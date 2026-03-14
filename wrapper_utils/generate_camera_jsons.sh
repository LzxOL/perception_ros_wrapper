#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="$(command -v python3)"
CAMERA_JSON_DIR="${ROOT_DIR}/camera_intrinsic_files"
CAMERA_YAML="${ROOT_DIR}/configs/camera.yaml"

usage() {
  echo "Usage: $0 --robot-name <name>"
  echo "  Example: $0 -r mt024"
}

ROBOT_NAME=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -r|--robot-name)
      ROBOT_NAME="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1"
      usage
      exit 2
      ;;
  esac
done

if [[ -z "${ROBOT_NAME}" ]]; then
  echo "ERROR: --robot-name is required"
  usage
  exit 2
fi

TIMEOUT_BIN="$(command -v timeout || true)"
if [[ -z "${TIMEOUT_BIN}" ]]; then
  echo "ERROR: 'timeout' command not found (coreutils). Please install it to enable 5s waiting protection."
  exit 2
fi

INTRINSIC_TASKS=(
  "/camera_head_front/color/camera_info::${ROBOT_NAME}_head_eye"
  "/left/color/camera_info::${ROBOT_NAME}_left_hand_eye"
  "/right/color/camera_info::${ROBOT_NAME}_right_hand_eye"
  "/camera_head_front/left_ir/camera_info::${ROBOT_NAME}_head_eye_left_ir"
  "/left/left_ir/camera_info::${ROBOT_NAME}_left_hand_eye_left_ir"
  "/right/left_ir/camera_info::${ROBOT_NAME}_right_hand_eye_left_ir"
)

D2C_TASKS=(
  "camera_head_front_depth_optical_frame::camera_head_front_color_optical_frame::${ROBOT_NAME}_head_eye"
  "left_depth_optical_frame::left_color_optical_frame::${ROBOT_NAME}_left_hand_eye"
  "right_depth_optical_frame::right_color_optical_frame::${ROBOT_NAME}_right_hand_eye"
)

run_intrinsic() {
  local topic="$1"
  local camera_name="$2"

  echo "Generating intrinsic JSON for ${camera_name} from ${topic}"
  timeout --signal=INT --kill-after=1s 5s \
    "${PYTHON_BIN}" "${ROOT_DIR}/wrapper_utils/get_intrinsic_params.py" \
      --topic-name "${topic}" \
      --camera-name "${camera_name}" || {
        ec=$?
        echo "ERROR: timeout after 5s waiting for CameraInfo on ${topic} (camera_name=${camera_name}), exit=${ec}"
        exit "${ec}"
      }
}

run_d2c() {
  local source="$1"
  local target="$2"
  local camera_name="$3"

  echo "Generating IR→RGB JSON for ${camera_name} (${source} → ${target})"
  timeout --signal=INT --kill-after=1s 5s \
    "${PYTHON_BIN}" "${ROOT_DIR}/wrapper_utils/get_d2c_params.py" \
      --source-frame "${source}" \
      --target-frame "${target}" \
      --camera-name "${camera_name}" || {
        ec=$?
        echo "ERROR: timeout after 5s waiting for TF ${source} -> ${target} (camera_name=${camera_name}), exit=${ec}"
        exit "${ec}"
      }
}

latest_json_basename() {
  local p
  # IMPORTANT: 这里不能把通配符 pattern 放进引号里，否则 * 不会展开，永远匹配不到文件
  p="$(ls -1t ${CAMERA_JSON_DIR}/$1 2>/dev/null | head -n 1 || true)"
  [[ -n "${p}" ]] && basename "${p}" || true
}

update_camera_yaml() {
  if [[ ! -f "${CAMERA_YAML}" ]]; then
    echo "WARN: camera yaml not found: ${CAMERA_YAML}"
    return 0
  fi

  local head_rgb head_ir head_d2c left_rgb left_ir left_d2c right_rgb right_ir right_d2c
  head_rgb="$(latest_json_basename "${ROBOT_NAME}_head_eye_intrinsic_result_*.json")"
  head_ir="$(latest_json_basename "${ROBOT_NAME}_head_eye_left_ir_intrinsic_result_*.json")"
  head_d2c="$(latest_json_basename "${ROBOT_NAME}_head_eye_ir_to_rgb_*.json")"
  left_rgb="$(latest_json_basename "${ROBOT_NAME}_left_hand_eye_intrinsic_result_*.json")"
  left_ir="$(latest_json_basename "${ROBOT_NAME}_left_hand_eye_left_ir_intrinsic_result_*.json")"
  left_d2c="$(latest_json_basename "${ROBOT_NAME}_left_hand_eye_ir_to_rgb_*.json")"
  right_rgb="$(latest_json_basename "${ROBOT_NAME}_right_hand_eye_intrinsic_result_*.json")"
  right_ir="$(latest_json_basename "${ROBOT_NAME}_right_hand_eye_left_ir_intrinsic_result_*.json")"
  right_d2c="$(latest_json_basename "${ROBOT_NAME}_right_hand_eye_ir_to_rgb_*.json")"

  CAMERA_YAML="${CAMERA_YAML}" HEAD_RGB="${head_rgb}" HEAD_IR="${head_ir}" HEAD_D2C="${head_d2c}" \
  LEFT_RGB="${left_rgb}" LEFT_IR="${left_ir}" LEFT_D2C="${left_d2c}" \
  RIGHT_RGB="${right_rgb}" RIGHT_IR="${right_ir}" RIGHT_D2C="${right_d2c}" \
  "${PYTHON_BIN}" - <<'PY'
import os, re
from pathlib import Path

p = Path(os.environ["CAMERA_YAML"])
lines = p.read_text(encoding="utf-8").splitlines(True)
m = {
    "head_eye": {
        "intrinsic_file": os.getenv("HEAD_RGB", ""),
        "ir_intrinsic_file": os.getenv("HEAD_IR", ""),
        "ir_to_rgb_file": os.getenv("HEAD_D2C", ""),
    },
    "left_hand_eye": {
        "intrinsic_file": os.getenv("LEFT_RGB", ""),
        "ir_intrinsic_file": os.getenv("LEFT_IR", ""),
        "ir_to_rgb_file": os.getenv("LEFT_D2C", ""),
    },
    "right_hand_eye": {
        "intrinsic_file": os.getenv("RIGHT_RGB", ""),
        "ir_intrinsic_file": os.getenv("RIGHT_IR", ""),
        "ir_to_rgb_file": os.getenv("RIGHT_D2C", ""),
    },
}

cur = None
changed = []
for i, line in enumerate(lines):
    mh = re.match(r"^([A-Za-z0-9_]+):\s*$", line)
    if mh:
        cur = mh.group(1)
        continue
    if cur not in m:
        continue
    for k, v in m[cur].items():
        if not v:
            continue
        if re.match(rf"^\s*{re.escape(k)}\s*:", line):
            indent = re.match(r"^(\s*)", line).group(1)
            new_line = f'{indent}{k}: "{v}"\n'
            if new_line != line:
                lines[i] = new_line
                changed.append(f"{cur}.{k}={v}")
            break

if changed:
    p.write_text("".join(lines), encoding="utf-8")
    print("Updated configs/camera.yaml:")
    for x in changed:
        print("  -", x)
else:
    print("No changes applied to configs/camera.yaml (no matching keys or empty JSON names).")
PY
}

echo "=== Generating intrinsic matrices ==="
for definition in "${INTRINSIC_TASKS[@]}"; do
  # bash 的 IFS 不支持多字符分隔符；不要用 IFS="::"
  topic="${definition%%::*}"
  camera_name="${definition#*::}"
  run_intrinsic "${topic}" "${camera_name}"
done

echo "=== Generating depth-to-color transforms ==="
for definition in "${D2C_TASKS[@]}"; do
  source="${definition%%::*}"
  rest="${definition#*::}"
  target="${rest%%::*}"
  camera_name="${rest#*::}"
  run_d2c "${source}" "${target}" "${camera_name}"
done

echo "=== Updating configs/camera.yaml to use newest generated JSONs ==="
update_camera_yaml

echo "=== All JSON files requested by this script have been generated ==="

