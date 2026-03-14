import argparse
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
import yaml


def _default_config_path() -> Path:
    # Prefer repo's current layout: configs/camera.yaml; fallback: config/camera.yaml
    repo_root = Path(__file__).resolve().parents[1]
    p1 = repo_root / "configs" / "camera.yaml"
    p2 = repo_root / "config" / "camera.yaml"
    return p1 if p1.exists() else p2


def _normalize_topic(name: str) -> str:
    name = (name or "").strip()
    if not name:
        return ""
    return name if name.startswith("/") else f"/{name}"


def _collect_required_topics(cfg: dict) -> dict:
    """
    Returns: { section_name: [topic1, topic2, ...] } for enabled cameras only.
    """
    required: dict[str, list[str]] = {}
    for section, section_cfg in (cfg or {}).items():
        if not isinstance(section_cfg, dict):
            continue
        if not bool(section_cfg.get("enabled", False)):
            continue

        topics: list[str] = []
        topics.append(_normalize_topic(section_cfg.get("rgb_topic", "")))
        topics.append(_normalize_topic(section_cfg.get("depth_topic", "")))

        if bool(section_cfg.get("enable_ir", False)):
            topics.append(_normalize_topic(section_cfg.get("left_ir_topic", "")))
            topics.append(_normalize_topic(section_cfg.get("right_ir_topic", "")))

        # Keep only non-empty; empty means config missing
        topics = [t for t in topics if t]
        required[section] = topics
    return required


class TopicChecker(Node):
    def __init__(self) -> None:
        super().__init__("camera_topic_checker")

    def topic_set(self) -> set[str]:
        return {name for name, _types in self.get_topic_names_and_types()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Validate ROS topics referenced by configs/camera.yaml (enabled cameras only).")
    parser.add_argument("--config", "-c", default=str(_default_config_path()), help="Path to camera.yaml")
    parser.add_argument("--timeout-sec", "-t", type=float, default=5.0, help="Max seconds to wait for topics to appear (default: 5)")
    args = parser.parse_args(argv)

    config_path = Path(args.config).expanduser().resolve()
    if not config_path.exists():
        print(f"ERROR: config not found: {config_path}", file=sys.stderr)
        return 2

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    required_by_section = _collect_required_topics(cfg)
    if not required_by_section:
        print(f"No enabled cameras found in {config_path} (nothing to validate).")
        return 0

    required_topics = {t for ts in required_by_section.values() for t in ts}

    rclpy.init(args=None)
    node = TopicChecker()
    try:
        deadline = time.time() + max(0.0, float(args.timeout_sec))
        missing = set(required_topics)
        while time.time() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            available = node.topic_set()
            missing = required_topics - available
            if not missing:
                break

        available = node.topic_set()

        # Print per-section result (enabled cameras only)
        ok_sections = 0
        for section, topics in required_by_section.items():
            miss_sec = [t for t in topics if t not in available]
            if miss_sec:
                print(f"MISSING: {section}")
                for t in miss_sec:
                    print(f"  - {t}")
            else:
                print(f"OK: {section}")
                for t in topics:
                    print(f"  - {t}")
                ok_sections += 1

        if not missing:
            print(f"OK: all required topics exist (sections={ok_sections}, topics={len(required_topics)}).")
            return 0

        print("ERROR: missing required ROS topics:")
        for section, topics in required_by_section.items():
            miss_sec = [t for t in topics if t in missing]
            if miss_sec:
                print(f"  - {section}: {', '.join(miss_sec)}")
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())


