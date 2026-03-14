import time
import argparse
from tqdm import tqdm
from glob import glob
import json
import os
import cv2
from loguru import logger
from bioexp_detector import BioExpDetector
from common_utils import convert_yolo_results_to_coco_format

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Bioexp Detection")
    parser.add_argument("-input_path", "-i", type=str,
                        default="./assets", help="Input data")
    parser.add_argument("--output", "-o", type=str,
                        default="./outputs", help="Path to output dir")
    parser.add_argument("--extension", "-ext", type=str,
                        default=".png", help="Image extension")
    args = parser.parse_args()

    input_path = args.input_path
    output = args.output
    ext = args.extension

    assert os.path.exists(input_path), f"{input_path} not found!"
    os.makedirs(output, exist_ok=True)

    img_list = []
    if input_path.endswith(ext):
        img_list.append(input_path)
    else:
        img_list = sorted(glob(os.path.join(input_path, f"**/*{ext}"),
                               recursive=True))
    # init detector
    detector = BioExpDetector(device="cuda:0")

    print(f"Found {len(img_list)} images.")

    # for test
    total_time = 0
    classes = None

    for img_id, img_path in tqdm(enumerate(img_list), total=len(img_list)):
        img = cv2.imread(img_path)

        img_name = os.path.basename(img_path)
        save_img_path = os.path.join(
            output, f"vis_{img_name.replace(ext, '.jpg')}")
        save_json_path = os.path.join(
            output, f"{img_name.replace(ext, '.json')}")

        start = time.time()
        # pred: ultralytics Results; results: customized handful results
        # if img_id == 0:
        #     results = detector(
        #         img, classes=[3], get_seg_masks=True)
        #     # box = np.array(results[0]["bbox"], dtype=int)
        #     results = detector.track_customized_bboxes(
        #         img, results[0]["bbox"], classes=[3])
        # else:
        #     results = detector.track_customized_bboxes(img)
        results = detector(
            img, classes=classes, get_seg_masks=True, sort_by="center")
        end = time.time()
        total_time += (end - start)
        vis_img = detector.vis_res(results, img)
        # save vis img
        cv2.imwrite(save_img_path, vis_img)

        # # Save in COCO format
        height, width = img.shape[:2]
        coco_result = convert_yolo_results_to_coco_format(
            results, 0, img_name, (height, width), detector.id2name_dict)
        with open(save_json_path, "w+") as f:
            json.dump(coco_result, f, indent=2)

    logger.info(
        f"Total time consumed: {total_time}, average time: {total_time/len(img_list) if len(img_list) > 0 else 0:.4f}")
