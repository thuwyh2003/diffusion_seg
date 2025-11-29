import os
import json
import cv2
import numpy as np
from pycococreator import pycoco

def convert_split(split_name):
    img_dir = f"/root/m2n2/BSR/BSDS500/data/images/{split_name}"
    gt_dir  = f"/root/m2n2/BSR/BSDS500/data/groundTruth/{split_name}"

    output_json = f"dataset/annotations/instances_{split_name}.json"

    images = []
    annotations = []
    categories = [{"id": 1, "name": "object"}]

    ann_id = 1
    for img_name in sorted(os.listdir(img_dir)):
        if not img_name.endswith(".jpg") and not img_name.endswith(".png"):
            continue
        
        img_path = os.path.join(img_dir, img_name)
        gt_path = os.path.join(gt_dir, img_name)

        if not os.path.exists(gt_path):
            continue
        
        # load image size
        img = cv2.imread(img_path)
        h, w = img.shape[:2]

        img_id = int(os.path.splitext(img_name)[0])

        # add image metadata
        images.append({
            "id": img_id,
            "file_name": img_name,
            "width": w,
            "height": h
        })

        # load mask
        mask = cv2.imread(gt_path, 0)
        if mask is None:
            continue
        
        # find connected regions
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 5:
                continue
            
            x, y, w_box, h_box = cv2.boundingRect(cnt)
            segmentation = cnt.flatten().tolist()

            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "area": area,
                "bbox": [x, y, w_box, h_box],
                "iscrowd": 0,
                "segmentation": [segmentation]
            })
            ann_id += 1

    coco_dict = {
        "images": images,
        "annotations": annotations,
        "categories": categories
    }

    with open(output_json, "w") as f:
        json.dump(coco_dict, f)
    
    print(f"Saved {output_json}")


if __name__ == "__main__":
    os.makedirs("dataset/annotations", exist_ok=True)

    for split in ["train", "val", "test"]:
        convert_split(split)
