# import numpy as np
# from scipy.io import loadmat
# from PIL import Image

# mat = loadmat("/root/m2n2/BSR/BSDS500/data/groundTruth/train/2092.mat")
# mask = mat["groundTruth"][0][2][0][0][0]

# mask = np.squeeze(mask).astype(np.uint8)

# # 如果是 0/1 mask，转成 0/255
# # if mask.max() == 1:
# #     mask = mask * 255
# print(mask)
# mask=mask*10
# Image.fromarray(mask).save("mask.png")
# print("saved mask.png")

from pycocotools import coco
import os
import cv2
from PIL import Image
import numpy as np
cocoGt = coco.COCO("/root/m2n2/datasets/coco/Berkeley/gt.json")
imgIds = cocoGt.getImgIds()

# # print(imgIds)
# imgId=imgIds[1]
# img_info = cocoGt.loadImgs([imgId])[0]
# print(img_info)
# img_fname = os.path.join("/root/m2n2/datasets/coco/Berkeley/images", img_info['file_name'])
# img = cv2.imread(img_fname)[:, :, ::-1]
# print(img)
# ann_ids = cocoGt.getAnnIds(imgIds=[int(imgId)])
# print(ann_ids)
# annotations = cocoGt.loadAnns(ann_ids)
# # print(annotations)



# gt_masks = np.zeros((len(annotations), img.shape[0], img.shape[1]), dtype=int)
# for ann_idx, annotation in enumerate(annotations):
#     gt_masks[ann_idx] = cocoGt.annToMask(annotation)
#     print("annotation",annotation)
#     print(cocoGt.annToMask(annotation))
#     Image.fromarray(cocoGt.annToMask(annotation)*255).save(f"/root/m2n2/ann_mask{ann_idx}.png")

img=os.listdir("/root/m2n2/datasets/coco/Berkeley/images")
print(len(img))

mask=os.listdir("/root/m2n2/datasets/raw/Berkeley/masks")
print(len(mask))

import json

with open("/root/m2n2/datasets/coco/Berkeley/gt.json",'r') as f:
    js=json.load(f)
for key,value in js.items():
    print(key,len(value))