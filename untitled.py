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
# cocoGt = coco.COCO("/root/m2n2/datasets/coco/Berkeley/gt.json")
# imgIds = cocoGt.getImgIds()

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

# img=os.listdir("/root/m2n2/datasets/coco/Berkeley/images")
# print(len(img))

# mask=os.listdir("/root/m2n2/datasets/raw/Berkeley/masks")
# print(len(mask))

# import json

# with open("/root/m2n2/datasets/coco/Berkeley/gt.json",'r') as f:
#     js=json.load(f)
# for key,value in js.items():
#     print(key,len(value))

import torch 
# cross=torch.randn([1,5,16384,77])
# cross = cross.mean(dim=1)[0]                       # [16384,77]
# # token_coord = torch.arange(77, device=cross.device).float() * (128*128 / 77)
# # print(token_coord)
# # token_coord = token_coord.long()                   # 77 个网格索引
# idx=torch.linspace(0,cross.shape[0]-1,step=77,device=cross.device,dtype=torch.long)
# # 先散回 16384 空间
# cross_spatial = torch.zeros([16384,16384], device=cross.device)
# cross_spatial[:,idx] = cross   # 平均像素响应
# print(cross_spatial)
# cross_map = cross_spatial.view(128,128,128,128)
out_shape=tuple([128, 128])
point=tuple([315,207])
in_shape=tuple([500,375])
print(np.array(in_shape)[::-1])
print(np.array(out_shape)[::-1]-1)
attn_coords=(np.array(out_shape)[::-1] - 1) * np.array(point) / np.array(in_shape)[::-1]

x0 = min(max(0, int(attn_coords[0])), out_shape[1] - 1)
y0 = min(max(0, int(attn_coords[1])), out_shape[0] - 1)
x1 = min(x0 + 1, out_shape[1] - 1)
y1 = min(y0 + 1, out_shape[0] - 1)
factor_x = attn_coords[0] - x0
factor_y = attn_coords[1] - y0
print("factor_x",factor_x)
print("factor_y",factor_y)
inv_x = 1.0 - factor_x
inv_y = 1.0 - factor_y

seg_map = torch.zeros((out_shape[0], out_shape[1]))
seg_map[y0, x0] += inv_x * inv_y
seg_map[y0, x1] += factor_x * inv_y
seg_map[y1, x0] += inv_x * factor_y
seg_map[y1, x1] += factor_x * factor_y
print(seg_map[50:55,104:110])
# We normalize to get a segmentation map with max value of 1
seg_map /= torch.max(seg_map)