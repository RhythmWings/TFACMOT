# TFACMOT
This is the official code repository for "TFACMOT: Dynamic 3D Multi-Object Tracking with Temporal-Fused Appearance Constraints". The current version does not include some tracker-related files. The complete version will be uploaded upon the paper's publication.

![](./doc/TFACMOT_wb.png)

## Kitti Results
Metrics on the KITTI tracking val seq [1,6,8,10,12,13,14,15,16,18,19]:

|detector|HOTA|DetA|AssA|
|:---:|:---:|:---:|:---:|
|PV-RCNN|81.179|78.400|84.323|
|CasA|83.794|81.390|86.434|
|VirConv|86.486|84.305|88.835|
 
 Metrics on the KITTI tracking test seq:

|detector|HOTA|DetA|AssA|
|:---:|:---:|:---:|:---:|
|VirConv|81.91|78.68|85.88|

## Acknowledgement

This project is not possible without the following excellent open-source codebases:

- [VirConvTrack](https://github.com/hailanyi/3D-Multi-Object-Tracker)
- [Poly-MOT](https://github.com/lixiaoyu2000/Poly-MOT)
