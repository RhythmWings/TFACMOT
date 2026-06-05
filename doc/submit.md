## A guide to submit results to KITTI test set

1. You need create a KITTI account.
2. You need prepare the test set detections, and organize the files as follows. This work already utilizes a portion of the data, which is obtained from: [VirConvTrack](https://github.com/hailanyi/3D-Multi-Object-Tracker). The method can be extended with additional detection data by practitioners.
```
data
└── virconv
       ├── testing
       |      ├──0000
       |      |    ├──000001.txt
       |      |    ├──....txt
       |      |    └──000153.txt
       |      ├──...
       |      └──0020
```
3. Modify the [config/TFAC_virconv_mot.yaml] to adapt the test set:

```
dataset_path: "data/tracking/training" # training -> testing
detections_path: "data/virconv/training" # training -> testing

tracking_seqs:  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28] # test tracking seq

```
4. Modify the config file path in [TFAC_kitti_3DMOT.py], and run the TFAC_kitti_3DMOT.py:

```
    parser.add_argument('--cfg_file', type=str, default="config/global/TFAC_virconv_mot.yaml",
                        help='specify the config for tracking')
```
5. The tracking results are saved into save_path in [config/TFAC_virconv_mot.yaml], you need zip all the .txt files into a single .zip file. The file can be submitted to KITTI website based on your KITTI account.
