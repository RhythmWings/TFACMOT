import numpy as np
import re
from .kitti_data_base import *
import os


def wrap_to_pi(angle_array):
    """Normalize angles to [-pi, pi)."""
    return (angle_array + np.pi) % (2 * np.pi) - np.pi


class KittiDetectionDataset:
    def __init__(self, root_path):
        self.root_path = root_path
        self.velo_path = os.path.join(self.root_path, "velodyne")
        self.image_path = os.path.join(self.root_path, "image_2")
        self.calib_path = os.path.join(self.root_path, "calib")
        self.label_path = os.path.join(self.root_path, "label_2")
        self.all_ids = os.listdir(self.velo_path)

    def __len__(self):
        return len(self.all_ids)

    def __getitem__(self, item):
        name = str(item).zfill(6)
        velo_path = os.path.join(self.velo_path, name + '.bin')
        image_path = os.path.join(self.image_path, name + '.png')
        calib_path = os.path.join(self.calib_path, name + '.txt')
        label_path = os.path.join(self.label_path, name + ".txt")

        P2, V2C = read_calib(calib_path)
        points = read_velodyne(velo_path, P2, V2C)
        image = read_image(image_path)
        labels, label_names = read_detection_label(label_path)
        labels[:, 3:6] = cam_to_velo(labels[:, 3:6], V2C)[:, :3]
        return P2, V2C, points, image, labels, label_names


class KittiTrackingDataset:
    """
    TFAC dataset:
    - returns 2D bboxes for appearance feature extraction
    - supports SF score filtering (sigmoid normalized) and optional 3D size filtering
    """
    def __init__(self, root_path, seq_id, ob_path=None, load_image=True, load_points=False, type=["Car"], config=None):
        self.seq_name = str(seq_id).zfill(4)
        self.root_path = root_path
        self.velo_path = os.path.join(self.root_path, "velodyne", self.seq_name)
        self.image_path = os.path.join(self.root_path, "image_02", self.seq_name)
        self.calib_path = os.path.join(self.root_path, "calib", self.seq_name)
        self.pose_path = os.path.join(self.root_path, "pose", self.seq_name, 'pose.txt')
        self.type = type
        self.config = config

        self.all_ids = os.listdir(self.velo_path)
        calib_path = self.calib_path + '.txt'
        self.P2, self.V2C = read_calib(calib_path)
        self.poses = read_pose(self.pose_path)
        self.load_image = load_image
        self.load_points = load_points
        self.ob_path = ob_path

    def __len__(self):
        return len(self.all_ids) - 1

    def sigmoid(self, x):
        return 1.0 / (1 + np.exp(-float(x)))

    def _get_cfg(self, key, default=None):
        if self.config is None:
            return default
        return getattr(self.config, key, default)

    def __getitem__(self, item):
        SF_threshold = self._get_cfg('SF_threshold', -100.0)
        enable_size_filter = self._get_cfg('use_car_filtered_dataset', False)

        min_car_length = self._get_cfg('min_car_length', 0.0)
        min_car_width = self._get_cfg('min_car_width', 0.0)
        min_car_height = self._get_cfg('min_car_height', 0.0)
        max_car_length = self._get_cfg('max_car_length', float('inf'))
        max_car_width = self._get_cfg('max_car_width', float('inf'))
        max_car_height = self._get_cfg('max_car_height', float('inf'))
        min_lw_ratio = self._get_cfg('min_car_length_width_ratio', 0.0)
        max_lw_ratio = self._get_cfg('max_car_length_width_ratio', float('inf'))
        min_wh_ratio = self._get_cfg('min_car_width_height_ratio', 0.0)
        max_wh_ratio = self._get_cfg('max_car_width_height_ratio', float('inf'))
        min_lh_ratio = self._get_cfg('min_car_length_height_ratio', 0.0)
        max_lh_ratio = self._get_cfg('max_car_length_height_ratio', float('inf'))

        name = str(item).zfill(6)
        velo_path = os.path.join(self.velo_path, name + '.bin')
        image_path = os.path.join(self.image_path, name + '.png')

        points = read_velodyne(velo_path, self.P2, self.V2C) if self.load_points else None
        image = read_image(image_path) if self.load_image else None
        pose = self.poses[item] if item in self.poses.keys() else None

        bboxes_2d_list = []
        if self.ob_path is not None:
            ob_path = os.path.join(self.ob_path, name + '.txt')
            if not os.path.exists(ob_path):
                objects = np.zeros(shape=(0, 7), dtype=np.float32)
                det_scores = np.zeros(shape=(0,), dtype=np.float32)
                bboxes_2d = np.zeros(shape=(0, 4), dtype=np.float32)
            else:
                objects_list = []
                det_scores_list = []
                with open(ob_path) as f:
                    for each_ob in f.readlines():
                        infos = re.split(' ', each_ob.strip())
                        if len(infos) < 16:
                            continue
                        if infos[0] not in self.type:
                            continue

                        raw_score = float(infos[15])
                        nor_score = self.sigmoid(raw_score)
                        if nor_score <= SF_threshold:
                            continue

                        # KITTI label format in this repo:
                        # infos[8:15] -> [w, h, l, x, y, z, yaw]
                        w = float(infos[8])
                        h = float(infos[9])
                        l = float(infos[10])
                        if enable_size_filter:
                            if (w < min_car_width or w > max_car_width or
                                    h < min_car_height or h > max_car_height or
                                    l < min_car_length or l > max_car_length):
                                continue
                            # ratio filters: l/w, w/h, l/h (skip if denominator too small)
                            eps = 1e-6
                            if w > eps:
                                lw = l / w
                                if lw < min_lw_ratio or lw > max_lw_ratio:
                                    continue
                            if h > eps:
                                wh = w / h
                                lh = l / h
                                if wh < min_wh_ratio or wh > max_wh_ratio:
                                    continue
                                if lh < min_lh_ratio or lh > max_lh_ratio:
                                    continue

                        objects_list.append(infos[8:15])
                        det_scores_list.append(raw_score)
                        bboxes_2d_list.append([float(infos[4]), float(infos[5]), float(infos[6]), float(infos[7])])

                if len(objects_list) != 0:
                    objects = np.array(objects_list, np.float32)
                    objects[:, 3:6] = cam_to_velo(objects[:, 3:6], self.V2C)[:, :3]
                    objects[:, 6] = wrap_to_pi(objects[:, 6])
                    det_scores = np.array(det_scores_list, np.float32)
                    bboxes_2d = np.array(bboxes_2d_list, dtype=np.float32)
                else:
                    objects = np.zeros(shape=(0, 7), dtype=np.float32)
                    det_scores = np.zeros(shape=(0,), dtype=np.float32)
                    bboxes_2d = np.zeros(shape=(0, 4), dtype=np.float32)
        else:
            objects = np.zeros(shape=(0, 7), dtype=np.float32)
            det_scores = np.zeros(shape=(0,), dtype=np.float32)
            bboxes_2d = np.zeros(shape=(0, 4), dtype=np.float32)

        return self.P2, self.V2C, points, image, objects, det_scores, pose, bboxes_2d


