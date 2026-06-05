from dataset.TFAC_kitti_dataset import KittiTrackingDataset
from dataset.kitti_data_base import velo_to_cam
from tracker.TFAC_tracker import Tracker3D
import time
import tqdm
import os
from tracker.config import cfg, cfg_from_yaml_file
from tracker.box_op import *
import numpy as np
import argparse

from evaluation_HOTA.scripts.run_kitti import eval_kitti
from evaluation_HOTA.scripts.analyse_run_kitti import eval_kitti as eval_kitti_analyse


def wrap_to_pi(angle):
    """Normalize angle to [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def track_one_seq(seq_id, config):
    """
    tracking one sequence (CA motion model baseline) + AFCM modules:
    - appearance feature extraction (ResNet50)
    - appearance constraint in association (first stage threshold)
    - SF score filtering + optional 3D size filtering in dataset
    - orientation/velocity based dynamic lifespan management (ODLTM/VDLTM)
    """
    dataset_path = config.dataset_path
    detections_path = config.detections_path
    tracking_type = config.tracking_type
    detections_path += "/" + str(seq_id).zfill(4)

    enable_appearance = bool(getattr(config, 'enable_appearance', True))

    # init tracker (appearance on/off)
    tracker = Tracker3D(box_type="Kitti", tracking_features=enable_appearance, config=config)
    tracker.current_seq_id = seq_id

    dataset = KittiTrackingDataset(
        dataset_path,
        seq_id=seq_id,
        ob_path=detections_path,
        type=[tracking_type],
        config=config,
        load_image=enable_appearance
    )

    # init ResNet50 feature extractor only when enable_appearance=True
    feature_extractor = None
    preprocess = None
    gpu_device = None
    if enable_appearance:
        import torch
        import torch.nn as nn
        import torchvision.models as models
        from torchvision import transforms

        if hasattr(config, 'gpu_id') and config.gpu_id >= 0:
            if torch.cuda.is_available() and config.gpu_id < torch.cuda.device_count():
                gpu_device = f'cuda:{config.gpu_id}'
                print(f"Using GPU {config.gpu_id} for ResNet50 feature extraction")
            else:
                gpu_device = 'cpu'
                print(f"Warning: specified GPU {getattr(config, 'gpu_id', -1)} unavailable, using CPU")
        else:
            gpu_device = 'cpu'
            print("Using CPU for ResNet50 feature extraction")

        resnet = models.resnet50(pretrained=True)
        feature_extractor = nn.Sequential(*list(resnet.children())[:-1])  # remove fc
        feature_extractor.eval()
        feature_extractor.to(gpu_device)

        preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    all_time = 0
    frame_num = 0

    for i in range(len(dataset)):
        P2, V2C, points, image, objects, det_scores, pose, bboxes_2d = dataset[i]

        # keep legacy thresholds (works together with SF filtering in dataset)
        mask = det_scores > config.input_score
        objects = objects[mask]
        det_scores = det_scores[mask]
        bboxes_2d = bboxes_2d[mask]

        appearance_features = None
        if enable_appearance:
            # extract appearance features in batch
            import torch
            import torch.nn as nn

            appearance_features = []
            if image is not None and len(objects) > 0:
                max_batch_size = getattr(config, 'feature_extraction_batch_size', 32)
                valid_crops = []
                valid_indices = []

                for obj_idx in range(len(objects)):
                    x1, y1, x2, y2 = bboxes_2d[obj_idx].astype(int)
                    x1 = max(0, min(x1, image.shape[1] - 1))
                    y1 = max(0, min(y1, image.shape[0] - 1))
                    x2 = max(x1 + 1, min(x2, image.shape[1]))
                    y2 = max(y1 + 1, min(y2, image.shape[0]))
                    crop = image[y1:y2, x1:x2].copy()
                    if crop.size > 0 and crop.shape[0] > 0 and crop.shape[1] > 0:
                        valid_crops.append(crop)
                        valid_indices.append(obj_idx)

                if len(valid_crops) > 0:
                    num_batches = (len(valid_crops) + max_batch_size - 1) // max_batch_size
                    for batch_idx in range(num_batches):
                        start_idx = batch_idx * max_batch_size
                        end_idx = min(start_idx + max_batch_size, len(valid_crops))
                        batch_crops = valid_crops[start_idx:end_idx]
                        batch_valid_indices = valid_indices[start_idx:end_idx]
                        try:
                            batch_tensors = [preprocess(crop) for crop in batch_crops]
                            batch_tensor = torch.stack(batch_tensors).to(gpu_device)
                            with torch.no_grad():
                                batch_feats = feature_extractor(batch_tensor)  # [B, 2048, 1, 1]
                                batch_feats = batch_feats.squeeze(-1).squeeze(-1)  # [B, 2048]
                                batch_feats = nn.functional.normalize(batch_feats, p=2, dim=1)
                            batch_feats_cpu = batch_feats.cpu().numpy()
                            for feat_idx, orig_idx in enumerate(batch_valid_indices):
                                while len(appearance_features) <= orig_idx:
                                    appearance_features.append(None)
                                appearance_features[orig_idx] = batch_feats_cpu[feat_idx]
                        except Exception as e:
                            print(f"Batch feature extraction failed (batch {batch_idx + 1}/{num_batches}): {e}")
                            for orig_idx in batch_valid_indices:
                                while len(appearance_features) <= orig_idx:
                                    appearance_features.append(None)
                                appearance_features[orig_idx] = np.zeros(2048, dtype=np.float32)

                for obj_idx in range(len(objects)):
                    if obj_idx >= len(appearance_features) or appearance_features[obj_idx] is None:
                        if obj_idx >= len(appearance_features):
                            appearance_features.append(np.zeros(2048, dtype=np.float32))
                        else:
                            appearance_features[obj_idx] = np.zeros(2048, dtype=np.float32)
            else:
                appearance_features = [np.zeros(2048, dtype=np.float32) for _ in range(len(objects))]

            appearance_features = np.array(appearance_features) if len(appearance_features) > 0 else np.zeros((0, 2048), dtype=np.float32)

        start = time.time()
        tracker.tracking(
            objects[:, :7],
            features=appearance_features,
            scores=det_scores,
            pose=pose,
            timestamp=i,
            loss=getattr(config, 'IF_USE_DIOU', False)
        )
        end = time.time()
        all_time += end - start
        frame_num += 1

    if len(dataset) > 0:
        tracker.current_timestamp = len(dataset) - 1

    return dataset, tracker, all_time, frame_num


def save_one_seq(dataset, seq_id, tracker, config):
    """saving tracking results"""
    save_path = config.save_path
    tracking_type = config.tracking_type
    s = time.time()
    tracks = tracker.post_processing(config)
    proc_time = s - time.time()
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    save_name = os.path.join(save_path, str(seq_id).zfill(4) + '.txt')

    frame_first_dict = {}
    for ob_id in tracks.keys():
        track = tracks[ob_id]
        for frame_id in track.trajectory.keys():
            ob = track.trajectory[frame_id]
            if ob.updated_state is None:
                continue
            if ob.score < config.post_score:
                continue
            if frame_id in frame_first_dict.keys():
                frame_first_dict[frame_id][ob_id] = (np.array(ob.updated_state.T), ob.score)
            else:
                frame_first_dict[frame_id] = {ob_id: (np.array(ob.updated_state.T), ob.score)}

    with open(save_name, 'w+') as f:
        for i in range(len(dataset)):
            P2, V2C, points, image, _, _, pose, _ = dataset[i]
            new_pose = np.mat(pose).I
            if i in frame_first_dict.keys():
                objects = frame_first_dict[i]
                for ob_id in objects.keys():
                    updated_state, score = objects[ob_id]

                    box_template = np.zeros(shape=(1, 7))
                    box_template[0, 0:3] = updated_state[0, 0:3]
                    motion_model = str(getattr(config, 'motion_model', 'ca')).lower()
                    if motion_model == 'ctra':
                        # CTRA state: [x,y,z,w,h,l,v,a,theta,omega] -> 10 dims
                        box_template[0, 3:6] = updated_state[0, 3:6]
                        box_template[0, 6] = updated_state[0, 8]
                    else:
                        # CA state: [x,y,z,vx,vy,vz,ax,ay,az,w,h,l,yaw,...]
                        box_template[0, 3:7] = updated_state[0, 9:13]

                    box = register_bbs(box_template, new_pose)
                    box[:, 6] = -box[:, 6] - np.pi / 2
                    box[:, 6] = wrap_to_pi(box[:, 6])
                    box[:, 2] -= box[:, 5] / 2
                    box[:, 0:3] = velo_to_cam(box[:, 0:3], V2C)[:, 0:3]
                    box = box[0]

                    box2d = bb3d_2_bb2d(box, P2)
                    print('%d %d %s -1 -1 -10 %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f'
                          % (i, ob_id, tracking_type, box2d[0][0], box2d[0][1], box2d[0][2],
                             box2d[0][3], box[5], box[4], box[3], box[0], box[1], box[2], box[6], score),
                          file=f)
    return proc_time


def tracking_val_seq(arg):
    yaml_file = arg.cfg_file
    config = cfg_from_yaml_file(yaml_file, cfg)
    config._config_file_path = yaml_file

    print("\nconfig file:", yaml_file)
    print("data path: ", config.dataset_path)
    print('detections path: ', config.detections_path)

    save_path = config.save_path
    os.makedirs(save_path, exist_ok=True)

    seq_list = config.tracking_seqs
    print("tracking seqs: ", seq_list)

    all_time, frame_num = 0, 0
    for id in tqdm.trange(len(seq_list)):
        seq_id = seq_list[id]
        dataset, tracker, this_time, this_num = track_one_seq(seq_id, config)
        proc_time = save_one_seq(dataset, seq_id, tracker, config)

        print(f"\nTrack lifespan statistics for sequence {seq_id:04d}:")
        tracker.print_track_lifespan()

        all_time += this_time
        all_time += proc_time
        frame_num += this_num

    print("Tracking time: ", all_time)
    print("Tracking frames: ", frame_num)
    print("Tracking FPS:", frame_num / all_time)
    print("Tracking ms:", all_time / frame_num)

    enable_analysis = getattr(config, 'enable_analysis_evaluation', False)
    if enable_analysis:
        print("\nRunning evaluation with analysis...")
        analysis_sequences_with_matrices = getattr(config, 'analysis_sequences_with_matrices', None)
        eval_kitti_analyse(analysis_sequences_with_matrices=analysis_sequences_with_matrices)
    else:
        print("\nRunning standard evaluation...")
        eval_kitti()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default="config/global/TFAC_virconv_mot.yaml",
                        help='specify the config for tracking')
    args = parser.parse_args()
    tracking_val_seq(args)


