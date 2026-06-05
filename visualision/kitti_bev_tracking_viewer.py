"""
Visualize KITTI tracking results in LiDAR BEV.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_VIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_ROOT, _VIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset.kitti_data_base import cam_to_velo, read_calib, read_pose, read_tracking_label
from viewer.color_map import generate_objects_color_map, generate_objects_colors

_OBJECTS_COLOR_MAP = generate_objects_color_map("rainbow")

# =============================================================================
# User config
# =============================================================================
USER = {
    # Sequence id
    "seq_id": 20,
    # KITTI tracking training root
    "dataset_root": r"../data/tracking/training",
    # Tracking result
    "track_label_file": r"data/kitti_tracking/TFAC/0020.txt",
    # For per-frame txt directory, set this and track_label_file to None
    "track_label_dir": None,
    # Output directory; saves BEV/{frame:06d}.png
    "save_path": r"result/TFAC/0020/bev_velodyne",
    # Classes to draw
    "classes": ("Car", "Van", "Truck", "Misc"),
    # Frame range: None = full sequence; or (start, end) inclusive, same as 000000 numbering
    "frame_index_range": (223, 242), #9: (110, 142), 20: (223, 242),
    # BEV extent 
    "bev_x_range": (0.0, 80.0),
    "bev_y_range": (-40.0, 40.0),
    # Meters per pixel; resolution inferred from ranges
    "bev_resolution_m": 0.1,
    # Point cloud height filter (meters); None = no filter
    "z_filter": (-2.5, 3.0),
    # Forward point cloud filter (x>0), same default as read_velodyne
    "x_forward_only": True,
    "show_track_ids": True,
    "show_class_names": False,
    # "camera" = KITTI tracking txt (camera frame, transformed to LiDAR for BEV via calib)
    "box_coordinate": "camera",
    "label_in_ref_frame": True,
    "use_pose": False,
    # False: raw point cloud only
    "show_boxes": True,
}


def _iter_frame_indices(n_frames: int, frame_index_range) -> range:
    if frame_index_range is None:
        return range(n_frames)
    if not (isinstance(frame_index_range, (tuple, list)) and len(frame_index_range) == 2):
        raise ValueError("frame_index_range must be None or (start, end) inclusive")
    start_id, end_id = int(frame_index_range[0]), int(frame_index_range[1])
    if start_id < 0 or end_id < start_id:
        raise ValueError("frame_index_range requires start>=0 and end>=start")
    if start_id >= n_frames:
        return range(0, 0)
    return range(start_id, min(end_id + 1, n_frames))


def _read_velodyne_bin(path: str, x_forward_only: bool = True) -> np.ndarray:
    """Read velodyne .bin; shape (N,4)."""
    pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    if x_forward_only:
        pts = pts[pts[:, 0] > 0]
    return pts


def _load_tracking_by_frame(
    track_file: Optional[str],
    track_dir: Optional[str],
    classes: Sequence[str],
) -> Tuple[Dict[int, List[np.ndarray]], Dict[int, List[str]], Dict[int, List[int]]]:
    """
    Returns frame_id -> boxes (M,8) each row [h,w,l,x,y,z,ry,track_id] (camera frame),
    names, ids.
    """
    classes_set = {c.strip() for c in classes}

    if track_file is not None and os.path.isfile(track_file):
        frame_dict, names_dict = read_tracking_label(track_file, list(classes_set))
        ids_dict: Dict[int, List[int]] = {}
        for fid, boxes in frame_dict.items():
            arr = np.array(boxes, dtype=np.float32)
            ids_dict[fid] = arr[:, -1].astype(int).tolist()
            frame_dict[fid] = arr[:, :-1]
        return frame_dict, names_dict, ids_dict

    if track_dir is None:
        raise FileNotFoundError("Set track_label_file or track_label_dir")

    frame_dict = {}
    names_dict = {}
    ids_dict = {}
    for name in sorted(os.listdir(track_dir)):
        if not name.endswith(".txt"):
            continue
        fid = int(os.path.splitext(name)[0])
        path = os.path.join(track_dir, name)
        boxes_list: List[np.ndarray] = []
        names_list: List[str] = []
        ids_list: List[int] = []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for raw in f:
                parts = re.split(r"\s+", raw.strip())
                if len(parts) < 17:
                    continue
                cls = parts[2]
                if cls not in classes_set:
                    continue
                tid = int(parts[1])
                hwlxyzry = np.array(parts[10:17], dtype=np.float32)
                boxes_list.append(hwlxyzry)
                names_list.append(cls)
                ids_list.append(tid)
        if boxes_list:
            frame_dict[fid] = boxes_list
            names_dict[fid] = names_list
            ids_dict[fid] = ids_list
    return frame_dict, names_dict, ids_dict


def _normalize_boxes_hwl(raw_boxes) -> np.ndarray:
    """
    Normalize to (M, 7) [h,w,l,x,y,z,ry] (camera frame).
    track_label_file path may yield ndarray per frame; per-frame dir yields list[np.ndarray].
    """
    if raw_boxes is None:
        return np.zeros((0, 7), dtype=np.float32)
    if isinstance(raw_boxes, np.ndarray):
        arr = np.asarray(raw_boxes, dtype=np.float32)
        if arr.size == 0:
            return np.zeros((0, 7), dtype=np.float32)
        if arr.ndim == 1:
            return arr.reshape(1, -1)[:, :7]
        return arr[:, :7]
    if isinstance(raw_boxes, list):
        if len(raw_boxes) == 0:
            return np.zeros((0, 7), dtype=np.float32)
        rows = [np.asarray(b, dtype=np.float32).reshape(-1)[:7] for b in raw_boxes]
        return np.stack(rows, axis=0)
    return np.zeros((0, 7), dtype=np.float32)


def _track_colors_bgr(track_ids: Sequence[int]) -> List[Tuple[int, int, int]]:
    """
    Same as 2D ``Viewer.add_3D_boxes``: ``viewer.color_map``, then RGB→BGR.
    """
    if len(track_ids) == 0:
        return []
    rgb = generate_objects_colors(track_ids, _OBJECTS_COLOR_MAP)
    return [(int(c[2]), int(c[1]), int(c[0])) for c in rgb]


def _filter_frame_by_classes(
    boxes_hwl: np.ndarray,
    names: Sequence[str],
    track_ids: Sequence[int],
    classes: Sequence[str],
) -> Tuple[np.ndarray, List[str], List[int]]:
    """Same filtering as 2D ``mask = np.isin(label_names, classes)``; preserves order."""
    if boxes_hwl.shape[0] == 0:
        return boxes_hwl, [], []
    names_arr = np.asarray(names)
    mask = np.isin(names_arr, list(classes))
    if not np.any(mask):
        return np.zeros((0, 7), dtype=np.float32), [], []
    return (
        boxes_hwl[mask],
        names_arr[mask].tolist(),
        np.asarray(track_ids, dtype=np.int32)[mask].tolist(),
    )


def _draw_bev_label(
    canvas: np.ndarray,
    text: str,
    anchor_u: int,
    anchor_v: int,
    color_bgr: Tuple[int, int, int],
    font_scale: float = 0.55,
    thickness: int = 1,
) -> None:
    """Draw ID above box exterior; style aligned with Viewer.show_2D: no fill, small colored text."""
    if not text:
        return
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    H, W = canvas.shape[0], canvas.shape[1]
    tx = int(anchor_u - tw // 2)
    ty = int(anchor_v - 8)
    ty = max(th + 2, min(H - baseline - 2, ty))
    tx = max(2, min(W - tw - 2, tx))
    # Thin black outline for readability without obscuring box edges
    cv2.putText(canvas, text, (tx, ty), font, font_scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(canvas, text, (tx, ty), font, font_scale, color_bgr, thickness, cv2.LINE_AA)


def _box_bottom_corners_cam(h: float, w: float, l: float, x: float, y: float, z: float, ry: float) -> np.ndarray:
    """
    KITTI camera-frame bottom corners (x-z plane, rotation_y about camera Y).

    Tracking txt stores native KITTI ``ry``; do not use ``pi - yaw`` from ``bb3d_2_bb2d``
    (that is OpenPCDet yaw); misuse adds 180° in x-z and flips BEV left/right vs point cloud.
    """
    x_corners = np.array([l / 2, l / 2, -l / 2, -l / 2], dtype=np.float64)
    z_corners = np.array([w / 2, -w / 2, -w / 2, w / 2], dtype=np.float64)
    y_corners = np.zeros(4, dtype=np.float64)
    c, s = np.cos(ry), np.sin(ry)
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    corners = np.vstack([x_corners, y_corners, z_corners])
    corners = (R @ corners).T + np.array([x, y, z], dtype=np.float64)
    return corners.astype(np.float32)


def _velo_world_to_frame_velo(xyz: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """
    KITTI pose: velo_t -> world (seq frame 0). Transform world/ref Velodyne points to frame-t ego LiDAR.
    Inverse of ``register_bbs(box, pose.I)`` when saving labels (row-vector right-multiply ``pose.T``).
    """
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    hom = np.concatenate([pts[:, :3], np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
    inv_pose = np.linalg.inv(pose)
    out = hom @ inv_pose.T
    return out[:, :3].astype(np.float32)


def _boxes_cam_to_velo_xy(
    boxes_hwl: np.ndarray,
    V2C: np.ndarray,
    pose: Optional[np.ndarray] = None,
    label_in_ref_frame: bool = True,
) -> List[np.ndarray]:
    """Camera-frame KITTI boxes -> calib -> (optional) current-frame LiDAR -> BEV (x,y)."""
    polys: List[np.ndarray] = []
    for row in boxes_hwl:
        h, w, l, x, y, z, ry = [float(v) for v in row[:7]]
        corners_cam = _box_bottom_corners_cam(h, w, l, x, y, z, ry)
        corners_velo = cam_to_velo(corners_cam, V2C)
        if label_in_ref_frame and pose is not None:
            corners_velo = _velo_world_to_frame_velo(corners_velo, pose)
        polys.append(corners_velo[:, 0:2].astype(np.float32))
    return polys


def _box_bottom_corners_velo(h: float, w: float, l: float, x: float, y: float, z: float, ry: float) -> np.ndarray:
    """
    KITTI LiDAR bottom corners: x forward, y left, z up; (x,y,z) is bottom center, ry about z.
    """
    pts = np.array(
        [
            [l / 2, w / 2, 0.0],
            [l / 2, -w / 2, 0.0],
            [-l / 2, -w / 2, 0.0],
            [-l / 2, w / 2, 0.0],
        ],
        dtype=np.float64,
    )
    c, s = np.cos(ry), np.sin(ry)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts = (R @ pts.T).T + np.array([x, y, z], dtype=np.float64)
    return pts.astype(np.float32)


def _looks_like_camera_kitti_labels(boxes_hwl: np.ndarray) -> bool:
    """
    KITTI tracking txt (camera frame): y is height (~1–2 m), z is forward depth (usually >5 m).
    Using velodyne mode wrongly treats z as forward x, lining all boxes in a vertical strip.
    """
    if boxes_hwl.shape[0] == 0:
        return True
    y = np.abs(boxes_hwl[:, 4])
    z = boxes_hwl[:, 5]
    return float(np.median(y)) < 4.0 and float(np.median(z)) > 3.0


def _boxes_to_velo_xy(
    boxes_hwl: np.ndarray,
    V2C: np.ndarray,
    box_coordinate: str = "camera",
    pose: Optional[np.ndarray] = None,
    label_in_ref_frame: bool = True,
) -> List[np.ndarray]:
    """Each box returns LiDAR BEV polygon (4,2) of x,y."""
    coord = str(box_coordinate).lower()
    if coord == "auto":
        coord = "velodyne" if not _looks_like_camera_kitti_labels(boxes_hwl) else "camera"
    if coord == "velodyne":
        if _looks_like_camera_kitti_labels(boxes_hwl):
            print("[BEV] Warning: labels are in camera format; using camera + cam_to_velo")
            coord = "camera"
        else:
            polys = []
            for row in boxes_hwl:
                corners = _box_bottom_corners_velo(*[float(v) for v in row[:7]])
                if label_in_ref_frame and pose is not None:
                    corners = _velo_world_to_frame_velo(corners, pose)
                polys.append(corners[:, 0:2])
            return polys
    return _boxes_cam_to_velo_xy(
        boxes_hwl, V2C, pose=pose, label_in_ref_frame=label_in_ref_frame
    )


def _world_to_bev_px(
    xy: np.ndarray,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    res_m: float,
    H: int,
    W: int,
) -> np.ndarray:
    """
    (N,2) LiDAR plane x,y -> pixel (u,v).
    x forward maps to image top; y left-positive (KITTI) maps to image left (u increases leftward).
    """
    x_min, x_max = x_range
    y_min, y_max = y_range
    u = ((y_max - xy[:, 1]) / res_m).astype(np.int32)
    v = ((x_max - xy[:, 0]) / res_m).astype(np.int32)
    u = np.clip(u, 0, W - 1)
    v = np.clip(v, 0, H - 1)
    return np.stack([u, v], axis=1)


def _draw_bev_frame(
    points_xyz: np.ndarray,
    box_polys_xy: List[np.ndarray],
    track_ids: List[int],
    class_names: List[str],
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    res_m: float,
    show_track_ids: bool,
    show_class_names: bool,
    colors_bgr: List[Tuple[int, int, int]],
) -> np.ndarray:
    x_min, x_max = x_range
    y_min, y_max = y_range
    W = int(np.ceil((y_max - y_min) / res_m))
    H = int(np.ceil((x_max - x_min) / res_m))
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:] = (245, 245, 245)  # light gray background (BGR)

    if points_xyz is not None and len(points_xyz) > 0:
        xy = points_xyz[:, 0:2]
        px = _world_to_bev_px(xy, x_range, y_range, res_m, H, W)
        for u, v in px:
            canvas[v, u] = (0, 0, 0)  # point cloud: black

    # Ego position (0,0)
    ego = _world_to_bev_px(np.array([[0.0, 0.0]], dtype=np.float32), x_range, y_range, res_m, H, W)
    cv2.circle(canvas, (int(ego[0, 0]), int(ego[0, 1])), 4, (0, 0, 255), -1)  # red, visible on light bg

    label_specs: List[Tuple[str, int, int, Tuple[int, int, int]]] = []

    for i, poly_xy in enumerate(box_polys_xy):
        color = colors_bgr[i] if i < len(colors_bgr) else (0, 255, 0)
        px = _world_to_bev_px(poly_xy, x_range, y_range, res_m, H, W)
        pts = px.reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)

        if show_track_ids or show_class_names:
            label = ""
            if show_track_ids and i < len(track_ids):
                label = str(track_ids[i])
            if show_class_names and i < len(class_names):
                label = (label + " " + class_names[i]).strip()
            if label:
                anchor_u = int((px[:, 0].min() + px[:, 0].max()) // 2)
                anchor_v = int(px[:, 1].min()) - 6
                label_specs.append((label, anchor_u, anchor_v, color))

    for label, anchor_u, anchor_v, color in label_specs:
        _draw_bev_label(canvas, label, anchor_u, anchor_v, color)

    # Axis labels (camera-style top view: forward up, left on left)
    cv2.putText(canvas, "+x forward (up)", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(canvas, "+y left (image left)", (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
    return canvas


def kitti_bev_viewer(
    seq_id: int = 0,
    dataset_root: str = "data/tracking/training",
    track_label_file: Optional[str] = None,
    track_label_dir: Optional[str] = None,
    save_path: str = "result/bev",
    classes: Sequence[str] = ("Car",),
    frame_index_range=None,
    bev_x_range: Tuple[float, float] = (0.0, 80.0),
    bev_y_range: Tuple[float, float] = (-40.0, 40.0),
    bev_resolution_m: float = 0.1,
    z_filter: Optional[Tuple[float, float]] = (-2.5, 3.0),
    x_forward_only: bool = True,
    show_track_ids: bool = True,
    show_class_names: bool = False,
    box_coordinate: str = "camera",
    label_in_ref_frame: bool = True,
    use_pose: bool = True,
    show_boxes: bool = True,
) -> None:
    seq_name = str(seq_id).zfill(4)
    velo_dir = os.path.join(dataset_root, "velodyne", seq_name)
    calib_path = os.path.join(dataset_root, "calib", seq_name + ".txt")
    pose_path = os.path.join(dataset_root, "pose", seq_name, "pose.txt")

    if not os.path.isdir(velo_dir):
        raise FileNotFoundError(f"Point cloud directory not found: {velo_dir}")

    frame_boxes: Dict[int, List] = {}
    frame_names: Dict[int, List[str]] = {}
    frame_ids: Dict[int, List[int]] = {}
    poses: Dict[int, np.ndarray] = {}
    V2C = None

    if show_boxes:
        _, V2C = read_calib(calib_path)
        if use_pose and label_in_ref_frame:
            if os.path.isfile(pose_path):
                poses = read_pose(pose_path)
            else:
                print(f"[BEV] Warning: pose file not found {pose_path}; labels will not be ref-frame->current-frame transformed")
        frame_boxes, frame_names, frame_ids = _load_tracking_by_frame(
            track_label_file, track_label_dir, classes
        )
    velo_files = sorted([f for f in os.listdir(velo_dir) if f.endswith(".bin")])
    classes_list = list(classes)
    n_frames = len(velo_files)

    out_dir = os.path.join(save_path, "BEV")
    os.makedirs(out_dir, exist_ok=True)

    box_coord_cfg = str(box_coordinate).lower()
    if show_boxes and box_coord_cfg not in ("auto", "camera", "velodyne"):
        raise ValueError('box_coordinate must be "auto" | "camera" | "velodyne"')

    for i in _iter_frame_indices(n_frames, frame_index_range):
        bin_path = os.path.join(velo_dir, velo_files[i])
        pts = _read_velodyne_bin(bin_path, x_forward_only=x_forward_only)
        if z_filter is not None and len(pts) > 0:
            z0, z1 = z_filter
            m = (pts[:, 2] >= z0) & (pts[:, 2] <= z1)
            pts = pts[m]

        polys: List[np.ndarray] = []
        tids: List[int] = []
        names: List[str] = []
        colors_bgr: List[Tuple[int, int, int]] = []
        pose_i = None
        if show_boxes:
            boxes_hwl = _normalize_boxes_hwl(frame_boxes.get(i, []))
            names = frame_names.get(i, [])
            tids = frame_ids.get(i, [])
            boxes_hwl, names, tids = _filter_frame_by_classes(
                boxes_hwl, names, tids, classes_list
            )
            colors_bgr = _track_colors_bgr(tids)
            pose_i = poses.get(i) if (use_pose and label_in_ref_frame) else None
            polys = (
                _boxes_to_velo_xy(
                    boxes_hwl,
                    V2C,
                    box_coord_cfg,
                    pose=pose_i,
                    label_in_ref_frame=label_in_ref_frame,
                )
                if boxes_hwl.shape[0] > 0
                else []
            )
        img = _draw_bev_frame(
            pts[:, 0:3] if len(pts) else None,
            polys,
            tids,
            names,
            bev_x_range,
            bev_y_range,
            bev_resolution_m,
            show_track_ids,
            show_class_names,
            colors_bgr=colors_bgr,
        )
        out_path = os.path.join(out_dir, f"{i:06d}.png")
        cv2.imwrite(out_path, img)
        mode = "boxes+points" if show_boxes else "points_only"
        print(f"saved BEV frame {i:06d} -> {out_path}  mode={mode}  boxes={len(polys)}")


def main():
    u = USER
    kitti_bev_viewer(
        seq_id=int(u["seq_id"]),
        dataset_root=str(u["dataset_root"]),
        track_label_file=u.get("track_label_file"),
        track_label_dir=u.get("track_label_dir"),
        save_path=str(u["save_path"]),
        classes=u.get("classes", ("Car",)),
        frame_index_range=u.get("frame_index_range"),
        bev_x_range=tuple(u.get("bev_x_range", (0.0, 80.0))),
        bev_y_range=tuple(u.get("bev_y_range", (-40.0, 40.0))),
        bev_resolution_m=float(u.get("bev_resolution_m", 0.1)),
        z_filter=u.get("z_filter"),
        x_forward_only=bool(u.get("x_forward_only", True)),
        show_track_ids=bool(u.get("show_track_ids", True)),
        show_class_names=bool(u.get("show_class_names", False)),
        box_coordinate=str(u.get("box_coordinate", "camera")),
        label_in_ref_frame=bool(u.get("label_in_ref_frame", True)),
        use_pose=bool(u.get("use_pose", True)),
        show_boxes=bool(u.get("show_boxes", True)),
    )


if __name__ == "__main__":
    main()
