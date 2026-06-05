from viewer.viewer import Viewer
import numpy as np
from dataset.kitti_dataset import KittiTrackingDataset


def _iter_frame_indices(n_frames, image_index_range):
    if image_index_range is None:
        return range(n_frames)
    if not (isinstance(image_index_range, (tuple, list)) and len(image_index_range) == 2):
        raise ValueError(
            "image_index_range must be None or a tuple/list of length 2; "
            "e.g. (1, 133) means frame indices 000001–000133"
        )
    start_id, end_id = int(image_index_range[0]), int(image_index_range[1])
    if start_id < 0 or end_id < start_id:
        raise ValueError("image_index_range requires start>=0 and end>=start (frame indices, not 1-based counts)")
    if start_id >= n_frames:
        return range(0, 0)
    hi_exclusive = min(end_id + 1, n_frames)
    return range(start_id, hi_exclusive)


def kitti_viewer(image_index_range=None):
    """
    Visualize tracking boxes on 2D images.

    image_index_range:
        None — process all frames in the sequence (default).
        (start, end) — only frames with indices in [start, end] (inclusive).
    """
    root = r"../data/tracking/training"
    label_path = r"data/kitti_tracking/TFAC/0009.txt"  
    save_path = r"result/TFAC/0009"
    dataset = KittiTrackingDataset(root, seq_id=9, label_path=label_path)

    vi = Viewer(box_type="Kitti")

    n = len(dataset)
    for i in _iter_frame_indices(n, image_index_range):
        P2, V2C, points, image, labels, label_names = dataset[i]

        if labels is not None:
            mask = np.isin(label_names, ["Car", "Van", "Misc", "Truck"])
            labels = labels[mask]
            label_names = label_names[mask]
            vi.add_3D_boxes(labels, ids=labels[:, -1].astype(int), box_info=label_names, caption_size=(0.09, 0.09))
            vi.add_3D_cars(labels, ids=labels[:, -1].astype(int), mesh_alpha=1)
        vi.add_points(points[:, :3])

        vi.add_image(image)
        vi.set_extrinsic_mat(V2C)
        vi.set_intrinsic_mat(P2)
        print(i)

        vi.show_2D(i, save_path)

        # vi.show_3D()


if __name__ == "__main__":
    # Default: annotate the full sequence
    kitti_viewer(image_index_range=(110, 142))
    # Only frames 000001–000133 (inclusive; 000000 is index 0 and excluded here; truncated if sequence is shorter):
    # kitti_viewer(image_index_range=(1, 133))
    # kitti_viewer()  # None = all frames
