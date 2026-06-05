"""
On specified sequences, compare the performance of "our method" with that of the "baseline" relative to the ground truth (KITTI tracking labels). 
The analysis aims to identify: in which frame intervals, and with "our method's" trajectory IDs as reference, our results are significantly better than the baseline.

Additionally, an ID / identity alignment purity​ analysis is supported (under a geometric matching threshold):

Taking the predicted trajectory ID​ as the anchor, 
examine whether it consistently corresponds to the same GT track_id​ across all successfully matched frames (GT alignment purity).

"""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# =============================================================================
# User config: edit here only (paths, seq id, thresholds, etc.)
# =============================================================================
USER = {
    # Sequence id; matches 4-digit filename
    "seq_id": 1,
    # Ground truth: directory containing label_02, or full path to a single 0000.txt file
    "gt_dir_or_file": r"/home/Project/TFACMOT/data/tracking/training/label_02",
    # Our tracking results: directory (with 0000.txt) or single txt file path
    "mine_dir_or_file": r"/home/Project/TFACMOT/visualision/data/kitti_tracking/TFAC",
    # Baseline tracking results: same as above
    "baseline_dir_or_file": r"/home/Project/TFACMOT/visualision/data/kitti_tracking/VirConvTrack",
    # Classes to analyze: tuple/list, or comma-separated string, e.g. "Car,Van"
    "classes": ("Car",),
    # Minimum BEV IoU to match with GT
    "match_iou": 0.15,
    # Minimum IoU advantage over baseline on the same GT (iou_mine - iou_baseline)
    "min_iou_improve": 0.08,
    # Minimum IoU between our box and GT
    "min_my_iou": 0.25,
    # Minimum consecutive frames in a merged interval; shorter runs are omitted from summary
    "min_run_frames": 3,
    # Optional: frame index range only (0-based, same as 000000 six-digit ids); keep None to disable
    "frame_start": None,
    "frame_end": None,
    # Optional: export JSON; None to disable
    "output_json": None,
    # "output_json": r"D:\Document\code\code\3D-Multiply-tracker\vis\compare_report_0000.json",
    # ---------- Predicted track ↔ GT ID alignment (frame-wise greedy pred↔GT, same match_iou) ----------
    "id_analysis_enable": True,
    # Min matched frames per predicted track id to include in aggregate stats (reduces noise from very short tracks)
    "id_min_matched_frames_per_track": 5,
    # Max per-predicted-track rows in JSON; 0 means omit per_pred_track list
    "id_max_pred_track_rows": 500,
    # If True, also output legacy GT-anchored table (multiple pred IDs / switch counts on same GT)
    "id_include_gt_anchored_legacy": False,
    # ---------- Legacy GT-anchored params (only when id_include_gt_anchored_legacy is True) ----------
    "id_min_both_matched_frames": 5,
    "id_min_baseline_unique_ids": 2,
    "id_max_timeline_rows_per_gt": 80,
}
# =============================================================================


Box7 = np.ndarray  # (7,) h,w,l,x,y,z,ry camera


def _resolve_seq_file(base: str, seq_id: int) -> str:
    """If base is a file, return it directly; if a directory, use ``{seq_id:04d}.txt``."""
    if os.path.isfile(base):
        return base
    path = os.path.join(base, f"{int(seq_id):04d}.txt")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Sequence file not found: {path} (check paths and seq_id in USER)")
    return path


def _parse_line(parts: List[str]) -> Optional[Tuple[int, int, str, Box7, float]]:
    if len(parts) < 17:
        return None
    try:
        frame = int(parts[0])
        tid = int(parts[1])
        cls = parts[2]
        h, w, l = float(parts[10]), float(parts[11]), float(parts[12])
        x, y, z = float(parts[13]), float(parts[14]), float(parts[15])
        ry = float(parts[16])
        score = float(parts[17]) if len(parts) > 17 else 1.0
    except (ValueError, IndexError):
        return None
    box = np.array([h, w, l, x, y, z, ry], dtype=np.float64)
    return frame, tid, cls, box, score


def load_kitti_track_file(
    path: str,
    classes: Optional[Sequence[str]] = None,
) -> Dict[int, List[Tuple[int, Box7, float]]]:
    """frame -> list of (track_id, box7_hwlxyzry, score)."""
    classes_set = None if classes is None else {c.strip() for c in classes}
    out: Dict[int, List[Tuple[int, Box7, float]]] = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = re.split(r"\s+", line)
            parsed = _parse_line(parts)
            if parsed is None:
                continue
            frame, tid, cls, box, score = parsed
            if classes_set is not None and cls not in classes_set:
                continue
            out.setdefault(frame, []).append((tid, box, score))
    return out


def _kitti_box_bev_polygon_xz(box: Box7) -> np.ndarray:
    """Bottom face of a KITTI camera-frame 3D box in BEV (x,z); shape (4,2), float32."""
    h, w, l, x, y, z, ry = [float(v) for v in np.asarray(box, dtype=np.float64).flatten().tolist()]
    corners = np.array(
        [
            [l / 2, l / 2, -l / 2, -l / 2],
            [0.0, 0.0, 0.0, 0.0],
            [w / 2, -w / 2, -w / 2, w / 2],
        ],
        dtype=np.float64,
    )
    rot = np.array(
        [
            [np.cos(ry), 0.0, np.sin(ry)],
            [0.0, 1.0, 0.0],
            [-np.sin(ry), 0.0, np.cos(ry)],
        ],
        dtype=np.float64,
    )
    c3d = rot @ corners
    c3d[0, :] += x
    c3d[1, :] += y
    c3d[2, :] += z
    xz = np.stack([c3d[0, :4], c3d[2, :4]], axis=1).astype(np.float32)
    return xz


def bev_rotated_iou(box_a: Box7, box_b: Box7) -> float:
    """
    IoU of two rotated rectangles in BEV (x-z).
    Uses convex polygon intersection; does not rely on ``cv2.RotatedRect`` (missing in some environments).
    """
    pa = _kitti_box_bev_polygon_xz(box_a).reshape(-1, 1, 2)
    pb = _kitti_box_bev_polygon_xz(box_b).reshape(-1, 1, 2)
    try:
        _ret, inter = cv2.intersectConvexConvex(pa, pb)
    except Exception:
        return 0.0
    if inter is None or len(inter) < 3:
        inter_area = 0.0
    else:
        inter_area = float(abs(cv2.contourArea(inter)))
    a1 = float(abs(cv2.contourArea(pa)))
    a2 = float(abs(cv2.contourArea(pb)))
    union = a1 + a2 - inter_area
    if union <= 1e-8:
        return 0.0
    return max(0.0, min(1.0, inter_area / union))


def greedy_match_pred_to_gt(
    pred_frame: List[Tuple[int, Box7, float]],
    gt_frame: List[Tuple[int, Box7, float]],
    match_iou: float,
) -> List[Tuple[int, int, float]]:
    """
    Greedy one-to-one matching: returns list of (pred_track_id, gt_track_id, iou), highest IoU first.
    Same as the geometric comparison path; links predicted track IDs to GT track IDs (independent per frame).
    """
    pairs: List[Tuple[float, int, int, Box7, Box7]] = []
    for pred_id, pred_box, _ in pred_frame:
        for gt_id, gt_box, _ in gt_frame:
            iou = bev_rotated_iou(pred_box, gt_box)
            if iou >= match_iou:
                pairs.append((iou, pred_id, gt_id, pred_box, gt_box))
    pairs.sort(key=lambda x: -x[0])
    used_pred = set()
    used_gt = set()
    matches: List[Tuple[int, int, float]] = []
    for iou, pred_id, gt_id, _, _ in pairs:
        if pred_id in used_pred or gt_id in used_gt:
            continue
        used_pred.add(pred_id)
        used_gt.add(gt_id)
        matches.append((pred_id, gt_id, iou))
    return matches


def greedy_match_my_to_gt(
    my_frame: List[Tuple[int, Box7, float]],
    gt_frame: List[Tuple[int, Box7, float]],
    match_iou: float,
) -> List[Tuple[int, int, float]]:
    """Legacy alias: equivalent to ``greedy_match_pred_to_gt``."""
    return greedy_match_pred_to_gt(my_frame, gt_frame, match_iou)


def best_baseline_iou_to_gt(
    gt_box: Box7,
    baseline_frame: List[Tuple[int, Box7, float]],
) -> Tuple[float, Optional[int]]:
    """Best BEV IoU to the given GT box among baseline boxes (0 if none)."""
    best_iou = 0.0
    best_id: Optional[int] = None
    for bid, bbox, _ in baseline_frame:
        iou = bev_rotated_iou(bbox, gt_box)
        if iou > best_iou:
            best_iou = iou
            best_id = bid
    return best_iou, best_id


def analyze(
    gt: Dict[int, List[Tuple[int, Box7, float]]],
    mine: Dict[int, List[Tuple[int, Box7, float]]],
    baseline: Dict[int, List[Tuple[int, Box7, float]]],
    match_iou: float,
    min_iou_improve: float,
    min_my_iou: float,
    frame_start: Optional[int],
    frame_end: Optional[int],
) -> Tuple[List[dict], List[dict]]:
    """
    Returns (per-frame win records, merged interval list).
    """
    frames = sorted(set(gt.keys()) | set(mine.keys()) | set(baseline.keys()))
    if frame_start is not None:
        frames = [f for f in frames if f >= frame_start]
    if frame_end is not None:
        frames = [f for f in frames if f <= frame_end]

    per_frame_wins: List[dict] = []

    for f in frames:
        gtf = gt.get(f, [])
        myf = mine.get(f, [])
        blf = baseline.get(f, [])
        if not myf or not gtf:
            continue
        matches = greedy_match_my_to_gt(myf, gtf, match_iou)
        gt_by_id = {gid: b for gid, b, _ in gtf}
        for my_id, gt_id, iou_m in matches:
            gt_box = gt_by_id.get(gt_id)
            if gt_box is None:
                continue
            iou_b, bl_tid = best_baseline_iou_to_gt(gt_box, blf)
            if iou_m < min_my_iou:
                continue
            if (iou_m - iou_b) < min_iou_improve:
                continue
            rec = {
                "frame": f,
                "my_track_id": my_id,
                "gt_track_id": gt_id,
                "iou_mine": round(iou_m, 4),
                "iou_baseline": round(iou_b, 4),
                "baseline_track_id": bl_tid,
                "iou_advantage": round(iou_m - iou_b, 4),
            }
            per_frame_wins.append(rec)

    by_my: Dict[int, List[int]] = defaultdict(list)
    for r in per_frame_wins:
        by_my[r["my_track_id"]].append(r["frame"])

    merged: List[dict] = []
    for my_id, frs in by_my.items():
        frs = sorted(set(frs))
        if not frs:
            continue
        run_start = frs[0]
        prev = frs[0]
        for x in frs[1:]:
            if x == prev + 1:
                prev = x
            else:
                merged.append({"my_track_id": my_id, "frame_start": run_start, "frame_end": prev})
                run_start = x
                prev = x
        merged.append({"my_track_id": my_id, "frame_start": run_start, "frame_end": prev})

    merged.sort(key=lambda z: (z["frame_start"], z["my_track_id"]))
    return per_frame_wins, merged


def _collect_pred_to_gt_sequences(
    frames: List[int],
    gt: Dict[int, List[Tuple[int, Box7, float]]],
    pred: Dict[int, List[Tuple[int, Box7, float]]],
    match_iou: float,
) -> Dict[int, List[Tuple[int, int, float]]]:
    """pred_track_id -> [(frame, gt_id, iou), ...] (appended per frame, unsorted)."""
    out: Dict[int, List[Tuple[int, int, float]]] = defaultdict(list)
    for f in frames:
        gtf = gt.get(f, [])
        if not gtf:
            continue
        pf = pred.get(f, [])
        for pred_id, gt_id, iou in greedy_match_pred_to_gt(pf, gtf, match_iou):
            out[pred_id].append((f, gt_id, float(iou)))
    return out


def _per_pred_track_gt_alignment_rows(
    pred_to_seq: Dict[int, List[Tuple[int, int, float]]],
    id_min_matched_frames_per_track: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Per predicted track: on all greedy-matched frames, how many distinct GT ids appear;
    purity = fraction of frames aligned with the dominant GT.
    """
    rows: List[Dict[str, Any]] = []
    weighted_purity_sum = 0.0
    total_matched_frames = 0
    n_ge = 0
    n_confused_ge = 0

    for pid in sorted(pred_to_seq.keys()):
        seq = sorted(pred_to_seq[pid], key=lambda x: x[0])
        gts = [g for _, g, _ in seq]
        ctr = Counter(gts)
        dominant_gt, c_dom = ctr.most_common(1)[0]
        unique_gt = len(ctr)
        n = len(seq)
        purity = (c_dom / n) if n else 0.0
        f_first = int(seq[0][0])
        f_last = int(seq[-1][0])
        span_inclusive = int(f_last - f_first + 1)
        rows.append(
            {
                "pred_track_id": int(pid),
                "n_matched_frames": int(n),
                "frame_first": f_first,
                "frame_last": f_last,
                "matched_frame_span_inclusive": span_inclusive,
                "unique_gt_ids": int(unique_gt),
                "dominant_gt_id": int(dominant_gt),
                "gt_alignment_purity": round(float(purity), 4),
            }
        )
        if n >= id_min_matched_frames_per_track:
            n_ge += 1
            weighted_purity_sum += purity * n
            total_matched_frames += n
            if unique_gt > 1:
                n_confused_ge += 1

    summary: Dict[str, Any] = {
        "n_pred_tracks_with_any_match": len(rows),
        "n_pred_tracks_ge_min_matched_frames": n_ge,
        "total_matched_frames_sum_all_tracks": int(sum(int(r["n_matched_frames"]) for r in rows)),
        "mean_gt_alignment_purity_frame_weighted": (
            round(weighted_purity_sum / total_matched_frames, 4) if total_matched_frames > 0 else None
        ),
        "fraction_pred_tracks_multi_gt_ge_min_frames": (
            round(n_confused_ge / n_ge, 4) if n_ge > 0 else None
        ),
        "total_matched_frames_in_purity_weighting": int(total_matched_frames),
    }
    return rows, summary


def _analyze_gt_anchored_legacy(
    gt: Dict[int, List[Tuple[int, Box7, float]]],
    mine: Dict[int, List[Tuple[int, Box7, float]]],
    baseline: Dict[int, List[Tuple[int, Box7, float]]],
    frames: List[int],
    match_iou: float,
    id_min_both_matched_frames: int,
    id_min_baseline_unique_ids: int,
    id_max_timeline_rows_per_gt: int,
) -> Dict[str, Any]:
    """Legacy: GT-anchored view of pred id count and adjacent-frame pred id switches (not the main GT-alignment metric)."""

    def _count_pred_switches_on_gt(seq: List[Tuple[int, int, float]]) -> int:
        s = sorted(seq, key=lambda x: x[0])
        if len(s) < 2:
            return 0
        n = 0
        for i in range(1, len(s)):
            if s[i][1] != s[i - 1][1]:
                n += 1
        return n

    per_gt_my: Dict[int, List[Tuple[int, int, float]]] = defaultdict(list)
    per_gt_bl: Dict[int, List[Tuple[int, int, float]]] = defaultdict(list)
    for f in frames:
        gtf = gt.get(f, [])
        if not gtf:
            continue
        myf = mine.get(f, [])
        blf = baseline.get(f, [])
        for pred_id, gt_id, iou in greedy_match_pred_to_gt(myf, gtf, match_iou):
            per_gt_my[gt_id].append((f, pred_id, float(iou)))
        for pred_id, gt_id, iou in greedy_match_pred_to_gt(blf, gtf, match_iou):
            per_gt_bl[gt_id].append((f, pred_id, float(iou)))

    all_gt_ids = sorted(set(per_gt_my.keys()) | set(per_gt_bl.keys()))
    per_gt_rows: List[Dict[str, Any]] = []

    for gid in all_gt_ids:
        my_seq = sorted(per_gt_my.get(gid, []), key=lambda x: x[0])
        bl_seq = sorted(per_gt_bl.get(gid, []), key=lambda x: x[0])
        my_by_f = {fr: (pid, iou) for fr, pid, iou in my_seq}
        bl_by_f = {fr: (pid, iou) for fr, pid, iou in bl_seq}
        both_frames = sorted(set(my_by_f.keys()) & set(bl_by_f.keys()))
        n_both = len(both_frames)
        u_my = len({pid for _, pid, _ in my_seq})
        u_bl = len({pid for _, pid, _ in bl_seq})
        sw_my = _count_pred_switches_on_gt(my_seq)
        sw_bl = _count_pred_switches_on_gt(bl_seq)
        all_ts = [x[0] for x in my_seq] + [x[0] for x in bl_seq]
        fmin, fmax = (None, None) if not all_ts else (min(all_ts), max(all_ts))

        row: Dict[str, Any] = {
            "gt_track_id": gid,
            "n_frames_mine_matched": len(my_seq),
            "n_frames_baseline_matched": len(bl_seq),
            "n_frames_both_matched": n_both,
            "unique_my_ids": u_my,
            "unique_baseline_ids": u_bl,
            "my_pred_id_switches_on_this_gt": sw_my,
            "baseline_pred_id_switches_on_this_gt": sw_bl,
            "frame_span": [fmin, fmax],
            "frame_span_inclusive_length": int(fmax - fmin + 1) if all_ts else 0,
        }

        if id_max_timeline_rows_per_gt > 0 and both_frames:
            sample = both_frames
            if len(sample) > id_max_timeline_rows_per_gt:
                step = max(1, len(sample) // id_max_timeline_rows_per_gt)
                sample = sample[::step][: id_max_timeline_rows_per_gt]
            timeline = []
            for fr in sample:
                mid, iou_m = my_by_f[fr]
                bid, iou_b = bl_by_f[fr]
                timeline.append(
                    {
                        "frame": fr,
                        "my_track_id": mid,
                        "baseline_track_id": bid,
                        "iou_mine": round(float(iou_m), 4),
                        "iou_baseline": round(float(iou_b), 4),
                    }
                )
            row["sampled_both_matched_timeline"] = timeline

        per_gt_rows.append(row)

    def _ok_both(r: Dict[str, Any]) -> bool:
        return int(r["n_frames_both_matched"]) >= id_min_both_matched_frames

    mine_single_bl_multi = [
        r
        for r in per_gt_rows
        if _ok_both(r)
        and int(r["unique_my_ids"]) == 1
        and int(r["unique_baseline_ids"]) >= id_min_baseline_unique_ids
    ]
    mine_single_bl_multi.sort(
        key=lambda r: (-int(r["baseline_pred_id_switches_on_this_gt"]), -int(r["unique_baseline_ids"]), int(r["gt_track_id"]))
    )

    bl_single_mine_multi = [
        r
        for r in per_gt_rows
        if _ok_both(r)
        and int(r["unique_baseline_ids"]) == 1
        and int(r["unique_my_ids"]) >= id_min_baseline_unique_ids
    ]
    bl_single_mine_multi.sort(
        key=lambda r: (-int(r["my_pred_id_switches_on_this_gt"]), -int(r["unique_my_ids"]), int(r["gt_track_id"]))
    )

    return {
        "per_gt": per_gt_rows,
        "highlights": {
            "mine_single_pred_id_baseline_multi_pred_id_same_gt": mine_single_bl_multi,
            "baseline_single_pred_id_mine_multi_pred_id_same_gt": bl_single_mine_multi,
        },
    }


def analyze_id_quality(
    gt: Dict[int, List[Tuple[int, Box7, float]]],
    mine: Dict[int, List[Tuple[int, Box7, float]]],
    baseline: Dict[int, List[Tuple[int, Box7, float]]],
    match_iou: float,
    frame_start: Optional[int],
    frame_end: Optional[int],
    id_min_matched_frames_per_track: int,
    id_max_pred_track_rows: int,
    id_include_gt_anchored_legacy: bool,
    id_min_both_matched_frames: int,
    id_min_baseline_unique_ids: int,
    id_max_timeline_rows_per_gt: int,
) -> Dict[str, Any]:
    """
    Primary metric: **predicted track ID** as anchor; measures whether matches stay on the same GT id.

    - Frame-wise greedy pred↔GT (IoU>=match_iou) yields (pred_id, gt_id).
    - Per pred_id: count unique_gt_ids; gt_alignment_purity = frames on dominant gt_id / total matched frames.
      unique_gt_ids==1 means the predicted track consistently aligns to one GT object under geometric matching.
    - **Not** based on pred id switch count: more tracks or more switches can still yield higher purity
      (consistent with appearance constraints and similar effects).
    """
    frames = sorted(set(gt.keys()) | set(mine.keys()) | set(baseline.keys()))
    if frame_start is not None:
        frames = [f for f in frames if f >= frame_start]
    if frame_end is not None:
        frames = [f for f in frames if f <= frame_end]

    mine_seq = _collect_pred_to_gt_sequences(frames, gt, mine, match_iou)
    bl_seq = _collect_pred_to_gt_sequences(frames, gt, baseline, match_iou)
    mine_rows, mine_sum = _per_pred_track_gt_alignment_rows(mine_seq, id_min_matched_frames_per_track)
    bl_rows, bl_sum = _per_pred_track_gt_alignment_rows(bl_seq, id_min_matched_frames_per_track)

    pm = mine_sum.get("mean_gt_alignment_purity_frame_weighted")
    pb = bl_sum.get("mean_gt_alignment_purity_frame_weighted")
    delta = None if pm is None or pb is None else round(float(pm) - float(pb), 4)

    mine_pure = sorted(
        [r for r in mine_rows if int(r["unique_gt_ids"]) == 1],
        key=lambda r: -int(r["n_matched_frames"]),
    )
    bl_confused = sorted(
        [r for r in bl_rows if int(r["unique_gt_ids"]) >= 2],
        key=lambda r: -int(r["n_matched_frames"]),
    )
    mine_confused = sorted(
        [r for r in mine_rows if int(r["unique_gt_ids"]) >= 2],
        key=lambda r: -int(r["n_matched_frames"]),
    )

    out: Dict[str, Any] = {
        "match_iou_used": match_iou,
        "id_min_matched_frames_per_track": id_min_matched_frames_per_track,
        "analysis_scope_frames": {
            "n_frames_in_analysis": int(len(frames)),
            "frame_index_min": int(min(frames)) if frames else None,
            "frame_index_max": int(max(frames)) if frames else None,
        },
        "prediction_anchored": {
            "mine": {
                "summary": mine_sum,
                "per_pred_track": mine_rows[: id_max_pred_track_rows] if id_max_pred_track_rows > 0 else [],
            },
            "baseline": {
                "summary": bl_sum,
                "per_pred_track": bl_rows[: id_max_pred_track_rows] if id_max_pred_track_rows > 0 else [],
            },
            "delta_mean_gt_alignment_purity_frame_weighted": delta,
        },
        "highlights": {
            "mine_pred_tracks_always_single_gt_sorted_by_length": mine_pure[:40],
            "baseline_pred_tracks_multi_gt_sorted_by_length": bl_confused[:40],
            "mine_pred_tracks_multi_gt_failures_sorted_by_length": mine_confused[:40],
        },
        "notes": (
            "Primary metric is predicted-track ↔ GT id alignment purity via frame-wise greedy matching and match_iou; "
            "not equivalent to official CLEAR/HOTA id metrics, and does not penalize more predicted tracks or more pred id switches."
        ),
        "legacy_gt_anchored": None,
    }

    if id_include_gt_anchored_legacy:
        out["legacy_gt_anchored"] = _analyze_gt_anchored_legacy(
            gt,
            mine,
            baseline,
            frames,
            match_iou,
            id_min_both_matched_frames,
            id_min_baseline_unique_ids,
            id_max_timeline_rows_per_gt,
        )

    return out


def main():
    u = USER
    seq = int(u["seq_id"])
    c = u["classes"]
    if isinstance(c, str):
        classes = [x.strip() for x in c.split(",") if x.strip()]
    else:
        classes = list(c)
    if not classes:
        classes = ["Car"]
    match_iou = float(u["match_iou"])
    min_iou_improve = float(u["min_iou_improve"])
    min_my_iou = float(u["min_my_iou"])
    min_run_frames = int(u["min_run_frames"])
    frame_start = u.get("frame_start")
    frame_end = u.get("frame_end")
    output_json = u.get("output_json")
    id_analysis_enable = bool(u.get("id_analysis_enable", True))
    id_min_matched_frames_per_track = int(u.get("id_min_matched_frames_per_track", 5))
    id_max_pred_track_rows = int(u.get("id_max_pred_track_rows", 500))
    id_include_gt_anchored_legacy = bool(u.get("id_include_gt_anchored_legacy", False))
    id_min_both_matched_frames = int(u.get("id_min_both_matched_frames", 5))
    id_min_baseline_unique_ids = int(u.get("id_min_baseline_unique_ids", 2))
    id_max_timeline_rows_per_gt = int(u.get("id_max_timeline_rows_per_gt", 80))

    gt_path = _resolve_seq_file(str(u["gt_dir_or_file"]), seq)
    mine_path = _resolve_seq_file(str(u["mine_dir_or_file"]), seq)
    base_path = _resolve_seq_file(str(u["baseline_dir_or_file"]), seq)

    gt = load_kitti_track_file(gt_path, classes)
    mine = load_kitti_track_file(mine_path, classes)
    baseline = load_kitti_track_file(base_path, classes)

    wins, merged = analyze(
        gt,
        mine,
        baseline,
        match_iou=match_iou,
        min_iou_improve=min_iou_improve,
        min_my_iou=min_my_iou,
        frame_start=frame_start,
        frame_end=frame_end,
    )

    merged_kept = [m for m in merged if (m["frame_end"] - m["frame_start"] + 1) >= min_run_frames]

    print("=== Config (from USER in this file) ===")
    print(f"Sequence: {seq:04d}")
    print(f"GT: {gt_path}")
    print(f"Our results: {mine_path}")
    print(f"Baseline results: {base_path}")
    print(f"Classes: {classes}")
    print(
        f"Thresholds: match_iou={match_iou}, min_iou_improve={min_iou_improve}, "
        f"min_my_iou={min_my_iou}, min_run_frames={min_run_frames}"
    )
    if frame_start is not None or frame_end is not None:
        print(f"Frame range: [{frame_start}, {frame_end}]")

    print("\n=== Intervals where ours is clearly better (by our track id) ===")
    if not merged_kept:
        print("(No intervals meet criteria; try lowering min_iou_improve / min_my_iou / match_iou in USER)")
    else:
        for m in merged_kept:
            fs, fe = m["frame_start"], m["frame_end"]
            print(
                f"  our ID {m['my_track_id']:5d}  |  frames {fs:6d}–{fe:6d}  "
                f"({fe - fs + 1} frames, {fs:06d}.png–{fe:06d}.png)"
            )

    print("\n=== Per-frame win count (all):", len(wins))
    if wins and len(wins) <= 40:
        for r in wins:
            bl = r["baseline_track_id"]
            bls = "None" if bl is None else str(bl)
            print(
                f"  frame {r['frame']:6d}  my_id {r['my_track_id']:4d}  gt_id {r['gt_track_id']:4d}  "
                f"iou_m {r['iou_mine']:.3f}  iou_bl {r['iou_baseline']:.3f}  (+{r['iou_advantage']:.3f})  "
                f"baseline_tid {bls}"
            )
    elif wins:
        print("  (Too many rows to print; set USER['output_json'] to save all)")

    id_report: Optional[Dict[str, Any]] = None
    if id_analysis_enable:
        id_report = analyze_id_quality(
            gt,
            mine,
            baseline,
            match_iou=match_iou,
            frame_start=frame_start,
            frame_end=frame_end,
            id_min_matched_frames_per_track=id_min_matched_frames_per_track,
            id_max_pred_track_rows=id_max_pred_track_rows,
            id_include_gt_anchored_legacy=id_include_gt_anchored_legacy,
            id_min_both_matched_frames=id_min_both_matched_frames,
            id_min_baseline_unique_ids=id_min_baseline_unique_ids,
            id_max_timeline_rows_per_gt=id_max_timeline_rows_per_gt,
        )
        pa = id_report["prediction_anchored"]
        sm = pa["mine"]["summary"]
        sb = pa["baseline"]["summary"]
        dlt = pa.get("delta_mean_gt_alignment_purity_frame_weighted")

        print("\n=== Predicted track ↔ GT id alignment (primary; IoU≥match_iou + frame-wise greedy) ===")
        sc = id_report.get("analysis_scope_frames") or {}
        print(
            f"  Frame scope: {sc.get('n_frames_in_analysis')} frame indices "
            f"[{sc.get('frame_index_min')}, {sc.get('frame_index_max')}] (same as USER frame_start/end crop)"
        )
        print(
            f"  Aggregate denominator: each predicted track needs at least {id_min_matched_frames_per_track} matched frames "
            f"for mean_gt_alignment_purity_frame_weighted / multi-GT fraction"
        )
        print(f"  Ours mean purity (frame-weighted): {sm.get('mean_gt_alignment_purity_frame_weighted')}")
        print(f"  Baseline mean purity (frame-weighted): {sb.get('mean_gt_alignment_purity_frame_weighted')}")
        print(f"  Delta (ours - baseline): {dlt}")
        print(
            f"  Ours: matched frames in purity weighting={sm.get('total_matched_frames_in_purity_weighting')} | "
            f"sum of matched frames over all tracks={sm.get('total_matched_frames_sum_all_tracks')}"
        )
        print(
            f"  Baseline: matched frames in purity weighting={sb.get('total_matched_frames_in_purity_weighting')} | "
            f"sum of matched frames over all tracks={sb.get('total_matched_frames_sum_all_tracks')}"
        )
        print(f"  Ours multi-GT track fraction (≥{id_min_matched_frames_per_track} frames): {sm.get('fraction_pred_tracks_multi_gt_ge_min_frames')}")
        print(f"  Baseline multi-GT track fraction (≥{id_min_matched_frames_per_track} frames): {sb.get('fraction_pred_tracks_multi_gt_ge_min_frames')}")

        hi = id_report["highlights"]
        mp = hi["mine_pred_tracks_always_single_gt_sorted_by_length"]
        bc = hi["baseline_pred_tracks_multi_gt_sorted_by_length"]
        mc = hi["mine_pred_tracks_multi_gt_failures_sorted_by_length"]
        print(f"\n  Ours always-single-GT predicted tracks (top 12 by match length): showing {len(mp)}")
        for r in mp[:12]:
            print(
                f"    pred_id {r['pred_track_id']:5d}  "
                f"frames[{r['frame_first']},{r['frame_last']}] "
                f"n_match={r['n_matched_frames']:4d} span={r['matched_frame_span_inclusive']:4d}  "
                f"uniq_gt={r['unique_gt_ids']} purity={r['gt_alignment_purity']}"
            )
        print(f"\n  Baseline multi-GT confused predicted tracks (top 10): showing {len(bc)}")
        for r in bc[:10]:
            print(
                f"    pred_id {r['pred_track_id']:5d}  "
                f"frames[{r['frame_first']},{r['frame_last']}] "
                f"n_match={r['n_matched_frames']:4d} span={r['matched_frame_span_inclusive']:4d}  "
                f"uniq_gt={r['unique_gt_ids']} purity={r['gt_alignment_purity']} dom_gt={r['dominant_gt_id']}"
            )
        if mc:
            print(f"\n  Ours multi-GT confused predicted tracks (top 8, for self-check): showing {len(mc)}")
            for r in mc[:8]:
                print(
                    f"    pred_id {r['pred_track_id']:5d}  "
                    f"frames[{r['frame_first']},{r['frame_last']}] "
                    f"n_match={r['n_matched_frames']:4d} span={r['matched_frame_span_inclusive']:4d}  "
                    f"uniq_gt={r['unique_gt_ids']} purity={r['gt_alignment_purity']} dom_gt={r['dominant_gt_id']}"
                )

        if id_include_gt_anchored_legacy and id_report.get("legacy_gt_anchored"):
            lg = id_report["legacy_gt_anchored"]
            print("\n=== Legacy GT-anchored stats (id_include_gt_anchored_legacy=True) ===")
            print(
                f"  See id_quality['legacy_gt_anchored']; "
                f"highlights: {list(lg.get('highlights', {}).keys())}"
            )

        print(f"\n  Note: {id_report['notes']}")

    if output_json:
        payload = {
            "user_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in u.items()},
            "resolved_paths": {"gt": gt_path, "mine": mine_path, "baseline": base_path},
            "intervals_all": merged,
            "intervals_kept": merged_kept,
            "per_frame_wins": wins,
            "id_quality": id_report,
        }
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\nWritten to: {output_json}")


if __name__ == "__main__":
    main()
