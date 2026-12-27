"""Offline-ready two-stage staff identification and tracking CLI.

Usage:
    python run_detection.py --source sample.mp4
    python run_detection.py --source <any_test_video.mp4> --output-dir outputs --show

Architecture:
    Stage 1 (Person Detection & Tracking):
        Local YOLOv8n + BoT-SORT with offline ReID (botsort_overhead.yaml, persist=True,
        classes=[0]) detects all people, matches tracks by both geometry and clothing
        appearance, and computes bottom-center footpoint coordinates ((x1 + x2) / 2, y2).
    Stage 2 (In-Crop Staff Tag Detection):
        Each tracked person crop is evaluated with the custom 1-class YOLOv8n tag
        detector (models/tag_detector.pt) inside a torso-zone spatial prior
        (rel_cx in [0.10, 0.90], rel_cy in [0.10, 0.85]).
    Stage 3 (Causal / Sliding-Window Confirmation):
        Every person is tracked normally with a subtle gray box. Stationary tracks
        (displacement < 80 px) are excluded. For moving tracks (displacement >= 80 px),
        once a torso crop receives a valid tag hit (conf >= 0.30), that track_id is
        confirmed as Staff from that frame forward with a 45-frame (~1.8s) cooldown/
        expiry window (reverting to unconfirmed gray if no fresh tag hit occurs within
        45 frames) plus a brief 15-frame (~0.6s) retroactive grace window before the
        first hit so walk starts feel smooth without bleeding across earlier ID swaps.
"""

from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

# Keep Ultralytics and Matplotlib config self-contained inside the workspace for offline runs.
PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO


@dataclass
class PersonObs:
    """Single-frame observation for a tracked person."""

    track_id: int
    person_box: tuple[float, float, float, float]  # x1, y1, x2, y2
    person_conf: float
    foot_x: float
    foot_y: float
    tag_box: tuple[float, float, float, float] | None = None  # full-frame coords
    tag_conf: float = 0.0


def run_pass_one(
    source: Path,
    person_weights: Path,
    tag_weights: Path,
    tracker_cfg: Path,
    person_conf: float,
    tag_conf: float,
    min_displacement_px: float,
    pre_grace_frames: int,
    cooldown_frames: int,
    max_subtrack_gap: int,
    person_imgsz: int,
    tag_imgsz: int,
    device: str | int,
) -> tuple[
    list[list[PersonObs]],
    set[int],
    dict[int, set[int]],
    dict[int, dict[str, float | int | list[int]]],
    dict[str, float | int],
]:
    """Pass 1: Stage 1 (BoT-SORT + ReID) + Stage 2 (tag detection) + Stage 3 (sliding window)."""
    person_model = YOLO(str(person_weights))
    tag_model = YOLO(str(tag_weights))

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open source video: {source}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frame_observations: list[list[PersonObs]] = []
    track_hit_frames: dict[int, list[int]] = defaultdict(list)
    track_points: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    track_max_conf: dict[int, float] = defaultdict(float)

    raw_tag_floor = min(0.18, tag_conf * 0.65)
    tracker_arg = str(tracker_cfg) if tracker_cfg.exists() else "botsort.yaml"

    t0 = time.perf_counter()
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        res = person_model.track(
            frame,
            persist=True,
            tracker=tracker_arg,
            classes=[0],
            conf=person_conf,
            imgsz=person_imgsz,
            device=device,
            verbose=False,
        )[0]

        obs_list: list[PersonObs] = []
        crop_meta: list[tuple[int, int, int, int, int]] = []  # (obs_idx, ox, oy, cw, ch)

        if res.boxes is not None and res.boxes.id is not None:
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            track_ids = res.boxes.id.int().cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()

            for box, tid, pconf in zip(boxes_xyxy, track_ids, confs):
                x1, y1, x2, y2 = map(float, box)
                foot_x = (x1 + x2) * 0.5
                foot_y = y2
                center_x = foot_x
                center_y = (y1 + y2) * 0.5
                tid_int = int(tid)
                track_points[tid_int].append((frame_idx, center_x, center_y))

                obs = PersonObs(
                    track_id=tid_int,
                    person_box=(x1, y1, x2, y2),
                    person_conf=float(pconf),
                    foot_x=foot_x,
                    foot_y=foot_y,
                )
                obs_idx = len(obs_list)
                obs_list.append(obs)

                cx1 = max(0, int(np.floor(x1)))
                cy1 = max(0, int(np.floor(y1)))
                cx2 = min(width, int(np.ceil(x2)))
                cy2 = min(height, int(np.ceil(y2)))
                cw, ch = cx2 - cx1, cy2 - cy1
                if cw >= 16 and ch >= 16:
                    crop_meta.append((obs_idx, cx1, cy1, cw, ch))

        # Stage 2: Per-crop tag detection preserving natural person crop aspect ratio.
        for idx_in_obs, ox, oy, cw, ch in crop_meta:
            crop = frame[oy : oy + ch, ox : ox + cw]
            tres = tag_model.predict(
                crop,
                imgsz=tag_imgsz,
                conf=raw_tag_floor,
                device=device,
                verbose=False,
            )[0]
            if tres.boxes is not None and len(tres.boxes) > 0:
                tconfs = tres.boxes.conf.cpu().numpy()
                tboxes = tres.boxes.xyxy.cpu().numpy()

                # Anatomical chest/upper-torso spatial prior: real chest badges sit in
                # rel_cx in [0.20, 0.80], rel_cy in [0.15, 0.52], rejecting hips/pants,
                # wrist/phone glare, and outer-corner desk/chair artifacts.
                valid_candidates = []
                for tb, tc in zip(tboxes, tconfs):
                    rel_cx = ((tb[0] + tb[2]) * 0.5) / max(cw, 1)
                    rel_cy = ((tb[1] + tb[3]) * 0.5) / max(ch, 1)
                    if 0.20 <= rel_cx <= 0.80 and 0.15 <= rel_cy <= 0.52:
                        valid_candidates.append((float(tc), tb))

                if not valid_candidates:
                    continue

                best_conf, best_tb = max(valid_candidates, key=lambda item: item[0])
                tx1, ty1, tx2, ty2 = map(float, best_tb)

                obs = obs_list[idx_in_obs]
                obs.tag_conf = best_conf
                obs.tag_box = (tx1 + ox, ty1 + oy, tx2 + ox, ty2 + oy)
                if best_conf > track_max_conf[obs.track_id]:
                    track_max_conf[obs.track_id] = best_conf

                if best_conf >= tag_conf:
                    track_hit_frames[obs.track_id].append(frame_idx)

        frame_observations.append(obs_list)
        frame_idx += 1

    cap.release()
    elapsed = time.perf_counter() - t0

    # Stage 3: Causal / sliding-window confirmation per track_id.
    # - Stationary tracks (< min_displacement_px) are never promoted to Staff.
    # - For moving tracks (>= min_displacement_px), a valid tag hit (conf >= tag_conf)
    #   activates Staff from that frame forward for up to cooldown_frames (45 frames / ~1.8s),
    #   resetting on every fresh hit and reverting to unconfirmed gray on expiry or across
    #   multi-frame occlusion gaps (> max_subtrack_gap).
    # - A brief retroactive grace window (pre_grace_frames = 15 frames / ~0.6s) before the
    #   first hit in a contiguous segment keeps walk starts smooth without bleeding across
    #   earlier ID swaps.
    track_stats: dict[int, dict[str, float | int | list[int]]] = {}
    staff_track_ids: set[int] = set()
    active_staff_frames: dict[int, set[int]] = {}

    for tid, pts in track_points.items():
        n_frames = len(pts)
        xs = [p[1] for p in pts]
        ys = [p[2] for p in pts]
        bbox_disp = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys)))
        hits = sorted(track_hit_frames.get(tid, []))

        track_stats[tid] = {
            "start_frame": pts[0][0],
            "end_frame": pts[-1][0],
            "n_frames": n_frames,
            "bbox_disp": bbox_disp,
            "hits": len(hits),
            "hit_frames": hits,
            "max_conf": track_max_conf.get(tid, 0.0),
            "reverted_frames": 0,
        }

        # Require both >= min_displacement_px total displacement AND >= 1.5 px/frame average
        # displacement rate so long slowly-drifting seated desk tracks (e.g., 97px over 238f)
        # cannot masquerade as walking corridor staff.
        avg_speed = bbox_disp / max(1, n_frames)
        if bbox_disp < min_displacement_px or avg_speed < 1.5 or not hits:
            continue

        # Split into contiguous sub-segments (gap <= max_subtrack_gap) so brief occlusions
        # or ID swaps after a track disappears cannot carry an old Staff state forward.
        subsegments: list[list[tuple[int, float, float]]] = [[pts[0]]]
        for p in pts[1:]:
            if p[0] - subsegments[-1][-1][0] > max_subtrack_gap:
                subsegments.append([p])
            else:
                subsegments[-1].append(p)

        hit_set = set(hits)
        valid_frames: set[int] = set()
        reverted_count = 0

        for seg in subsegments:
            seg_frames = [p[0] for p in seg]
            seg_hits = [f for f in seg_frames if f in hit_set]
            if not seg_hits:
                # Sub-segment after a dropout has no fresh tag hit: stays unconfirmed gray.
                reverted_count += len(seg_frames)
                continue

            first_hit = seg_hits[0]
            # 1) Brief retroactive grace window before first hit (at most pre_grace_frames).
            for f_cur in seg_frames:
                if first_hit - pre_grace_frames <= f_cur < first_hit:
                    valid_frames.add(f_cur)

            # 2) Causal forward state machine with cooldown_frames expiry.
            last_hit_seen: int | None = None
            for f_cur in seg_frames:
                if f_cur in hit_set:
                    last_hit_seen = f_cur
                if last_hit_seen is not None:
                    if f_cur - last_hit_seen <= cooldown_frames:
                        valid_frames.add(f_cur)
                    else:
                        # Cooldown expired without a fresh tag hit -> revert to gray!
                        reverted_count += 1

        track_stats[tid]["reverted_frames"] = reverted_count
        if valid_frames:
            staff_track_ids.add(tid)
            active_staff_frames[tid] = valid_frames

    video_meta = {
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": frame_idx,
        "inference_sec": elapsed,
        "inference_fps": frame_idx / max(elapsed, 1e-6),
    }
    return (
        frame_observations,
        staff_track_ids,
        active_staff_frames,
        track_stats,
        video_meta,
    )


def draw_hud(
    frame: np.ndarray,
    frame_idx: int,
    total_frames: int,
    timestamp_sec: float,
    staff_obs: PersonObs | None,
) -> None:
    """Draw a clean semi-transparent status HUD in the top-left corner."""
    h, w = frame.shape[:2]
    panel_w = min(470, w - 20)
    panel_h = 74
    x0, y0 = 14, 14

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0.0, frame)
    border_col = (50, 225, 90) if staff_obs is not None else (95, 105, 118)
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), border_col, 2)

    present_str = "YES" if staff_obs is not None else "NO"
    status_col = (60, 240, 100) if staff_obs is not None else (110, 125, 245)

    line1_prefix = f"Frame {frame_idx:04d}/{total_frames - 1:04d} | Staff Present: "
    cv2.putText(
        frame,
        line1_prefix,
        (x0 + 12, y0 + 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (240, 244, 248),
        2,
        cv2.LINE_AA,
    )
    (tw, _), _ = cv2.getTextSize(line1_prefix, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    cv2.putText(
        frame,
        present_str,
        (x0 + 12 + tw, y0 + 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        status_col,
        2,
        cv2.LINE_AA,
    )

    if staff_obs is not None:
        line2 = (
            f"Time: {timestamp_sec:5.2f}s | ID #{staff_obs.track_id} | "
            f"XY: ({staff_obs.foot_x:.0f}, {staff_obs.foot_y:.0f}) | "
            f"Tag: {staff_obs.tag_conf:.2f}"
        )
    else:
        line2 = f"Time: {timestamp_sec:5.2f}s | No confirmed staff in frame"

    cv2.putText(
        frame,
        line2,
        (x0 + 12, y0 + 57),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (205, 214, 224),
        1,
        cv2.LINE_AA,
    )


def draw_fading_trail(frame: np.ndarray, points: deque[tuple[int, int]]) -> None:
    """Draw a smooth fading green motion trail for the staff footpoint."""
    n = len(points)
    if n < 2:
        return
    pts = list(points)
    overlay = frame.copy()
    for i in range(1, n):
        alpha = i / float(n)
        thickness = max(1, int(round(1 + 3.5 * alpha)))
        color = (
            int(20 + 40 * alpha),
            int(120 + 135 * alpha),
            int(30 + 30 * alpha),
        )
        cv2.line(overlay, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0.0, frame)


def annotate_frame(
    frame: np.ndarray,
    frame_idx: int,
    total_frames: int,
    timestamp_sec: float,
    obs_list: list[PersonObs],
    active_staff_frames: dict[int, set[int]],
    primary_staff: PersonObs | None,
    trails: dict[int, deque[tuple[int, int]]],
    tag_display_conf: float,
) -> np.ndarray:
    """Render person boxes, inner tag boxes, footpoint marker, motion trail, and HUD."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    def is_staff_now(tid: int) -> bool:
        return frame_idx in active_staff_frames.get(tid, ())

    # Subtle gray boxes for non-staff tracked people so two-stage filtering is visually clear.
    for obs in obs_list:
        if is_staff_now(obs.track_id):
            continue
        x1, y1, x2, y2 = map(int, obs.person_box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (145, 150, 158), 1, cv2.LINE_AA)

    # Render confirmed staff tracks ONLY on frames where the track is actively moving or
    # recently had a confirmed tag hit inside its torso crop.
    for obs in obs_list:
        if not is_staff_now(obs.track_id):
            continue
        x1, y1, x2, y2 = map(int, obs.person_box)
        fx, fy = int(round(obs.foot_x)), int(round(obs.foot_y))
        trails[obs.track_id].append((fx, fy))
        draw_fading_trail(vis, trails[obs.track_id])

        # Green person bounding box.
        cv2.rectangle(vis, (x1, y1), (x2, y2), (40, 235, 75), 2, cv2.LINE_AA)

        # Staff header pill above bounding box.
        label = f"STAFF #{obs.track_id}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ly1 = max(0, y1 - lh - 8)
        cv2.rectangle(vis, (x1, ly1), (min(w - 1, x1 + lw + 10), ly1 + lh + 8), (30, 195, 65), -1)
        cv2.putText(
            vis,
            label,
            (x1 + 5, ly1 + lh + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (10, 15, 10),
            2,
            cv2.LINE_AA,
        )

        # Inner tag bounding box whenever detected on this frame.
        if obs.tag_box is not None and obs.tag_conf >= tag_display_conf:
            tx1, ty1, tx2, ty2 = map(int, obs.tag_box)
            cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), (0, 225, 255), 2, cv2.LINE_AA)
            t_lbl = f"tag {obs.tag_conf:.2f}"
            cv2.putText(
                vis,
                t_lbl,
                (tx1, max(14, ty1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 225, 255),
                1,
                cv2.LINE_AA,
            )

        # Bottom-center footpoint dot + coordinate readout.
        cv2.circle(vis, (fx, fy), 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, (fx, fy), 5, (30, 235, 90), -1, cv2.LINE_AA)
        cv2.circle(vis, (fx, fy), 2, (15, 20, 25), -1, cv2.LINE_AA)

        coord_txt = f"({obs.foot_x:.0f}, {obs.foot_y:.0f})"
        (cw, ch), _ = cv2.getTextSize(coord_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cx0 = min(max(4, fx + 10), w - cw - 12)
        cy0 = min(max(ch + 8, fy + 6), h - 8)
        cv2.rectangle(vis, (cx0 - 4, cy0 - ch - 4), (cx0 + cw + 4, cy0 + 4), (18, 22, 28), -1)
        cv2.rectangle(vis, (cx0 - 4, cy0 - ch - 4), (cx0 + cw + 4, cy0 + 4), (40, 235, 75), 1)
        cv2.putText(
            vis,
            coord_txt,
            (cx0, cy0),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 255, 240),
            1,
            cv2.LINE_AA,
        )

    draw_hud(vis, frame_idx, total_frames, timestamp_sec, primary_staff)
    return vis


def add_keyframe_badge_inset(
    annotated_frame: np.ndarray,
    raw_frame: np.ndarray,
    staff_obs: PersonObs,
) -> np.ndarray:
    """Attach a crisp magnified inset of the detected staff person & tag for PDF reports."""
    out = annotated_frame.copy()
    h, w = out.shape[:2]
    x1, y1, x2, y2 = map(int, staff_obs.person_box)
    pad = 12
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = raw_frame[cy1:cy2, cx1:cx2].copy()
    if crop.size == 0:
        return out

    # Draw the tag box onto the zoom crop before resizing.
    if staff_obs.tag_box is not None:
        tx1, ty1, tx2, ty2 = staff_obs.tag_box
        cv2.rectangle(
            crop,
            (int(tx1 - cx1), int(ty1 - cy1)),
            (int(tx2 - cx1), int(ty2 - cy1)),
            (0, 225, 255),
            2,
            cv2.LINE_AA,
        )

    inset_size = 190
    ch, cw = crop.shape[:2]
    scale = inset_size / float(max(ch, cw))
    nw, nh = max(40, int(round(cw * scale))), max(40, int(round(ch * scale)))
    zoom = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)

    margin = 16
    card_w = max(nw, 168)
    ix2 = w - margin
    iy2 = h - margin
    card_x1 = ix2 - card_w
    iy1 = iy2 - nh
    img_x1 = card_x1 + (card_w - nw) // 2

    # Dark card behind inset.
    cv2.rectangle(out, (card_x1 - 6, iy1 - 26), (ix2 + 6, iy2 + 6), (18, 22, 28), -1)
    cv2.rectangle(out, (card_x1 - 6, iy1 - 26), (ix2 + 6, iy2 + 6), (0, 225, 255), 2)
    out[iy1:iy2, img_x1 : img_x1 + nw] = zoom
    cv2.putText(
        out,
        f"Zoom #{staff_obs.track_id} | conf {staff_obs.tag_conf:.2f}",
        (card_x1, iy1 - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (0, 230, 255),
        1,
        cv2.LINE_AA,
    )
    return out


def save_timeline_chart(
    df: pd.DataFrame,
    out_path: Path,
    tag_conf_threshold: float,
    cooldown_frames: int,
    pre_grace_frames: int,
    source_name: str,
) -> None:
    """Generate a high-DPI 2-panel staff presence & confidence timeline chart."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
        }
    )
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(12.5, 6.2),
        dpi=300,
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.35], "hspace": 0.16},
    )
    fig.patch.set_facecolor("white")

    frames = df["frame_idx"].to_numpy()
    present = df["staff_present"].astype(int).to_numpy()
    confs = df["tag_conf"].fillna(0.0).to_numpy()

    total_frames = len(df)
    staff_frames = int(present.sum())
    pct = 100.0 * staff_frames / max(1, total_frames)
    unique_tracks = [
        int(t) for t in df.loc[df["staff_present"], "track_id"].dropna().unique().tolist()
    ]

    # Top panel: Tracklet-smoothed binary presence.
    ax1.fill_between(frames, 0, present, step="mid", color="#16A34A", alpha=0.28, label="Staff Present (Tracklet-Smoothed)")
    ax1.step(frames, present, where="mid", color="#15803D", linewidth=1.6)
    ax1.set_ylim(-0.08, 1.28)
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["NO", "YES"], fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Staff Present", fontsize=10, fontweight="bold", color="#1E293B")
    ax1.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax1.set_title(
        f"Staff Identification Timeline — {source_name}  "
        f"({staff_frames}/{total_frames} frames = {pct:.1f}% | "
        f"{len(unique_tracks)} confirmed staff tracklets)",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )

    # Label each confirmed staff tracklet once with clean staggered callouts (no overlap).
    track_spans: list[tuple[int, int, int]] = []
    for tid in unique_tracks:
        t_frames = df.loc[df["track_id"] == tid, "frame_idx"].to_numpy()
        if len(t_frames) > 0:
            track_spans.append((int(t_frames.min()), int(t_frames.max()), int(tid)))
    track_spans.sort(key=lambda x: x[0])

    ax1.set_ylim(-0.08, 1.66)
    y_levels = [1.06, 1.25, 1.44]
    for k, (seg_start, seg_end, tid) in enumerate(track_spans):
        mid = (seg_start + seg_end) * 0.5
        y_pos = y_levels[k % len(y_levels)]
        ax1.annotate(
            f"#{tid} ({seg_start}-{seg_end})",
            xy=(mid, 1.0),
            xytext=(mid, y_pos),
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#14532D",
            bbox=dict(boxstyle="round,pad=0.18", fc="#DCFCE7", ec="#86EFAC", lw=0.75),
            arrowprops=dict(arrowstyle="-", color="#15803D", lw=0.75, alpha=0.65),
        )
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)

    # Bottom panel: Per-frame tag detector confidence on confirmed staff.
    ax2.axhline(
        tag_conf_threshold,
        color="#DC2626",
        linestyle="--",
        linewidth=1.2,
        label=(
            f"Valid Tag Hit Threshold (conf >= {tag_conf_threshold:.2f}, "
            f"-{pre_grace_frames}f grace / +{cooldown_frames}f cooldown)"
        ),
    )
    hit_mask = (present == 1) & (confs >= tag_conf_threshold)
    low_mask = (present == 1) & (confs > 0.0) & (confs < tag_conf_threshold)

    ax2.vlines(frames[hit_mask], 0, confs[hit_mask], color="#0284C7", linewidth=1.4, alpha=0.85)
    ax2.scatter(
        frames[hit_mask],
        confs[hit_mask],
        color="#0369A1",
        s=18,
        zorder=4,
        label=f"Confirmed Tag Hits ({int(hit_mask.sum())} frames)",
    )
    if np.any(low_mask):
        ax2.scatter(
            frames[low_mask],
            confs[low_mask],
            color="#F59E0B",
            s=14,
            alpha=0.8,
            zorder=3,
            label="Sub-Threshold Detections (Bridged by Tracklet Smoothing)",
        )

    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlim(0, max(1, total_frames - 1))
    ax2.set_ylabel("Tag Confidence", fontsize=10, fontweight="bold", color="#1E293B")
    ax2.set_xlabel("Video Frame Index", fontsize=10, fontweight="bold", color="#1E293B")
    ax2.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)

    # Secondary top x-axis showing timestamp in seconds.
    fps = total_frames / max(df["timestamp_sec"].iloc[-1] + 1e-6, 1e-6) if total_frames > 1 else 25.0
    ax_top = ax1.twiny()
    ax_top.set_xlim(0, (total_frames - 1) / max(fps, 1e-6))
    ax_top.set_xlabel("Timestamp (seconds)", fontsize=9, color="#475569")
    ax_top.tick_params(labelsize=8.5, colors="#475569")

    fig.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.10, hspace=0.16)
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)


def select_keyframe_indices(
    frame_observations: list[list[PersonObs]],
    active_staff_frames: dict[int, set[int]],
    max_keyframes: int = 3,
) -> dict[int, PersonObs]:
    """Select up to 3 temporally diverse keyframes spanning the video's staff timeline.

    Partitions the full staff activity span [t_min, t_max] into equal time windows and
    selects the cleanest central-torso detection in each window, ensuring report snapshots
    showcase both early appearances (e.g., white-shirt walk) and later appearances (e.g.,
    black-hoodie walk).
    """
    best_per_track: dict[int, tuple[float, int, PersonObs]] = {}
    for f_idx, obs_list in enumerate(frame_observations):
        for obs in obs_list:
            if f_idx not in active_staff_frames.get(obs.track_id, ()) or obs.tag_box is None:
                continue
            x1, y1, x2, y2 = obs.person_box
            tx1, ty1, tx2, ty2 = obs.tag_box
            rel_cx = (((tx1 + tx2) * 0.5) - x1) / max(1.0, x2 - x1)
            rel_cy = (((ty1 + ty2) * 0.5) - y1) / max(1.0, y2 - y1)
            # Favor crisp center-chest badge detections over peripheral hits for report visuals.
            center_bonus = 0.25 if (0.20 <= rel_cx <= 0.80 and 0.15 <= rel_cy <= 0.72) else 0.0
            score = obs.tag_conf + center_bonus
            prev = best_per_track.get(obs.track_id)
            if prev is None or score > prev[0]:
                best_per_track[obs.track_id] = (score, f_idx, obs)

    if not best_per_track:
        return {}

    chrono = sorted(best_per_track.values(), key=lambda x: x[1])
    if len(chrono) <= max_keyframes:
        return {f_idx: obs for _score, f_idx, obs in chrono}

    # Partition [first_frame, last_frame] into max_keyframes equal time windows.
    f_min, f_max = chrono[0][1], chrono[-1][1]
    edges = np.linspace(f_min, f_max + 1, num=max_keyframes + 1)
    chosen: list[tuple[float, int, PersonObs]] = []
    used_tids: set[int] = set()

    for w_i in range(max_keyframes):
        lo, hi = edges[w_i], edges[w_i + 1]
        in_win = [item for item in chrono if lo <= item[1] < hi]
        if in_win:
            pick = max(in_win, key=lambda x: x[0])
            chosen.append(pick)
            used_tids.add(pick[2].track_id)

    # Top up from remaining highest-scoring distinct tracks if any time window was empty.
    if len(chosen) < max_keyframes:
        remaining = sorted(
            (item for item in chrono if item[2].track_id not in used_tids),
            key=lambda x: x[0],
            reverse=True,
        )
        chosen.extend(remaining[: max_keyframes - len(chosen)])

    chosen.sort(key=lambda x: x[1])
    return {f_idx: obs for _score, f_idx, obs in chosen}


def run_pipeline(args: argparse.Namespace) -> None:
    source = args.source.resolve()
    if not source.exists():
        raise FileNotFoundError(f"Source video not found: {source}")
    if not args.person_weights.exists():
        raise FileNotFoundError(f"Person weights not found: {args.person_weights}")
    if not args.tag_weights.exists():
        raise FileNotFoundError(f"Tag detector weights not found: {args.tag_weights}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device: str | int = 0 if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    device_name = torch.cuda.get_device_name(0) if device == 0 else str(device)
    print(f"[pipeline] Source : {source}")
    print(f"[pipeline] Device : {device_name}")
    print(f"[pipeline] Models : person={args.person_weights.name}, tag={args.tag_weights.name}")

    # Pass 1: BoT-SORT + ReID tracking + causal sliding-window confirmation.
    frame_obs, staff_track_ids, active_staff_frames, track_stats, meta = run_pass_one(
        source=source,
        person_weights=args.person_weights,
        tag_weights=args.tag_weights,
        tracker_cfg=args.tracker,
        person_conf=args.person_conf,
        tag_conf=args.tag_conf,
        min_displacement_px=args.min_displacement,
        pre_grace_frames=args.pre_grace_frames,
        cooldown_frames=args.cooldown_frames,
        max_subtrack_gap=args.max_subtrack_gap,
        person_imgsz=args.person_imgsz,
        tag_imgsz=args.tag_imgsz,
        device=device,
    )

    total_frames = int(meta["total_frames"])
    fps = float(meta["fps"])
    width = int(meta["width"])
    height = int(meta["height"])
    print(
        f"[pipeline] Pass 1 complete: {total_frames} frames in {meta['inference_sec']:.2f}s "
        f"({meta['inference_fps']:.1f} FPS) | Tracker: {args.tracker.name}"
    )
    print(
        f"[pipeline] Confirmed Staff tracks (moving>={args.min_displacement:.0f}px, "
        f"hit>={args.tag_conf:.2f}, grace=-{args.pre_grace_frames}f, cooldown=+{args.cooldown_frames}f): "
        f"{sorted(staff_track_ids)}"
    )
    stationary_promoted = [
        tid for tid in staff_track_ids if float(track_stats[tid]["bbox_disp"]) < args.min_displacement
    ]
    print(f"[pipeline] Stationary tracks promoted: {len(stationary_promoted)}")
    total_reverted = 0
    for tid in sorted(staff_track_ids):
        st = track_stats[tid]
        af = sorted(active_staff_frames[tid])
        hits_list = list(st["hit_frames"])
        reverted = int(st["reverted_frames"])
        total_reverted += reverted
        post_last_hit = af[-1] - hits_list[-1]
        pre_first_hit = hits_list[0] - af[0]
        print(
            f"  - Track #{tid:3d}: active {af[0]:4d}-{af[-1]:4d} "
            f"({len(af):2d}/{int(st['n_frames']):2d} frames, hits={int(st['hits']):2d} "
            f"[{hits_list[0]}..{hits_list[-1]}], max_conf={float(st['max_conf']):.3f}, "
            f"disp={float(st['bbox_disp']):5.1f}px, pre={pre_first_hit:2d}f, post={post_last_hit:2d}f, "
            f"reverted={reverted:2d}f)"
        )

    # Lingering-box audit: check if any confirmed Staff frame occurs > cooldown_frames after
    # its last hit or on a frame where a non-staff person is left behind with a Staff box.
    max_post_tail = max(
        (
            max(active_staff_frames[tid]) - max(track_stats[tid]["hit_frames"])
            for tid in staff_track_ids
        ),
        default=0,
    )
    multi_staff_frames = [
        f_idx
        for f_idx, ol in enumerate(frame_obs)
        if sum(1 for o in ol if f_idx in active_staff_frames.get(o.track_id, ())) > 1
    ]
    print(
        f"[audit] Max frames after last tag hit: {max_post_tail}f (limit {args.cooldown_frames}f) | "
        f"Reverted/expired post-gap or post-cooldown frames: {total_reverted} | "
        f"Simultaneous multi-Staff frames: {len(multi_staff_frames)}"
    )

    # Build primary staff observation per frame + results.csv table.
    rows: list[dict[str, object]] = []
    primary_per_frame: list[PersonObs | None] = []
    for f_idx, obs_list in enumerate(frame_obs):
        staff_candidates = [
            o for o in obs_list if f_idx in active_staff_frames.get(o.track_id, ())
        ]
        primary: PersonObs | None = None
        if staff_candidates:
            primary = max(
                staff_candidates,
                key=lambda o: (o.tag_conf, int(track_stats[o.track_id]["hits"])),
            )
        primary_per_frame.append(primary)
        ts = f_idx / fps
        if primary is not None:
            rows.append(
                {
                    "frame_idx": f_idx,
                    "timestamp_sec": round(ts, 4),
                    "staff_present": True,
                    "track_id": int(primary.track_id),
                    "staff_x": round(primary.foot_x, 2),
                    "staff_y": round(primary.foot_y, 2),
                    "tag_conf": round(primary.tag_conf, 4),
                }
            )
        else:
            rows.append(
                {
                    "frame_idx": f_idx,
                    "timestamp_sec": round(ts, 4),
                    "staff_present": False,
                    "track_id": "",
                    "staff_x": "",
                    "staff_y": "",
                    "tag_conf": 0.0,
                }
            )

    df = pd.DataFrame(rows)
    csv_path = args.output_dir / "results.csv"
    df.to_csv(csv_path, index=False)
    staff_frame_count = int(df["staff_present"].sum())
    print(f"[pipeline] Wrote CSV   : {csv_path} ({staff_frame_count}/{total_frames} staff frames)")

    # Select up to 3 distinct keyframe snapshots for report visual aids.
    keyframe_targets = select_keyframe_indices(frame_obs, active_staff_frames, max_keyframes=3)
    saved_keyframes: list[Path] = []

    # Pass 2: Render annotated video & capture keyframes.
    out_video_path = args.output_dir / f"{source.stem}_annotated.mp4"
    writer = None
    if not args.no_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))

    if not args.no_video or keyframe_targets or args.show:
        cap = cv2.VideoCapture(str(source))
        trails: dict[int, deque[tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=args.trail_len)
        )
        tag_display_conf = min(0.25, args.tag_conf)
        kf_counter = 0

        for f_idx in range(total_frames):
            ok, raw_frame = cap.read()
            if not ok:
                break
            annotated = annotate_frame(
                frame=raw_frame,
                frame_idx=f_idx,
                total_frames=total_frames,
                timestamp_sec=f_idx / fps,
                obs_list=frame_obs[f_idx],
                active_staff_frames=active_staff_frames,
                primary_staff=primary_per_frame[f_idx],
                trails=trails,
                tag_display_conf=tag_display_conf,
            )

            if writer is not None:
                writer.write(annotated)

            if f_idx in keyframe_targets:
                kf_counter += 1
                kf_img = add_keyframe_badge_inset(
                    annotated_frame=annotated,
                    raw_frame=raw_frame,
                    staff_obs=keyframe_targets[f_idx],
                )
                kf_path = args.output_dir / f"keyframe_{kf_counter}.png"
                cv2.imwrite(str(kf_path), kf_img)
                saved_keyframes.append(kf_path)

            if args.show:
                cv2.imshow("FootfallCam Staff Identification", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        cap.release()
        if writer is not None:
            writer.release()
            print(f"[pipeline] Wrote Video : {out_video_path}")
        if args.show:
            cv2.destroyAllWindows()

    for kf_path in saved_keyframes:
        print(f"[pipeline] Saved Keyfr.: {kf_path}")

    # Generate high-DPI timeline chart.
    if not args.no_charts:
        chart_path = args.output_dir / "timeline_chart.png"
        df_plot = df.copy()
        df_plot["track_id"] = pd.to_numeric(df_plot["track_id"], errors="coerce")
        df_plot["tag_conf"] = pd.to_numeric(df_plot["tag_conf"], errors="coerce").fillna(0.0)
        save_timeline_chart(
            df=df_plot,
            out_path=chart_path,
            tag_conf_threshold=args.tag_conf,
            cooldown_frames=args.cooldown_frames,
            pre_grace_frames=args.pre_grace_frames,
            source_name=source.name,
        )
        print(f"[pipeline] Saved Chart : {chart_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline two-stage staff identification and bottom-center footpoint tracker."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to input video file (e.g., sample.mp4).",
    )
    parser.add_argument(
        "--person-weights",
        type=Path,
        default=PROJECT_ROOT / "models" / "yolov8n.pt",
        help="Path to local YOLOv8n person detector weights.",
    )
    parser.add_argument(
        "--tag-weights",
        type=Path,
        default=PROJECT_ROOT / "models" / "tag_detector.pt",
        help="Path to custom trained staff tag detector weights.",
    )
    parser.add_argument(
        "--tracker",
        type=Path,
        default=PROJECT_ROOT / "botsort_overhead.yaml",
        help="Path to local BoT-SORT + ReID YAML config tuned for overhead CCTV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Directory for CSV, annotated video, timeline chart, and keyframes.",
    )
    parser.add_argument(
        "--person-conf",
        type=float,
        default=0.25,
        help="Confidence threshold for Stage 1 person detection.",
    )
    parser.add_argument(
        "--tag-conf",
        type=float,
        default=0.30,
        help="Valid torso-zone tag hit confidence threshold to activate/refresh Staff state.",
    )
    parser.add_argument(
        "--min-displacement",
        type=float,
        default=80.0,
        help="Minimum track bbox displacement (px) required to qualify as a walking staff track.",
    )
    parser.add_argument(
        "--pre-grace-frames",
        type=int,
        default=15,
        help="Brief retroactive grace window (frames, ~0.6s) before a track's first valid tag hit.",
    )
    parser.add_argument(
        "--cooldown-frames",
        type=int,
        default=45,
        help="Causal forward expiry window (frames, ~1.8s) after the most recent valid tag hit.",
    )
    parser.add_argument(
        "--max-subtrack-gap",
        type=int,
        default=4,
        help="Maximum frame gap before resetting Staff confirmation state (blocks occlusion ID swaps).",
    )
    parser.add_argument(
        "--person-imgsz",
        type=int,
        default=640,
        help="Inference resolution for Stage 1 person detector.",
    )
    parser.add_argument(
        "--tag-imgsz",
        type=int,
        default=384,
        help="Inference resolution for Stage 2 in-crop tag detector (384 resolves tiny foreshortened white-shirt tags).",
    )
    parser.add_argument(
        "--trail-len",
        type=int,
        default=35,
        help="Number of recent footpoints shown in the fading motion trail.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run inference on ('auto', '0', 'cpu').",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display live annotated video window (press 'q' to quit).",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip writing annotated MP4 video.",
    )
    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="Skip writing timeline_chart.png.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
