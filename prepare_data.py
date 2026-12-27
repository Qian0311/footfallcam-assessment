"""Automated synthetic dataset generator for FootfallCam staff tag detection.

Pipeline:
1. Runs local YOLOv8n + ByteTrack on sample.mp4 to detect person tracks.
2. Filters strictly for stationary/seated desk workers (max center displacement < 20 px)
   so walking staff members are never accidentally sampled as negative backgrounds.
3. Extracts ~58 diverse person crops across stationary tracks and splits them 85/15
   (train/val) BEFORE synthesis to avoid background leakage.
4. Synthesizes 500 images (80% positive, 20% negative) where **50% of positive images**
   (in both train and val) feature bright white / off-white / light-gray shirt backgrounds
   (oversampling real light-shirt crops and synthesizing realistic shaded light-fabric
   torso regions) with the white lower half of tag.png blended smoothly into the shirt so
   the model learns the black piano-key teeth pattern itself—not just a bright white patch
   on a dark hoodie.
5. Applies full 0-360 deg rotation, 10-34 px scale jitter, brightness/contrast jitter,
   mild Gaussian/motion blur, and non-stripe hard-negative distractors.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

# Keep Ultralytics config inside the workspace for offline / sandbox compatibility.
PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))

import cv2
import numpy as np
from ultralytics import YOLO


def extract_stationary_person_crops(
    video_path: Path,
    yolo_weights: Path,
    max_displacement_px: float = 20.0,
    target_crops: int = 58,
    min_box_w: int = 55,
    min_box_h: int = 65,
    min_track_len: int = 3,
    conf: float = 0.25,
    pad_ratio: float = 0.08,
    seed: int = 42,
) -> list[np.ndarray]:
    """Extract person crops exclusively from stationary/seated tracks."""
    rng = random.Random(seed)
    model = YOLO(str(yolo_weights))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    tracks: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=conf,
            verbose=False,
        )[0]
        if res.boxes is not None and res.boxes.id is not None:
            boxes = res.boxes.xyxy.cpu().numpy()
            ids = res.boxes.id.int().cpu().numpy()
            for box, tid in zip(boxes, ids):
                x1, y1, x2, y2 = map(float, box)
                tracks[int(tid)].append((frame_idx, x1, y1, x2, y2))
        frame_idx += 1
    cap.release()

    stationary_tracks: dict[int, list[tuple[int, float, float, float, float]]] = {}
    for tid, obs in tracks.items():
        if len(obs) < min_track_len:
            continue
        cxs = [(o[1] + o[3]) * 0.5 for o in obs]
        cys = [(o[2] + o[4]) * 0.5 for o in obs]
        avg_w = float(np.mean([o[3] - o[1] for o in obs]))
        avg_h = float(np.mean([o[4] - o[2] for o in obs]))
        disp = float(np.hypot(max(cxs) - min(cxs), max(cys) - min(cys)))
        if disp < max_displacement_px and avg_w >= min_box_w and avg_h >= min_box_h:
            stationary_tracks[tid] = obs

    if not stationary_tracks:
        raise RuntimeError(
            "No stationary person tracks found under the displacement threshold."
        )

    print(
        f"[prepare_data] Found {len(stationary_tracks)} stationary tracks "
        f"(displacement < {max_displacement_px:.1f}px) out of {len(tracks)} total tracks."
    )

    selected_requests: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    track_ids = sorted(stationary_tracks.keys())
    per_track_quota = max(1, int(np.ceil(target_crops / len(track_ids))))

    candidates: list[tuple[int, int, float, float, float, float]] = []
    for tid in track_ids:
        obs = stationary_tracks[tid]
        k = min(len(obs), max(per_track_quota, 2))
        indices = np.linspace(0, len(obs) - 1, num=k, dtype=int)
        seen_f = set()
        for idx in indices:
            f_idx, x1, y1, x2, y2 = obs[idx]
            if f_idx not in seen_f:
                seen_f.add(f_idx)
                candidates.append((f_idx, tid, x1, y1, x2, y2))

    rng.shuffle(candidates)
    if len(candidates) > target_crops:
        chosen: list[tuple[int, int, float, float, float, float]] = []
        used_tracks = set()
        leftover = []
        for item in candidates:
            if item[1] not in used_tracks:
                chosen.append(item)
                used_tracks.add(item[1])
            else:
                leftover.append(item)
        chosen.extend(leftover[: max(0, target_crops - len(chosen))])
        candidates = chosen

    for f_idx, tid, x1, y1, x2, y2 in candidates:
        selected_requests[f_idx].append((tid, x1, y1, x2, y2))

    crops: list[np.ndarray] = []
    cap = cv2.VideoCapture(str(video_path))
    needed_frames = set(selected_requests.keys())
    max_needed = max(needed_frames)
    frame_idx = 0
    while frame_idx <= max_needed:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx in needed_frames:
            for _tid, x1, y1, x2, y2 in selected_requests[frame_idx]:
                bw = x2 - x1
                bh = y2 - y1
                px = bw * pad_ratio
                py = bh * pad_ratio
                cx1 = max(0, int(round(x1 - px)))
                cy1 = max(0, int(round(y1 - py)))
                cx2 = min(frame_w, int(round(x2 + px)))
                cy2 = min(frame_h, int(round(y2 + py)))
                crop = frame[cy1:cy2, cx1:cx2]
                if crop.size > 0 and crop.shape[0] >= 48 and crop.shape[1] >= 48:
                    crops.append(crop.copy())
        frame_idx += 1
    cap.release()

    print(f"[prepare_data] Extracted {len(crops)} stationary person crops.")
    return crops


def torso_mean_luminance(crop: np.ndarray) -> float:
    """Measure average brightness of the central torso region of a person crop."""
    h, w = crop.shape[:2]
    roi = crop[int(h * 0.25) : int(h * 0.72), int(w * 0.25) : int(w * 0.75)]
    if roi.size == 0:
        roi = crop
    return float(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).mean())


def synthesize_light_shirt_torso(crop: np.ndarray, rng: random.Random) -> np.ndarray:
    """Create a realistic bright white / off-white / light-gray shaded torso shirt region.

    Keeps the surrounding person silhouette, hair, pants, and office desk context intact
    while replacing/lifting the central torso region with realistic softly shaded white,
    cool-white, cream, or light-gray fabric matching overhead camera footage.
    """
    out = crop.copy().astype(np.float32)
    h, w = out.shape[:2]

    # Pick a realistic white / off-white / cool-white / light-gray shirt palette (BGR).
    palette = rng.choice(["cool_white", "pure_white", "cream", "light_gray"])
    if palette == "cool_white":
        base_bgr = np.array(
            [rng.uniform(210, 242), rng.uniform(205, 238), rng.uniform(192, 228)],
            dtype=np.float32,
        )
    elif palette == "pure_white":
        v = rng.uniform(215, 246)
        base_bgr = np.array([v + rng.uniform(-6, 6), v + rng.uniform(-6, 6), v + rng.uniform(-6, 6)], dtype=np.float32)
    elif palette == "cream":
        base_bgr = np.array(
            [rng.uniform(195, 228), rng.uniform(208, 238), rng.uniform(215, 245)],
            dtype=np.float32,
        )
    else:  # light_gray
        v = rng.uniform(175, 212)
        base_bgr = np.array([v + rng.uniform(-5, 8), v + rng.uniform(-5, 6), v + rng.uniform(-6, 5)], dtype=np.float32)

    # Smooth 2D fabric shading (directional illumination + subtle gentle fold undulation).
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx / max(1, w - 1)) * 2.0 - 1.0
    yn = (yy / max(1, h - 1)) * 2.0 - 1.0
    theta = rng.uniform(0.0, 2.0 * np.pi)
    grad = np.cos(theta) * xn + np.sin(theta) * yn
    shading = 1.0 + grad * rng.uniform(0.06, 0.16)

    # Subtle low-frequency cloth fold waves (never sharp high-contrast stripes).
    freq = rng.uniform(1.2, 2.8)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    fold = 1.0 + np.sin((np.cos(theta + 1.1) * xn + np.sin(theta + 1.1) * yn) * freq + phase) * rng.uniform(0.02, 0.06)

    # Preserve a touch of natural underlying texture so the fabric looks photographic.
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
    rel_tex = (gray - gray_blur) * rng.uniform(0.18, 0.38)

    fabric = base_bgr[None, None, :] * (shading * fold)[..., None] + rel_tex[..., None]
    fabric = np.clip(fabric, 120, 252)

    # Soft elliptical torso mask centered inside the person crop.
    mask = np.zeros((h, w), dtype=np.float32)
    cx = int(round(w * rng.uniform(0.45, 0.55)))
    cy = int(round(h * rng.uniform(0.42, 0.55)))
    ax = max(12, int(round(w * rng.uniform(0.30, 0.42))))
    ay = max(12, int(round(h * rng.uniform(0.28, 0.40))))
    cv2.ellipse(mask, (cx, cy), (ax, ay), rng.uniform(-25, 25), 0, 360, 1.0, -1)
    k = max(9, (min(h, w) // 5) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    mask = np.clip(mask * rng.uniform(0.92, 1.0), 0.0, 1.0)[..., None]

    blended = fabric * mask + out * (1.0 - mask)
    return np.clip(blended, 0, 255).astype(np.uint8)


def apply_tag_photometric_augmentations(
    tag_bgr: np.ndarray,
    rng: random.Random,
    is_light_shirt: bool,
    local_bg_bgr: np.ndarray,
) -> np.ndarray:
    """Jitter tag brightness, contrast, tint, and blur.

    When placed on a bright white/light-gray shirt, matches the white regions of tag.png
    to the underlying shirt brightness/tint so the white lower half blends seamlessly into
    the shirt and the model learns the dark piano-key teeth pattern itself.
    """
    img = tag_bgr.astype(np.float32)
    p_lo, p_hi = np.percentile(img, [3, 97])

    if is_light_shirt:
        # Crop 2px off outer edges of tag.png to remove its faint gray border artifact,
        # then map bright/white regions cleanly to 1.0 so ONLY the crisp 3-bar dark
        # piano-key teeth appear on the white shirt (matching F378, F382, F386, F462).
        inner = tag_bgr[2:-2, 2:-2] if tag_bgr.shape[0] > 10 and tag_bgr.shape[1] > 10 else tag_bgr
        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY).astype(np.float32)
        p_dark, p_white = np.percentile(gray, [5, 72])
        if p_white > p_dark + 10:
            norm = np.clip((gray - p_dark) / (p_white - p_dark), 0.0, 1.0)
            norm = np.power(norm, rng.uniform(0.55, 0.85))
            teeth_min = rng.uniform(0.10, 0.44)
            trans = teeth_min + norm * (1.0 - teeth_min)
            bg_mean = np.clip(local_bg_bgr.astype(np.float32), 165.0, 248.0)
            img = bg_mean[None, None, :] * trans[..., None]
            # Resize back to tag_bgr dimensions so caller geometry stays exact.
            img = cv2.resize(img, (tag_bgr.shape[1], tag_bgr.shape[0]), interpolation=cv2.INTER_AREA)
        else:
            img = np.clip(img, 0, 255)
    else:
        if p_hi > p_lo + 10:
            target_lo = rng.uniform(0.0, 42.0)
            target_hi = rng.uniform(170.0, 250.0)
            img = (img - p_lo) / (p_hi - p_lo) * (target_hi - target_lo) + target_lo
        alpha = rng.uniform(0.78, 1.30)
        beta = rng.uniform(-18.0, 28.0)
        img = img * alpha + beta

    # Subtle ambient color cast jitter.
    channel_gains = np.array(
        [rng.uniform(0.95, 1.05), rng.uniform(0.96, 1.04), rng.uniform(0.95, 1.05)],
        dtype=np.float32,
    )
    img *= channel_gains
    img = np.clip(img, 0, 255).astype(np.uint8)

    # Mild Gaussian or directional motion blur matching moving pedestrians.
    blur_roll = rng.random()
    if blur_roll < 0.35:
        sigma = rng.uniform(0.30, 0.85)
        img = cv2.GaussianBlur(img, (3, 3), sigmaX=sigma)
    elif blur_roll < 0.50:
        k = rng.choice([3, 5])
        kernel = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[k // 2, :] = 1.0 / k
        else:
            kernel[:, k // 2] = 1.0 / k
        img = cv2.filter2D(img, -1, kernel)

    return img


def add_hard_negative_distractor(crop: np.ndarray, rng: random.Random) -> np.ndarray:
    """Paste a non-stripe hard-negative distractor (plain patch, soft gradient, or phone).

    Deliberately avoids high-contrast multi-bar/stripe patterns so white-shirt piano-key
    teeth are not over-penalized.
    """
    canvas = crop.copy()
    ch, cw = canvas.shape[:2]
    tw = rng.randint(10, max(12, min(32, int(cw * 0.34))))
    th = rng.randint(8, max(10, min(26, int(ch * 0.28))))

    patch_type = rng.choice(["solid", "soft_gradient", "rounded_blob"])
    base_val = rng.randint(55, 225)
    patch = np.full((th, tw, 3), base_val, dtype=np.uint8)

    if patch_type == "soft_gradient":
        grad = np.linspace(max(30, base_val - 28), min(245, base_val + 28), tw, dtype=np.float32)
        patch = np.tile(grad[None, :, None], (th, 1, 3)).astype(np.uint8)

    patch = cv2.GaussianBlur(patch, (3, 3), sigmaX=rng.uniform(0.6, 1.2))
    mask = np.full((th, tw), 255, dtype=np.uint8)
    if patch_type == "rounded_blob":
        mask[:] = 0
        cv2.ellipse(mask, (tw // 2, th // 2), (max(2, tw // 2 - 1), max(2, th // 2 - 1)), 0, 0, 360, 255, -1)
    mask = cv2.GaussianBlur(mask, (3, 3), sigmaX=0.7)

    rot_patch, rot_mask = rotate_image_and_mask(patch, mask, rng.uniform(0.0, 360.0))
    ys, xs = np.where(rot_mask > 20)
    if len(xs) > 0 and len(ys) > 0:
        rot_patch = rot_patch[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        rot_mask = rot_mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    rh, rw = rot_patch.shape[:2]
    if rw < cw - 4 and rh < ch - 4:
        px = rng.randint(max(2, int(cw * 0.2)), max(2, min(cw - rw - 2, int(cw * 0.8) - rw)))
        py = rng.randint(max(2, int(ch * 0.2)), max(2, min(ch - rh - 2, int(ch * 0.8) - rh)))
        roi = canvas[py : py + rh, px : px + rw].astype(np.float32)
        alpha_f = (rot_mask.astype(np.float32) / 255.0)[..., None] * rng.uniform(0.60, 0.92)
        canvas[py : py + rh, px : px + rw] = np.clip(
            rot_patch.astype(np.float32) * alpha_f + roi * (1.0 - alpha_f), 0, 255
        ).astype(np.uint8)
    return canvas


def rotate_image_and_mask(
    img: np.ndarray, mask: np.ndarray, angle_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate image and alpha mask by any angle in [0, 360) without clipping corners."""
    h, w = img.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos = abs(mat[0, 0])
    sin = abs(mat[0, 1])
    new_w = max(1, int(np.ceil(h * sin + w * cos)))
    new_h = max(1, int(np.ceil(h * cos + w * sin)))
    mat[0, 2] += (new_w * 0.5) - cx
    mat[1, 2] += (new_h * 0.5) - cy

    rot_img = cv2.warpAffine(
        img, mat, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
    )
    rot_mask = cv2.warpAffine(
        mask, mat, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=0
    )
    return rot_img, rot_mask


def augment_background_crop(crop: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply subtle realistic variations and normalize to walking-person crop scale.

    Stationary desk-worker crops are often compact (~75x95 px), whereas walking corridor
    person crops are taller (~90-145 x 145-190 px). Scaling crops into the walking-person
    size range before pasting 10-34 px tags guarantees the trained detector sees realistic
    relative tag-to-person ratios (6%-22% of crop height) at imgsz=256.
    """
    out = crop.copy()
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    if rng.random() < 0.5:
        out = cv2.flip(out, 0)

    # Match walking-person crop dimensions (~90-150 px wide x 135-190 px tall) 70% of the time.
    if rng.random() < 0.70:
        target_h = rng.randint(135, 190)
        target_w = rng.randint(88, 148)
        out = cv2.resize(out, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    if rng.random() < 0.7:
        alpha = rng.uniform(0.84, 1.16)
        beta = rng.uniform(-16.0, 16.0)
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    return out


def composite_tag_onto_crop(
    crop: np.ndarray,
    tag_bgr: np.ndarray,
    rng: random.Random,
    is_light_shirt: bool,
    min_scale_px: int = 10,
    max_scale_px: int = 34,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Paste rotated, scaled, photometrically matched tag onto the crop torso area."""
    canvas = crop.copy()
    ch, cw = canvas.shape[:2]

    # Log-uniform scale jitter (10 px to 34 px width) with realistic overhead vertical
    # foreshortening (aspect ratio 0.40 to 0.78) so flat chest badges seen from above
    # (e.g., 13x6 px on white shirts) are explicitly learned alongside upright badges.
    max_allowed = max(min_scale_px, min(max_scale_px, int(min(cw, ch) * 0.36)))
    if is_light_shirt:
        # Bias slightly toward realistic 10-24 px white-shirt chest tags while still spanning up to 34 px.
        log_w = rng.uniform(np.log(min_scale_px), np.log(min(max_allowed, 28)))
        target_w = int(round(np.exp(log_w)))
    else:
        log_w = rng.uniform(np.log(min_scale_px), np.log(max_allowed))
        target_w = int(round(np.exp(log_w)))
    aspect_orig = tag_bgr.shape[0] / float(tag_bgr.shape[1])
    if is_light_shirt:
        aspect_jitter = aspect_orig * rng.uniform(0.58, 1.05)
    else:
        aspect_jitter = aspect_orig * rng.uniform(0.72, 1.15)
    target_h = max(6, int(round(target_w * aspect_jitter)))

    resized_tag = cv2.resize(tag_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # Full 0-360 degree random rotation for overhead fisheye camera invariance.
    angle = rng.uniform(0.0, 360.0)

    # Soft 1px feathered border mask so the tag blends seamlessly without sharp paste seams.
    mask = np.full((target_h, target_w), 255, dtype=np.uint8)
    if target_h >= 6 and target_w >= 6:
        mask[0, :] = 128
        mask[-1, :] = 128
        mask[:, 0] = 128
        mask[:, -1] = 128
        mask = cv2.GaussianBlur(mask, (3, 3), sigmaX=0.65)

    # Choose torso placement first so we can sample the exact local shirt color underneath.
    _, tmp_rot_mask = rotate_image_and_mask(resized_tag, mask, angle)
    ys, xs = np.where(tmp_rot_mask > 20)
    if len(xs) > 0 and len(ys) > 0:
        est_w = int(xs.max()) - int(xs.min()) + 1
        est_h = int(ys.max()) - int(ys.min()) + 1
    else:
        est_w, est_h = target_w, target_h

    # Keep light-shirt placement cleanly centered inside the shaded white torso region.
    if is_light_shirt:
        x_min = max(2, int(cw * 0.28))
        x_max = max(x_min, min(cw - est_w - 2, int(cw * 0.72) - est_w))
        y_min = max(2, int(ch * 0.26))
        y_max = max(y_min, min(ch - est_h - 2, int(ch * 0.70) - est_h))
    else:
        x_min = max(2, int(cw * 0.22))
        x_max = max(x_min, min(cw - est_w - 2, int(cw * 0.78) - est_w))
        y_min = max(2, int(ch * 0.20))
        y_max = max(y_min, min(ch - est_h - 2, int(ch * 0.78) - est_h))

    px = rng.randint(x_min, max(x_min, x_max))
    py = rng.randint(y_min, max(y_min, y_max))

    local_roi = canvas[
        py : min(ch, py + max(1, est_h)), px : min(cw, px + max(1, est_w))
    ]
    local_bg_bgr = (
        local_roi.reshape(-1, 3).mean(axis=0)
        if local_roi.size > 0
        else np.array([220.0, 220.0, 220.0], dtype=np.float32)
    )

    aug_tag = apply_tag_photometric_augmentations(
        resized_tag, rng, is_light_shirt=is_light_shirt, local_bg_bgr=local_bg_bgr
    )
    rot_tag, rot_mask = rotate_image_and_mask(aug_tag, mask, angle)

    ys, xs = np.where(rot_mask > 20)
    if len(xs) > 0 and len(ys) > 0:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        rot_tag = rot_tag[y0:y1, x0:x1]
        rot_mask = rot_mask[y0:y1, x0:x1]

    th, tw = rot_tag.shape[:2]
    if tw >= cw - 4 or th >= ch - 4:
        scale = min((cw - 6) / max(1, tw), (ch - 6) / max(1, th))
        tw = max(7, int(tw * scale))
        th = max(7, int(th * scale))
        rot_tag = cv2.resize(rot_tag, (tw, th), interpolation=cv2.INTER_AREA)
        rot_mask = cv2.resize(rot_mask, (tw, th), interpolation=cv2.INTER_LINEAR)

    px = min(px, max(0, cw - tw - 1))
    py = min(py, max(0, ch - th - 1))

    roi = canvas[py : py + th, px : px + tw].astype(np.float32)
    alpha_f = (rot_mask.astype(np.float32) / 255.0)[..., None]

    if is_light_shirt:
        # Photometric multiply blending: white pixels in the badge become 100% transparent
        # against the white shirt (zero visible box border), leaving only the crisp black
        # piano-key teeth printed directly onto the shaded fabric!
        bg_ref = np.maximum(local_bg_bgr.astype(np.float32), 160.0)
        trans = np.clip(rot_tag.astype(np.float32) / bg_ref[None, None, :], 0.0, 1.0)
        multiplied = roi * trans
        blended = multiplied * alpha_f + roi * (1.0 - alpha_f)
    else:
        eff_alpha = alpha_f * rng.uniform(0.88, 1.0)
        blended = rot_tag.astype(np.float32) * eff_alpha + roi * (1.0 - eff_alpha)
    canvas[py : py + th, px : px + tw] = np.clip(blended, 0, 255).astype(np.uint8)

    # Occasional global mild compression/blur matching H.264 overhead camera footage.
    if rng.random() < 0.30:
        canvas = cv2.GaussianBlur(canvas, (3, 3), sigmaX=rng.uniform(0.3, 0.75))
    if rng.random() < 0.35:
        ok, enc = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(70, 92)])
        if ok:
            canvas = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    cx = (px + tw * 0.5) / cw
    cy = (py + th * 0.5) / ch
    nw = tw / cw
    nh = th / ch
    return canvas, (cx, cy, nw, nh)


def generate_dataset(
    video_path: Path,
    tag_path: Path,
    yolo_weights: Path,
    out_dir: Path,
    num_images: int = 500,
    val_ratio: float = 0.15,
    positive_ratio: float = 0.80,
    light_shirt_ratio: float = 0.50,
    target_crops: int = 58,
    seed: int = 42,
) -> Path:
    """Create the balanced dark/white-shirt synthetic YOLO dataset and dataset/data.yaml."""
    rng = random.Random(seed)
    np.random.seed(seed)

    tag_raw = cv2.imread(str(tag_path), cv2.IMREAD_UNCHANGED)
    if tag_raw is None:
        raise FileNotFoundError(f"Could not read tag image: {tag_path}")
    tag_bgr = (
        tag_raw[:, :, :3]
        if tag_raw.ndim == 3 and tag_raw.shape[2] >= 3
        else cv2.cvtColor(tag_raw, cv2.COLOR_GRAY2BGR)
    )

    crops = extract_stationary_person_crops(
        video_path=video_path,
        yolo_weights=yolo_weights,
        target_crops=target_crops,
        seed=seed,
    )

    # Split source crops 85/15 BEFORE synthesis so val uses unseen background crops.
    rng.shuffle(crops)
    n_val_crops = max(6, int(round(len(crops) * val_ratio)))
    val_crops = crops[:n_val_crops]
    train_crops = crops[n_val_crops:]

    if out_dir.exists():
        shutil.rmtree(out_dir)

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    n_val = int(round(num_images * val_ratio))
    n_train = num_images - n_val

    splits = [
        ("train", train_crops, n_train),
        ("val", val_crops, n_val),
    ]

    summary = {}
    for split, split_crops, count in splits:
        # Partition crops into naturally lighter vs darker crops so we can oversample light ones.
        light_pool = [c for c in split_crops if torso_mean_luminance(c) >= 135.0]
        dark_pool = [c for c in split_crops if torso_mean_luminance(c) < 135.0] or split_crops

        n_pos = int(round(count * positive_ratio))
        n_neg = count - n_pos
        n_pos_light = int(round(n_pos * light_shirt_ratio))
        n_pos_dark = n_pos - n_pos_light
        n_neg_light = int(round(n_neg * 0.45))
        n_neg_dark = n_neg - n_neg_light

        # Tuple: (is_pos, is_light_shirt)
        plan = (
            [(True, True)] * n_pos_light
            + [(True, False)] * n_pos_dark
            + [(False, True)] * n_neg_light
            + [(False, False)] * n_neg_dark
        )
        rng.shuffle(plan)

        for i, (is_pos, is_light) in enumerate(plan):
            if is_light:
                # Oversample naturally light crops when available, and synthesize realistic
                # bright white/off-white/light-gray shaded shirt regions so 50% of positives
                # truly teach dark-teeth-on-white-shirt recognition.
                if light_pool and rng.random() < 0.30:
                    base_crop = augment_background_crop(rng.choice(light_pool), rng)
                    if torso_mean_luminance(base_crop) < 175.0:
                        base_crop = synthesize_light_shirt_torso(base_crop, rng)
                else:
                    base_crop = augment_background_crop(rng.choice(split_crops), rng)
                    base_crop = synthesize_light_shirt_torso(base_crop, rng)
            else:
                base_crop = augment_background_crop(rng.choice(dark_pool), rng)

            tag_str = ("pos_white" if is_light else "pos_dark") if is_pos else ("neg_white" if is_light else "neg_dark")
            stem = f"{split}_{i:04d}_{tag_str}"
            img_out = out_dir / "images" / split / f"{stem}.jpg"
            lbl_out = out_dir / "labels" / split / f"{stem}.txt"

            if is_pos:
                synth_img, (cx, cy, nw, nh) = composite_tag_onto_crop(
                    base_crop,
                    tag_bgr,
                    rng,
                    is_light_shirt=is_light,
                    min_scale_px=10,
                    max_scale_px=34,
                )
                cv2.imwrite(str(img_out), synth_img)
                lbl_out.write_text(
                    f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n", encoding="utf-8"
                )
            else:
                # Non-stripe hard distractors on ~60% of dark negatives (blocking phones/bright
                # desk patches on dark clothes) and ~25% of white negatives.
                dist_prob = 0.25 if is_light else 0.60
                if rng.random() < dist_prob:
                    base_crop = add_hard_negative_distractor(base_crop, rng)
                if rng.random() < 0.25:
                    base_crop = cv2.GaussianBlur(base_crop, (3, 3), sigmaX=rng.uniform(0.3, 0.75))
                cv2.imwrite(str(img_out), base_crop)
                lbl_out.write_text("", encoding="utf-8")

        summary[split] = {
            "total": count,
            "pos_light": n_pos_light,
            "pos_dark": n_pos_dark,
            "neg": n_neg,
            "source_crops": len(split_crops),
            "natural_light_crops": len(light_pool),
        }

    yaml_path = out_dir / "data.yaml"
    yaml_content = (
        f"path: {out_dir.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: 1\n"
        f"names:\n"
        f"  0: staff_tag\n"
    )
    yaml_path.write_text(yaml_content, encoding="utf-8")

    print("[prepare_data] Dataset generation complete:")
    for split, stats in summary.items():
        print(
            f"  - {split:5s}: {stats['total']} images "
            f"({stats['pos_light']} white-pos / {stats['pos_dark']} dark-pos / {stats['neg']} neg) "
            f"from {stats['source_crops']} base crops ({stats['natural_light_crops']} naturally light)"
        )
    print(f"  - YAML : {yaml_path}")
    return yaml_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate balanced dark/white-shirt synthetic staff-tag YOLO dataset.")
    parser.add_argument("--video", type=Path, default=PROJECT_ROOT / "sample.mp4")
    parser.add_argument("--tag", type=Path, default=PROJECT_ROOT / "tag.png")
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "models" / "yolov8n.pt")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "dataset")
    parser.add_argument("--num-images", type=int, default=500)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--pos-ratio", type=float, default=0.80)
    parser.add_argument("--light-shirt-ratio", type=float, default=0.50)
    parser.add_argument("--target-crops", type=int, default=58)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_dataset(
        video_path=args.video,
        tag_path=args.tag,
        yolo_weights=args.weights,
        out_dir=args.out,
        num_images=args.num_images,
        val_ratio=args.val_ratio,
        positive_ratio=args.pos_ratio,
        light_shirt_ratio=args.light_shirt_ratio,
        target_crops=args.target_crops,
        seed=args.seed,
    )
