# FootfallCam Staff Identification & Tracking Pipeline

An offline-ready, two-stage computer vision pipeline that detects every frame containing a staff member wearing the black-and-white piano-key name tag (`tag.png`)—across **both white-shirt and dark-hoodie appearances**—and tracks their bottom-center footpoint coordinates `(x, y)` in overhead 3D sensor footage.

## Repository Structure

```text
footfallcam-assessment/
├── sample.mp4                 # Input overhead fisheye office clip (960x720, 25 FPS, 1341 frames)
├── tag.png                    # Reference staff badge template (88x59)
├── botsort_overhead.yaml      # Local BoT-SORT + offline ReID config (gmc=none, buffer=30)
├── prepare_data.py            # Automated 50/50 white-and-dark shirt synthetic dataset generator
├── train_tag_detector.py      # Offline 1-class YOLOv8n training script (imgsz=256, 40 epochs)
├── run_detection.py           # Offline-ready live demo & evaluation CLI
├── requirements.txt           # Python dependencies
├── models/
│   ├── yolov8n.pt             # Local pretrained person detector (COCO class 0)
│   └── tag_detector.pt        # Custom trained 1-class staff_tag detector
├── dataset/                   # Generated synthetic YOLO dataset (425 train / 75 val)
└── outputs/
    ├── results.csv            # Per-frame staff presence & (x, y) footpoint log
    ├── sample_annotated.mp4   # Visualized video with boxes, footpoint, trail, and HUD
    ├── timeline_chart.png     # 300-DPI presence & tag-confidence timeline chart
    └── keyframe_{1..3}.png    # Annotated report keyframes (white-shirt + black-hoodie insets)
```

## Setup (Offline Ready)

All model weights (`models/yolov8n.pt`, `models/tag_detector.pt`), tracker configuration (`botsort_overhead.yaml`), and runtime libraries (`lap`, PyTorch CUDA, Ultralytics, OpenCV, pandas, matplotlib) are installed locally inside `.venv`, and scripts pin `YOLO_CONFIG_DIR` / `MPLCONFIGDIR` inside the workspace so inference requires **zero internet access**.

```powershell
# Activate the local virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# (Optional) Re-install dependencies on a fresh machine
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Live Demo & CLI Usage

Run on `sample.mp4` or any unseen test video offline:

```powershell
# Standard offline run (writes outputs/results.csv, *_annotated.mp4, timeline_chart.png, keyframe_*.png)
.\.venv\Scripts\python.exe run_detection.py --source sample.mp4

# Live interview laptop demo with real-time display window (press 'q' to quit)
.\.venv\Scripts\python.exe run_detection.py --source path\to\test_video.mp4 --show

# Optional tuning flags
.\.venv\Scripts\python.exe run_detection.py --source test.mp4 --output-dir outputs_test --tag-conf 0.30 --pre-grace-frames 15 --cooldown-frames 45 --min-displacement 80
```

To reproduce synthetic dataset generation and training from scratch:

```powershell
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe train_tag_detector.py
```

## Model Design & Architecture

### 1. White-Shirt & Dark-Hoodie Balanced Synthetic Dataset (`prepare_data.py`)
- **Leakage-free background harvesting:** Runs local `YOLOv8n` + `ByteTrack` on `sample.mp4` and extracts 58 person crops exclusively from **stationary/seated desk workers** (tracks with maximum center displacement `< 20 px`). Source crops are split 85/15 (`49` train / `9` val) *before* synthesis to prevent background memorization.
- **50/50 White-Shirt & Dark-Shirt Rebalancing (500 images: 425 train / 75 val; 80% pos / 20% neg):** Because seated desk workers predominantly wear dark/blue shirts, **50% of positive training and validation images** (`170` white-pos + `170` dark-pos in train; `30` + `30` in val) synthesize realistic shaded white, cool-white, cream, and light-gray torso shirts alongside oversampled light crops.
- **Photometric multiply blending on white shirts:** On bright white/light-gray shirts, `tag.png`'s outer 2px border artifact is trimmed and its white lower half is multiply-blended invisibly into the fabric so the detector learns the **3-bar black piano-key teeth pattern itself** rather than relying on a white rectangle contrasting against a dark hoodie.
- **Walking-scale calibration & domain randomization:** Crops are normalized to realistic walking-person dimensions (`88–148 × 135–190 px`) before pasting badges with full `0°–360°` rotation, `10–34 px` log-uniform scale jitter, overhead vertical foreshortening, brightness/contrast jitter, blur/JPEG artifacts, and non-stripe hard-negative distractors.

### 2. Custom Tag Detector (`models/tag_detector.pt`)
- Lightweight 1-class `YOLOv8n` (`staff_tag`) fine-tuned offline from `models/yolov8n.pt` at `imgsz=256` for 40 epochs on an NVIDIA RTX 3060 Laptop GPU (`~1m 52s`).
- **Validation performance (unseen base crops, 50% white / 50% dark):** `Precision = 0.9987`, `Recall = 1.0000`, `mAP@50 = 1.0000`, `mAP@50-95 = 0.7894`.

### 3. Two-Stage Inference & Causal Sliding-Window Confirmation (`run_detection.py`)
1. **Stage 1 — Overhead Person Tracking with Offline ReID:** `models/yolov8n.pt` with local [botsort_overhead.yaml](botsort_overhead.yaml) (`tracker_type: botsort`, `with_reid: True`, `model: auto`, `appearance_thresh: 0.25`, `proximity_thresh: 0.50`, `match_thresh: 0.75`, `track_buffer: 30`, `gmc_method: none`) extracts appearance embeddings natively from `yolov8n.pt`'s backbone (100% offline, zero external ReID weights) so nearby pedestrians with different clothing do not swap IDs when crossing paths.
2. **Stage 2 — In-Crop Chest Tag Detection:** Each tracked person crop is evaluated with `models/tag_detector.pt` preserving natural aspect ratio at `--tag-imgsz 384` inside an anatomical upper-torso/chest spatial prior (`rel_cx ∈ [0.20, 0.80]`, `rel_cy ∈ [0.15, 0.52]`), rejecting hips/wrists, phones, and background desk/chair artifacts.
3. **Stage 3 — Causal / Sliding-Window Confirmation:**
   - Every person is tracked normally with a subtle gray box; whole-track retroactive promotion is disabled.
   - Stationary or slowly drifting desk tracks (`displacement < 80 px` or `< 1.5 px/frame`) are never promoted.
   - Once a moving track receives a valid chest tag hit (`conf >= 0.30`), it is marked `Staff` **from that frame forward** with a **45-frame (~1.8 s) cooldown/expiry window** (reverting to unconfirmed gray if no fresh tag hit occurs within 45 frames or across multi-frame dropout gaps `> 4` frames), plus a brief **15-frame (~0.6 s) pre-hit grace window** so walk starts feel smooth without bleeding across earlier crossings.

## Results on `sample.mp4`

- **Throughput:** 1,341 frames processed in **44.89 s** (**29.9 FPS**, faster than real-time 25 FPS video) on RTX 3060 Laptop GPU, 100% offline.
- **Staff Presence:** **216 / 1,341 frames (16.1%)** across **8 clean, unified staff tracklets** (`0` stationary tracks promoted, `0` simultaneous multi-Staff frames, max `5` frames after last tag hit):

| Walk Segment | Track ID | Active Frames | Tag Hits (`>= 0.30`) | Peak Tag Conf | Path Disp. |
|---|---:|---|---:|---:|---:|
| White Shirt (Pass 1) | `#22` | `369 – 389` (21 frames) | 1 | `0.603` | `166.7 px` |
| White Shirt (Pass 2) | `#27` | `445 – 472` (26 frames) | 2 | `0.453` | `199.6 px` |
| White Shirt (Loop 2 / F549) | `#34` | `544 – 559` (16 frames) | 1 | `0.394` | `195.1 px` |
| Black Hoodie (Pass 1) | `#59` | `827 – 864` (37 frames) | 7 | `0.865` | `229.2 px` |
| Black Hoodie (Pass 2) | `#68` | `912 – 943` (32 frames) | 10 | `0.841` | `242.0 px` |
| Black Hoodie (Pass 3) | `#76` | `997 – 1028` (32 frames) | 15 | `0.864` | `222.0 px` |
| Black Hoodie (Pass 4) | `#84` | `1095 – 1121` (27 frames) | 15 | `0.865` | `198.0 px` |
| Black Hoodie (Pass 5) | `#89` | `1183 – 1207` (25 frames) | 8 | `0.870` | `196.2 px` |

- **Report Keyframes:** `outputs/keyframe_1.png` (`F0384`, white-shirt `STAFF #22`, `conf 0.60`), `outputs/keyframe_2.png` (`F0862`, black-hoodie `STAFF #59`, `conf 0.86`), and `outputs/keyframe_3.png` (`F1201`, black-hoodie `STAFF #89`, `conf 0.87`, companion unflagged in gray).
- **Output CSV Schema (`outputs/results.csv`):** `frame_idx, timestamp_sec, staff_present, track_id, staff_x, staff_y, tag_conf` (one contiguous row per video frame).

## Key Assumptions & Future Work

- **Bottom-Center Coordinate Convention:** Staff location `(staff_x, staff_y)` is strictly defined as the person bounding box's bottom-center footpoint `((x1 + x2) / 2, y2)` in image pixel coordinates.
- **Tracklet Continuity & Motion Prior:** Staff badge identity is assumed constant across a contiguous ByteTrack sub-segment, and corridor staff exhibit meaningful spatial displacement (`>= 80 px`) relative to seated office workers.
- **Overhead Lower-Hemisphere Recall (Future Work):** Standard COCO `YOLOv8n` is biased toward upright silhouettes and can miss people walking upside-down in the lower half of a top-down fisheye image; adding dual-orientation (`0° + 180°`) Stage 1 fusion or fine-tuning the person detector on overhead views would further extend full-corridor trajectory coverage.
