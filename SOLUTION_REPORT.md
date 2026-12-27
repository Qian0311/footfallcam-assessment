# Staff Identification & Coordinate Tracking from Overhead 3D Sensor Video
**FootfallCam AI Evaluation — Technical Solution Report**

---

## 1. Executive Summary

To identify every video frame containing a staff member wearing the black-and-white piano-key badge (`tag.png`) and locate their pixel coordinates `(x, y)` in overhead fisheye footage (`sample.mp4`: `960×720`, `25 FPS`, `1,341` frames / `53.6 s`), I built a **100% offline, real-time two-stage vision and tracking pipeline** trained **without manual frame labeling**.

- **Task 1 (Frame Presence):** Detected **216 / 1,341 frames (16.1%)** across **8 unified walking tracklets**, capturing all **3 earlier white-shirt passes** (`14.76 s – 22.36 s`) and all **5 later black-hoodie passes** (`33.08 s – 48.28 s`), with **0 false positives** on seated desk workers, office keyboards, or nearby walking companions.
- **Task 2 (Bonus — Staff `(x, y)` Coordinates):** Outputs per-frame ground-plane footpoint coordinates `((x1 + x2) / 2, y2)` in `outputs/results.csv` and renders them live with a fading trajectory trail and status HUD in `outputs/sample_annotated.mp4`.
- **Live Laptop Demo Ready:** Runs completely offline at **29.9 FPS** (`~1.2×` real-time on an NVIDIA RTX 3060 Laptop GPU) via a single command: `python run_detection.py --source <any_test_video.mp4> --show`.

---

## 2. System Architecture & Key Highlights

```text
Input Frame (960×720)
   │
   ▼
[Stage 1] Person Detection & ReID Tracking
   │  Local YOLOv8n (class 0) + BoT-SORT (with_reid=True, model=auto, gmc=none)
   │  → Persistent track_ids matched by geometry + clothing appearance (100% offline)
   │  → Computes bottom-center footpoint: (x, y) = ((x1 + x2) / 2, y2)
   ▼
[Stage 2] In-Crop Chest Badge Detection
   │  Custom 1-class YOLOv8n (models/tag_detector.pt, trained @ imgsz=256, infer @ imgsz=384)
   │  → Runs strictly inside tracked person crops (eliminates desk keyboard false positives)
   │  → Anatomical chest-zone spatial prior: rel_cx ∈ [0.20, 0.80], rel_cy ∈ [0.15, 0.52]
   ▼
[Stage 3] Causal / Sliding-Window Confirmation
   │  Walking filter: total bbox displacement ≥ 80 px AND avg speed ≥ 1.5 px/frame
   │  → Valid chest hit (conf ≥ 0.30) activates Staff from that frame forward
   │  → 45-frame (~1.8 s) expiry cooldown + 15-frame (~0.6 s) pre-hit grace + 4-frame gap reset
   ▼
Outputs: results.csv | *_annotated.mp4 | timeline_chart.png | keyframe_{1..3}.png
```

### Key Engineering Decisions

1. **Zero-Annotation Synthetic Data Generation (`prepare_data.py`)**
   - **Leakage-free negative harvesting:** Runs local `YOLOv8n + ByteTrack` on `sample.mp4` and extracts **58 base person crops** exclusively from **18 stationary/seated desk workers** (displacement `< 20 px`), guaranteeing the walking staff member is never sampled as a negative without hardcoding timestamps. Base crops are split **85/15** (`49` train / `9` val) *before* synthesis to prevent background leakage.
   - **50/50 White-Shirt & Dark-Shirt Balancing (`500` images: `425` train / `75` val, `80%` pos / `20%` neg):** Because seated workers mostly wore dark/blue shirts, 50% of positive samples synthesize realistic shaded white/cool-white/cream/light-gray shirts and use **photometric multiply blending** (trimming `tag.png`'s outer 2 px border so its white lower half dissolves invisibly into white fabric). This forces the detector to learn the **3-bar dark piano-key teeth itself** rather than relying on a bright white rectangle against a dark hoodie.
   - **Overhead Fisheye & Walking-Scale Calibration:** Base crops are resized to walking-person proportions (`88–148 × 135–190 px`) before pasting badges with full **`0°–360°` random rotation**, `10–34 px` log-uniform scale jitter, vertical perspective foreshortening, photometric/blur/JPEG jitter, and non-stripe hard-negative distractors (solid/gradient patches and blobs).
   - **Custom Tag Detector (`models/tag_detector.pt`):** 1-class `YOLOv8n` trained offline for 40 epochs at `imgsz=256` (`~1.9 min` on RTX 3060), achieving **`Precision = 0.9987`**, **`Recall = 1.0000`**, **`mAP@50 = 1.0000`**, **`mAP@50-95 = 0.7894`** on unseen validation crops.

2. **Resolving Tiny White-Shirt Tags Without Retraining**
   - On tall walking crops (`~90×175 px`), real white-shirt tags are vertically foreshortened to `~13×6 px`—nearly aliasing under `YOLOv8n`'s stride-8 (`P3`) head at `imgsz=256`. Running the exact same fully-convolutional weights per crop at `--tag-imgsz 384` preserves natural crop aspect ratio and recovers all 3 white-shirt loops cleanly while maintaining **29.9 FPS** end-to-end.

3. **Eliminating False Positives & Tracker ID-Switching**
   - **In-crop chest prior (`rel_cx ∈ [0.20, 0.80]`, `rel_cy ∈ [0.15, 0.52]`):** Restricting search to the anatomical upper torso eliminates false hits from real office keyboards, slatted white chair backs, and companions' bright wrist/hip glare.
   - **`BoT-SORT + Offline ReID` (`botsort_overhead.yaml`):** Setting `with_reid: True` and `model: auto` reuses `yolov8n.pt`'s native backbone embeddings (zero extra model downloads) with `gmc_method: none`, preventing identity swaps when pedestrians cross paths.
   - **Causal Sliding-Window State Machine:** Whole-track retroactive labeling is replaced by a per-track state machine requiring `displacement ≥ 80 px` and `speed ≥ 1.5 px/frame` (blocking slowly drifting seated desk workers). A valid hit (`conf ≥ 0.30`) activates `Staff` for up to `45` frames (`~1.8 s`, resetting on each fresh hit) with a `15`-frame (`~0.6 s`) pre-hit grace window and automatic reversion to gray after expiry or `> 4`-frame occlusion gaps.

---

## 3. Verification Results on `sample.mp4`

| Segment | Track ID | Frames | Timestamp | Active Frames | Hits (`≥0.30`) | Peak Conf | Path Disp. | Start `(x, y)` → End `(x, y)` |
|---|---:|---|---|---:|---:|---:|---:|---|
| White Shirt (Pass 1) | `#22` | `369–389` | `14.76–15.56 s` | 21 | 1 | `0.603` | `166.7 px` | `(543, 233)` → `(561, 294)` |
| White Shirt (Pass 2) | `#27` | `445–472` | `17.80–18.88 s` | 26 | 2 | `0.453` | `199.6 px` | `(560, 325)` → `(537, 271)` |
| White Shirt (Loop 2) | `#34` | `544–559` | `21.76–22.36 s` | 16 | 1 | `0.394` | `195.1 px` | `(671, 161)` → `(543, 263)` |
| Black Hoodie (Pass 1) | `#59` | `827–864` | `33.08–34.56 s` | 37 | 7 | `0.865` | `229.2 px` | `(562, 335)` → `(545, 326)` |
| Black Hoodie (Pass 2) | `#68` | `912–943` | `36.48–37.72 s` | 32 | 10 | `0.841` | `242.0 px` | `(564, 359)` → `(556, 341)` |
| Black Hoodie (Pass 3) | `#76` | `997–1028` | `39.88–41.12 s` | 32 | 15 | `0.864` | `222.0 px` | `(539, 269)` → `(561, 329)` |
| Black Hoodie (Pass 4) | `#84` | `1095–1121` | `43.80–44.84 s` | 27 | 15 | `0.865` | `198.0 px` | `(672, 163)` → `(555, 323)` |
| Black Hoodie (Pass 5) | `#89` | `1183–1207` | `47.32–48.28 s` | 25 | 8 | `0.870` | `196.2 px` | `(535, 251)` → `(569, 277)` |

**Audit Summary:** `216 / 1,341` staff frames (`16.1%`) | `0` stationary tracks promoted | `0` simultaneous multi-Staff frames | max `5` frames post-last-hit (`limit 45`) | `29.9 FPS` end-to-end.

### Visual Evidence
- **Presence & Confidence Timeline:** ![Staff Identification Timeline](outputs/timeline_chart.png)
- **Annotated Keyframe Snapshots:**
  - White-shirt detection (`F0384`, `STAFF #22`, `conf 0.60`): ![Keyframe 1](outputs/keyframe_1.png)
  - Black-hoodie detection with passing worker unflagged (`F0862`, `STAFF #59`, `conf 0.86`): ![Keyframe 2](outputs/keyframe_2.png)
  - Black-hoodie detection with adjacent companion unflagged (`F1201`, `STAFF #89`, `conf 0.87`): ![Keyframe 3](outputs/keyframe_3.png)

---

## 4. AI-Assisted Engineering Workflow (How Antigravity Was Used End-to-End)

Rather than treating AI as a one-shot code generator, I used **Google Antigravity** as an interactive, tool-using engineering partner inside a **human-in-the-loop, verify-every-step workflow** covering environment setup, dataset engineering, model training, empirical debugging, and report generation:

1. **Architecture-First Prompting & Offline Environment Setup**
   - I decomposed the FootfallCam brief into a clear technical specification upfront (zero-label stationary crop harvesting, 2-stage person→badge inference, bottom-center footpoint convention, and offline live-demo CLI) and directed Antigravity to audit the local machine (Python 3.12.6, RTX 3060 CUDA), inspect `sample.mp4`/`tag.png`, configure `.venv`, download local weights (`models/yolov8n.pt`, `lap`), and isolate Ultralytics/Matplotlib config paths for 100% offline execution.
2. **Iterative Diagnosis Driven by Visual Inspection (4 Closed-Loop Refinements)**
   - **Pass 1 — Baseline & Hard Negatives:** Antigravity wrote `prepare_data.py`, `train_tag_detector.py`, and `run_detection.py`, generated visual sanity-check grids of synthetic labels, and ran baseline inference—catching the black-hoodie tracks while visual inspection surfaced a companion false positive and a slatted chair-back hit, resolved via hard-negative distractors and a torso spatial prior.
   - **Pass 2 — White-Shirt Recovery:** After reviewing `outputs/sample_annotated.mp4`, I flagged that earlier white-shirt passes (`frames 0–825`) were missed. Antigravity zoomed into the raw chest pixels (`F378–F462`), diagnosed **YOLOv8 stride-8 aliasing** on tiny `~13×6 px` vertically foreshortened tags plus missing white-shirt contrast, and resolved both with 50/50 white-shirt photometric multiply blending, walking-scale crop calibration, and per-crop `--tag-imgsz 384` inference.
   - **Pass 3 — Motion Guards & Loop 2 Recovery:** Reviewing the updated video surfaced a seated top-center worker flagged via ID switching and a fast-walking motion-blurred pass (`F549`). I directed Antigravity to inspect frames `500–700`, raise the displacement floor to `80 px`, and recover Loop 2 (`Track #34`).
   - **Pass 4 — Zero Crossing ID Swaps:** Spotting lingering green boxes when pedestrians walked past staff, I directed Antigravity to inspect Ultralytics' `BoT-SORT` ReID source code (confirming `model: auto` runs 100% offline via `yolov8n.pt`'s native backbone features), deploy `botsort_overhead.yaml`, replace whole-track retroactive promotion with a **causal sliding window (`-15f` grace / `+45f` cooldown)**, and tighten the chest prior (`[0.20, 0.80] × [0.15, 0.52]`) + speed floor (`≥ 1.5 px/f`)—verified visually on crossing frames (`F0549`, `F0925`, `F1198`, `F1208`, `F1220`) with **0 false positives and 0 simultaneous multi-Staff frames**.
3. **Automated Visual Aids & Self-Verified Documentation**
   - Once the pipeline passed visual and numerical audits, I directed Antigravity to extract verified statistics directly from `outputs/results.csv`, generate high-DPI visual aids (`timeline_chart.png` and magnified keyframe insets), author `README.md` and `SOLUTION_REPORT.md`, and compile a print-styled HTML/SVG template into the final 2-page `SOLUTION_REPORT.pdf`—visually reading back the rendered PDF pages to verify zero overflow, crisp figures, and strict 2-page compliance.

---

## 5. Assumptions, Limitations & Future Improvements

- **Coordinate Convention:** Staff `(x, y)` is strictly defined as the bottom-center footpoint `((x1 + x2) / 2, y2)` of the person bounding box in image coordinates, approximating floor contact for retail footfall analytics.
- **Motion & Visibility Assumptions:** Staff walk through the corridor (`≥ 80 px` displacement, `≥ 1.5 px/frame`) and briefly expose the chest badge at least once per contiguous pass; stationary desk workers are intentionally excluded.
- **Overhead Fisheye Lower-Hemisphere Recall (Future Work):** Standard COCO `YOLOv8n` favors upright people and can drop upside-down silhouettes in the far lower hemisphere of a ceiling fisheye camera (`y > 500`). Extending Stage 1 with dual-orientation (`0° + 180°`) fusion or fine-tuning on overhead retail sensor data—and utilizing the 3D sensor's depth map when available—would provide full-frame continuity regardless of walking direction.
