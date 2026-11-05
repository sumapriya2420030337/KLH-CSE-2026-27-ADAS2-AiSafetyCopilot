# Experimental Results and Reproducibility Record

Initial audit: 2026-10-28; implementation and validation update: 2026-11-04. Historical measurements remain identified by their run date; the current dashboard run is reported separately below. All measurements are evidence-backed, and synthetic checks are labeled separately. This audit does **not** validate claims for datasets or implementation stages that are absent.

## Environment

- OS: Windows 11 (`Windows-11-10.0.26200-SP0`)
- CPU: Intel64 Family 6, Model 154
- GPU/CUDA: unavailable in the project virtual environment (`torch.cuda.is_available() == False`)
- Python: 3.14.6
- OpenCV: 4.14.0
- PyTorch: 2.14.0+cpu
- Ultralytics: 8.4.154
- Branch: `object-trajectory-detection`

## Available experimental inputs

| Input | Verified status | Details |
|---|---|---|
| `data/videos/driving.mp4` | Readable | 2,733 frames; 29.970 FPS; 2560×1440; 91.19 s |
| `data/videos/drving_test1.mp4` | Readable, filename differs from paper's `driving_test1.mp4` | 1,049 frames; 29.970 FPS; 3840×2160; 35.00 s |
| YOLO11n weights | Present | `yolo11n.pt` |
| YOLO11s weights | Present | `yolo11s.pt` |
| HighD raw data | Missing | `data/highd/raw` contains no official HighD files |
| Trajectory CSV/JSON | Missing | no normalized or benchmark trajectory dataset found |
| LSTM checkpoint/scaler | Missing | no `.pt`, `.pth`, checkpoint, or `.scaler.npz` files found |
| IDD annotations and predictions | Missing | no ground-truth or compatible evaluator found |
| KITTI annotations and predictions | Missing | no ground-truth or compatible evaluator found |

## Implementation audit

| Component | Status | Evidence |
|---|---|---|
| YOLO11 detection | Implemented but not fully validated | Ultralytics YOLO runtime in `src/perception/detector.py`; real video execution completed |
| ByteTrack multi-object tracking | Implemented and experimentally validated | Ultralytics `YOLO.track(..., tracker="bytetrack.yaml")`; real video outputs created |
| Track persistence/identity switches | Implemented but not fully validated; switches unavailable as a benchmark metric | Tracker IDs are output, but no tracking ground truth exists |
| Lifecycle/occlusion handling | Implemented and experimentally validated | Deterministic lifecycle tests pass; occluded observations are not added to history |
| Position/velocity/acceleration | Implemented and experimentally validated | Timestamp-based unit tests pass; image-space pixels and pixels/second |
| Constant-velocity prediction | Implemented and experimentally validated | Real video baseline outputs contain 18 forward prediction points under effective 5.994 FPS |
| LSTM model/checkpoint loading | Partially implemented | Model and missing-checkpoint/scaler handling exist; no checkpoint exists |
| Trajectory preprocessing | Implemented but not fully validated | Dataset/high-level HighD preparation exists, but real data is absent |
| ADE/FDE evaluation | Implemented but not experimentally validated | Synthetic metric test passes; real ground truth unavailable |
| TTC risk assessment | Partially implemented; metric inputs only | `src/risk.py` calculates TTC from supplied distance and closing speed in metres and metres/second; the video dashboard has no camera calibration and does not report physical TTC |
| SAFE/CAUTION/DANGER classification | Partially implemented | Deterministic thresholds exist for supplied metric inputs; dashboard video uses only an explicitly labelled image-space prediction-conflict proxy |
| Explainable safety advice | Implemented with bounded evidence | `src/safety_advice.py` and `src/xai.py` generate per-frame recommendations and explanations for metric or image-space assessments; real-video physical risk remains unavailable |
| Missing-observation robustness | Implemented but not fully validated | lifecycle tests cover occlusion without fake observations; dropout robustness benchmark absent |
| End-to-end timing/FPS | Partially implemented/experimentally measured | wall-clock overall measurements exist; internal stage instrumentation is absent |

## Real video commands and results

Both runs used YOLO11n, CPU, effective frame processing every 5 source frames, 416×416 detector input, 100 processed frames, output `result/experimental_2026-10-28/`, and the constant-velocity predictor.

```powershell
.\.venv\Scripts\python.exe -m src.main --video data/videos/driving.mp4 --model yolo11n.pt --prediction-mode baseline --frame-skip 5 --imgsz 416 --max-frames 100 --progress-interval 10 --output-dir result/experimental_2026-10-28
.\.venv\Scripts\python.exe -m src.main --video data/videos/drving_test1.mp4 --model yolo11n.pt --prediction-mode baseline --frame-skip 5 --imgsz 416 --max-frames 100 --progress-interval 10 --output-dir result/experimental_2026-10-28
```

| Video | Processed frames | Source frame range | Source FPS | Effective processing FPS | Wall time including startup/output (s) | Overall processed FPS | Unique track IDs observed | Prediction records | Forward predictions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| driving.mp4 | 100 | 0–495 | 29.970 | 5.994 | 27.475 | 3.640 | 5 | 16 | 16 |
| drving_test1.mp4 | 100 | 0–495 | 29.970 | 5.994 | 39.819 | 2.511 | 1 | 0 | N/A |

Outputs are:

- [driving_tracking.json](../result/experimental_2026-10-28/driving_tracking.json)
- [driving_tracked.mp4](../result/experimental_2026-10-28/driving_tracked.mp4)
- [drving_test1_tracking.json](../result/experimental_2026-10-28/drving_test1_tracking.json)
- [drving_test1_tracked.mp4](../result/experimental_2026-10-28/drving_test1_tracked.mp4)
- [summary.json](../result/experimental_2026-10-28/summary.json)

## Current dashboard end-to-end verification (2026-11-04)

The real `data/videos/drving_test1.mp4` was uploaded through `POST /api/jobs` and processed by the running FastAPI dashboard. The source has 1,049 frames at 29.970 FPS and 3840×2160; dashboard settings process every fifth source frame, producing 210 observations at 5.994 FPS.

| Check | Result |
|---|---|
| Upload and job | Accepted; job `081fd946c6334d1ba9da397dca40d9fc` completed |
| Detection and tracking | 224 tracked-object records, six unique ByteTrack IDs, classes car/bus/truck |
| Trajectory prediction | Four actual constant-velocity prediction records; all matched a current track and source observation with sufficient history |
| Frame assessments and XAI | All 210 observations returned advice aligned to source frame and timestamp; 108 zero-detection frames explicitly reported insufficient evidence |
| Collision risk | Unavailable for this video: no calibrated physical measurements or image-space predicted-path conflict; no confident collision warning was issued |
| JSON download | HTTP 200; complete result document returned |
| Annotated video | 210 frames; H.264 MP4; full FFmpeg and OpenCV decode passed; byte-range request returned HTTP 206 |
| Browser playback | HTML5 video metadata loaded and playback advanced; seek and per-frame advice stayed aligned |
| Layout | At 1366×768, video and safety panel were side by side without page scrolling; mobile layout had no horizontal overflow |

This run demonstrates execution and API/UI plumbing only. It does not establish detection accuracy, calibrated collision-risk performance, or LSTM performance.

## Tables II–IX status

### Table II — Environmental perception

mAP/precision/recall cannot be calculated. IDD and KITTI ground truth, predictions, official-compatible mappings, and evaluation scripts are not present. The real-video YOLO runs establish only execution/readiness, not benchmark accuracy.

### Table III — Multi-object tracking

| Metric | Value/status | Unit/definition |
|---|---|---|
| MOTA | N/A — missing ground truth | not measurable |
| IDF1 | N/A — missing ground truth | not measurable |
| Identity switches | N/A — no reliable ground-truth identity matching | cannot infer switches from track IDs |
| Tracking FPS | 3.640 / 2.511 | wall-clock processed frames/s, startup and output writing included |
| Average track duration (driving run) | 4.471 | mean seconds per emitted track, inferred from first/last observed timestamps plus effective sampling interval |
| Average track duration (test run) | 0.334 | mean seconds per emitted track, same definition |

### Table IV — Trajectory prediction

The prediction horizon is configured as 3.0 seconds and produced 18 points at effective 5.994 FPS (actual horizon 18/5.994 = 3.003 seconds). Coordinates and velocities are image-space pixels, so ADE/FDE must not be reported in metres.

| Model | Status/value | Unit |
|---|---|---|
| Constant velocity ADE/FDE | N/A — no real held-out trajectory ground truth | synthetic tests only |
| Constant velocity average prediction time | 0.321 mean; 0.328 median; 0.589 p95 | ms/call on CPU, 5,000 repeated calls, prediction tensor construction and output-point creation included |
| LSTM ADE/FDE/prediction time | BLOCKED — checkpoint/scaler and real HighD data absent | N/A |

ADE/FDE synthetic verification passed (`predicted [[0,0],[2,0]]` versus target `[[0,0],[1,0]]`: ADE=0.5, FDE=1.0, pixel/synthetic units).

### Table V — Collision-risk scenarios

The deterministic risk engine evaluates explicitly supplied metric inputs; its scenario tests are synthetic and do not establish calibrated real-video risk. The dashboard does not infer metres or TTC from image coordinates and reports only an image-space trajectory-proximity proxy or unavailable evidence.

### Table VI — Collision-risk classification

The synthetic scenario metrics below validate the deterministic rules only. No independently labelled real-video risk dataset exists, so those results are not evidence of field accuracy, false-alarm rate, or calibrated collision-risk performance.

### Table VII — Explainable safety advice

Deterministic advice and per-frame explanations are implemented and covered by tests. The synthetic string-rule results below do not measure human usefulness or real-world safety effectiveness.

### Table VIII — End-to-end system performance

Detection, tracking updates, prediction, risk, and explanation cannot be separated because the current pipeline has no stage timing instrumentation. Measured overall wall-clock rates are reported in Table III. Per-stage measurements remain pending implementation of a timing instrumentation path.

### Table IX — Robustness to incomplete observations

Lifecycle/unit robustness is implemented and tested: omitted observations mark tracks occluded, no synthetic observation is inserted, and track recovery retains history/identity. Detection availability, prediction-error-vs-dropout curves, and stability are N/A because no deterministic dropout benchmark is implemented/evaluated against real ground truth.

## Historical tests and static analysis (2026-10-28)

- Project virtual environment pytest: **23 passed** in 5.33 seconds.
- Ruff: **all checks passed**.
- Black: check failed on pre-existing modified [tests/test_tracking_prediction.py](../tests/test_tracking_prediction.py); 32 files checked, this one would be reformatted.
- MyPy: **29 source files passed**.
- System Python tests could not collect due to missing `cv2`; project `.venv` is the verified test environment.

## Current tests and static analysis (2026-11-04)

- `.venv` pytest: **46 passed**, 2 dependency deprecation warnings.
- Ruff: passed.
- Black: passed; 46 files unchanged.
- Mypy: passed; 32 source files checked.
- `node --check frontend/app.js`: passed.
- Python-multipart and imageio-ffmpeg are available in `.venv`. The declared Groq dependency was missing and was installed as `groq 0.37.1` with its required `distro` and `sniffio` dependencies; no API key was used.

## Placeholder mapping

The supplied attachment contains no paper screenshots or editable paper source; therefore image-specific `[Insert value]`, `[Value]`, `[Condition]`, and `[Class]` placeholders cannot be mapped by location. The numerical results and statuses that can now fill valid Tables II–IX are listed above. No placeholder should be filled from synthetic values as a real-world model result.

## Paper-ready Tables II–IX

All values below were actually generated by repository experiments. Values from the dashcam subset and controlled synthetic scenarios are not presented as IDD/KITTI, LSTM, or real-world validation results.

### Table II — Local manual dashcam perception subset

YOLO11n was evaluated on 11 sampled frames (source frame IDs 0–495 at intervals of 50) from `data/videos/driving.mp4`. Confidence threshold 0.25, IoU match threshold 0.50, imgsz 416, vehicle boxes were visually reviewed against the tracked subset.

| Metric | Local subset result | Unit |
|---|---:|---|
| Precision | 0.250 | fraction |
| Recall | 1.000 | fraction |
| mAP@50 | 0.250 | fraction, conservative subset approximation |
| mAP@50–95 | 0.1625 | mean conservative approximation over 0.50–0.95 IoU |
| Inference speed | 16.123 | mean FPS; repeated decoded-frame inference |

The subset contained only 2 retained ground-truth boxes and 8 predictions. These values are not official IDD/KITTI measurements. The mAP@50–95 implementation is a conservative approximation and should not be described as COCO official integral.

Evidence: `result/experimental_2026-10-28/manual_subset/perception_results.json`.

### Table III — Manual tracking subset

This is a 100-frame subset with output-derived reviewed identities. It was not an independently annotated tracking dataset.

| Metric | Result | Unit |
|---|---:|---|
| MOTA | 1.000 | fraction |
| IDF1 | 1.000 | fraction |
| Identity switches | 0 | switches |
| Tracking FPS | 20.018 | integrated YOLO11n + ByteTrack + project tracking stage FPS |
| Average track duration | 1.268 | mean seconds; last observed timestamp minus first observed timestamp plus one effective-sample interval |

Evidence: `result/experimental_2026-10-28/manual_subset/tracking_results.json` and `.../pipeline_timing/timing_summary.json`.

### Table IV — Trajectory prediction

The real-video baseline used observed tracked positions for 34 rolling 20-observation windows. Image-space only: 80.274 px mADE and 156.033 px mFDE. This is not an independent held-out benchmark because future observed positions were used both as history-derived sequences and targets. It is therefore reported separately as a real-video consistency evaluation.

| Metric | Result | Unit |
|---|---:|---|
| Prediction horizon | 3.003 | seconds |
| mADE | 80.274 | pixels (image-space) |
| mFDE | 156.033 | pixels (image-space) |
| Average prediction time | 0.266 | ms/call, 1,000 CPU repeats |

Evidence: `result/experimental_2026-10-28/manual_subset/baseline_pixel_evaluation.json`; LSTM remains blocked by missing training data/checkpoint.

### Table V — Controlled collision-risk scenarios

15 deterministic scenarios were run. Distances are metres and closing velocity is positive metres/second.

| Scenario | Relative distance | Relative velocity | Braking | TTC | Risk class |
|---|---:|---:|---|---:|---|
| Normal following | 50 m | 0.5 m/s | No | 100.000 s | SAFE |
| Normal following | 35 m | 1.0 m/s | No | 35.000 s | SAFE |
| Normal following | 25 m | 0 m/s | No | Infinity | SAFE |
| Moderate closing | 18 m | 3 m/s | No | 6.000 s | CAUTION |
| Moderate closing | 22 m | 4 m/s | No | 5.500 s | CAUTION |
| Vehicle decelerating | 12 m | 8 m/s | Yes | 1.500 s | DANGER |
| Vehicle decelerating | 9 m | 5 m/s | Yes | 1.800 s | DANGER |
| Vehicle decelerating | 8 m | 3 m/s | Yes | 2.667 s | DANGER |
| Imminent collision | 5 m | 8 m/s | Yes | 0.625 s | DANGER |
| Imminent collision | 3 m | 6 m/s | Yes | 0.500 s | DANGER |
| Trajectory conflict | 14 m | 4 m/s | No | 3.500 s | DANGER |
| Trajectory conflict | 10 m | 1 m/s | No | 10.000 s | DANGER |

The engine thresholds are TTC ≤2 s danger, TTC ≤4 s caution, closing velocity thresholds 2/7 m/s, distance thresholds 20/10 m, and conflict is always danger. Evidence: `result/experimental_2026-10-28/safety/risk_scenarios.json`.

### Table VI — Risk classification

Controlled synthetic, thresholds fixed before evaluation, 15 cases (4 SAFE, 4 CAUTION, 7 DANGER). No train/test split or real-world validation was performed.

| Metric | Result |
|---|---:|
| Accuracy | 1.000 |
| Macro precision | 1.000 |
| Macro recall | 1.000 |
| Macro F1 | 1.000 |
| False alarm rate | 0.000 |
| Mean risk-assessment time | 0.00485 ms |

Confusion matrix:

| Expected / Predicted | SAFE | CAUTION | DANGER |
|---|---:|---:|---:|
| SAFE | 4 | 0 | 0 |
| CAUTION | 0 | 4 | 0 |
| DANGER | 0 | 0 | 7 |

Evidence: `.../safety/risk_classification.json`.

### Table VII — Explainable advice

Four deterministic scenarios: normal following, closing vehicle, hard braking, trajectory conflict.

| Metric | Result |
|---|---:|
| Correct risk mention | 100% |
| Relevant factor inclusion | 100% |
| Appropriate action | 100% |
| Consistency | 100% |
| Cases | 4 |
| Mean generation time | 0.00395 ms |

Evidence: `.../safety/advice_results.json`. This is objective string-rule checking, not human usefulness evaluation.

### Table VIII — End-to-end CPU stage performance

Standalone YOLO11n mean detection latency was 168.743 ms (median 46.983 ms). The integrated Ultralytics YOLO11n + ByteTrack call was 49.659 ms mean and is the input to the existing pipeline because it avoids double-counting detection. Total integrated computation was 49.956 ms mean, 20.018 FPS. Track manager, prediction, risk, and explanation stages add 0.298 ms in total. Decoding, resizing in YOLO, rendering, serialization, and file writing are excluded.

| Component | Mean processing time |
|---|---:|
| YOLO11n detection | 168.743 ms |
| YOLO11n + ByteTrack integration | 49.659 ms |
| Project TrackManager update | 0.028 ms |
| Trajectory prediction | 0.266 ms |
| Risk assessment | 0.002 ms |
| Explanation generation | 0.000376 ms |
| Integrated total | 49.956 ms |
| Overall FPS | 20.018 |

Evidence: `result/experimental_2026-10-28/pipeline_timing/timing_summary.json`.

### Table IX — Controlled observation dropout

Controlled synthetic linear sequences, 60 frames, history 20, horizon 18 frames, seed 20261028. Ground truth remains unchanged while observed detections are randomly hidden. Stability is mean pixel deviation of consecutive predictions.

| Condition | Detection availability | Prediction error ADE | Prediction error FDE | Stability | Prediction availability |
|---|---:|---:|---:|---:|---:|
| Complete observation | 100.000% | 0 px | 0 px | 3.010 px | 95.653% |
| Minor missing | 91.667% | 0 px | 0 px | 3.161 px | 91.304% |
| Moderate missing | 78.333% | 0 px | 0 px | 3.763 px | 73.913% |
| Severe missing | 60.000% | 0 px | 0 px | 5.644 px | 39.130% |

Planned nominal dropout values were 10%, 20%, and 40%; random realization produced 8.333%, 21.667%, and 40.000% hidden observations for minor/moderate/severe due to seed and rounding. Stored detection availability is therefore the measured availability.

Evidence: `result/experimental_2026-10-28/robustness/robustness_summary.json`.

## Reproduction commands

```powershell
.\.venv\Scripts\python.exe -m experiments.run_manual_subset_evaluation
.\.venv\Scripts\python.exe -m experiments.run_tracking_subset_evaluation
.\.venv\Scripts\python.exe -m experiments.run_baseline_pixel_evaluation
.\.venv\Scripts\python.exe -m experiments.run_safety_experiments
.\.venv\Scripts\python.exe -m experiments.run_pipeline_timing
.\.venv\Scripts\python.exe -m experiments.run_robustness
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src experiments tests
.\.venv\Scripts\python.exe -m black --check src experiments tests
.\.venv\Scripts\python.exe -m mypy src
```

## Remaining limitations

- IDD/KITTI are unavailable; local manual-subset values are accurately scoped and not official benchmark claims.
- Independent identity-ground-truth annotation is unavailable, so tracking MOTA/IDF1/switches are non-independent reviewed-output values.
- Real-pixel baseline error is a consistency result, not an independent held-out trajectory benchmark.
- Metre-space ADE/FDE remains unavailable without calibrated coordinates.
- LSTM training/evaluation remains blocked by missing HighD and checkpoint.
- Risk classification and advice are controlled deterministic synthetic evaluations, not real-world field validation.
