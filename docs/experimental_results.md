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
| IDD | Unavailable locally; not evaluated | the [official IDD portal](https://idd.insaan.iiit.ac.in/) requires authorized access; images, matching annotations, split manifest, and official class mapping are needed |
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
| SAFE/CAUTION/DANGER classification | Partially implemented | Dashboard now evaluates active/recently occluded road-user tracks against an explicitly labelled camera-centered image-space corridor proxy; calibrated physical risk remains unavailable |
| Explainable safety advice | Implemented with bounded evidence | `src/safety_advice.py` and `src/xai.py` generate per-frame recommendations and explanations for metric or image-space assessments; real-video physical risk remains unavailable |
| Missing-observation robustness | Synthetic evaluation added | deterministic physics-based scenarios measure pixels, missing-frame handling, and history preservation; no real-world dropout ground truth |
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

## Visual corridor risk and browser verification (2026-11-05)

The existing full-length `data/videos/drving_test1.mp4` was uploaded through the updated FastAPI job API using YOLO11n/ByteTrack and the constant-velocity baseline. The updated run completed 210 sampled observations (source frames 0–1045, 29.970 FPS source, 5.994 FPS processed), produced 224 tracked-object records, six track IDs, and four actual prediction records. Per-frame advice frame IDs and timestamps matched their source observations; all prediction track IDs and observation frame IDs matched the same output observation.

| Evidence | Result |
|---|---|
| Current visual assessments | 45 of 210 frames had usable current/recent road-user evidence: 41 CAUTION, 3 DANGER, 1 SAFE. Other frames explicitly lacked current/recent corridor evidence. |
| Prominent truck scene | Eight CAUTION observations at source frames 725, 735, 845, 850, 855, 860, 865, and 870. The last three retained a recent occluded track, capped at CAUTION. |
| Direction and physical risk | Oncoming direction, calibrated distance, relative speed, collision probability, and TTC were not established. The explanation identifies this uncertainty; no physical unit was fabricated. |
| Video delivery | Annotated output was H.264 MP4, 3840×2160 at 5.994 FPS. OpenCV decoded the first frame; an HTTP byte-range request returned 206 Partial Content. |
| Browser dashboard | A five-second crop from the same real dashcam segment was uploaded in the integrated browser. The truck warning displayed from detection confidence and image-space box/corridor evidence despite zero predictions at the first frame. At a later frame, a recently occluded truck retained CAUTION with age/missed-frame disclosure. |
| Timeline synchronization | Seeking the explorer updated video time; seeking the video updated the slider and selected source frame/timestamp. Playback advanced and the selected-observation summary followed. |

These are execution checks and controlled image-space proxy observations, not collision-risk benchmark metrics or evidence of lane detection. The camera-centered trapezoid can diverge from curved/off-center lanes; a SAFE result only means that this proxy did not observe corridor overlap in that frame. No physical TTC, oncoming-direction classifier, lane-marking model, drivable-area model, or trained LSTM checkpoint is available.

The latest repository test suite passed **56 tests**; Ruff, Black, MyPy (`src`), and JavaScript syntax validation also passed. No local-subset precision, recall, AP, MOTA, IDF1, real-world risk accuracy, or false-alarm benchmark is claimed because independent ground-truth annotations are unavailable. Synthetic ADE/FDE values are reported separately in pixel units.

## Tables II–IX status

### Table II — Environmental perception

mAP/precision/recall cannot be calculated on the local subset because its two retained boxes are output-derived. IDD files and matching annotations are not present, so IDD has not been evaluated. The real-video YOLO runs establish inference execution only, not benchmark accuracy.

### Table III — Multi-object tracking

| Metric | Value/status | Unit/definition |
|---|---|---|
| MOTA | N/A — missing ground truth | not measurable |
| IDF1 | N/A — missing ground truth | not measurable |
| Identity switches | N/A — no reliable ground-truth identity matching | cannot infer switches from track IDs |
| Tracker output | 13 active objects, 2 active cars, 2 car IDs on 11 selected frames | descriptive output counts only; no accuracy inference |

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

Detection, tracking updates, prediction, risk, and explanation cannot be separated in the integrated pipeline. Measured overall wall-clock rates are reported in the real-video command/results section; per-stage timing is not claimed here.

### Table IX — Robustness to incomplete observations

Lifecycle/unit robustness is implemented and tested: omitted observations mark tracks occluded, no synthetic observation is inserted, and track recovery retains history/identity. The generated sensor-dropout and temporary-occlusion cases are reported in `synthetic/evaluation.json`; they are controlled synthetic paths, not real ground truth or real-world robustness claims.

## Historical tests and static analysis (2026-10-28)

- Project virtual environment pytest: **23 passed** in 5.33 seconds.
- Ruff: **all checks passed**.
- Black: check failed on pre-existing modified [tests/test_tracking_prediction.py](../tests/test_tracking_prediction.py); 32 files checked, this one would be reformatted.
- MyPy: **29 source files passed**.
- System Python tests could not collect due to missing `cv2`; project `.venv` is the verified test environment.

## Latest tests and static analysis

- `.venv` pytest after dataset-evaluation updates: **56 passed**, 2 dependency deprecation warnings.
- Ruff: passed.
- Black: passed; 49 files unchanged.
- Mypy: passed; 32 source files checked.
- `node --check frontend/app.js`: passed.
- Python-multipart and imageio-ffmpeg are available in `.venv`. The declared Groq dependency was missing and was installed as `groq 0.37.1` with its required `distro` and `sniffio` dependencies; no API key was used.

## Placeholder mapping

The supplied attachment contains no paper screenshots or editable paper source; therefore image-specific `[Insert value]`, `[Value]`, `[Condition]`, and `[Class]` placeholders cannot be mapped by location. The numerical results and statuses that can now fill valid Tables II–IX are listed above. No placeholder should be filled from synthetic values as a real-world model result.

## Paper-ready Tables II–IX

All values below were actually generated by repository experiments. Values from the dashcam subset and controlled synthetic scenarios are not presented as IDD, LSTM, or real-world validation results.

### Table II — Local dashcam perception subset

YOLO11n pretrained inference was run on the fixed 11 source frames `[0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 495]` from `data/videos/driving.mp4`. The subset retains two car boxes. Inspection showed both boxes and tracker IDs exactly match `driving_tracking.json`, the output being evaluated; the annotations are therefore not independent labels. Empty annotation entries are not treated as verified negative frames.

| Metric | Result | Unit |
|---|---|---|
| Sample count | 11 | sampled video frames |
| Retained target annotations | 2 | boxes; output-derived, not independent ground truth |
| Detection precision / recall / AP | Not reported | independent, complete ground truth is unavailable |
| Inference latency / class counts | 32.774 ms mean after the first call; 34.013 ms median | CPU inference only; first call 2,187.943 ms; class counts are model outputs, not accuracy |

This supersedes and withdraws the earlier precision, recall, and approximate mAP claims in the previous result JSON. The runner does not modify the source annotation file. Evidence: `result/experimental_2026-10-28/manual_subset/perception_results.json`.

### Table III — Local dashcam tracking subset

Tracker output is summarized only on the same 11 source frames. It is not compared against itself as ground truth.

| Metric | Result |
|---|---|
| Independent identity / localization labels | Unavailable |
| MOTA, IDF1, identity switches | Not reported |
| Tracker-output counts | Recorded in the result JSON; not accuracy metrics |

This supersedes and withdraws the prior output-derived MOTA, IDF1, and identity-switch claims. Evidence: `result/experimental_2026-10-28/manual_subset/tracking_results.json`.

### Table IV — Trajectory prediction

The real-video trajectory output is not scored as a benchmark: the repository has no independent ground-truth trajectories for the dashcam subset. The current constant-velocity evaluator and LSTM can be evaluated against generated ground truth in the synthetic tests below. LSTM video inference remains blocked by the missing trained checkpoint/scaler.

### Table IV-A — Physics-based synthetic trajectory scenarios

`experiments/run_synthetic_scenarios.py` generates 90-frame, 6 FPS image-space paths and evaluates a constant-velocity baseline with a five-observation history and a 3-second horizon. Cases include steady motion, sudden braking, sensor dropouts, temporary occlusion, and a lateral cut-in. ADE/FDE are calculated against generated future positions and reported only in pixels. The synthetic track ID is supplied consistently to the lifecycle manager; this does not evaluate ByteTrack ID assignment or re-identification.

| Scenario | mADE | mFDE | Unit |
|---|---:|---:|---|
| Constant velocity | 0.000 | 0.000 | px |
| Sudden braking | 9.314 | 25.147 | px |
| Sensor dropout | 0.000 | 0.000 | px |
| Temporary occlusion | 0.000 | 0.000 | px |
| Lateral cut-in | 44.281 | 110.294 | px |

Each condition uses 90 frames at 6 FPS and a 3-second horizon. Detection availability is 88.889% for sensor dropout and 96.667% for temporary occlusion; the result JSON records exact missing frame indices. Constant-velocity motion yields zero error for matching constant-velocity paths; dropout errors remain zero because the simulated paths remain linear and prediction is scored only when the track is active. The measurements do not show robustness to arbitrary real sensor failures.

These are repeatable synthetic measurements, not real-road accuracy claims. Evidence: `result/experimental_2026-10-28/synthetic/evaluation.json`.

### Table V — Controlled synthetic collision-risk scenarios

Six synthetic scenarios use simple relative-motion/deceleration inputs. The distances and speeds below are generated states in metres and metres/second; they are not measurements from dashcam footage.

| Scenario | Relative distance | Relative velocity | Braking | TTC | Risk class |
|---|---:|---:|---|---:|---|
| Safe following | 50 m | 0.5 m/s | No | 100.000 s | SAFE |
| Moderate approach | 18 m | 3 m/s | No | 6.000 s | CAUTION |
| Vehicle cut-in | 16 m | 4 m/s | No | 4.000 s | DANGER |
| Sudden braking | 7 m | 10 m/s | Yes | 0.700 s | DANGER |
| Hard braking | 7 m | 5 m/s | Yes | 1.400 s | DANGER |
| Pedestrian crossing | 8 m | 2 m/s | No | 4.000 s | DANGER |

All cases are synthetic; the reported metre and metre/second values are generated from simple relative-motion/deceleration scenarios, not measured dashcam distances. The engine thresholds are TTC ≤2 s danger, TTC ≤4 s caution, closing velocity thresholds 2/7 m/s, distance thresholds 20/10 m, and conflict is always danger. This is rule-consistency evidence, not real-world risk accuracy. Evidence: `result/experimental_2026-10-28/synthetic/evaluation.json`.

### Table VI — Risk classification

Controlled synthetic, six predeclared cases (1 SAFE, 1 CAUTION, 4 DANGER). The labels exercise the same deterministic rules being checked; the result is scenario consistency, not empirical classifier performance. No train/test split or real-world validation was performed.

| Expected / predicted | SAFE | CAUTION | DANGER |
|---|---:|---:|---:|
| SAFE | 1 | 0 | 0 |
| CAUTION | 0 | 1 | 0 |
| DANGER | 0 | 0 | 4 |

Scenario consistency: 6/6. Evidence: `result/experimental_2026-10-28/synthetic/evaluation.json`.

### Table VII — Explainable advice

Synthetic explainable-alert checks cover predicted path conflict, a recently occluded truck, and complete sensor dropout.

| Case | Output | Evidence / limitation |
|---|---|---|
| Predicted path conflict | DANGER | Tracks 10 and 20; predicted centres approach within 5 px at future relative time 2 s |
| Temporary occlusion | CAUTION | Track 30; 2 missed frames; last evidence is 0.2 s old |
| Sensor dropout | INSUFFICIENT EVIDENCE | No confident collision warning is fabricated when there are no observations |

These are deterministic synthetic outputs, not human usefulness or real-world safety evaluations. Evidence: `result/experimental_2026-10-28/synthetic/evaluation.json`.

### Table VIII — End-to-end CPU stage performance

The reproducible real-video runs processed 100 frames each. Wall-clock measurements include startup and output work, so they are not per-stage inference benchmarks. The local 11-frame subset inference-only measurement is listed in Table II and reports the first-call warm-up separately.

| Video | Processed frames | Wall time | Overall processed rate |
|---|---:|---:|---:|
| `driving.mp4` | 100 | 27.475 s | 3.640 FPS |
| `drving_test1.mp4` | 100 | 39.819 s | 2.511 FPS |

Evidence: real-video results above; run the documented reproduction commands for a fresh measurement.

### Table IX — Synthetic observation dropout and occlusion

| Condition | Missing frames | Detection availability | mADE / mFDE | Track handling |
|---|---|---:|---:|---|
| Sensor dropout | 10 of 90 | 88.889% | 0 / 0 px | Same supplied ID retained; no history is added during misses |
| Temporary occlusion | 3 of 90 | 96.667% | 0 / 0 px | Same supplied ID retained; history unchanged during occlusion |

Both paths remain linear, so zero error is expected for the constant-velocity predictor when observations resume; this does not demonstrate general sensor-dropout tolerance. The separate visual dropout case returns insufficient evidence instead of a confident collision alert. Evidence: `result/experimental_2026-10-28/synthetic/evaluation.json`.

## Reproduction commands

```powershell
.\.venv\Scripts\python.exe -m experiments.run_manual_subset_evaluation
.\.venv\Scripts\python.exe -m experiments.run_tracking_subset_evaluation
.\.venv\Scripts\python.exe -m experiments.run_synthetic_scenarios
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

- IDD is unavailable and has not been evaluated. The official portal requires authorized access to the matching images, annotations, split manifest, and class mapping. No other dataset is substituted for IDD.
- Independent identity-ground-truth annotation is unavailable, so tracking MOTA/IDF1/switches are not reported.
- Real-pixel baseline error is a consistency result, not an independent held-out trajectory benchmark.
- Metre-space ADE/FDE remains unavailable without calibrated coordinates.
- LSTM training/evaluation remains blocked by missing HighD and checkpoint.
- Risk classification and advice are controlled deterministic synthetic evaluations, not real-world field validation.
