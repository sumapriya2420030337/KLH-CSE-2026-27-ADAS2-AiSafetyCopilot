# AI Safety Copilot for Autonomous Driving

A Computer Vision and Deep Learning-Based Predictive Driver Assistance System Using CARLA Simulation.

---

## 📌 Project Overview
The **AI Safety Copilot** continuously monitors driving environments within the CARLA Autonomous Driving Simulator[cite: 1]. Moving beyond traditional reactive ADAS, this system leverages Computer Vision and Deep Learning to predict hazards, assess dynamic collision risks, and provide proactive, explainable safety recommendations[cite: 1].

---

## 🎯 Key Objectives
* **Object & Environment Perception:** Build a real-time computer vision pipeline to detect vehicles, pedestrians, lane boundaries, traffic signs, and traffic lights[cite: 1].
* **Tracking & Trajectory Prediction:** Implement multi-object tracking and movement forecasting for surrounding road users[cite: 1].
* **Dynamic Risk Assessment:** Analyze traffic scenarios to project collision risks and trigger timely safety alerts[cite: 1].
* **Explainable AI (XAI):** Integrate an XAI decision module delivering transparent, human-understandable reasoning for every decision[cite: 1].

---

## 📄 Abstract
This project evaluates deep learning perception and prediction algorithms by combining high-fidelity simulated sensor outputs from the CARLA Simulator with standard real-world autonomous driving benchmark datasets[cite: 1]. Unlike conventional driver-assistance systems that act only after detecting immediate hazards[cite: 1], the proposed architecture integrates multi-object tracking, trajectory prediction, dynamic risk assessment, and Explainable AI (XAI)[cite: 1]. By leveraging simulation-based environments, the framework provides a robust, hardware-free testbed for developing proactive autonomous driving safety mechanisms[cite: 1].

---

## 📊 Datasets

* **Dataset Overview:**
  * **CULane Dataset:** A large-scale benchmark for urban lane detection containing complex traffic scenarios, severe illumination shifts, and diverse lane structures.
  * **BDD100K Dataset:** A diverse, multi-task driving dataset featuring 100,000 video clips captured across varied weather conditions, times of day, and urban environments. Used for object detection, lane marking detection, and drivable area analysis[cite: 1].
  * **CARLA Telemetry:** Simulated multi-modal sensor streams (RGB cameras, Depth maps, LiDAR, IMU/GNSS)[cite: 1].

* **Downloadable Links:**
  * [Download CULane Dataset (Kaggle Repository)](https://www.kaggle.com/datasets/manideep1108/culane)
  * [Download BDD100K Dataset (Berkeley DeepDrive Official)](https://bdd-data.berkeley.edu/)

---

## 🔬 Research & References

* **Risk Assessment in Autonomous Driving: A Comprehensive Survey of Risk Sources, Methodologies, and System Architectures — [Springer Article Link](https://link.springer.com/article/10.1007/s43684-025-00112-1)
* **Promoting CAV Deployment by Enhancing the Perception Phase of Autonomous Driving Using Explainable AI — [Purdue e-Pubs Download Link](https://docs.lib.purdue.edu/cgi/viewcontent.cgi?article=1041&context=ccat)
* **

---

## 👥 Team Members

| Name | Roll No |
| :--- | :--- |
| **RAYAPUREDDI RISHI SRICHARAN** | 2420030638 |
| **CHITTARI SUMA PRIYA VARMA**   | 2420030337 |
| **TEJASWI KANNEKANTI**          | 2420030517 |

## Person 1 + Person 2 Prototype

The working backend path is:

`video -> YOLO detections -> Pydantic Detection -> Ultralytics ByteTrack -> lifecycle/occlusion state -> image-space motion -> trajectory prediction -> JSON/video output`

Tracking uses the maintained ByteTrack implementation bundled with `ultralytics==8.4.154`, invoked through `YOLO.track(..., tracker="bytetrack.yaml", persist=True)`. The project requires `lap>=0.5.12` for its association solver. The root [bytetrack.yaml](bytetrack.yaml) configures high-confidence association, low-confidence recovery, new-track activation, matching, and the lost-track buffer. `TrackManager` adds the project lifecycle, velocity, history, and Pydantic contract around those genuine tracker IDs.

Run the pipeline with the existing `.venv`:

```powershell
.\.venv\Scripts\python.exe -m src.main --video data/videos/example.mp4 --model yolo11s.pt --prediction-mode baseline
```

For CPU-friendly development, process every fifth source frame, use a smaller YOLO input, cap the run at 100 processed frames, and log progress every 10 processed frames:

```powershell
python -m src.main --video data/videos/driving.mp4 --model yolo11n.pt --prediction-mode baseline --frame-skip 5 --imgsz 416 --max-frames 100 --progress-interval 10
```

`frame_skip`, `imgsz`, `max_frames`, and `progress_interval` can also be set under `video` in `config.yaml`. Defaults are full frame-rate processing (`frame_skip: 1`), `imgsz: 416`, no frame limit, and progress every 10 processed frames. Source frame IDs and timestamps are retained when frames are skipped, and velocity remains based on elapsed source-video time. Use `frame_skip: 1` and omit `max_frames` for final full-frame-rate runs; increase `imgsz` when higher detector detail is needed.

`baseline` is a constant-velocity development predictor and is not a trained LSTM. Use `--prediction-mode lstm` after configuring a trained checkpoint in `config.yaml`. The prediction horizon is calculated as `fps * horizon_seconds`; the default is 3 seconds. Tracking thresholds, history length, and model settings are in `config.yaml`.

Train a checkpoint only after placing a selected nuScenes/HighD-derived trajectory file at the configured path:

```powershell
.\.venv\Scripts\python.exe -m src.trajectory.train --dataset data/trajectories.csv --output-dir artifacts/trajectory
```

The loader accepts CSV or flat JSON with `track_id`, `timestamp`, `frame_id`, `center_x`, and `center_y`, plus optional class, velocity, and speed fields. It groups strictly by track ID, orders observations temporally, splits by trajectory, and fits normalization only on training trajectories. The current repository has no such dataset locally, so training, ADE, FDE, validation loss, and test loss are not yet measured. The command fails clearly rather than substituting the driving video or fabricating metrics.

For HighD, place the official raw files without renaming them under `data/highd/raw/`. The adapter expects files such as `01_tracks.csv` and `01_recordingMeta.csv`, where the tracks file contains the official HighD columns `id`, `frame`, `x`, `y`, `width`, `height`, `xVelocity`, and `yVelocity`. Prepare a separate normalized dataset with:

```powershell
.\.venv\Scripts\python.exe -m src.trajectory.prepare_highd
```

This writes `data/trajectories/highd.csv`, never overwrites raw files, preserves temporal order, converts box coordinates to centers, computes timestamps and speed, and namespaces vehicle IDs across recordings. Training splits by recording source to avoid leakage between adjacent windows. No HighD files are currently present in this workspace, so this command currently stops with a missing-input message.

The LSTM checkpoint and scaler are saved under `artifacts/trajectory/`. LSTM video inference requires both files and raises an actionable error when either is missing. Baseline and LSTM outputs use separate names: `*_tracking.json`/`*_tracked.mp4` versus `*_tracking_lstm.json`/`*_tracked_lstm.mp4`.

Start the FastAPI backend and complete web dashboard first with:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Keep that terminal running. Verify `http://127.0.0.1:8000/health` returns HTTP 200 before uploading. The dashboard uses the same origin and must not be opened through a separate Live Server or file URL. The upload limit is 2048 MB by default and can be changed with `ADAS_MAX_UPLOAD_MB`; uploads are streamed to disk rather than held in application memory. Both limits should be considered against available disk space.

Then open `http://127.0.0.1:8000/`. The dashboard is server-rendered by FastAPI from `frontend/`; there is no separate frontend build step. Upload an MP4, AVI, MOV, or MKV file, preview it, select **Analyze Video**, and follow the genuine pipeline progress. The dashboard uses YOLO11n, Ultralytics ByteTrack, and the constant-velocity predictor. Frame skipping, source timestamps, processed-frame counts, detections, track IDs, predictions, annotated output, and JSON results are returned by the real backend.

Dashboard processing is limited to a CPU-friendly 416-pixel detector input, every fifth source frame, and 300 processed frames. Full-resolution or full-frame-rate runs should use `src.main` directly. The dashboard can report a clearly labelled image-space prediction-proximity proxy when predicted centres of separate tracks approach within its configured pixel threshold. It is not an ego-path conflict, physical collision, calibrated risk, collision probability, or TTC. Without that proxy evidence, the result is explicitly insufficient; pixel-space measurements are never presented as metres. Lane, traffic-sign, and traffic-light outputs are also not invented when no corresponding trained detector or calibrated plugin is configured.

Endpoints:

- `GET /health`
- `POST /tracking/frame`, accepting and returning `TrackingFrameOutput`
- `POST /explanation/safety`, returning an evidence-grounded risk explanation

### Evidence-grounded safety explanations

Risk classification remains authoritative in `src/risk.py`. For each serialized observation, `src/safety_advice.py` selects a deterministic precautionary action from the assessment and track freshness, then `src/xai.py` creates the explanation from that same assessment, action, detections/tracks, and prediction records. The per-frame `risk_assessment.advice` object includes the assessment status/mode and level, actual risk factors, recommended action, reason, plain-language explanation, relevant object evidence (IDs, classes, boxes, and confidence), observed motion/history, predicted paths and horizon when present, source frame/timestamp, prediction availability and known insufficient-history cause, uncertainty, unavailable evidence, and deterministic generation method. `GET /api/jobs/{job_id}/results` and the JSON download route also backfill this structure for older result JSON that predates XAI fields; a missing prediction never suppresses a conservative explanation. The separate `SafetyExplanation` schema used by `POST /explanation/safety` contains metric-rule evidence and must only be supplied calibrated metric inputs; pixel-space pipeline values must not be passed to that endpoint as metres.

Groq is the optional hosted language layer; it is never required to run the ADAS pipeline. Configure a key in the environment or a local ignored `.env` file based on `.env.example`:

```powershell
# Optional: set this only when enabling the hosted explanation layer.
$env:GROQ_API_KEY = "<your-key>"
$env:ADAS_LLM_TIMEOUT_SECONDS = "10"
.\.venv\Scripts\python.exe -m pytest tests/test_safety_experiments.py -q
```

The default Groq model identifier is `openai/gpt-oss-20b`, configurable through `GROQ_MODEL`. Set `ADAS_LLM_DISABLED=true`, omit `GROQ_API_KEY`, or run without optional packages to use `deterministic_fallback`. Credentials and provider availability were not assumed: no real Groq key was used in automated tests. The official Groq Python SDK is installed from `requirements.txt`; `python-dotenv` loads only the local ignored `.env` file.

The client sends only structured evidence, validates JSON against the schema, forbids risk-level changes, reason codes outside the deterministic assessment, unsupported evidence values, and invented claims, and falls back for malformed output, timeout, authentication errors, rate limits, or provider errors. The LLM does not classify risk or control the vehicle; output is decision support.

### Person 3 Integration Contract

Person 3 consumes `TrackingFrameOutput` from `src.tracking.schemas`; it does not need YOLO or ByteTrack internals. Each tracked object exposes `track_id`, `class`, current `timestamp`, `bbox`, `center`, image-space `velocity` (pixels/second), `speed`, image-space `acceleration`, lifecycle `status`, and `trajectory_history`. History entries are actual observed measurements with source timestamp, frame ID, position, velocity, speed, acceleration, and status; no point is appended during an occlusion. `predicted_trajectory` contains future `x`, `y`, and absolute timestamp values when prediction is available. Frame-level `predictions` remains available with the track ID and prediction horizon.

The baseline and LSTM evaluation helper compares both predictors on the same held-out windows and reports ADE, FDE, prediction horizon, and measured average inference time in dataset coordinate units. Training summaries use the best validation checkpoint and report baseline/LSTM metrics only after a real dataset run. No HighD data or trained trajectory checkpoint is included in this workspace. Physical speed, collision risk, TTC/MTTC, risk decisions, uncertainty, and safety recommendations are intentionally outside this module.
