from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import cv2

from src.perception.config import PerceptionConfig
from src.perception.detector import YoloDetector
from src.risk import assess_risk
from src.safety_advice import generate_advice
from src.tracking.schemas import Detection
from src.tracking.track_manager import TrackManager, TrackManagerConfig
from src.trajectory.predictor import TrajectoryPredictor

OUT = Path("result/experimental_2026-10-28/pipeline_timing")
OUT.mkdir(parents=True, exist_ok=True)
config = PerceptionConfig(model_path="yolo11n.pt", image_size=416)
detector = YoloDetector(
    config.model_path,
    0.25,
    config.iou,
    config.image_size,
    config.resolved_device(),
    config.object_classes,
)
cap = cv2.VideoCapture("data/videos/driving.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
ok, frame = cap.read()
cap.release()
detection = []
byte = []
manager = TrackManager(TrackManagerConfig(history_size=30))
predictor = TrajectoryPredictor(fps=5.994005994, horizon_seconds=3, sequence_length=20)
for _ in range(30):
    started = time.perf_counter_ns()
    detector.detect(frame)
    detection.append((time.perf_counter_ns() - started) / 1e6)
    started = time.perf_counter_ns()
    detections = detector.track_structured(frame, 0, 0)
    byte.append((time.perf_counter_ns() - started) / 1e6)
# Tracking backend latency above includes YOLO+ByteTrack; separate TrackManager association is measured below.
manager_times = []
detections = [
    Detection(
        tracker_id=1,
        class_id=2,
        class_name="car",
        confidence=0.9,
        bbox=(100, 100, 200, 200),
        frame_id=i,
        timestamp=i / 5.994005994,
    )
    for i in range(30)
]
for detection_item in detections:
    started = time.perf_counter_ns()
    manager.update([detection_item])
    manager_times.append((time.perf_counter_ns() - started) / 1e6)
state = manager.get(1)
prediction_times = []
for _ in range(1000):
    started = time.perf_counter_ns()
    predictor.predict(state)
    prediction_times.append((time.perf_counter_ns() - started) / 1e6)
risk_times = []
advice_times = []
for _ in range(1000):
    started = time.perf_counter_ns()
    risk = assess_risk(12, 8, True)
    risk_times.append((time.perf_counter_ns() - started) / 1e6)
    started = time.perf_counter_ns()
    generate_advice(risk.risk_class, risk.factors)
    advice_times.append((time.perf_counter_ns() - started) / 1e6)


def summary(values):
    return {
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "p95_ms": statistics.quantiles(values, n=20)[18],
        "runs": len(values),
    }


tracking_update = summary(manager_times)
result = {
    "hardware": "Windows 11, Intel64 CPU, PyTorch CPU; no CUDA",
    "configuration": {
        "model": "yolo11n.pt",
        "imgsz": 416,
        "frame_skip": 5,
        "effective_fps": 5.994005994,
        "decoded_frame_reuse": "30 repeated runs of one decoded frame",
        "measurements_exclude": "video decoding, rendering, serialization, file writing",
    },
    "detection": summary(detection),
    "bytetrack_update_including_yolo": summary(byte),
    "trackmanager_update": tracking_update,
    "trajectory_prediction": summary(prediction_times),
    "risk_assessment": summary(risk_times),
    "explanation_generation": summary(advice_times),
    "total_sum_mean_ms_integrated_tracking": statistics.mean(byte)
    + statistics.mean(manager_times)
    + statistics.mean(prediction_times)
    + statistics.mean(risk_times)
    + statistics.mean(advice_times),
    "overall_fps_integrated_tracking": 1000
    / (
        statistics.mean(byte)
        + statistics.mean(manager_times)
        + statistics.mean(prediction_times)
        + statistics.mean(risk_times)
        + statistics.mean(advice_times)
    ),
    "double_count_warning": "Integrated tracking call includes YOLO detection; standalone detection is reported separately and excluded from the integrated total.",
}
(OUT / "timing_summary.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
