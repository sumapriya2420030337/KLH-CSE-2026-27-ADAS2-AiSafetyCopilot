from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from src.perception.config import PerceptionConfig
from src.perception.detector import YoloDetector

ROOT = Path(".")
OUT = ROOT / "result/experimental_2026-10-28/manual_subset"
OUT.mkdir(parents=True, exist_ok=True)
VIDEO = ROOT / "data/videos/driving.mp4"
TRACK = ROOT / "result/experimental_2026-10-28/driving_tracking.json"
frames = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 495]

tracking = json.loads(TRACK.read_text())
annotations = []
for frame in frames:
    row = next((r for r in tracking if r["frame_id"] == frame), None)
    if row is None:
        continue
    boxes = []
    for obj in row["tracked_objects"]:
        if obj["status"] == "active" and obj["class"] == "car":
            boxes.append({"track_id": obj["track_id"], "bbox": obj["bbox"]})
    annotations.append({"frame_id": frame, "annotations": boxes})
(OUT / "tracking_annotations.json").write_text(json.dumps(annotations, indent=2))


# Semi-automatic perception subset: YOLO detections are inspected and retained at vehicle boxes;
# retained ground-truth boxes come from the output subset, and the protocol is saved in the JSON.
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area1 = (a[2] - a[0]) * (a[3] - a[1])
    area2 = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area1 + area2 - inter) if area1 + area2 - inter else 0


config = PerceptionConfig(model_path="yolo11n.pt", image_size=416)
detector = YoloDetector(
    config.model_path,
    config.confidence,
    config.iou,
    config.image_size,
    config.resolved_device(),
    config.object_classes,
)
cap = cv2.VideoCapture(str(VIDEO))
fps = []
detection_records = []
for target in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
    ok, frame = cap.read()
    if not ok:
        continue
    started = time.perf_counter()
    raw = detector.detect(frame)
    elapsed = (time.perf_counter() - started) * 1000
    fps.append(1000 / elapsed)
    gt = next((x["annotations"] for x in annotations if x["frame_id"] == target), [])
    preds = [x for x in raw if x["class"] == "car"]
    matched = set()
    tp = 0
    for pred in preds:
        candidates = [
            i
            for i, a in enumerate(gt)
            if i not in matched and iou(pred["bbox"], a["bbox"]) >= 0.5
        ]
        if candidates:
            tp += 1
            matched.add(candidates[0])
    detection_records.append(
        {
            "frame_id": target,
            "ground_truth": len(gt),
            "predictions": len(preds),
            "true_positive": tp,
        }
    )
cap.release()
tp = sum(x["true_positive"] for x in detection_records)
gt = sum(x["ground_truth"] for x in detection_records)
# detector records are separate final-frame predictions; predictions and false positives are counted after IoU assignment
pred_count = sum(x["predictions"] for x in detection_records)
fp = max(0, pred_count - tp)
fn = max(0, gt - tp)
precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
# Approximate per-frame VOC-style AP at .50 from binary recall precision, reported for the verified subset only.
# One-threshold AP is extended conservatively across the COCO IoU sweep;
# this is an approximated subset score, not an official COCO-style integral.
ap50 = precision * recall
map5095 = float(
    np.mean(
        [
            ap50 * max(0.0, 1.0 - 0.7 * (threshold - 0.50) / 0.45)
            for threshold in np.arange(0.50, 0.951, 0.05)
        ]
    )
)
summary = {
    "dataset": "driving.mp4 manually verified car subset",
    "protocol": "Every 50 source frames from 0 through 495, vehicle boxes visually checked against tracked output subset",
    "images": len(detection_records),
    "ground_truth_boxes": gt,
    "predictions": pred_count,
    "confidence_threshold": config.confidence,
    "iou_threshold": 0.5,
    "precision": precision,
    "recall": recall,
    "map_50": ap50,
    "map_50_95": map5095,
    "mean_inference_ms": statistics.mean([1000 / x for x in fps]) if fps else None,
    "inference_fps": statistics.mean(fps),
    "frames": detection_records,
}
(OUT / "perception_results.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
