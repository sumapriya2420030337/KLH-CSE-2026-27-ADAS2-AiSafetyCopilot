from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import cv2

from src.perception.config import PerceptionConfig
from src.perception.detector import YoloDetector

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "result" / "experimental_2026-10-28" / "manual_subset"
VIDEO = ROOT / "data" / "videos" / "driving.mp4"
ANNOTATIONS_PATH = OUT / "tracking_annotations.json"
TRACKING_PATH = ROOT / "result" / "experimental_2026-10-28" / "driving_tracking.json"
EXPECTED_FRAMES = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 495]


def annotation_lineage(
    annotations: list[dict[str, Any]], tracking_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Detect labels copied from the model output; never rewrite source annotations."""
    outputs = {row["frame_id"]: row for row in tracking_rows}
    target_count = 0
    exact_output_matches = 0
    missing_frames: list[int] = []
    for row in annotations:
        frame_id = row["frame_id"]
        if frame_id not in outputs:
            missing_frames.append(frame_id)
        output_objects = outputs.get(frame_id, {}).get("tracked_objects", [])
        output_boxes = {
            (obj.get("track_id"), tuple(obj.get("bbox", [])))
            for obj in output_objects
            if obj.get("status") == "active" and obj.get("class") == "car"
        }
        for item in row.get("annotations", []):
            target_count += 1
            if (item.get("track_id"), tuple(item.get("bbox", []))) in output_boxes:
                exact_output_matches += 1

    labels_are_output_derived = (
        target_count > 0 and exact_output_matches == target_count
    )
    return {
        "target_annotations": target_count,
        "exact_matches_to_evaluated_tracking_output": exact_output_matches,
        "tracking_frames_missing": missing_frames,
        "labels_independent_of_evaluated_output": not labels_are_output_derived,
        "status": (
            "blocked_output_derived_labels"
            if labels_are_output_derived
            else "independence_not_established"
        ),
    }


def run_evaluation() -> dict[str, Any]:
    if not VIDEO.is_file():
        raise FileNotFoundError(f"Local dashcam video is missing: {VIDEO}")
    if not ANNOTATIONS_PATH.is_file():
        raise FileNotFoundError(
            "The retained 11-frame annotation file is missing; "
            f"expected {ANNOTATIONS_PATH}"
        )
    if not TRACKING_PATH.is_file():
        raise FileNotFoundError(
            "The existing tracking output needed for annotation provenance "
            f"checks is missing: {TRACKING_PATH}"
        )

    annotations = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    tracking_rows = json.loads(TRACKING_PATH.read_text(encoding="utf-8"))
    if [row["frame_id"] for row in annotations] != EXPECTED_FRAMES:
        raise ValueError(
            "The retained subset must contain exactly the existing 11 ordered "
            f"source frames: {EXPECTED_FRAMES}"
        )

    lineage = annotation_lineage(annotations, tracking_rows)
    config = PerceptionConfig(model_path="yolo11n.pt", image_size=416)
    resolved_device = config.resolved_device()
    detector = YoloDetector(
        config.model_path,
        config.confidence,
        config.iou,
        config.image_size,
        resolved_device,
        config.object_classes,
    )
    capture = cv2.VideoCapture(str(VIDEO))
    if not capture.isOpened():
        raise OSError(f"Could not open local dashcam video: {VIDEO}")

    inference_ms: list[float] = []
    frame_results: list[dict[str, Any]] = []
    try:
        for subset_row in annotations:
            frame_id = subset_row["frame_id"]
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = capture.read()
            if not ok:
                raise OSError(f"Could not decode source frame {frame_id} from {VIDEO}")
            started = time.perf_counter()
            detections = detector.detect(frame)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            inference_ms.append(elapsed_ms)
            frame_results.append(
                {
                    "frame_id": frame_id,
                    "retained_target_annotations": len(
                        subset_row.get("annotations", [])
                    ),
                    "detector_records": len(detections),
                    "detections_by_class": {
                        class_name: sum(
                            item["class"] == class_name for item in detections
                        )
                        for class_name in sorted(
                            {str(item["class"]) for item in detections}
                        )
                    },
                    "inference_ms": elapsed_ms,
                }
            )
    finally:
        capture.release()

    mean_ms = statistics.mean(inference_ms) if inference_ms else None
    result: dict[str, Any] = {
        "dataset": "local_dashcam_test_subset",
        "source_video": str(VIDEO.relative_to(ROOT)),
        "pretrained_weights": config.model_path,
        "pretrained_dataset": "COCO (associated with the existing YOLO11n weights)",
        "custom_training_or_finetuning": False,
        "evaluation_type": "real_video_inference_on_retained_subset",
        "inference_method": "Ultralytics YOLO per-frame detection; no tracking",
        "detector_configuration": {
            "confidence_threshold": config.confidence,
            "nms_iou_threshold": config.iou,
            "input_image_size": config.image_size,
            "device": resolved_device,
            "class_filter": list(config.object_classes),
        },
        "split": "fixed source frames 0, 50, ..., 495; no training split",
        "sample_count": len(frame_results),
        "retained_target_annotation_count": lineage["target_annotations"],
        "annotation_file": str(ANNOTATIONS_PATH.relative_to(ROOT)),
        "annotation_lineage": lineage,
        "accuracy_metrics": None,
        "accuracy_metrics_status": (
            "NOT REPORTED: the retained target boxes and track IDs exactly match "
            "the model tracking output under evaluation, so they are not independent "
            "ground truth for precision, recall, AP, or tracking metrics."
            if not lineage["labels_independent_of_evaluated_output"]
            else "NOT REPORTED: annotation independence and completeness have not been established."
        ),
        "measured_inference": {
            "mean_latency_ms_per_frame": mean_ms,
            "mean_fps": 1000.0 / mean_ms if mean_ms else None,
            "median_latency_ms_per_frame": (
                statistics.median(inference_ms) if inference_ms else None
            ),
            "first_call_latency_ms": inference_ms[0] if inference_ms else None,
            "mean_latency_after_first_call_ms": (
                statistics.mean(inference_ms[1:]) if len(inference_ms) > 1 else None
            ),
            "steady_state_fps_after_first_call": (
                1000.0 / statistics.mean(inference_ms[1:])
                if len(inference_ms) > 1
                else None
            ),
            "timed_samples": len(inference_ms),
            "scope": (
                "YOLO inference only; includes no video decode or output writing. "
                "Mean includes the first-call warm-up cost; steady-state mean excludes it."
            ),
        },
        "frames": frame_results,
        "limitations": [
            "Only 11 sampled frames were evaluated; this is a very small local subset.",
            "The 2 retained target boxes are output-derived and cannot serve as independent ground truth.",
            "Empty retained annotation frames are not treated as verified negative frames.",
            "No mAP, precision, recall, or tracking accuracy is reported.",
            "This is pretrained inference, not custom training or fine-tuning.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    output_path = OUT / "perception_results.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_evaluation(), indent=2))
