from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "result" / "experimental_2026-10-28"
OUTPUT = RESULTS / "manual_subset" / "tracking_results.json"
TRACKING_PATH = RESULTS / "driving_tracking.json"
ANNOTATIONS_PATH = RESULTS / "manual_subset" / "tracking_annotations.json"


def run_evaluation() -> dict[str, Any]:
    if not TRACKING_PATH.is_file():
        raise FileNotFoundError(f"Tracking output is missing: {TRACKING_PATH}")
    if not ANNOTATIONS_PATH.is_file():
        raise FileNotFoundError(
            f"Retained annotation file is missing: {ANNOTATIONS_PATH}"
        )
    tracking = json.loads(TRACKING_PATH.read_text(encoding="utf-8"))
    annotations = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    subset_frame_ids = {row["frame_id"] for row in annotations}
    subset_tracking = [
        row for row in tracking if row.get("frame_id") in subset_frame_ids
    ]

    active_objects = [
        obj
        for row in subset_tracking
        for obj in row.get("tracked_objects", [])
        if obj.get("status") == "active"
    ]
    active_cars = [obj for obj in active_objects if obj.get("class") == "car"]
    result: dict[str, Any] = {
        "dataset": "local_dashcam_test_subset",
        "source_video": "data/videos/driving.mp4",
        "evaluation_type": "real_video_tracker_output_audit",
        "split": "fixed 11-frame evaluation subset; no training split",
        "sample_count": len(annotations),
        "tracker_output_frames_present": len(subset_tracking),
        "tracker_output_frames_missing": sorted(
            subset_frame_ids - {row.get("frame_id") for row in subset_tracking}
        ),
        "pretrained_weights_dataset": "COCO (YOLO11n pretrained weights)",
        "custom_training_or_finetuning": False,
        "tracker_output_summary": {
            "frames": len(subset_tracking),
            "active_object_records": len(active_objects),
            "active_car_records": len(active_cars),
            "unique_active_car_tracker_ids": sorted(
                {obj["track_id"] for obj in active_cars}
            ),
        },
        "annotation_file": str(ANNOTATIONS_PATH.relative_to(ROOT)),
        "annotation_provenance": (
            "The two retained car boxes and IDs were copied from driving_tracking.json, "
            "the same tracker output under examination. The annotations are not "
            "independent tracking ground truth."
        ),
        "tracking_accuracy_metrics": None,
        "tracking_accuracy_metrics_status": (
            "NOT REPORTED: independent identity and localization ground truth is "
            "unavailable; MOTA, IDF1, identity switches, precision, and recall "
            "cannot be validly calculated from these output-derived annotations."
        ),
        "limitations": [
            "Only 11 sampled frames and two retained target annotations exist.",
            "The annotation file is not independent of the evaluated tracker output.",
            "Counts describe tracker output only; they are not accuracy measurements.",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_evaluation(), indent=2))
