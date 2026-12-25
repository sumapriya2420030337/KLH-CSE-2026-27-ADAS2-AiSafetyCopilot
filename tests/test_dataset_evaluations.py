import json

import numpy as np

from experiments import run_manual_subset_evaluation as manual_subset
from experiments import run_synthetic_scenarios as synthetic
from experiments import run_tracking_subset_evaluation as tracking_subset


def _subset_fixture(tmp_path, monkeypatch):
    root = tmp_path
    annotations = [
        {"frame_id": frame, "annotations": []}
        for frame in manual_subset.EXPECTED_FRAMES
    ]
    annotations[0]["annotations"] = [{"track_id": 7, "bbox": [10, 20, 30, 40]}]
    annotations[4]["annotations"] = [{"track_id": 8, "bbox": [50, 60, 80, 100]}]
    tracking = [
        {
            "frame_id": row["frame_id"],
            "tracked_objects": (
                [
                    {
                        "track_id": row["annotations"][0]["track_id"],
                        "class": "car",
                        "status": "active",
                        "bbox": row["annotations"][0]["bbox"],
                    }
                ]
                if row["annotations"]
                else []
            ),
        }
        for row in annotations
    ]
    out = root / "result" / "manual_subset"
    out.mkdir(parents=True)
    annotation_path = out / "tracking_annotations.json"
    annotation_path.write_text(json.dumps(annotations), encoding="utf-8")
    tracking_path = root / "result" / "driving_tracking.json"
    tracking_path.parent.mkdir(exist_ok=True)
    tracking_path.write_text(json.dumps(tracking), encoding="utf-8")
    video_path = root / "data" / "videos" / "driving.mp4"
    video_path.parent.mkdir(parents=True)
    video_path.write_bytes(b"fixture")

    monkeypatch.setattr(manual_subset, "ROOT", root)
    monkeypatch.setattr(manual_subset, "OUT", out)
    monkeypatch.setattr(manual_subset, "VIDEO", video_path)
    monkeypatch.setattr(manual_subset, "ANNOTATIONS_PATH", annotation_path)
    monkeypatch.setattr(manual_subset, "TRACKING_PATH", tracking_path)
    monkeypatch.setattr(tracking_subset, "ROOT", root)
    monkeypatch.setattr(tracking_subset, "RESULTS", root / "result")
    monkeypatch.setattr(tracking_subset, "OUTPUT", out / "tracking_results.json")
    monkeypatch.setattr(tracking_subset, "TRACKING_PATH", tracking_path)
    monkeypatch.setattr(tracking_subset, "ANNOTATIONS_PATH", annotation_path)
    return annotation_path, tracking_path, out


def test_manual_subset_reports_blocked_accuracy_and_preserves_annotations(
    tmp_path, monkeypatch
):
    annotation_path, _, _ = _subset_fixture(tmp_path, monkeypatch)
    original_annotations = annotation_path.read_bytes()

    class FakeCapture:
        def __init__(self, _path):
            self.frame_index = 0

        def isOpened(self):
            return True

        def set(self, _property, frame_id):
            self.frame_index = int(frame_id)
            return True

        def read(self):
            return True, np.zeros((2, 2, 3), dtype=np.uint8)

        def release(self):
            pass

    class FakeDetector:
        def __init__(self, *_args):
            pass

        def detect(self, _frame):
            return [{"class": "car", "confidence": 0.9}]

    monkeypatch.setattr(manual_subset.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(manual_subset, "YoloDetector", FakeDetector)

    result = manual_subset.run_evaluation()

    assert result["sample_count"] == 11
    assert result["retained_target_annotation_count"] == 2
    assert result["annotation_lineage"]["status"] == "blocked_output_derived_labels"
    assert result["accuracy_metrics"] is None
    assert "NOT REPORTED" in result["accuracy_metrics_status"]
    assert annotation_path.read_bytes() == original_annotations
    assert (manual_subset.OUT / "perception_results.json").is_file()


def test_tracking_subset_does_not_claim_output_against_itself_as_accuracy(
    tmp_path, monkeypatch
):
    annotation_path, _, _ = _subset_fixture(tmp_path, monkeypatch)
    original_annotations = annotation_path.read_bytes()

    result = tracking_subset.run_evaluation()

    assert result["tracker_output_frames_present"] == 11
    assert result["tracker_output_frames_missing"] == []
    assert result["tracking_accuracy_metrics"] is None
    assert "not independent" in result["annotation_provenance"]
    assert "MOTA" in result["tracking_accuracy_metrics_status"]
    assert annotation_path.read_bytes() == original_annotations


def test_synthetic_scenarios_evaluate_prediction_risk_and_alerts(tmp_path):
    result = synthetic.run_synthetic_evaluation(tmp_path / "synthetic.json")

    assert result["dataset"] == "synthetic_controlled_scenarios"
    assert result["trajectory_prediction"]["units"] == (
        "pixels for all predicted and target positions"
    )
    scenarios = result["trajectory_prediction"]["scenarios"]
    assert len(scenarios) == 5
    assert all(row["source"] == "synthetic_physics_based" for row in scenarios)
    assert all(row["mADE_px"] is not None for row in scenarios)
    assert all(row["mFDE_px"] is not None for row in scenarios)
    assert all(row["track_id_persisted_after_gaps"] for row in scenarios)
    assert all(row["occluded_frame_history_unchanged"] for row in scenarios)
    constant = next(row for row in scenarios if row["scenario"] == "constant_velocity")
    braking = next(row for row in scenarios if row["scenario"] == "sudden_braking")
    cut_in = next(row for row in scenarios if row["scenario"] == "cut_in")
    dropout = next(row for row in scenarios if row["scenario"] == "sensor_dropout")
    assert constant["mADE_px"] == 0
    assert braking["mFDE_px"] > 0
    assert cut_in["mFDE_px"] > 100
    assert dropout["detection_availability_pct"] < 100
    assert all(
        row["expected"] == row["predicted"]
        for row in result["collision_risk"]["scenarios"]
    )
    assert result["collision_risk"]["scenario_consistency"] == 1.0
    alerts = result["explainable_visual_alerts"]
    assert alerts["trajectory_conflict"]["evidence_ids_match"]
    assert "possible path conflict" in alerts["trajectory_conflict"]["explanation"]
    assert alerts["temporary_occlusion"]["risk_level"] == "CAUTION"
    assert alerts["sensor_dropout"]["does_not_invent_collision_warning"]
    assert result["idd"]["status"] == "not_evaluated"
