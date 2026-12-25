from src.risk import assess_image_space_prediction_conflict
from src.safety_advice import generate_dashboard_advice
from src.tracking.schemas import PredictedTrajectoryPoint, TrajectoryPrediction


def _prediction(track_id, x, y, timestamp=1.0):
    return TrajectoryPrediction(
        track_id=track_id,
        horizon_seconds=1.0,
        predicted_positions=((x, y),),
        predicted_trajectory=[PredictedTrajectoryPoint(timestamp=timestamp, x=x, y=y)],
    )


def test_proxy_conflict_produces_action_and_evidence():
    predictions = [_prediction(1, 100.0, 100.0), _prediction(2, 101.0, 100.0)]
    assessment = assess_image_space_prediction_conflict(1920, 1080, predictions)
    advice = generate_dashboard_advice(
        assessment,
        frame_id=30,
        source_timestamp=1.0,
        tracked_objects=(
            {"track_id": 1, "class": "car"},
            {"track_id": 2, "class": "truck"},
        ),
    )
    assert assessment["available"] is True
    assert advice["risk_level"] == "DANGER"
    assert advice["track_ids"] == [1, 2]
    assert advice["frame_id"] == 30
    assert (
        "pixels" not in assessment["units"]
        or assessment["units"] == "pixels; relative timestamps in seconds"
    )
    assert "not a confirmed physical collision" in advice["explanation"]


def test_insufficient_proxy_evidence_produces_safe_action_without_warning():
    assessment = assess_image_space_prediction_conflict(1920, 1080, [])
    advice = generate_dashboard_advice(assessment, frame_id=5, source_timestamp=0.2)
    assert advice["risk_level"] == "INSUFFICIENT EVIDENCE"
    assert advice["recommended_action"].startswith(
        "Do not issue a confident collision warning"
    )
    assert advice["evidence"] == []
    assert "calibrated" in " ".join(advice["missing_evidence"])
    assert advice["object_evidence"] == []
    assert advice["trajectory_evidence"] == []
    assert "No tracked-object evidence" in advice["explanation"]


def test_proxy_unavailable_does_not_fabricate_calibrated_evidence():
    assessment = assess_image_space_prediction_conflict(
        1920, 1080, [_prediction(1, 100.0, 100.0)]
    )
    advice = generate_dashboard_advice(assessment, frame_id=1, source_timestamp=0.1)
    assert assessment["available"] is False
    assert "metres" not in advice["explanation"].lower()
    assert advice["track_ids"] == []


def test_explanation_contains_observed_object_motion_and_prediction_evidence():
    predictions = [
        _prediction(1, 100.0, 100.0, timestamp=2.0).model_dump(),
        _prediction(2, 101.0, 100.0, timestamp=2.0).model_dump(),
    ]
    assessment = assess_image_space_prediction_conflict(
        1920,
        1080,
        [
            _prediction(1, 100.0, 100.0, timestamp=2.0),
            _prediction(2, 101.0, 100.0, timestamp=2.0),
        ],
    )
    advice = generate_dashboard_advice(
        assessment,
        frame_id=42,
        source_timestamp=1.5,
        tracked_objects=(
            {
                "track_id": 1,
                "class": "car",
                "bbox": [10.0, 20.0, 50.0, 80.0],
                "confidence": 0.91,
                "center": [30.0, 50.0],
                "velocity": [2.0, 0.5],
                "speed": 2.06,
                "speed_unit": "pixels/second",
                "timestamp": 1.5,
                "trajectory_history": [
                    {"frame_id": 38, "timestamp": 1.3, "x": 28.0, "y": 49.0}
                ],
            },
            {
                "track_id": 2,
                "class": "truck",
                "bbox": [60.0, 20.0, 100.0, 80.0],
                "confidence": 0.87,
                "center": [80.0, 50.0],
                "velocity": [-1.0, 0.0],
                "speed": 1.0,
                "speed_unit": "pixels/second",
                "timestamp": 1.5,
            },
        ),
        predictions=tuple(predictions),
    )

    assert advice["risk_level"] == "DANGER"
    assert advice["assessment_risk_level"] == "DANGER"
    assert advice["risk_factors"] == ["predicted trajectory conflict"]
    assert advice["frame_id"] == 42
    assert advice["timestamp"] == 1.5
    assert advice["track_ids"] == [1, 2]
    assert {item["class"] for item in advice["object_evidence"]} == {"car", "truck"}
    assert advice["object_evidence"][0]["bbox"] == [10.0, 20.0, 50.0, 80.0]
    assert advice["motion_evidence"][0]["trajectory_history"][0]["frame_id"] == 38
    assert advice["trajectory_evidence"][0]["method"] == "constant_velocity"
    assert advice["trajectory_evidence"][0]["coordinate_units"] == "pixels"
    assert "image-space" in advice["explanation"]
    assert "not a confirmed physical collision" in advice["explanation"]
    assert advice["recommended_action"] in advice["explanation"]
    assert advice["unavailable_evidence"]


def test_insufficient_evidence_explanation_keeps_observations_and_missing_fields():
    assessment = assess_image_space_prediction_conflict(1920, 1080, [])
    advice = generate_dashboard_advice(
        assessment,
        frame_id=9,
        source_timestamp=0.3,
        tracked_objects=(
            {
                "track_id": 4,
                "class": "pedestrian",
                "bbox": [1.0, 2.0, 10.0, 20.0],
                "confidence": 0.8,
                "center": [5.0, 11.0],
                "timestamp": 0.3,
            },
        ),
    )

    assert advice["risk_level"] == "INSUFFICIENT EVIDENCE"
    assert advice["assessment_risk_level"] is None
    assert advice["frame_id"] == 9
    assert advice["timestamp"] == 0.3
    assert advice["object_evidence"][0]["class"] == "pedestrian"
    assert advice["trajectory_evidence"] == []
    assert "No confident collision-risk conclusion" in advice["explanation"]
    assert any("ego-vehicle path" in item for item in advice["unavailable_evidence"])
    assert "meters" not in advice["explanation"].lower()


def test_stale_conflicting_track_downgrades_recommendation_with_traceable_reason():
    assessment = assess_image_space_prediction_conflict(
        1920,
        1080,
        [_prediction(1, 100.0, 100.0), _prediction(2, 101.0, 100.0)],
    )
    advice = generate_dashboard_advice(
        assessment,
        frame_id=13,
        source_timestamp=0.6,
        tracked_objects=(
            {"track_id": 1, "class": "car", "status": "lost", "missed_frames": 4},
            {"track_id": 2, "class": "truck", "status": "active", "missed_frames": 0},
        ),
        predictions=(
            _prediction(1, 100.0, 100.0).model_dump(),
            _prediction(2, 101.0, 100.0).model_dump(),
        ),
    )

    assert advice["assessment_risk_level"] == "DANGER"
    assert advice["risk_level"] == "INSUFFICIENT EVIDENCE"
    assert advice["status"] == "uncertain"
    assert "stale or lost" in advice["reason"]
    assert advice["uncertainty"]
