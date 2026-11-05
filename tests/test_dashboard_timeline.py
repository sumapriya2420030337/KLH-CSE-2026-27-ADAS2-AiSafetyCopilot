from pathlib import Path

from src.tracking.schemas import TrackingFrameOutput, TrajectoryPrediction


def test_tracking_frame_serializes_source_and_output_timeline():
    frame = TrackingFrameOutput(
        frame_id=150,
        timestamp=5.005,
        output_frame_index=30,
        output_timestamp=5.005005,
        tracked_objects=[],
        predictions=[],
    )
    data = frame.model_dump(by_alias=True)
    assert data["frame_id"] == 150
    assert data["timestamp"] == 5.005
    assert data["output_frame_index"] == 30
    assert data["output_timestamp"] == 5.005005


def test_prediction_serializes_pixel_units_and_observation():
    prediction = TrajectoryPrediction(
        track_id=46,
        horizon_seconds=3.0,
        predicted_positions=((1.0, 2.0),),
        predicted_trajectory=[],
        method="constant_velocity",
        coordinate_units="pixels",
        observation_frame_id=150,
        observation_timestamp=5.005,
    )
    data = prediction.model_dump(by_alias=True)
    assert data["method"] == "constant_velocity"
    assert data["coordinate_units"] == "pixels"
    assert data["observation_frame_id"] == 150
    assert data["observation_timestamp"] == 5.005


def test_frontend_contains_playback_synchronization_and_no_source_time_recalculation():
    app = Path("frontend/app.js").read_text(encoding="utf-8")
    assert "video.addEventListener('timeupdate',sync)" in app
    assert "video.addEventListener('loadedmetadata'" in app
    assert "frame_id" in app
    assert "output_frame_index" in app
    assert "drawPredictions(predictions)" in app


def test_frontend_shows_frame_xai_and_clears_stale_assessment():
    app = Path("frontend/app.js").read_text(encoding="utf-8")
    css = Path("frontend/styles.css").read_text(encoding="utf-8")
    assert "advice.object_evidence" in app
    assert "advice.motion_evidence" in app
    assert "advice.trajectory_evidence" in app
    assert "advice.risk_factors" in app
    assert "advice.unavailable_evidence" in app
    assert (
        "No frame assessment or recommendation is associated with playback time" in app
    )
    assert "advice.recommended_action" in app
    assert "assessment is withheld to prevent stale or misaligned advice." in app
    assert "No recommendation or risk level is inferred in the browser." in app
    assert "COLLISION RISK UNAVAILABLE — INSUFFICIENT EVIDENCE" in app
    assert (
        "No prediction: the track has not accumulated the predictor’s minimum history."
        in app
    )
    assert "RECOMMENDED ACTION" in app
    assert "WHY THIS ACTION?" in app
    assert 'data-risk-state="${riskState}"' in app
    assert "recommended-action-card" in css
    assert "font-size:clamp(22px,2.8vw,28px)" in css
    assert '.safety-xai[data-risk-state="insufficient"]' in css
    assert '.safety-xai[data-risk-state="low"]' in css
    assert '.safety-xai[data-risk-state="moderate"]' in css
    assert '.safety-xai[data-risk-state="high"]' in css
    assert "@media(max-width:600px)" in css
    assert "grid-template-columns:1fr" in css
