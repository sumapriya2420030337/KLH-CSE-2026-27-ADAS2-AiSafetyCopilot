from src.risk import assess_frame_risk
from src.safety_advice import generate_dashboard_advice


def _track(
    track_id=1,
    class_name="truck",
    bbox=(350.0, 500.0, 650.0, 950.0),
    velocity=(0.0, 0.0),
):
    return {
        "track_id": track_id,
        "class": class_name,
        "bbox": bbox,
        "confidence": 0.91,
        "status": "active",
        "missed_frames": 0,
        "velocity": velocity,
        "timestamp": 1.0,
    }


def test_large_truck_in_visual_corridor_triggers_evidence_grounded_warning():
    tracked = _track()
    assessment = assess_frame_risk(1000, 1000, [tracked])
    advice = generate_dashboard_advice(
        assessment,
        frame_id=30,
        source_timestamp=1.0,
        tracked_objects=(tracked,),
    )

    assert assessment["available"] is True
    assert assessment["risk_level"] == "DANGER"
    assert assessment["mode"] == "image_space_ego_corridor_proxy"
    assert assessment["physical_risk_available"] is False
    assert assessment["hazards"][0]["track_id"] == 1
    assert "current_visual_corridor_overlap" in assessment["factors"]
    assert "ttc" not in assessment
    assert advice["risk_level"] == "DANGER"
    assert advice["track_ids"] == [1]
    assert advice["object_evidence"][0]["class"] == "truck"
    assert "not a confirmed physical collision" in advice["explanation"]


def test_truck_class_alone_does_not_force_danger():
    small_truck = _track(bbox=(430.0, 480.0, 570.0, 700.0))

    assessment = assess_frame_risk(1000, 1000, [small_truck])
    advice = generate_dashboard_advice(
        assessment,
        frame_id=31,
        source_timestamp=1.1,
        tracked_objects=(small_truck,),
    )

    assert assessment["risk_level"] == "CAUTION"
    assert advice["risk_level"] == "CAUTION"
    assert any(
        "cannot reliably distinguish oncoming" in item for item in advice["uncertainty"]
    )


def test_object_outside_corridor_is_not_promoted_to_hazard_by_class():
    truck_in_other_image_region = _track(bbox=(850.0, 500.0, 980.0, 700.0))

    assessment = assess_frame_risk(1000, 1000, [truck_in_other_image_region])

    assert assessment["risk_level"] == "SAFE"
    assert assessment["hazards"] == []
    assert "physical_risk_available" in assessment
    assert assessment["physical_risk_available"] is False


def test_predicted_track_path_entering_corridor_is_reported_without_ttc():
    tracked = _track(bbox=(850.0, 480.0, 980.0, 700.0))
    prediction = {
        "track_id": tracked["track_id"],
        "observation_timestamp": 1.0,
        "predicted_trajectory": [
            {"timestamp": 1.5, "x": 500.0, "y": 800.0},
            {"timestamp": 2.0, "x": 500.0, "y": 900.0},
        ],
    }

    assessment = assess_frame_risk(1000, 1000, [tracked], [prediction])

    assert assessment["risk_level"] == "CAUTION"
    hazard = assessment["hazards"][0]
    assert hazard["track_id"] == tracked["track_id"]
    assert hazard["predicted_corridor_conflict"] is True
    assert hazard["predicted_conflict_horizon_seconds"] == 0.5
    assert "predicted_path_enters_visual_corridor" in hazard["factors"]
    assert "ttc" not in assessment


def test_stale_objects_are_not_used_as_current_corridor_evidence():
    stale = _track()
    stale.update(status="occluded", missed_frames=4)

    assessment = assess_frame_risk(1000, 1000, [stale])

    assert assessment["available"] is False
    assert assessment["risk_level"] is None
    assert assessment["hazards"] == []


def test_recently_occluded_truck_keeps_only_a_cautious_visual_warning():
    occluded = _track()
    occluded.update(
        status="occluded",
        missed_frames=3,
        last_seen_timestamp=1.0,
    )
    assessment = assess_frame_risk(1000, 1000, [occluded], source_timestamp=1.5)
    advice = generate_dashboard_advice(
        assessment,
        frame_id=15,
        source_timestamp=1.5,
        tracked_objects=(occluded,),
    )

    assert assessment["risk_level"] == "CAUTION"
    assert assessment["hazards"][0]["status"] == "occluded"
    assert assessment["hazards"][0]["evidence_age_seconds"] == 0.5
    assert advice["risk_level"] == "CAUTION"
    assert advice["status"] == "visual_hazard_warning"
    assert "recently occluded" in advice["explanation"]
    assert any("occluded" in item for item in advice["uncertainty"])


def test_visual_direction_cue_is_explicitly_not_an_oncoming_classification():
    approaching_in_image = _track(velocity=(0.0, 50.0))

    assessment = assess_frame_risk(1000, 1000, [approaching_in_image])
    hazard = assessment["hazards"][0]

    assert hazard["image_motion_cue"] == (
        "downward_image_motion_consistent_with_approach"
    )
    assert any(
        "cannot reliably distinguish oncoming" in item
        for item in assessment["uncertainty"]
    )
