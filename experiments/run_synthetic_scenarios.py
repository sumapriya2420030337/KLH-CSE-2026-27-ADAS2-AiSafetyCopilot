from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.risk import (
    assess_frame_risk,
    assess_image_space_prediction_conflict,
    assess_risk,
)
from src.safety_advice import generate_dashboard_advice
from src.tracking.schemas import (
    Detection,
    PredictedTrajectoryPoint,
    TrajectoryPrediction,
)
from src.tracking.track_manager import TrackManager, TrackManagerConfig
from src.trajectory.predictor import TrajectoryPredictor
from src.xai import generate_explanation

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "result" / "experimental_2026-10-28" / "synthetic" / "evaluation.json"
FPS = 6.0
FRAME_COUNT = 90
HISTORY = 5
HORIZON_SECONDS = 3.0
HORIZON_FRAMES = round(FPS * HORIZON_SECONDS)
SCENARIO_NAMES = (
    "constant_velocity",
    "sudden_braking",
    "sensor_dropout",
    "temporary_occlusion",
    "cut_in",
)


def _position(scenario: str, frame_id: int) -> tuple[float, float]:
    time_s = frame_id / FPS
    if scenario == "sudden_braking":
        initial_speed = 60.0
        braking_start = 6.0
        deceleration = 30.0
        elapsed = min(
            max(0.0, time_s - braking_start),
            initial_speed / deceleration,
        )
        braking_distance = initial_speed * elapsed - 0.5 * deceleration * elapsed**2
        y = 300.0 + initial_speed * min(time_s, braking_start) + braking_distance
        return 800.0, y
    if scenario == "cut_in":
        lateral_progress = min(1.0, max(0.0, (time_s - 5.0) / 2.0))
        return 450.0 + 300.0 * lateral_progress, 300.0 + 30.0 * time_s
    return 450.0, 300.0 + 30.0 * time_s


def _missing_frames(scenario: str) -> set[int]:
    if scenario == "sensor_dropout":
        return set(range(24, 28)) | set(range(54, 60))
    if scenario == "temporary_occlusion":
        return set(range(36, 39))
    return set()


def evaluate_prediction_scenario(scenario: str) -> dict[str, Any]:
    missing = _missing_frames(scenario)
    manager = TrackManager(TrackManagerConfig(history_size=30, max_missing_frames=20))
    predictor = TrajectoryPredictor(
        fps=FPS,
        horizon_seconds=HORIZON_SECONDS,
        sequence_length=HISTORY,
    )
    errors: list[float] = []
    final_errors: list[float] = []
    predictions = 0
    observations = 0
    occluded_observations = 0
    seen_track_ids: list[int] = []
    occlusion_history_unchanged = True

    for frame_id in range(FRAME_COUNT):
        x, y = _position(scenario, frame_id)
        timestamp = frame_id / FPS
        if frame_id not in missing:
            detection = Detection(
                tracker_id=1,
                class_id=2,
                class_name="car",
                confidence=1.0,
                bbox=(x - 5.0, y - 5.0, x + 5.0, y + 5.0),
                frame_id=frame_id,
                timestamp=timestamp,
            )
            frame_objects = manager.update([detection])
            observations += 1
            seen_track_ids.extend(
                obj.track_id for obj in frame_objects if obj.status == "active"
            )
        else:
            previous_state = manager.get(1)
            history_length_before = (
                len(previous_state.history) if previous_state is not None else None
            )
            manager.update([])
            occluded_observations += 1
            state_after_miss = manager.get(1)
            if history_length_before is not None and state_after_miss is not None:
                occlusion_history_unchanged &= (
                    len(state_after_miss.history) == history_length_before
                )

        state = manager.get(1)
        if state is None or frame_id + HORIZON_FRAMES >= FRAME_COUNT:
            continue
        prediction = predictor.predict(state)
        if prediction is None:
            continue
        if prediction.observation_frame_id != state.last_seen_frame:
            raise AssertionError(
                "Prediction observation frame does not match track state"
            )
        predicted = np.asarray(prediction.predicted_positions, dtype=float)
        target = np.asarray(
            [
                _position(scenario, future_frame)
                for future_frame in range(frame_id + 1, frame_id + HORIZON_FRAMES + 1)
            ],
            dtype=float,
        )
        if predicted.shape != target.shape:
            raise AssertionError(
                "Prediction horizon and synthetic target lengths differ"
            )
        point_errors = np.linalg.norm(predicted - target, axis=1)
        errors.extend(float(value) for value in point_errors)
        final_errors.append(float(point_errors[-1]))
        predictions += 1

    state = manager.get(1)
    identity_persisted = state is not None and set(seen_track_ids) == {1}
    return {
        "scenario": scenario,
        "source": "synthetic_physics_based",
        "coordinate_units": "image pixels",
        "fps": FPS,
        "frames": FRAME_COUNT,
        "missing_detection_frames": sorted(missing),
        "detection_availability_pct": 100.0 * observations / FRAME_COUNT,
        "occluded_observations": occluded_observations,
        "prediction_method": "constant_velocity",
        "prediction_horizon_seconds": HORIZON_FRAMES / FPS,
        "prediction_windows": predictions,
        "mADE_px": statistics.mean(errors) if errors else None,
        "mFDE_px": statistics.mean(final_errors) if final_errors else None,
        "track_id_persisted_after_gaps": identity_persisted,
        "occluded_frame_history_unchanged": occlusion_history_unchanged,
        "limitations": [
            "Synthetic paths are analytically generated and do not represent real-road performance.",
            "The same synthetic source track ID is supplied across observations; this does not evaluate ByteTrack ID assignment or re-identification.",
            "Metrics are in image pixels; no physical scale or camera calibration is used.",
        ],
    }


def evaluate_risk_scenarios() -> dict[str, Any]:
    scenarios = [
        {
            "id": "safe_following",
            "description": "Steady following with a large gap",
            "initial_distance_m": 50.0,
            "ego_speed_mps": 20.0,
            "target_speed_mps": 19.5,
            "simulation_time_s": 0.0,
            "target_deceleration_mps2": 0.0,
            "braking": False,
            "trajectory_conflict": False,
            "expected": "SAFE",
        },
        {
            "id": "moderate_approach",
            "description": "Approaching vehicle with moderate closing speed",
            "initial_distance_m": 21.0,
            "ego_speed_mps": 20.0,
            "target_speed_mps": 17.0,
            "simulation_time_s": 1.0,
            "target_deceleration_mps2": 0.0,
            "braking": False,
            "trajectory_conflict": False,
            "expected": "CAUTION",
        },
        {
            "id": "vehicle_cut_in",
            "description": "Vehicle enters the simulated ego path",
            "initial_distance_m": 20.0,
            "ego_speed_mps": 20.0,
            "target_speed_mps": 16.0,
            "simulation_time_s": 1.0,
            "target_deceleration_mps2": 0.0,
            "braking": False,
            "trajectory_conflict": True,
            "expected": "DANGER",
        },
        {
            "id": "sudden_braking",
            "description": "Lead vehicle decelerates sharply at short range",
            "initial_distance_m": 12.0,
            "ego_speed_mps": 20.0,
            "target_speed_mps": 20.0,
            "simulation_time_s": 1.0,
            "target_deceleration_mps2": 10.0,
            "braking": True,
            "trajectory_conflict": False,
            "expected": "DANGER",
        },
        {
            "id": "hard_braking",
            "description": "Short gap with ego braking evidence",
            "initial_distance_m": 7.0,
            "ego_speed_mps": 20.0,
            "target_speed_mps": 15.0,
            "simulation_time_s": 0.0,
            "target_deceleration_mps2": 0.0,
            "braking": True,
            "trajectory_conflict": False,
            "expected": "DANGER",
        },
        {
            "id": "pedestrian_crossing",
            "description": "Pedestrian crosses the simulated vehicle path",
            "initial_distance_m": 8.0,
            "ego_speed_mps": 20.0,
            "target_speed_mps": 18.0,
            "simulation_time_s": 0.0,
            "target_deceleration_mps2": 0.0,
            "braking": False,
            "trajectory_conflict": True,
            "expected": "DANGER",
        },
    ]
    rows: list[dict[str, Any]] = []
    latency_ms: list[float] = []
    confusion = {
        actual: {predicted: 0 for predicted in ("SAFE", "CAUTION", "DANGER")}
        for actual in ("SAFE", "CAUTION", "DANGER")
    }
    for scenario in scenarios:
        elapsed = scenario["simulation_time_s"]
        target_deceleration = scenario["target_deceleration_mps2"]
        target_travel = (
            scenario["target_speed_mps"] * elapsed
            - 0.5 * target_deceleration * elapsed**2
        )
        current_distance = (
            scenario["initial_distance_m"]
            + target_travel
            - scenario["ego_speed_mps"] * elapsed
        )
        target_speed = max(
            0.0, scenario["target_speed_mps"] - target_deceleration * elapsed
        )
        closing_speed = scenario["ego_speed_mps"] - target_speed
        started = time.perf_counter_ns()
        assessment = assess_risk(
            current_distance,
            closing_speed,
            scenario["braking"],
            scenario["trajectory_conflict"],
        )
        latency_ms.append((time.perf_counter_ns() - started) / 1e6)
        explanation = generate_explanation(assessment)
        confusion[scenario["expected"]][assessment.risk_class] += 1
        rows.append(
            {
                **scenario,
                "distance_m": current_distance,
                "closing_speed_mps": closing_speed,
                "ttc_s": assessment.ttc,
                "predicted": assessment.risk_class,
                "factors": list(assessment.factors),
                "explanation": explanation.model_dump(mode="json"),
            }
        )

    correct = sum(confusion[label][label] for label in confusion)
    sample_count = len(rows)
    return {
        "source": "synthetic_physics_based",
        "coordinate_units": {"distance": "metres", "speed": "metres/second"},
        "scenario_count": sample_count,
        "expected_labels": "Predeclared synthetic scenario outcomes; not human-labelled road data.",
        "scenario_consistency": correct / sample_count if sample_count else None,
        "confusion_matrix": confusion,
        "mean_assessment_latency_ms": statistics.mean(latency_ms),
        "scenarios": rows,
        "limitations": [
            "These cases validate deterministic rule consistency only.",
            "The supplied metric values are synthetic simulation state, not measured video distances.",
            "No real-world risk accuracy or false-alarm rate is inferred.",
        ],
    }


def evaluate_visual_alert_scenarios() -> dict[str, Any]:
    crossing_time = 2.0
    predictions = [
        TrajectoryPrediction(
            track_id=10,
            horizon_seconds=1.0,
            predicted_positions=[(500.0, 500.0)],
            predicted_trajectory=[
                PredictedTrajectoryPoint(timestamp=crossing_time, x=500.0, y=500.0)
            ],
            observation_timestamp=1.0,
        ),
        TrajectoryPrediction(
            track_id=20,
            horizon_seconds=1.0,
            predicted_positions=[(505.0, 500.0)],
            predicted_trajectory=[
                PredictedTrajectoryPoint(timestamp=crossing_time, x=505.0, y=500.0)
            ],
            observation_timestamp=1.0,
        ),
    ]
    tracks = (
        {
            "track_id": 10,
            "class": "car",
            "bbox": [450.0, 650.0, 550.0, 850.0],
            "confidence": 1.0,
            "center": [500.0, 750.0],
            "velocity": [0.0, -50.0],
            "speed_unit": "pixels/second",
            "status": "active",
            "missed_frames": 0,
        },
        {
            "track_id": 20,
            "class": "car",
            "bbox": [400.0, 450.0, 600.0, 550.0],
            "confidence": 1.0,
            "center": [500.0, 500.0],
            "velocity": [50.0, 0.0],
            "speed_unit": "pixels/second",
            "status": "active",
            "missed_frames": 0,
        },
    )
    conflict = assess_image_space_prediction_conflict(1000, 1000, predictions)
    conflict_advice = generate_dashboard_advice(
        conflict,
        frame_id=12,
        source_timestamp=1.0,
        tracked_objects=tracks,
        predictions=tuple(
            prediction.model_dump(mode="json") for prediction in predictions
        ),
    )

    occluded_track = {
        "track_id": 30,
        "class": "truck",
        "bbox": [350.0, 500.0, 650.0, 950.0],
        "confidence": 0.9,
        "center": [500.0, 725.0],
        "velocity": [0.0, 0.0],
        "timestamp": 1.0,
        "last_seen_timestamp": 1.0,
        "status": "occluded",
        "missed_frames": 2,
    }
    occlusion_assessment = assess_frame_risk(
        1000, 1000, (occluded_track,), source_timestamp=1.2
    )
    occlusion_advice = generate_dashboard_advice(
        occlusion_assessment,
        frame_id=13,
        source_timestamp=1.2,
        tracked_objects=(occluded_track,),
    )
    dropout_assessment = assess_frame_risk(1000, 1000, ())
    dropout_advice = generate_dashboard_advice(
        dropout_assessment,
        frame_id=14,
        source_timestamp=1.4,
    )

    return {
        "source": "synthetic_physics_based",
        "coordinate_units": "image pixels; relative time in seconds",
        "trajectory_conflict": {
            "risk_level": conflict.get("risk_level"),
            "track_ids": conflict_advice["track_ids"],
            "recommendation": conflict_advice["recommended_action"],
            "explanation": conflict_advice["explanation"],
            "evidence_ids_match": conflict_advice["track_ids"] == [10, 20],
        },
        "temporary_occlusion": {
            "risk_level": occlusion_advice["risk_level"],
            "status": occlusion_advice["status"],
            "track_ids": occlusion_advice["track_ids"],
            "recommendation": occlusion_advice["recommended_action"],
            "uncertainty": occlusion_advice["uncertainty"],
            "evidence_age_seconds": occlusion_assessment["hazards"][0][
                "evidence_age_seconds"
            ],
        },
        "sensor_dropout": {
            "risk_level": dropout_advice["risk_level"],
            "assessment_status": dropout_assessment["status"],
            "recommendation": dropout_advice["recommended_action"],
            "does_not_invent_collision_warning": (
                dropout_advice["risk_level"] == "INSUFFICIENT EVIDENCE"
            ),
        },
    }


def run_synthetic_evaluation(output_path: Path = OUTPUT) -> dict[str, Any]:
    result = {
        "dataset": "synthetic_controlled_scenarios",
        "provenance": "Generated analytically by this script; not a real dataset.",
        "custom_model_training": False,
        "trajectory_prediction": {
            "source": "synthetic_physics_based",
            "method": "constant_velocity",
            "history_points": HISTORY,
            "horizon_seconds": HORIZON_SECONDS,
            "simulation": {
                "frames": FRAME_COUNT,
                "fps": FPS,
                "standard_path_initial_center_px": [450.0, 300.0],
                "constant_velocity_px_per_second": [0.0, 30.0],
                "sudden_braking": {
                    "initial_center_px": [800.0, 300.0],
                    "initial_speed_px_per_second": 60.0,
                    "braking_start_seconds": 6.0,
                    "deceleration_px_per_second_squared": 30.0,
                    "stop_after_seconds": 2.0,
                },
                "cut_in": {
                    "initial_center_px": [450.0, 300.0],
                    "initial_x_px": 450.0,
                    "lateral_shift_px": 300.0,
                    "start_seconds": 5.0,
                    "duration_seconds": 2.0,
                },
                "sensor_dropout_frames": sorted(_missing_frames("sensor_dropout")),
                "temporary_occlusion_frames": sorted(
                    _missing_frames("temporary_occlusion")
                ),
            },
            "scenarios": [
                evaluate_prediction_scenario(scenario) for scenario in SCENARIO_NAMES
            ],
            "units": "pixels for all predicted and target positions",
        },
        "collision_risk": evaluate_risk_scenarios(),
        "explainable_visual_alerts": evaluate_visual_alert_scenarios(),
        "idd": {
            "status": "not_evaluated",
            "reason": "IDD images and annotations are not included or locally available.",
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_synthetic_evaluation(), indent=2))
