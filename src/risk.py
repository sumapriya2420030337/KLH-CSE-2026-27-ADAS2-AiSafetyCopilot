from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TriggeredRule:
    reason_code: str
    description: str
    threshold: str
    value: float | None = None
    unit: str = ""


@dataclass(frozen=True)
class RiskAssessment:
    risk_class: str
    ttc: float | None
    relative_distance: float
    relative_velocity: float
    braking: bool
    factors: tuple[str, ...]
    risk_score: float = 0.0
    triggered_rules: tuple[TriggeredRule, ...] = ()
    uncertainty: tuple[str, ...] = ()


@dataclass(frozen=True)
class RiskThresholds:
    ttc_danger_s: float = 2.0
    ttc_caution_s: float = 4.0
    closing_velocity_caution_mps: float = 2.0
    closing_velocity_danger_mps: float = 7.0
    distance_caution_m: float = 20.0
    distance_danger_m: float = 10.0


def assess_image_space_prediction_conflict(
    frame_width: int,
    frame_height: int,
    predictions: list[Any],
) -> dict[str, Any]:
    """Derive a clearly labelled image-space proxy from predicted paths.

    This method must not be interpreted as physical TTC or collision probability.
    A conflict is reported only when two predicted centres are within 1.5% of the
    shorter source-frame dimension at the same future timestamp.
    """
    threshold_px = 0.015 * min(frame_width, frame_height)
    trajectories: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    for prediction in predictions:
        for record in prediction.predicted_trajectory:
            trajectories.append(
                {
                    "track_id": prediction.track_id,
                    "timestamp": record.timestamp,
                    "x": record.x,
                    "y": record.y,
                }
            )
    for index, first in enumerate(trajectories):
        for second in trajectories[index + 1 :]:
            if first["track_id"] == second["track_id"]:
                continue
            if abs(first["timestamp"] - second["timestamp"]) > 1e-3:
                continue
            distance = math.hypot(first["x"] - second["x"], first["y"] - second["y"])
            if distance <= threshold_px:
                conflicts.append(
                    {
                        "track_a": first["track_id"],
                        "track_b": second["track_id"],
                        "timestamp": first["timestamp"],
                        "distance_px": distance,
                    }
                )
    if conflicts:
        return {
            "available": True,
            "mode": "image_space_prediction_proxy",
            "risk_level": "DANGER",
            "units": "pixels; relative timestamps in seconds",
            "factors": ["predicted trajectory conflict"],
            "conflicts": conflicts[:10],
            "threshold": {
                "proximity_px": threshold_px,
                "description": "1.5% of shorter source-frame dimension",
            },
            "uncertainty": ["Not a physical TTC or calibrated collision probability."],
        }
    return {
        "available": False,
        "mode": "unavailable",
        "risk_level": None,
        "units": None,
        "factors": [],
        "conflicts": [],
        "uncertainty": [
            "No real-world calibrated distance, closing speed, TTC, or predicted trajectory conflict was available."
        ],
    }


_ROAD_USER_CLASSES = {
    "person",
    "bicycle",
    "motorcycle",
    "car",
    "bus",
    "truck",
}


def _corridor_half_width(frame_width: int, y: float, frame_height: int) -> float:
    """Approximate the central driving corridor with a lower-frame trapezoid."""
    top = 0.45 * frame_height
    progress = min(1.0, max(0.0, (y - top) / max(1.0, frame_height - top)))
    return frame_width * (0.08 + 0.24 * progress)


def _point_in_corridor(x: float, y: float, frame_width: int, frame_height: int) -> bool:
    if y < 0.45 * frame_height or y > frame_height:
        return False
    return abs(x - frame_width / 2.0) <= _corridor_half_width(
        frame_width, y, frame_height
    )


def assess_frame_risk(
    frame_width: int,
    frame_height: int,
    tracked_objects: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]] = (),
    source_timestamp: float | None = None,
) -> dict[str, Any]:
    """Assess visual hazards against an explicitly approximate ego corridor.

    The proxy uses a lower-frame trapezoid centered on the camera. It is not a
    lane detector, calibrated ego path, physical distance estimate, or TTC.
    """
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame dimensions must be positive")

    predictions_by_track: dict[int, list[Mapping[str, Any]]] = {}
    for prediction in predictions:
        track_id = prediction.get("track_id")
        if isinstance(track_id, int):
            predictions_by_track.setdefault(track_id, []).append(prediction)

    evaluated: list[dict[str, Any]] = []
    hazards: list[dict[str, Any]] = []
    factors: list[str] = []
    active_track_count = 0
    for tracked in tracked_objects:
        track_id = tracked.get("track_id")
        class_name = tracked.get("class", tracked.get("class_name"))
        status = tracked.get("status", "active")
        missed_frames = tracked.get("missed_frames", 0)
        active = status == "active" and missed_frames == 0
        recently_occluded = (
            status == "occluded"
            and isinstance(missed_frames, int)
            and 1 <= missed_frames <= 3
        )
        if (
            not isinstance(track_id, int)
            or not isinstance(class_name, str)
            or class_name.lower() not in _ROAD_USER_CLASSES
            or not (active or recently_occluded)
        ):
            continue

        raw_box = tracked.get("bbox")
        if not isinstance(raw_box, Sequence) or isinstance(raw_box, (str, bytes)):
            continue
        if len(raw_box) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(value) for value in raw_box)
        except (TypeError, ValueError):
            continue
        if (
            not all(math.isfinite(value) for value in (x1, y1, x2, y2))
            or x2 <= x1
            or y2 <= y1
        ):
            continue
        observed_at = tracked.get("last_seen_timestamp", tracked.get("timestamp"))
        evidence_age: float | None = None
        if recently_occluded and isinstance(observed_at, (int, float)):
            current_time = (
                source_timestamp if source_timestamp is not None else observed_at
            )
            if (
                not isinstance(current_time, (int, float))
                or not math.isfinite(current_time)
                or current_time < observed_at
            ):
                continue
            evidence_age = current_time - observed_at
            if evidence_age > 1.0:
                continue
        if active:
            active_track_count += 1

        box_width = x2 - x1
        box_height = y2 - y1
        bottom = min(float(frame_height), max(0.0, y2))
        corridor_half_width = _corridor_half_width(frame_width, bottom, frame_height)
        corridor_left = frame_width / 2.0 - corridor_half_width
        corridor_right = frame_width / 2.0 + corridor_half_width
        horizontal_overlap = max(0.0, min(x2, corridor_right) - max(x1, corridor_left))
        overlap_fraction = horizontal_overlap / box_width
        current_overlap = bottom >= 0.45 * frame_height and overlap_fraction >= 0.2
        area_fraction = min(1.0, box_width * box_height / (frame_width * frame_height))
        velocity = tracked.get("velocity")
        vertical_velocity = 0.0
        if (
            isinstance(velocity, Sequence)
            and not isinstance(velocity, (str, bytes))
            and len(velocity) == 2
        ):
            try:
                vertical_velocity = float(velocity[1])
            except (TypeError, ValueError):
                vertical_velocity = 0.0
        downward_motion = math.isfinite(vertical_velocity) and vertical_velocity >= max(
            8.0, frame_height * 0.015
        )

        predicted_conflict = False
        conflict_horizon: float | None = None
        for prediction in predictions_by_track.get(track_id, []):
            trajectory = prediction.get("predicted_trajectory", [])
            observation_time = prediction.get("observation_timestamp")
            if not isinstance(trajectory, Sequence) or isinstance(
                trajectory, (str, bytes)
            ):
                continue
            if not isinstance(observation_time, (int, float)):
                observation_time = tracked.get("timestamp")
            for point in trajectory:
                if not isinstance(point, Mapping):
                    continue
                x, y, point_time = (
                    point.get("x"),
                    point.get("y"),
                    point.get("timestamp"),
                )
                if (
                    not isinstance(x, (int, float))
                    or not isinstance(y, (int, float))
                    or not isinstance(point_time, (int, float))
                    or not isinstance(observation_time, (int, float))
                ):
                    continue
                if not (
                    math.isfinite(x)
                    and math.isfinite(y)
                    and math.isfinite(point_time)
                    and math.isfinite(observation_time)
                ):
                    continue
                horizon = point_time - observation_time
                if horizon <= 0.0:
                    continue
                if _point_in_corridor(x, y, frame_width, frame_height) and (
                    conflict_horizon is None or horizon < conflict_horizon
                ):
                    predicted_conflict = True
                    conflict_horizon = horizon

        object_factors: list[str] = []
        if current_overlap:
            object_factors.append("current_visual_corridor_overlap")
        if predicted_conflict:
            object_factors.append("predicted_path_enters_visual_corridor")
        if area_fraction >= 0.12:
            object_factors.append("large_image_extent")
        if downward_motion:
            object_factors.append("downward_image_motion")
        if recently_occluded:
            object_factors.append("recently_occluded_track")

        potential_hazard = current_overlap or predicted_conflict
        visually_close = bottom >= 0.75 * frame_height
        danger = (
            potential_hazard
            and current_overlap
            and visually_close
            and (
                area_fraction >= 0.12
                or (downward_motion and box_height / frame_height >= 0.2)
                or (
                    predicted_conflict
                    and conflict_horizon is not None
                    and conflict_horizon <= 1.0
                    and downward_motion
                )
            )
        )
        object_risk = (
            "DANGER" if danger and active else "CAUTION" if potential_hazard else "SAFE"
        )
        item: dict[str, Any] = {
            "track_id": track_id,
            "class": class_name,
            "bbox": [x1, y1, x2, y2],
            "confidence": tracked.get("confidence"),
            "status": status,
            "missed_frames": missed_frames,
            "evidence_age_seconds": evidence_age,
            "current_corridor_overlap": current_overlap,
            "corridor_overlap_fraction": overlap_fraction,
            "image_area_fraction": area_fraction,
            "risk_level": object_risk,
            "factors": object_factors,
            "image_motion_cue": (
                "downward_image_motion_consistent_with_approach"
                if downward_motion
                else "direction_unavailable_from_current_image_motion"
            ),
            "predicted_corridor_conflict": predicted_conflict,
            "predicted_conflict_horizon_seconds": conflict_horizon,
        }
        evaluated.append(item)
        if potential_hazard:
            hazards.append(item)
            factors.extend(object_factors)

    if not evaluated or (active_track_count == 0 and not hazards):
        return {
            "available": False,
            "status": "unavailable",
            "mode": "image_space_ego_corridor_proxy",
            "risk_level": None,
            "units": "image pixels and relative seconds; no physical units",
            "physical_risk_available": False,
            "factors": [],
            "hazards": [],
            "evaluated_objects": [],
            "uncertainty": [
                (
                    "No current active vehicle or pedestrian track was available for corridor assessment."
                    if not evaluated
                    else "Only stale or occluded tracks were available and none supported a current corridor warning."
                )
            ],
        }

    risk_level = (
        "DANGER"
        if any(item["risk_level"] == "DANGER" for item in hazards)
        else "CAUTION" if hazards else "SAFE"
    )
    if not factors:
        factors.append("no_visual_corridor_overlap_observed")
    uncertainty = [
        "The corridor is a camera-centered image-space proxy, not detected lane boundaries or a validated ego path.",
        "Image-space motion cannot reliably distinguish oncoming traffic from ego-camera motion.",
        "Physical distance, relative speed, collision probability, and TTC are unavailable without calibration.",
    ]
    for hazard in hazards:
        if hazard["status"] == "occluded":
            uncertainty.append(
                f"Track {hazard['track_id']} is occluded; its last observed box was retained for a precautionary warning."
            )
    return {
        "available": True,
        "status": "evaluated_visual_proxy",
        "mode": "image_space_ego_corridor_proxy",
        "risk_level": risk_level,
        "units": "image pixels and relative seconds; no physical units",
        "physical_risk_available": False,
        "factors": list(dict.fromkeys(factors)),
        "hazards": hazards,
        "evaluated_objects": evaluated,
        "ego_corridor": {
            "shape": "camera-centered lower-frame trapezoid",
            "top_y_fraction": 0.45,
            "half_width_fraction_at_top": 0.08,
            "half_width_fraction_at_bottom": 0.32,
        },
        "uncertainty": uncertainty,
    }


def assess_risk(
    distance_m: float,
    relative_velocity_mps: float,
    braking: bool,
    lane_conflict: bool = False,
    thresholds: RiskThresholds | None = None,
) -> RiskAssessment:
    """Assess closing risk. Positive relative velocity means the gap is closing."""
    if not isinstance(distance_m, (int, float)) or distance_m < 0:
        raise TypeError("distance_m must be a finite non-negative number")
    if not isinstance(relative_velocity_mps, (int, float)):
        raise TypeError("relative_velocity_mps must be a finite number")
    if not math.isfinite(distance_m) or not math.isfinite(relative_velocity_mps):
        raise ValueError("risk inputs must be finite")
    thresholds = thresholds or RiskThresholds()
    closing_speed = max(0.0, relative_velocity_mps)
    ttc = distance_m / closing_speed if closing_speed > 1e-6 else None
    factors: list[str] = []
    rules: list[TriggeredRule] = []
    if lane_conflict:
        factors.append("trajectory conflict")
        rules.append(
            TriggeredRule(
                "TRAJECTORY_CONFLICT",
                "Predicted path conflict",
                "lane_conflict == true",
                1.0,
                "boolean",
            )
        )
    if closing_speed >= thresholds.closing_velocity_caution_mps:
        factors.append("closing speed")
        rules.append(
            TriggeredRule(
                "CLOSING_SPEED",
                "Closing speed exceeds caution threshold",
                f"closing_speed >= {thresholds.closing_velocity_caution_mps} m/s",
                closing_speed,
                "m/s",
            )
        )
    if braking:
        factors.append("own vehicle braking detected")
        rules.append(
            TriggeredRule(
                "BRAKING_DETECTED",
                "Braking/deceleration indicator is active",
                "braking == true",
                1.0,
                "boolean",
            )
        )
    if ttc is not None and ttc <= thresholds.ttc_danger_s:
        factors.append("dangerous TTC")
        rules.append(
            TriggeredRule(
                "TTC_DANGER",
                "TTC is at or below danger threshold",
                f"ttc <= {thresholds.ttc_danger_s} s",
                ttc,
                "s",
            )
        )
    elif ttc is not None and ttc <= thresholds.ttc_caution_s:
        factors.append("elevated TTC")
        rules.append(
            TriggeredRule(
                "TTC_CAUTION",
                "TTC is at or below caution threshold",
                f"ttc <= {thresholds.ttc_caution_s} s",
                ttc,
                "s",
            )
        )

    danger = (
        lane_conflict
        or (ttc is not None and ttc <= thresholds.ttc_danger_s)
        or (
            distance_m <= thresholds.distance_danger_m
            and closing_speed >= thresholds.closing_velocity_danger_mps
        )
        or (braking and ttc is not None and ttc <= thresholds.ttc_caution_s)
    )
    caution = not danger and (
        (ttc is not None and ttc <= thresholds.ttc_caution_s)
        or closing_speed >= thresholds.closing_velocity_caution_mps
        or distance_m <= thresholds.distance_caution_m
        or braking
    )
    risk = "DANGER" if danger else "CAUTION" if caution else "SAFE"
    if risk == "SAFE":
        factors.append("stable distance")
    return RiskAssessment(
        risk,
        ttc,
        distance_m,
        relative_velocity_mps,
        braking,
        tuple(factors),
        risk_score={"SAFE": 0.2, "CAUTION": 0.6, "DANGER": 0.9}[risk],
        triggered_rules=tuple(rules),
        uncertainty=tuple(
            ["stable closing speed not directly observed"]
            if closing_speed == 0.0
            else []
        ),
    )
