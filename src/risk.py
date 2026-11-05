from __future__ import annotations

import math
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
