from __future__ import annotations

from typing import cast

_ADVICE = {
    "SAFE": "SAFE: stable distance; maintain speed and safe following gap",
    "CAUTION": "CAUTION: maintain distance and monitor the closing vehicle",
    "DANGER": "DANGER: slow down immediately and be prepared to stop",
}


def generate_advice(risk_class: str, factors: tuple[str, ...]) -> str:
    if risk_class not in _ADVICE:
        raise ValueError("risk_class must be SAFE, CAUTION, or DANGER")
    if "trajectory conflict" in factors:
        return "DANGER: prepare to stop and avoid the conflicting path"
    if "own vehicle braking detected" in factors:
        return "DANGER: slow down immediately and increase following distance"
    return _ADVICE[risk_class]


def generate_structured_advice(assessment):
    """Compatibility entry point backed by the evidence-grounded XAI module."""
    from .xai import generate_explanation

    return generate_explanation(
        assessment, predicted_conflict="trajectory conflict" in assessment.factors
    )


def generate_dashboard_advice(
    assessment: dict[str, object],
    *,
    frame_id: int,
    source_timestamp: float,
    tracked_objects: tuple[dict[str, object], ...] = (),
    predictions: tuple[dict[str, object], ...] = (),
    minimum_prediction_history: int | None = None,
) -> dict[str, object]:
    """Choose a supported action and attach a structured deterministic explanation."""
    from .xai import generate_dashboard_explanation

    conflicts = cast(list[dict[str, object]], assessment.get("conflicts", []))
    hazards = cast(list[dict[str, object]], assessment.get("hazards", []))
    recently_occluded_hazard_ids = {
        track_id
        for hazard in hazards
        if hazard.get("status") == "occluded"
        and isinstance(hazard.get("missed_frames"), int)
        and 1 <= int(cast(int, hazard.get("missed_frames"))) <= 3
        and isinstance(hazard.get("evidence_age_seconds"), (int, float))
        and float(cast(float, hazard.get("evidence_age_seconds"))) <= 1.0
        if isinstance((track_id := hazard.get("track_id")), int)
    }
    track_ids = sorted(
        {
            track_id
            for conflict in conflicts
            for track_id in (conflict.get("track_a"), conflict.get("track_b"))
            if isinstance(track_id, int)
        }
        | {
            track_id
            for hazard in hazards
            if hazard.get("risk_level") in {"CAUTION", "DANGER"}
            if isinstance((track_id := hazard.get("track_id")), int)
        }
    )
    objects_by_id = {obj.get("track_id"): obj for obj in tracked_objects}
    uncertainties = list(cast(list[str], assessment.get("uncertainty", [])))
    uncertain_track_ids: list[int] = []
    for track_id in track_ids:
        obj = objects_by_id.get(track_id, {})
        status = str(obj.get("status", "active")).lower()
        missed_frames = int(cast(int, obj.get("missed_frames", 0)))
        if track_id in recently_occluded_hazard_ids:
            uncertainties.append(
                f"track {track_id} is recently occluded; the visual warning is limited to CAUTION"
            )
            continue
        if status in {"lost", "terminated"} or missed_frames >= 3:
            uncertain_track_ids.append(track_id)
            uncertainties.append(
                f"track {track_id} is stale or lost (status={status}, missed frames={missed_frames})"
            )

    force_insufficient = bool(uncertain_track_ids)
    risk_level = assessment.get("risk_level")
    assessment_supported = assessment.get("available") is True and risk_level in {
        "SAFE",
        "CAUTION",
        "DANGER",
    }
    if assessment_supported and not force_insufficient:
        if risk_level == "DANGER":
            action = (
                "Reduce speed and prepare to brake if safe; treat this as a visual "
                "hazard warning, not a confirmed collision."
            )
        elif risk_level == "CAUTION":
            action = (
                "Continue monitoring the possible corridor conflict and reduce speed "
                "if the hazard persists."
            )
        else:
            action = (
                "No visual corridor conflict was observed; continue monitoring and "
                "maintain a safe following distance."
            )
        if hazards:
            action_reason = (
                f"The image-space ego-corridor proxy classified this observation as "
                f"{risk_level} from the tracked-object position, corridor overlap, "
                "image extent, and available motion cues."
            )
            advice_status = (
                "visual_hazard_warning"
                if risk_level in {"CAUTION", "DANGER"}
                else "evaluated_visual_proxy"
            )
        else:
            action_reason = (
                f"The image-space proxy classified this observation as {risk_level}; "
                "this is not a calibrated physical risk estimate."
            )
            advice_status = (
                "image_space_proxy"
                if assessment.get("mode") == "image_space_prediction_proxy"
                else "evaluated_visual_proxy"
            )
    else:
        action = (
            "Do not issue a confident collision warning; continue monitoring "
            "and preserve a safe following gap when appropriate."
        )
        if uncertain_track_ids:
            action_reason = (
                "The conflict references stale or lost tracks "
                f"{uncertain_track_ids}; temporal evidence is insufficient for a confident warning."
            )
            advice_status = "uncertain"
        else:
            action_reason = (
                "The risk module returned unavailable, so the system does not issue a "
                "confident collision warning."
            )
            advice_status = "unavailable"
    assessment_for_xai = dict(assessment)
    if uncertainties:
        assessment_for_xai["uncertainty"] = sorted(set(uncertainties))
    explanation = generate_dashboard_explanation(
        assessment_for_xai,
        recommended_action=action,
        action_reason=action_reason,
        frame_id=frame_id,
        source_timestamp=source_timestamp,
        tracked_objects=tracked_objects,
        predictions=predictions,
        minimum_prediction_history=minimum_prediction_history,
        force_insufficient_evidence=force_insufficient,
    )
    result = explanation.model_dump(mode="json")
    result.update(
        {
            "status": advice_status,
            "track_ids": track_ids,
            "evidence": conflicts if conflicts else hazards,
            "hazards": hazards,
            "missing_evidence": result["unavailable_evidence"],
        }
    )
    return result


def evaluate_advice(
    expected_risk: str,
    factors: tuple[str, ...],
    expected_factor: str,
    expected_action: str,
) -> dict[str, object]:
    advice = generate_advice(expected_risk, factors)
    correct_risk = advice.upper().startswith(expected_risk)
    factor_ok = (
        expected_factor.lower() in " ".join(factors).lower()
        or expected_factor.lower() in advice.lower()
    )
    action_ok = expected_action.lower() in advice.lower()
    return {
        "advice": advice,
        "risk_mention": bool(correct_risk),
        "factor_included": factor_ok,
        "action_correct": action_ok,
        "consistent": factor_ok and action_ok,
    }
