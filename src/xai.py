from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

try:
    from dotenv import load_dotenv as _load_dotenv
except ImportError:  # pragma: no cover - dependency is declared in requirements.txt
    _load_dotenv = None  # type: ignore[assignment]

from .risk import RiskAssessment

if _load_dotenv is not None:
    _load_dotenv()


class ExplanationEvidence(BaseModel):
    code: str
    description: str
    value: float | None = None
    unit: str = ""
    threshold: str = ""


class SafetyExplanation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    risk_level: str
    reason_codes: list[str]
    evidence: list[ExplanationEvidence]
    explanation: str
    recommended_action: str
    uncertainty: list[str]
    generation_method: str


class DashboardSafetyExplanation(BaseModel):
    """Auditable per-observation explanation serialized by the jobs API."""

    risk_level: str
    assessment_risk_level: str | None
    assessment_status: str
    assessment_mode: str
    risk_factors: list[str]
    recommended_action: str
    reason: str
    explanation: str
    object_evidence: list[dict[str, Any]]
    motion_evidence: list[dict[str, Any]]
    trajectory_evidence: list[dict[str, Any]]
    prediction_status: str
    frame_id: int
    timestamp: float
    uncertainty: list[str]
    unavailable_evidence: list[str]
    generation_method: str = "deterministic_fallback"


def _object_evidence(
    tracked_objects: Sequence[Mapping[str, Any]],
    relevant_track_ids: set[int],
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for obj in tracked_objects:
        track_id = obj.get("track_id")
        if not isinstance(track_id, int) or (
            relevant_track_ids and track_id not in relevant_track_ids
        ):
            continue
        item: dict[str, Any] = {"track_id": track_id}
        for key in (
            "class",
            "class_name",
            "bbox",
            "confidence",
            "status",
            "missed_frames",
        ):
            if key in obj and obj[key] is not None:
                item[key] = obj[key]
        evidence.append(item)
    return evidence


def _motion_evidence(
    tracked_objects: Sequence[Mapping[str, Any]],
    relevant_track_ids: set[int],
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for obj in tracked_objects:
        track_id = obj.get("track_id")
        if not isinstance(track_id, int) or (
            relevant_track_ids and track_id not in relevant_track_ids
        ):
            continue
        motion: dict[str, Any] = {"track_id": track_id}
        for key in (
            "timestamp",
            "center",
            "velocity",
            "speed",
            "speed_unit",
            "acceleration",
            "trajectory_history",
        ):
            if key in obj and obj[key] is not None:
                motion[key] = obj[key]
        if len(motion) > 1:
            evidence.append(motion)
    return evidence


def _trajectory_evidence(
    predictions: Sequence[Mapping[str, Any]],
    relevant_track_ids: set[int],
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for prediction in predictions:
        track_id = prediction.get("track_id")
        if not isinstance(track_id, int) or (
            relevant_track_ids and track_id not in relevant_track_ids
        ):
            continue
        item: dict[str, Any] = {"track_id": track_id}
        for key in (
            "method",
            "horizon_seconds",
            "coordinate_units",
            "observation_frame_id",
            "observation_timestamp",
            "predicted_trajectory",
        ):
            if key in prediction and prediction[key] is not None:
                item[key] = prediction[key]
        evidence.append(item)
    return evidence


def generate_dashboard_explanation(
    assessment: Mapping[str, Any],
    *,
    recommended_action: str,
    action_reason: str,
    frame_id: int,
    source_timestamp: float,
    tracked_objects: Sequence[Mapping[str, Any]] = (),
    predictions: Sequence[Mapping[str, Any]] = (),
    minimum_prediction_history: int | None = None,
    force_insufficient_evidence: bool = False,
) -> DashboardSafetyExplanation:
    """Explain a frame's recommendation only from its serialized assessment evidence."""
    conflicts = assessment.get("conflicts", [])
    if not isinstance(conflicts, list):
        conflicts = []
    hazards = assessment.get("hazards", [])
    if not isinstance(hazards, list):
        hazards = []
    relevant_track_ids = {
        track_id
        for conflict in conflicts
        if isinstance(conflict, Mapping)
        for track_id in (conflict.get("track_a"), conflict.get("track_b"))
        if isinstance(track_id, int)
    }
    relevant_track_ids.update(
        track_id
        for hazard in hazards
        if isinstance(hazard, Mapping)
        and hazard.get("risk_level") in {"CAUTION", "DANGER"}
        if isinstance((track_id := hazard.get("track_id")), int)
    )

    object_evidence = _object_evidence(tracked_objects, relevant_track_ids)
    motion_evidence = _motion_evidence(tracked_objects, relevant_track_ids)
    trajectory_evidence = _trajectory_evidence(predictions, relevant_track_ids)
    prediction_track_ids = {
        track_id
        for prediction in predictions
        if isinstance((track_id := prediction.get("track_id")), int)
    }
    no_prediction_objects = [
        obj
        for obj in tracked_objects
        if isinstance(obj.get("track_id"), int)
        and obj.get("track_id") not in prediction_track_ids
    ]
    history_gaps: list[str] = []
    for obj in no_prediction_objects:
        history = obj.get("trajectory_history")
        observed_count = len(history) if isinstance(history, (list, tuple)) else 0
        if (
            minimum_prediction_history is not None
            and minimum_prediction_history > 0
            and observed_count < minimum_prediction_history
        ):
            class_name = obj.get("class", obj.get("class_name", "tracked object"))
            history_gaps.append(
                f"{class_name} (ID: {obj['track_id']}) has {observed_count} "
                f"history observation(s); the predictor requires at least "
                f"{minimum_prediction_history}"
            )
    if trajectory_evidence and not no_prediction_objects:
        prediction_status = "available"
    elif history_gaps:
        prediction_status = "insufficient_tracking_history"
    elif no_prediction_objects:
        prediction_status = "no_prediction_record"
    else:
        prediction_status = "no_tracked_object_prediction"
    assessment_level = assessment.get("risk_level")
    assessment_level = assessment_level if isinstance(assessment_level, str) else None
    assessment_status = str(assessment.get("status", "unavailable"))
    assessment_mode = str(assessment.get("mode", "unavailable"))
    raw_factors = assessment.get("factors", [])
    risk_factors = (
        [factor for factor in raw_factors if isinstance(factor, str)]
        if isinstance(raw_factors, (list, tuple))
        else []
    )
    raw_uncertainty = assessment.get("uncertainty", [])
    uncertainty = (
        [item for item in raw_uncertainty if isinstance(item, str)]
        if isinstance(raw_uncertainty, (list, tuple))
        else []
    )
    for obj in tracked_objects:
        track_id = obj.get("track_id")
        if not isinstance(track_id, int) or (
            relevant_track_ids and track_id not in relevant_track_ids
        ):
            continue
        missed_frames = obj.get("missed_frames")
        status = obj.get("status")
        if isinstance(missed_frames, int) and missed_frames > 0:
            uncertainty.append(
                f"track {track_id} has {missed_frames} missed detection frame(s)"
            )
        if isinstance(status, str) and status.lower() in {
            "lost",
            "terminated",
            "occluded",
            "unstable",
        }:
            uncertainty.append(f"track {track_id} status is {status}")
    unavailable_evidence = [
        "camera calibration and a validated ego-vehicle path",
        "detected lane boundaries; the visual corridor is camera-centered",
        "calibrated real-world distance and relative speed",
        "validated physical time-to-collision",
        "calibrated prediction confidence is not supplied by the baseline predictor",
    ]
    uncertainty.extend(history_gaps)

    insufficient = (
        force_insufficient_evidence or assessment.get("available") is not True
    )
    if insufficient:
        risk_level = "INSUFFICIENT EVIDENCE"
        if not trajectory_evidence and not hazards:
            unavailable_evidence.append(
                "a relevant predicted trajectory or supported path-conflict measurement"
            )
        observed_details: list[str] = []
        for item in object_evidence:
            label = item.get("class", item.get("class_name", "tracked object"))
            detail = f"{label} (ID: {item['track_id']})"
            confidence = item.get("confidence")
            if isinstance(confidence, (int, float)):
                detail += f" with detector confidence {confidence:.3f}"
            observed_details.append(detail)
        for item in motion_evidence:
            center = item.get("center")
            velocity = item.get("velocity")
            if (
                isinstance(center, (list, tuple))
                and len(center) == 2
                and all(isinstance(value, (int, float)) for value in center)
            ):
                position_detail = f"center ({center[0]:.1f}, {center[1]:.1f}) pixels"
                if (
                    isinstance(velocity, (list, tuple))
                    and len(velocity) == 2
                    and all(isinstance(value, (int, float)) for value in velocity)
                ):
                    position_detail += (
                        f" and observed image-space velocity "
                        f"({velocity[0]:.2f}, {velocity[1]:.2f}) pixels/second"
                    )
                observed_details.append(f"track {item['track_id']} {position_detail}")
        observed_text = (
            f"Observed evidence: {'; '.join(observed_details)}. "
            if observed_details
            else "No tracked-object evidence is available for this observation. "
        )
        prediction_details = [
            f"track {item['track_id']} has a {item.get('method', 'unspecified')} "
            f"image-space prediction over {item.get('horizon_seconds', 'unspecified')} seconds"
            for item in trajectory_evidence
        ]
        prediction_text = (
            f"Prediction evidence: {'; '.join(prediction_details)}. "
            if prediction_details
            else "No predicted trajectory is available. "
        )
        if history_gaps:
            prediction_text += (
                "The known prediction blocker is insufficient tracking history: "
                + "; ".join(history_gaps)
                + ". "
            )
        elif no_prediction_objects:
            prediction_text += (
                "No prediction record was emitted for the tracked object(s); "
                "the result does not identify a more specific predictor cause. "
            )
        missing = "; ".join(dict.fromkeys(uncertainty + unavailable_evidence))
        explanation = (
            f"At source frame {frame_id} ({source_timestamp:.3f} seconds), the available "
            f"evidence does not support a reliable collision-risk conclusion. "
            f"No confident collision-risk conclusion is available. {observed_text}"
            f"{prediction_text}{action_reason} Missing evidence: {missing}."
        )
        reason = action_reason
    elif assessment_mode == "image_space_ego_corridor_proxy":
        risk_level = assessment_level or "INSUFFICIENT EVIDENCE"
        relevant_hazards = [
            hazard
            for hazard in hazards
            if isinstance(hazard, Mapping)
            and (not relevant_track_ids or hazard.get("track_id") in relevant_track_ids)
        ]
        if relevant_hazards:
            hazard_details: list[str] = []
            for hazard in relevant_hazards:
                track_id = hazard.get("track_id")
                label = hazard.get("class", "tracked road user")
                detail = f"{label} (ID: {track_id})"
                confidence = hazard.get("confidence")
                if isinstance(confidence, (int, float)):
                    detail += f" with detector confidence {confidence:.3f}"
                box = hazard.get("bbox")
                if isinstance(box, (list, tuple)) and len(box) == 4:
                    detail += (
                        f" at image-space box "
                        f"({box[0]:.1f}, {box[1]:.1f}, {box[2]:.1f}, {box[3]:.1f}) pixels"
                    )
                if hazard.get("status") == "occluded":
                    missed = hazard.get("missed_frames", "unknown")
                    age = hazard.get("evidence_age_seconds")
                    detail += f"; recently occluded for {missed} processed frame(s)"
                    if isinstance(age, (int, float)):
                        detail += f", last observed {age:.3f} seconds ago"
                item_factors = hazard.get("factors", [])
                if isinstance(item_factors, (list, tuple)) and item_factors:
                    detail += (
                        f"; factors: {', '.join(str(item) for item in item_factors)}"
                    )
                if hazard.get("image_motion_cue") == (
                    "downward_image_motion_consistent_with_approach"
                ):
                    detail += (
                        "; downward image motion is consistent with approach but "
                        "does not establish oncoming direction"
                    )
                hazard_details.append(detail)
            observed = "; ".join(hazard_details)
        else:
            observed = "No evaluated tracked object overlapped the approximate visual corridor."
        if history_gaps:
            prediction_limit = (
                " Trajectory prediction is unavailable because of insufficient "
                "tracking history: " + "; ".join(history_gaps) + "."
            )
        elif no_prediction_objects:
            prediction_limit = (
                " No trajectory prediction record was emitted for every current "
                "tracked object."
            )
        else:
            prediction_limit = ""
        factors_text = ", ".join(risk_factors) or "no additional risk factors"
        assessment_description = (
            "visual hazard warning"
            if risk_level in {"CAUTION", "DANGER"}
            else "visual corridor screening result"
        )
        reason = (
            f"The camera-centered image-space corridor proxy classified this frame "
            f"as {risk_level} from {factors_text}. {observed}{prediction_limit}"
        )
        explanation = (
            f"At source frame {frame_id} ({source_timestamp:.3f} seconds), the visual "
            f"hazard assessment is {risk_level}. {observed} "
            f"{prediction_limit} "
            f"The recommendation is: {recommended_action} This is an image-space "
            f"{assessment_description}, not a confirmed physical collision or calibrated "
            "TTC. The assumed camera-centered corridor may not match the true lane, "
            "and image motion alone cannot establish whether a vehicle is oncoming."
        )
    else:
        risk_level = assessment_level or "INSUFFICIENT EVIDENCE"
        conflict = (
            conflicts[0] if conflicts and isinstance(conflicts[0], Mapping) else {}
        )
        distance = conflict.get("distance_px")
        future_timestamp = conflict.get("timestamp")
        track_ids = sorted(relevant_track_ids)
        track_names = []
        for track_id in track_ids:
            matching = next(
                (obj for obj in tracked_objects if obj.get("track_id") == track_id),
                {},
            )
            name = matching.get("class", matching.get("class_name"))
            track_names.append(
                f"{name} (ID: {track_id})"
                if isinstance(name, str)
                else f"tracked object (ID: {track_id})"
            )
        objects_text = ", ".join(track_names) or "the tracked objects"
        threshold = assessment.get("threshold", {})
        threshold_description = (
            threshold.get("description") if isinstance(threshold, Mapping) else None
        )
        if isinstance(distance, (int, float)) and isinstance(
            future_timestamp, (int, float)
        ):
            conflict_detail = (
                f"Their predicted image-space centres come within {distance:.2f} pixels "
                f"at future relative timestamp {future_timestamp:.3f} seconds"
            )
        else:
            conflict_detail = (
                "Their predicted image-space paths satisfy the configured conflict rule"
            )
        reason = (
            f"The {assessment_mode} assessment marks {assessment_level or 'a conflict'} "
            f"because {conflict_detail}"
            + (
                f" (threshold: {threshold_description})"
                if isinstance(threshold_description, str)
                else ""
            )
            + "."
        )
        explanation = (
            f"At source frame {frame_id} ({source_timestamp:.3f} seconds), predictions for "
            f"{objects_text} indicate a possible path conflict: {conflict_detail[0].lower() + conflict_detail[1:]}. This supports the "
            f"{risk_level} image-space proxy status and the recommendation: "
            f"{recommended_action} This is not a confirmed physical collision; "
            "the available video does not establish ego-vehicle path, real-world distance, "
            "relative speed, or physical time-to-collision."
        )
        uncertainty = list(dict.fromkeys(uncertainty))

    return DashboardSafetyExplanation(
        risk_level=risk_level,
        assessment_risk_level=assessment_level,
        assessment_status=assessment_status,
        assessment_mode=assessment_mode,
        risk_factors=risk_factors,
        recommended_action=recommended_action,
        reason=reason,
        explanation=explanation,
        object_evidence=object_evidence,
        motion_evidence=motion_evidence,
        trajectory_evidence=trajectory_evidence,
        prediction_status=prediction_status,
        frame_id=frame_id,
        timestamp=source_timestamp,
        uncertainty=list(dict.fromkeys(uncertainty)),
        unavailable_evidence=list(dict.fromkeys(unavailable_evidence)),
    )


def deterministic_explanation(
    assessment: RiskAssessment,
    object_id: int | str | None = None,
    predicted_conflict: bool = False,
    observation_age_s: float | None = None,
) -> SafetyExplanation:
    reasons = [rule.reason_code for rule in assessment.triggered_rules]
    evidence = [
        ExplanationEvidence(
            code=rule.reason_code,
            description=rule.description,
            value=rule.value,
            unit=rule.unit,
            threshold=rule.threshold,
        )
        for rule in assessment.triggered_rules
    ]
    uncertainty = list(assessment.uncertainty)
    if observation_age_s is not None and observation_age_s > 1.0:
        uncertainty.append(f"latest observation is {observation_age_s:.2f} s old")
    if predicted_conflict:
        reasons = list(dict.fromkeys(["TRAJECTORY_CONFLICT", *reasons]))

    if assessment.risk_class == "DANGER":
        explanation = (
            "A potential collision risk is indicated by the supplied measurements."
        )
        action = (
            "Reduce speed and prepare to brake as appropriate while avoiding the conflicting path."
            if predicted_conflict
            else "Reduce speed and prepare to brake as appropriate."
        )
    elif assessment.risk_class == "CAUTION":
        explanation = "The vehicle is closing or following at a distance that warrants monitoring."
        action = "Increase following distance when safe and monitor the vehicle ahead."
    else:
        explanation = "The available measurements indicate stable separation."
        action = "Continue monitoring the vehicle ahead."

    if uncertainty:
        explanation += " Some observations are stale or unavailable, so this is decision support only."
    return SafetyExplanation(
        risk_level=assessment.risk_class,
        reason_codes=reasons,
        evidence=evidence,
        explanation=explanation,
        recommended_action=action,
        uncertainty=uncertainty,
        generation_method="deterministic_fallback",
    )


class OpenAICompatibleLLM:
    def __init__(
        self,
        endpoint_env: str = "ADAS_LLM_ENDPOINT",
        key_env: str = "ADAS_LLM_API_KEY",
        model_env: str = "ADAS_LLM_MODEL",
        timeout_s: float = 10.0,
    ) -> None:
        self.endpoint_env = endpoint_env
        self.key_env = key_env
        self.model_env = model_env
        self.timeout_s = timeout_s

    def enabled(self) -> bool:
        return bool(os.getenv(self.endpoint_env) and os.getenv(self.key_env))

    def generate(
        self, structured_input: dict[str, Any], timeout_s: float | None = None
    ) -> str:
        endpoint = os.getenv(self.endpoint_env)
        api_key = os.getenv(self.key_env)
        model = os.getenv(self.model_env, "default")
        if not endpoint or not api_key:
            raise RuntimeError("LLM provider is not configured")
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "Use only supplied evidence. Return JSON matching the requested safety explanation schema. Never change risk_level or invent measurements.",
                },
                {
                    "role": "user",
                    "content": json.dumps(structured_input, sort_keys=True),
                },
            ],
            "temperature": 0,
        }
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(
            request, timeout=timeout_s or self.timeout_s
        ) as response:
            envelope = json.loads(response.read().decode("utf-8"))
        return str(envelope["choices"][0]["message"]["content"])


class GroqLLM:
    """Groq chat-completions provider; credentials and network are optional."""

    def __init__(
        self,
        api_key_env: str = "GROQ_API_KEY",
        model_env: str = "GROQ_MODEL",
        timeout_s: float = 10.0,
    ) -> None:
        self.api_key_env = api_key_env
        self.model_env = model_env
        try:
            timeout_s = float(os.getenv("ADAS_LLM_TIMEOUT_SECONDS", timeout_s))
        except ValueError:
            timeout_s = 10.0
        self.timeout_s = timeout_s

    def enabled(self) -> bool:
        disabled = os.getenv("ADAS_LLM_DISABLED", "false").lower() in {
            "1",
            "true",
            "yes",
        }
        return not disabled and bool(os.getenv(self.api_key_env))

    def generate(
        self, structured_input: dict[str, Any], timeout_s: float | None = None
    ) -> str:
        try:
            from groq import Groq
        except ImportError as exc:
            raise RuntimeError("groq package is not installed") from exc
        api_key = os.getenv(self.api_key_env)
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not configured")
        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model=os.getenv(self.model_env, "openai/gpt-oss-20b"),
            messages=[
                {
                    "role": "system",
                    "content": "Use only supplied evidence. Return JSON matching the requested safety-explanation schema. Do not change risk_level, invent measurements, add object IDs, or add unsupported factors.",
                },
                {
                    "role": "user",
                    "content": json.dumps(structured_input, sort_keys=True),
                },
            ],
            temperature=0,
            timeout=timeout_s or self.timeout_s,
            response_format={"type": "json_object"},
        )
        return str(completion.choices[0].message.content or "")


def _validate_llm_output(output: str, fallback: SafetyExplanation) -> SafetyExplanation:
    try:
        data = json.loads(output)
        candidate = SafetyExplanation.model_validate(data)
    except (json.JSONDecodeError, ValueError, TypeError, KeyError):
        raise ValueError("LLM output is not valid JSON matching the explanation schema")
    if candidate.risk_level != fallback.risk_level:
        raise ValueError("LLM output changed the deterministic risk level")
    allowed_codes = set(fallback.reason_codes)
    if not set(candidate.reason_codes).issubset(allowed_codes):
        raise ValueError("LLM output contains unsupported reason codes")
    allowed_values = {(item.code, item.value, item.unit) for item in fallback.evidence}
    if any(
        (item.code, item.value, item.unit) not in allowed_values
        for item in candidate.evidence
    ):
        raise ValueError("LLM output contains unsupported evidence")
    if candidate.generation_method not in {"llm", "deterministic_fallback"}:
        raise ValueError("LLM output has unsupported generation method")
    if candidate.generation_method != "llm":
        raise ValueError("LLM output must identify itself as LLM-generated")
    return candidate


def generate_explanation(
    assessment: RiskAssessment,
    *,
    object_id: int | str | None = None,
    predicted_conflict: bool = False,
    observation_age_s: float | None = None,
    llm: OpenAICompatibleLLM | None = None,
) -> SafetyExplanation:
    fallback = deterministic_explanation(
        assessment, object_id, predicted_conflict, observation_age_s
    )
    provider = llm or GroqLLM()
    if not provider.enabled():
        return fallback
    structured = {
        "risk_level": fallback.risk_level,
        "reason_codes": fallback.reason_codes,
        "evidence": [item.model_dump() for item in fallback.evidence],
        "uncertainty": fallback.uncertainty,
    }
    try:
        raw = provider.generate(structured)
        return _validate_llm_output(raw, fallback)
    except Exception:  # noqa: BLE001 - SDK errors are provider-version-specific.
        return fallback
