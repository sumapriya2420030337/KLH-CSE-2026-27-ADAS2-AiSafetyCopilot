import json

from src.risk import assess_risk
from src.safety_advice import evaluate_advice, generate_advice
from src.xai import OpenAICompatibleLLM, generate_explanation


class MockLLM(OpenAICompatibleLLM):
    def __init__(self, output: str | Exception):
        self.output = output

    def enabled(self) -> bool:
        return True

    def generate(self, structured_input: dict, timeout_s: float | None = None) -> str:
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


def test_risk_scenarios():
    assert assess_risk(50, 0.5, False).risk_class == "SAFE"
    assert assess_risk(18, 3, False).risk_class == "CAUTION"
    assert assess_risk(12, 8, True).risk_class == "DANGER"
    assert assess_risk(5, 8, True).risk_class == "DANGER"
    assert assess_risk(14, 4, False, True).risk_class == "DANGER"


def test_advice_checks():
    normal = evaluate_advice("SAFE", (), "stable distance", "maintain")
    conflict = evaluate_advice(
        "DANGER", ("trajectory conflict",), "conflict", "prepare to stop"
    )
    assert normal["consistent"] and conflict["consistent"]
    assert generate_advice("CAUTION", ("closing speed",)).startswith("CAUTION")


def test_structured_xai_and_stale_uncertainty():
    result = generate_explanation(assess_risk(18, 3, False), observation_age_s=2.5)
    assert result.risk_level == "CAUTION"
    assert result.reason_codes == ["CLOSING_SPEED"]
    assert any("old" in item for item in result.uncertainty)
    assert result.model_dump()["generation_method"] == "deterministic_fallback"


def test_llm_output_is_validated_and_cannot_change_risk():
    fallback = assess_risk(18, 3, False)
    valid = {
        "risk_level": "CAUTION",
        "reason_codes": ["CLOSING_SPEED"],
        "evidence": [],
        "explanation": "Closing speed and TTC are supplied as evidence.",
        "recommended_action": "Monitor and increase distance when safe.",
        "uncertainty": [],
        "generation_method": "llm",
    }
    result = generate_explanation(fallback, llm=MockLLM(json.dumps(valid)))
    assert result.risk_level == "CAUTION"
    assert result.generation_method == "llm"

    wrong_risk = dict(valid, risk_level="DANGER")
    result = generate_explanation(fallback, llm=MockLLM(json.dumps(wrong_risk)))
    assert result.risk_level == "CAUTION"
    assert result.generation_method == "deterministic_fallback"


def test_llm_failures_and_malformed_output_fallback():
    assessment = assess_risk(50, 0.5, False)
    for provider in (
        MockLLM(TimeoutError("slow")),
        MockLLM("not json"),
        MockLLM(json.dumps({"risk_level": "SAFE"})),
    ):
        result = generate_explanation(assessment, llm=provider)
        assert result.generation_method == "deterministic_fallback"
        assert result.risk_level == "SAFE"


def test_groq_is_disabled_without_credentials(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("ADAS_LLM_DISABLED", "true")
    assessment = assess_risk(50, 0.5, False)
    from src.xai import GroqLLM, generate_explanation

    result = generate_explanation(assessment, llm=GroqLLM())
    assert result.generation_method == "deterministic_fallback"


def test_invalid_measurements_are_rejected():
    import pytest

    with pytest.raises(ValueError):
        assess_risk(float("nan"), 1, False)
    with pytest.raises(ValueError):
        assess_risk(10, float("inf"), False)
