from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from src.risk import assess_risk
from src.safety_advice import evaluate_advice

OUT = Path("result/experimental_2026-10-28/safety")
OUT.mkdir(parents=True, exist_ok=True)

SCENARIOS = [
    {
        "id": "normal-1",
        "scenario": "Normal following",
        "distance": 50,
        "relative_velocity": 0.5,
        "braking": False,
        "conflict": False,
        "expected": "SAFE",
    },
    {
        "id": "normal-2",
        "scenario": "Normal following",
        "distance": 35,
        "relative_velocity": 1.0,
        "braking": False,
        "conflict": False,
        "expected": "SAFE",
    },
    {
        "id": "normal-3",
        "scenario": "Normal following",
        "distance": 30,
        "relative_velocity": 1.5,
        "braking": False,
        "conflict": False,
        "expected": "SAFE",
    },
    {
        "id": "normal-4",
        "scenario": "Normal following",
        "distance": 25,
        "relative_velocity": 0,
        "braking": False,
        "conflict": False,
        "expected": "SAFE",
    },
    {
        "id": "closing-1",
        "scenario": "Moderate closing",
        "distance": 18,
        "relative_velocity": 3,
        "braking": False,
        "conflict": False,
        "expected": "CAUTION",
    },
    {
        "id": "closing-2",
        "scenario": "Moderate closing",
        "distance": 22,
        "relative_velocity": 4,
        "braking": False,
        "conflict": False,
        "expected": "CAUTION",
    },
    {
        "id": "closing-3",
        "scenario": "Moderate closing",
        "distance": 15,
        "relative_velocity": 2.5,
        "braking": False,
        "conflict": False,
        "expected": "CAUTION",
    },
    {
        "id": "closing-4",
        "scenario": "Moderate closing",
        "distance": 20,
        "relative_velocity": 2,
        "braking": False,
        "conflict": False,
        "expected": "CAUTION",
    },
    {
        "id": "braking-1",
        "scenario": "Vehicle decelerating",
        "distance": 12,
        "relative_velocity": 8,
        "braking": True,
        "conflict": False,
        "expected": "DANGER",
    },
    {
        "id": "braking-2",
        "scenario": "Vehicle decelerating",
        "distance": 9,
        "relative_velocity": 5,
        "braking": True,
        "conflict": False,
        "expected": "DANGER",
    },
    {
        "id": "braking-3",
        "scenario": "Vehicle decelerating",
        "distance": 8,
        "relative_velocity": 3,
        "braking": True,
        "conflict": False,
        "expected": "DANGER",
    },
    {
        "id": "imminent-1",
        "scenario": "Imminent collision",
        "distance": 5,
        "relative_velocity": 8,
        "braking": True,
        "conflict": False,
        "expected": "DANGER",
    },
    {
        "id": "imminent-2",
        "scenario": "Imminent collision",
        "distance": 3,
        "relative_velocity": 6,
        "braking": True,
        "conflict": False,
        "expected": "DANGER",
    },
    {
        "id": "conflict-1",
        "scenario": "Trajectory conflict",
        "distance": 14,
        "relative_velocity": 4,
        "braking": False,
        "conflict": True,
        "expected": "DANGER",
    },
    {
        "id": "conflict-2",
        "scenario": "Trajectory conflict",
        "distance": 10,
        "relative_velocity": 1,
        "braking": False,
        "conflict": True,
        "expected": "DANGER",
    },
]


def confusion(predictions: list[str], expected: list[str]) -> dict[str, dict[str, int]]:
    labels = ["SAFE", "CAUTION", "DANGER"]
    return {
        actual: {
            predicted: sum(
                a == actual and p == predicted for a, p in zip(expected, predictions)
            )
            for predicted in labels
        }
        for actual in labels
    }


def metrics(matrix: dict[str, dict[str, int]]) -> dict[str, object]:
    labels = ["SAFE", "CAUTION", "DANGER"]
    total = sum(sum(row.values()) for row in matrix.values())
    correct = sum(matrix[label][label] for label in labels)
    per_class = {}
    for label in labels:
        tp = matrix[label][label]
        fp = sum(matrix[a][label] for a in labels if a != label)
        fn = sum(matrix[label][a] for a in labels if a != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp + fn,
        }
    macro_p = statistics.mean(v["precision"] for v in per_class.values())
    macro_r = statistics.mean(v["recall"] for v in per_class.values())
    macro_f1 = statistics.mean(v["f1"] for v in per_class.values())
    false_alarms = sum(matrix["SAFE"][label] for label in ("CAUTION", "DANGER")) / sum(
        matrix["SAFE"].values()
    )
    return {
        "accuracy": correct / total,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "false_alarm_rate_safe_as_non_safe": false_alarms,
        "per_class": per_class,
        "samples": total,
    }


predicted = []
rows = []
times = []
for item in SCENARIOS:
    started = time.perf_counter_ns()
    result = assess_risk(
        item["distance"], item["relative_velocity"], item["braking"], item["conflict"]
    )
    times.append((time.perf_counter_ns() - started) / 1e6)
    predicted.append(result.risk_class)
    rows.append(
        {
            **item,
            "ttc": result.ttc,
            "predicted": result.risk_class,
            "factors": list(result.factors),
        }
    )

matrix = confusion(predicted, [item["expected"] for item in SCENARIOS])
classification = metrics(matrix)
classification["mean_assessment_time_ms"] = statistics.mean(times)
classification["median_assessment_time_ms"] = statistics.median(times)

ADVICE_CASES = [
    ("Normal following", "SAFE", (), "stable distance", "maintain"),
    ("Closing vehicle", "CAUTION", ("closing speed",), "closing", "distance"),
    (
        "Hard braking",
        "DANGER",
        ("own vehicle braking detected",),
        "braking",
        "slow down",
    ),
    (
        "Trajectory conflict",
        "DANGER",
        ("trajectory conflict",),
        "conflict",
        "prepare to stop",
    ),
]
advice_rows = []
advice_times = []
for scenario, risk, factors, factor, action in ADVICE_CASES:
    started = time.perf_counter_ns()
    result = evaluate_advice(risk, factors, factor, action)
    advice_times.append((time.perf_counter_ns() - started) / 1e6)
    advice_rows.append({"scenario": scenario, **result})

advice_summary = {
    "cases": len(advice_rows),
    "risk_mention_correct_pct": 100
    * sum(bool(x["risk_mention"]) for x in advice_rows)
    / len(advice_rows),
    "factor_included_pct": 100
    * sum(bool(x["factor_included"]) for x in advice_rows)
    / len(advice_rows),
    "action_correct_pct": 100
    * sum(bool(x["action_correct"]) for x in advice_rows)
    / len(advice_rows),
    "consistent_pct": 100
    * sum(bool(x["consistent"]) for x in advice_rows)
    / len(advice_rows),
    "mean_generation_time_ms": statistics.mean(advice_times),
    "median_generation_time_ms": statistics.median(advice_times),
}

(OUT / "risk_scenarios.json").write_text(json.dumps(rows, indent=2))
(OUT / "risk_classification.json").write_text(
    json.dumps({"confusion_matrix": matrix, "metrics": classification}, indent=2)
)
(OUT / "advice_results.json").write_text(
    json.dumps({"cases": advice_rows, "summary": advice_summary}, indent=2)
)
print(
    json.dumps({"classification": classification, "advice": advice_summary}, indent=2)
)
