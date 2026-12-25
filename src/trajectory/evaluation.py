from __future__ import annotations

from collections.abc import Sized
from time import perf_counter
from typing import TypedDict, cast

import torch
from torch.utils.data import DataLoader, Dataset

from src.trajectory.lstm_model import TrajectoryLSTM
from src.trajectory.metrics import displacement_errors
from src.trajectory.preprocessing import FeatureNormalizer


class PredictorMetrics(TypedDict):
    ade: float
    fde: float
    average_prediction_time_ms: float


class EvaluationMetrics(TypedDict):
    sample_count: int
    prediction_horizon_seconds: float
    baseline: PredictorMetrics
    lstm: PredictorMetrics


def evaluate_predictors(
    model: TrajectoryLSTM,
    dataset: Dataset[tuple[torch.Tensor, torch.Tensor]],
    prediction_steps: int,
    sampling_rate: float,
    normalizer: FeatureNormalizer | None = None,
) -> EvaluationMetrics:
    """Compare constant-velocity and LSTM predictions on the same held-out windows."""
    if len(cast(Sized, dataset)) == 0:
        raise ValueError("evaluation dataset contains no complete trajectory windows")
    if prediction_steps <= 0 or sampling_rate <= 0:
        raise ValueError("prediction_steps and sampling_rate must be positive")

    device = next(model.parameters()).device
    model_was_training = model.training
    model.eval()
    baseline_predictions: list[torch.Tensor] = []
    lstm_predictions: list[torch.Tensor] = []
    targets_all: list[torch.Tensor] = []
    baseline_seconds = 0.0
    lstm_seconds = 0.0
    sample_count = 0

    if normalizer is None:
        mean = torch.zeros(4, dtype=torch.float32, device=device)
        scale = torch.ones(4, dtype=torch.float32, device=device)
    else:
        mean = torch.as_tensor(normalizer.mean, dtype=torch.float32, device=device)
        scale = torch.as_tensor(normalizer.scale, dtype=torch.float32, device=device)
    steps = (
        torch.arange(1, prediction_steps + 1, dtype=torch.float32, device=device).view(
            1, prediction_steps, 1
        )
        / sampling_rate
    )

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    try:
        with torch.inference_mode():
            for inputs, targets in DataLoader(dataset, batch_size=64):
                inputs = inputs.to(device)
                targets = targets.to(device)
                raw_inputs = inputs * scale + mean
                raw_targets = targets * scale[:2] + mean[:2]

                synchronize()
                started = perf_counter()
                baseline = raw_inputs[:, -1:, :2] + steps * raw_inputs[:, -1:, 2:4]
                synchronize()
                baseline_seconds += perf_counter() - started

                synchronize()
                started = perf_counter()
                lstm = model(inputs, prediction_steps)
                synchronize()
                lstm_seconds += perf_counter() - started
                lstm = lstm * scale[:2] + mean[:2]

                baseline_predictions.append(baseline.cpu())
                lstm_predictions.append(lstm.cpu())
                targets_all.append(raw_targets.cpu())
                sample_count += inputs.shape[0]
    finally:
        model.train(model_was_training)

    targets = torch.cat(targets_all)
    baseline = torch.cat(baseline_predictions)
    lstm = torch.cat(lstm_predictions)
    baseline_ade, baseline_fde = displacement_errors(baseline, targets)
    lstm_ade, lstm_fde = displacement_errors(lstm, targets)
    return {
        "sample_count": sample_count,
        "prediction_horizon_seconds": prediction_steps / sampling_rate,
        "baseline": {
            "ade": baseline_ade,
            "fde": baseline_fde,
            "average_prediction_time_ms": baseline_seconds * 1000 / sample_count,
        },
        "lstm": {
            "ade": lstm_ade,
            "fde": lstm_fde,
            "average_prediction_time_ms": lstm_seconds * 1000 / sample_count,
        },
    }
