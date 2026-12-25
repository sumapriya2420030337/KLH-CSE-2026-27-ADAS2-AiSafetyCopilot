from __future__ import annotations

import argparse
import json
from collections.abc import Sized
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .dataset import TrajectoryDataset, TrajectoryObservation, load_observations
from .evaluation import evaluate_predictors
from .lstm_model import TrajectoryLSTM
from .metrics import displacement_errors
from .preprocessing import FeatureNormalizer


@dataclass
class TrainingConfig:
    sequence_length: int = 75
    prediction_steps: int = 75
    sampling_rate: float = 25.0
    history_seconds: float = 3.0
    prediction_seconds: float = 3.0
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.0
    learning_rate: float = 1e-3
    batch_size: int = 32
    epochs: int = 20
    seed: int = 42


def _arrays(observations: list, sampling_rate: float) -> list[tuple[str, np.ndarray]]:
    grouped: dict[tuple[str, int], list] = {}
    for observation in observations:
        grouped.setdefault((observation.source_id, observation.track_id), []).append(
            observation
        )
    trajectories: list[tuple[str, np.ndarray]] = []
    max_gap = 1.5 / sampling_rate
    for (source_id, _), values in grouped.items():
        values.sort(key=lambda item: (item.timestamp, item.frame_id))
        segment: list[TrajectoryObservation] = []
        for observation in values:
            if segment and (
                observation.timestamp <= segment[-1].timestamp
                or observation.timestamp - segment[-1].timestamp > max_gap
            ):
                trajectories.append((source_id, _trajectory_values(segment)))
                segment = []
            segment.append(observation)
        if segment:
            trajectories.append((source_id, _trajectory_values(segment)))
    return trajectories


def _trajectory_values(observations: list[TrajectoryObservation]) -> np.ndarray:
    return np.asarray(
        [
            [item.center_x, item.center_y, item.velocity_x, item.velocity_y]
            for item in observations
        ],
        dtype=np.float32,
    )


def _split_tracks(
    trajectories: list[tuple[str, np.ndarray]], seed: int
) -> tuple[list[np.ndarray], ...]:
    by_source: dict[str, list[np.ndarray]] = {}
    for source, trajectory in trajectories:
        by_source.setdefault(source, []).append(trajectory)
    if len(by_source) < 3:
        raise ValueError(
            "at least three HighD recordings are required for source-level train/validation/test splits"
        )
    rng = np.random.default_rng(seed)
    sources = list(by_source)
    order = rng.permutation(len(sources))
    train_end = max(1, int(len(order) * 0.7))
    validation_end = min(len(order) - 1, max(train_end + 1, int(len(order) * 0.85)))
    return (
        [
            trajectory
            for index in order[:train_end]
            for trajectory in by_source[sources[index]]
        ],
        [
            trajectory
            for index in order[train_end:validation_end]
            for trajectory in by_source[sources[index]]
        ],
        [
            trajectory
            for index in order[validation_end:]
            for trajectory in by_source[sources[index]]
        ],
    )


def _evaluate(
    model: TrajectoryLSTM,
    dataset: Dataset,
    prediction_steps: int,
    normalizer: FeatureNormalizer | None = None,
) -> tuple[float, float, float]:
    if len(cast(Sized, dataset)) == 0:
        return float("nan"), float("nan"), float("nan")
    loader = DataLoader(dataset, batch_size=64)
    loss_function = nn.MSELoss()
    losses: list[float] = []
    ade_values: list[float] = []
    fde_values: list[float] = []
    model.eval()
    with torch.inference_mode():
        for inputs, targets in loader:
            predictions = model(inputs, prediction_steps)
            losses.append(float(loss_function(predictions, targets).item()))
            if normalizer is not None:
                mean = torch.as_tensor(normalizer.mean[:2], dtype=torch.float32)
                scale = torch.as_tensor(normalizer.scale[:2], dtype=torch.float32)
                predictions = predictions * scale + mean
                targets = targets * scale + mean
            ade, fde = displacement_errors(predictions, targets)
            ade_values.append(ade)
            fde_values.append(fde)
    return (
        float(np.mean(losses)),
        float(np.mean(ade_values)),
        float(np.mean(fde_values)),
    )


def train_from_file(
    dataset_path: Path, output_dir: Path, config: TrainingConfig
) -> dict[str, object]:
    torch.manual_seed(config.seed)
    observations = load_observations(dataset_path)
    trajectories = _arrays(observations, config.sampling_rate)
    train_trajectories, validation_trajectories, test_trajectories = _split_tracks(
        trajectories, config.seed
    )
    normalizer = FeatureNormalizer.fit(np.concatenate(train_trajectories, axis=0))
    train_set = TrajectoryDataset(
        train_trajectories, config.sequence_length, config.prediction_steps, normalizer
    )
    validation_set = TrajectoryDataset(
        validation_trajectories,
        config.sequence_length,
        config.prediction_steps,
        normalizer,
    )
    test_set = TrajectoryDataset(
        test_trajectories, config.sequence_length, config.prediction_steps, normalizer
    )
    if len(train_set) == 0:
        raise ValueError(
            "training trajectories do not contain a complete input/target window"
        )
    if len(validation_set) == 0 or len(test_set) == 0:
        raise ValueError(
            "validation and test recordings must each contain a complete trajectory window"
        )
    model = TrajectoryLSTM(
        input_size=4,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        dropout=config.dropout,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_function = nn.MSELoss()
    best_validation = float("inf")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "trajectory_lstm.pt"
    for _ in range(config.epochs):
        model.train()
        for inputs, targets in DataLoader(
            train_set, batch_size=config.batch_size, shuffle=True
        ):
            optimizer.zero_grad()
            loss = loss_function(model(inputs, config.prediction_steps), targets)
            loss.backward()
            optimizer.step()
        validation_loss, _, _ = _evaluate(
            model, validation_set, config.prediction_steps, normalizer
        )
        if validation_loss < best_validation:
            best_validation = validation_loss
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_config": {
                        "input_size": 4,
                        "hidden_size": config.hidden_size,
                        "num_layers": config.num_layers,
                        "dropout": config.dropout,
                        "output_size": 2,
                    },
                },
                checkpoint_path,
            )
    np.savez(
        output_dir / "trajectory_lstm.scaler.npz",
        mean=normalizer.mean,
        scale=normalizer.scale,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    test_loss, _, _ = _evaluate(model, test_set, config.prediction_steps, normalizer)
    test_metrics = evaluate_predictors(
        model,
        test_set,
        config.prediction_steps,
        config.sampling_rate,
        normalizer,
    )
    summary: dict[str, object] = {
        "dataset": str(dataset_path),
        "train_sequences": len(train_set),
        "validation_sequences": len(validation_set),
        "test_sequences": len(test_set),
        "best_validation_loss": best_validation,
        "test_loss": test_loss,
        "prediction_horizon_seconds": test_metrics["prediction_horizon_seconds"],
        "baseline_ade": test_metrics["baseline"]["ade"],
        "baseline_fde": test_metrics["baseline"]["fde"],
        "baseline_average_prediction_time_ms": test_metrics["baseline"][
            "average_prediction_time_ms"
        ],
        "lstm_ade": test_metrics["lstm"]["ade"],
        "lstm_fde": test_metrics["lstm"]["fde"],
        "lstm_average_prediction_time_ms": test_metrics["lstm"][
            "average_prediction_time_ms"
        ],
        "metric_coordinate_units": "dataset coordinates",
        "checkpoint": str(checkpoint_path),
        "scaler": str(output_dir / "trajectory_lstm.scaler.npz"),
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def train(
    trajectories: list[np.ndarray],
    sequence_length: int,
    prediction_steps: int,
    epochs: int,
    output_path: Path,
) -> None:
    """Compatibility entry point for callers already supplying trajectory arrays."""
    config = TrainingConfig(
        sequence_length=sequence_length,
        prediction_steps=prediction_steps,
        epochs=epochs,
    )
    dataset = TrajectoryDataset(trajectories, sequence_length, prediction_steps)
    if len(dataset) == 0:
        raise ValueError(
            "trajectory data does not contain a complete input/target window"
        )
    model = TrajectoryLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    for _ in range(epochs):
        for inputs, targets in DataLoader(
            dataset, batch_size=config.batch_size, shuffle=True
        ):
            optimizer.zero_grad()
            loss = nn.MSELoss()(model(inputs, prediction_steps), targets)
            loss.backward()
            optimizer.step()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": {"input_size": 4, "hidden_size": 64, "num_layers": 2},
        },
        output_path,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train the Person 2 LSTM trajectory predictor."
    )
    parser.add_argument("--dataset", type=Path, default=Path("data/trajectories.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/trajectory"))
    parser.add_argument("--history-seconds", type=float, default=3.0)
    parser.add_argument("--prediction-seconds", type=float, default=3.0)
    parser.add_argument("--sampling-rate", type=float, default=25.0)
    parser.add_argument("--history-length", type=int)
    parser.add_argument("--prediction-length", type=int)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if not args.dataset.exists():
        parser.error(
            f"trajectory dataset is missing: {args.dataset}; provide nuScenes/HighD-derived CSV or JSON"
        )
    summary = train_from_file(
        args.dataset,
        args.output_dir,
        TrainingConfig(
            sequence_length=args.history_length
            or round(args.history_seconds * args.sampling_rate),
            prediction_steps=args.prediction_length
            or round(args.prediction_seconds * args.sampling_rate),
            sampling_rate=args.sampling_rate,
            history_seconds=args.history_seconds,
            prediction_seconds=args.prediction_seconds,
            epochs=args.epochs,
        ),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
