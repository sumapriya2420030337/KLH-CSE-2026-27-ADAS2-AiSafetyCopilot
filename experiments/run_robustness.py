from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

import numpy as np

from src.tracking.schemas import Detection
from src.tracking.track_manager import TrackManager, TrackManagerConfig
from src.trajectory.predictor import TrajectoryPredictor

OUT = Path("result/experimental_2026-10-28/robustness")
OUT.mkdir(parents=True, exist_ok=True)
FPS = 5.994005994
HISTORY = 20
FUTURE = 18


def run(dropout: float, seed: int):
    rng = random.Random(seed)
    ground = [(100 + 3 * f, 200 + f * 0.25) for f in range(60)]
    kept = [rng.random() >= dropout for _ in range(60)]
    manager = TrackManager(TrackManagerConfig(history_size=30, max_missing_frames=30))
    predictor = TrajectoryPredictor(fps=FPS, horizon_seconds=3, sequence_length=HISTORY)
    ade = []
    fdes = []
    deviations = []
    id_changes = []
    predicted_count = 0
    previous_id = None
    baseline_prediction = None
    for f, (x, y) in enumerate(ground):
        if kept[f]:
            d = Detection(
                tracker_id=1,
                class_id=2,
                class_name="car",
                confidence=0.9,
                bbox=(x - 10, y - 5, x + 10, y + 5),
                frame_id=f,
                timestamp=f / FPS,
            )
            objs = manager.update([d])
            current_id = objs[0].track_id if objs else None
        else:
            manager.update([])
            current_id = manager.get(1).track_id if manager.get(1) else None
        if current_id != previous_id and previous_id is not None:
            id_changes.append(f)
        previous_id = current_id
        state = manager.get(1)
        pred = predictor.predict(state) if state else None
        if pred and f >= HISTORY and f + FUTURE + 1 <= len(ground):
            prediction = np.asarray(pred.predicted_positions, dtype=float)
            target = np.asarray(ground[f + 1 : f + 1 + FUTURE], dtype=float)
            ade.extend(np.linalg.norm(prediction - target, axis=1))
            fdes.append(float(np.linalg.norm(prediction[-1] - target[-1])))
            if baseline_prediction is not None:
                deviations.append(
                    float(
                        np.mean(
                            np.linalg.norm(prediction - baseline_prediction, axis=1)
                        )
                    )
                )
            baseline_prediction = prediction
            predicted_count += 1
    return {
        "dropout": dropout,
        "seed": seed,
        "detection_availability_pct": 100 * sum(kept) / len(kept),
        "prediction_windows": predicted_count,
        "ade_px": statistics.mean(ade) if ade else None,
        "fde_px": statistics.mean(fdes) if fdes else None,
        "prediction_deviation_px": statistics.mean(deviations) if deviations else 0.0,
        "id_changes": len(id_changes),
        "prediction_availability_pct": 100
        * predicted_count
        / (len(ground) - HISTORY - FUTURE + 1),
    }


rows = [run(d, 20261028) for d in (0, 0.10, 0.20, 0.40)]
(OUT / "robustness_summary.json").write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
