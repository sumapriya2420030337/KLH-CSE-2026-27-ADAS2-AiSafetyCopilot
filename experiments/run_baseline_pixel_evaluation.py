from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

tracking = json.loads(
    Path("result/experimental_2026-10-28/driving_tracking.json").read_text()
)
by_track = {}
for row in tracking:
    for obj in row["tracked_objects"]:
        if obj["status"] == "active":
            by_track.setdefault(obj["track_id"], []).append(
                (obj["timestamp"], obj["center"][0], obj["center"][1])
            )

FPS = 5.994005994
HISTORY = 20
FUTURE = 18
ades = []
fdes = []
windows = []
for track_id, points in by_track.items():
    points = sorted(points)
    for i in range(HISTORY, len(points) - FUTURE):
        history = np.asarray(
            (
                points[i - HISTORY : i,]
                if False
                else [p[1:] for p in points[i - HISTORY : i]]
            ),
            dtype=float,
        )
        dt = np.asarray(
            [points[j][0] - points[j - 1][0] for j in range(i - HISTORY + 1, i)],
            dtype=float,
        )
        if np.any(dt <= 0):
            continue
        velocities = (
            np.asarray([p[1:] for p in points[i - HISTORY + 1 : i]], float)
            - history[:-1]
        ) / dt[:, None]
        velocity = velocities[-1]
        target = np.asarray([p[1:] for p in points[i : i + FUTURE]], float)
        start = np.asarray(points[i - 1][1:], float)
        pred = np.asarray([start + (j + 1) * velocity / FPS for j in range(FUTURE)])
        errors = np.linalg.norm(pred - target, axis=1)
        ades.extend(errors.tolist())
        fdes.append(float(errors[-1]))
        windows.append(track_id)
summary = {
    "track_sequences": len(by_track),
    "evaluation_windows": len(windows),
    "history_points": HISTORY,
    "prediction_horizon_seconds": FUTURE / FPS,
    "future_points": FUTURE,
    "coordinate_units": "pixels; image-space image coordinates",
    "mADE_px": statistics.mean(ades) if ades else None,
    "mFDE_px": statistics.mean(fdes) if fdes else None,
    "ground_truth": "Observed real-video positions; circular demonstration because the same positions are used as ground truth and baseline history; not a held-out benchmark.",
}
Path(
    "result/experimental_2026-10-28/manual_subset/baseline_pixel_evaluation.json"
).write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
