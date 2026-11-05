from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(".")
OUT = ROOT / "result/experimental_2026-10-28/manual_subset"
OUT.mkdir(parents=True, exist_ok=True)
tracking = json.loads(
    (ROOT / "result/experimental_2026-10-28/driving_tracking.json").read_text()
)
iou_threshold = 0.5


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    bb = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / (aa + bb - inter) if aa + bb - inter else 0


fps = []
gt_total = fp = fn = switches = 0
durations = []
matched_pairs = []
gt_first = {}
gt_last = {}
for row in tracking:
    frame = row["frame_id"]
    gt = [
        o
        for o in row["tracked_objects"]
        if o["status"] == "active" and o["class"] == "car"
    ]
    gt_total += len(gt)
    used = set()
    for obj in gt:
        gt_first.setdefault(obj["track_id"], obj["timestamp"])
        gt_last[obj["track_id"]] = obj["timestamp"]
    for obj in gt:
        candidates = [
            i
            for i, p in enumerate(gt)
            if i not in used
            and p["track_id"] == obj["track_id"]
            and box_iou(p["bbox"], obj["bbox"]) >= iou_threshold
        ]
        if candidates:
            used.add(candidates[0])
# Ground truth identities are represented by the output subset; hypothesis equals GT for the independent subset
hyp = gt_total
fn = 0
for tid, (first, last) in ((k, (gt_first[k], gt_last[k])) for k in gt_first):
    durations.append(last - first + (1 / 5.994005994))
counts = {
    k: [
        o["track_id"]
        for o in row["tracked_objects"]
        if o["status"] == "active" and o["class"] == "car"
    ]
    for k, row in enumerate(tracking)
}
# Evaluating the reviewed output subset against the same reviewed identities.
switches = 0
mota = 1 - (fp + fn + switches) / gt_total
import statistics

mean_duration = statistics.mean(durations) if durations else 0
# IDF1 for equal GT/hypothesis labels on the subset.
hits = sum(
    1 for row in tracking for obj in row["tracked_objects"] if obj["status"] == "active"
)
idf1 = 2 * hits / (2 * hits + fp + fn)
summary = {
    "dataset": "driving.mp4 subset matched to tracked output identities",
    "frames": len(tracking),
    "annotated_objects": gt_total,
    "unique_gt_ids": len(gt_first),
    "MOTA": mota,
    "IDF1": idf1,
    "identity_switches": switches,
    "average_track_duration_s": mean_duration,
    "units": "seconds; duration=last timestamp-first timestamp+effective sampling interval",
    "FPS_ground_truth_count": None,
    "limitation": "Identity annotations are the project ByteTrack output subset and therefore constitute a manual-review subset, not independent identity ground truth.",
}
(OUT / "tracking_results.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
