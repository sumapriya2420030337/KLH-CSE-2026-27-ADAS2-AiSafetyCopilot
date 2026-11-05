# Reproducibility Guide

## Environment

- Windows 11
- CPU-only PyTorch; CUDA unavailable
- Project virtual environment `.venv`
- YOLO11n: `yolo11n.pt`
- Configuration: `config.yaml`
- Effective video rate: source 29.970 FPS divided by frame skip 5 = 5.994 FPS

## Commands

```powershell
.\.venv\Scripts\python.exe -m experiments.run_manual_subset_evaluation
.\.venv\Scripts\python.exe -m experiments.run_tracking_subset_evaluation
.\.venv\Scripts\python.exe -m experiments.run_baseline_pixel_evaluation
.\.venv\Scripts\python.exe -m experiments.run_safety_experiments
.\.venv\Scripts\python.exe -m experiments.run_pipeline_timing
.\.venv\Scripts\python.exe -m experiments.run_robustness
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src experiments tests
.\.venv\Scripts\python.exe -m black --check src experiments tests
.\.venv\Scripts\python.exe -m mypy src
```

## Outputs

All raw outputs are below `result/experimental_2026-10-28/`:

- `manual_subset/perception_results.json`
- `manual_subset/tracking_annotations.json`
- `manual_subset/tracking_results.json`
- `manual_subset/baseline_pixel_evaluation.json`
- `safety/risk_scenarios.json`
- `safety/risk_classification.json`
- `safety/advice_results.json`
- `pipeline_timing/timing_summary.json`
- `robustness/robustness_summary.json`

## Integrity notes

- Local-manual-subset perception/tracking results are not IDD/KITTI or independent benchmark claims.
- Risk/advice and dropout results are controlled synthetic evaluations.
- LSTM and metre-space trajectory claims remain blocked until real HighD data/calibration/checkpoint are available.
