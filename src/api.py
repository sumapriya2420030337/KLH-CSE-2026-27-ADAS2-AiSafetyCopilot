from __future__ import annotations

import asyncio
import json
import os
import threading
import uuid
from pathlib import Path
from typing import Annotated, Any

import cv2
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import load_settings
from .perception.config import PerceptionConfig
from .perception.detector import YoloDetector
from .pipeline import run_video
from .risk import assess_frame_risk, assess_risk
from .safety_advice import generate_dashboard_advice
from .tracking.schemas import TrackingFrameOutput, TrajectoryPrediction
from .xai import generate_explanation

ROOT = Path(__file__).resolve().parent.parent
UPLOAD_DIR = ROOT / "result" / "uploads"
OUTPUT_DIR = ROOT / "result" / "dashboard"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = int(os.getenv("ADAS_MAX_UPLOAD_MB", "2048")) * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
DASHBOARD_PREDICTION_HISTORY = 5


def _enrich_missing_frame_xai(
    frames: list[dict[str, Any]],
    *,
    width: int,
    height: int,
    minimum_prediction_history: int,
) -> list[dict[str, Any]]:
    """Backfill structured advice in legacy result files without frame assessments."""
    required_advice_fields = {
        "risk_level",
        "recommended_action",
        "reason",
        "explanation",
        "object_evidence",
        "motion_evidence",
        "trajectory_evidence",
        "prediction_status",
        "risk_factors",
        "uncertainty",
        "unavailable_evidence",
        "frame_id",
        "timestamp",
    }
    for frame in frames:
        existing_assessment = frame.get("risk_assessment")
        existing_advice = (
            existing_assessment.get("advice")
            if isinstance(existing_assessment, dict)
            else None
        )
        if (
            isinstance(existing_advice, dict)
            and required_advice_fields.issubset(existing_advice)
            and isinstance(existing_assessment, dict)
            and existing_assessment.get("mode") == "image_space_ego_corridor_proxy"
        ):
            continue

        frame_id = frame.get("frame_id")
        timestamp = frame.get("timestamp")
        if not isinstance(frame_id, int) or not isinstance(timestamp, (int, float)):
            raise TypeError("Result frame is missing its source frame ID or timestamp")
        raw_objects = frame.get("tracked_objects", [])
        raw_predictions = frame.get("predictions", [])
        if not isinstance(raw_objects, list) or not isinstance(raw_predictions, list):
            raise TypeError("Result frame tracks and predictions must be arrays")
        if not all(isinstance(obj, dict) for obj in raw_objects):
            raise TypeError("Result frame contains an invalid tracked-object record")
        prediction_records = [
            TrajectoryPrediction.model_validate(prediction).model_dump(by_alias=True)
            for prediction in raw_predictions
        ]
        if width > 0 and height > 0:
            assessment = assess_frame_risk(
                width,
                height,
                raw_objects,
                prediction_records,
                source_timestamp=float(timestamp),
            )
        else:
            assessment = {
                "available": False,
                "status": "unavailable",
                "mode": "unavailable",
                "risk_level": None,
                "units": None,
                "physical_risk_available": False,
                "factors": [],
                "hazards": [],
                "evaluated_objects": [],
                "conflicts": [],
                "uncertainty": [
                    "Source video dimensions are unavailable; image-space assessment was skipped."
                ],
            }
        advice = generate_dashboard_advice(
            assessment,
            frame_id=frame_id,
            source_timestamp=float(timestamp),
            tracked_objects=tuple(raw_objects),
            predictions=tuple(prediction_records),
            minimum_prediction_history=minimum_prediction_history,
        )
        assessment["advice"] = advice
        frame["risk_assessment"] = assessment
    return frames


app = FastAPI(title="AI Safety Copilot")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

jobs: dict[str, dict[str, Any]] = {}
jobs_lock = threading.Lock()


class VideoProcessRequest(BaseModel):
    video_path: Path
    model_path: str = "yolo11n.pt"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "module": "adas-safety-copilot"}


@app.get("/api/capabilities")
def capabilities() -> dict[str, Any]:
    return {
        "perception": {
            "vehicles_pedestrians": True,
            "traffic_lights": True,
            "traffic_signs": True,
            "traffic_sign_classes": ["stop sign"],
            "lanes": False,
            "drivable_area": False,
        },
        "tracking_prediction": {
            "bytetrack": True,
            "constant_velocity_prediction": True,
            "trained_lstm": False,
        },
        "risk_xai": {
            "synthetic_world_coordinate_risk": True,
            "real_video_risk": False,
            "image_space_visual_hazard_proxy": True,
            "calibrated_physical_risk": False,
            "deterministic_xai": True,
            "optional_groq": True,
        },
    }


@app.post("/tracking/frame", response_model=TrackingFrameOutput)
def tracking_frame(frame: TrackingFrameOutput) -> TrackingFrameOutput:
    return frame


@app.post("/explanation/safety")
def safety_explanation(
    distance_m: float,
    relative_velocity_mps: float,
    braking: bool = False,
    lane_conflict: bool = False,
):
    assessment = assess_risk(distance_m, relative_velocity_mps, braking, lane_conflict)
    return generate_explanation(assessment, predicted_conflict=lane_conflict)


@app.post("/tracking/process", response_model=list[TrackingFrameOutput])
def process_video(request: VideoProcessRequest) -> list[TrackingFrameOutput]:
    settings = load_settings()
    perception_config = PerceptionConfig(model_path=request.model_path)
    detector = YoloDetector(
        perception_config.model_path,
        perception_config.confidence,
        perception_config.iou,
        perception_config.image_size,
        perception_config.resolved_device(),
        perception_config.object_classes,
    )
    return run_video(
        request.video_path,
        lambda frame, frame_id, timestamp: detector.track_structured(
            frame, frame_id, timestamp
        ),
        settings,
    )


def _update_job(job_id: str, **values: Any) -> None:
    with jobs_lock:
        jobs[job_id].update(values)


def _process_job(job_id: str) -> None:
    with jobs_lock:
        job = jobs[job_id]
        video_path = Path(job["video_path"])
    try:
        _update_job(job_id, status="processing", stage="Opening video", percent=1.0)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise OSError("Uploaded video could not be opened")
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        if frame_count <= 0:
            raise OSError("Video contains no readable frames")

        settings = load_settings()
        settings.video.frame_skip = 5
        settings.video.max_frames = 300
        settings.video.imgsz = 416
        settings.video.progress_interval = 1
        settings.prediction.sequence_length = DASHBOARD_PREDICTION_HISTORY
        settings.prediction.horizon_seconds = 3.0
        output_video = OUTPUT_DIR / f"{job_id}_annotated.mp4"
        output_json = OUTPUT_DIR / f"{job_id}_tracking.json"
        perception_config = PerceptionConfig(model_path="yolo11n.pt", image_size=416)
        detector = YoloDetector(
            perception_config.model_path,
            perception_config.confidence,
            perception_config.iou,
            416,
            perception_config.resolved_device(),
            perception_config.object_classes,
        )

        def progress(update: dict[str, Any]) -> None:
            total = max(1, frame_count)
            processed_source = min(frame_count, update["source_frame"] + 1)
            percent = min(99.0, 96.0 * processed_source / total)
            _update_job(
                job_id,
                stage="Detecting, tracking, and predicting",
                percent=percent,
                processed_frames=update["processed_frames"],
                source_frame=update["source_frame"],
                timestamp=update["timestamp"],
                total_frames=frame_count,
            )

        _update_job(job_id, stage="Detecting, tracking, and predicting", percent=2.0)
        outputs = run_video(
            video_path,
            lambda frame, frame_id, timestamp: detector.track_structured(
                frame, frame_id, timestamp
            ),
            settings,
            output_video,
            progress,
        )
        enriched_outputs: list[TrackingFrameOutput] = []
        for frame in outputs:
            objects = [obj.model_dump(by_alias=True) for obj in frame.tracked_objects]
            prediction_records = [
                prediction.model_dump(by_alias=True) for prediction in frame.predictions
            ]
            assessment = assess_frame_risk(
                width,
                height,
                objects,
                prediction_records,
                source_timestamp=frame.timestamp,
            )
            advice = generate_dashboard_advice(
                assessment,
                frame_id=frame.frame_id,
                source_timestamp=frame.timestamp,
                tracked_objects=tuple(objects),
                predictions=tuple(prediction_records),
                minimum_prediction_history=settings.prediction.sequence_length,
            )
            assessment["advice"] = advice
            enriched_outputs.append(
                frame.model_copy(update={"risk_assessment": assessment})
            )
        output_json.write_text(
            json.dumps(
                [item.model_dump(by_alias=True) for item in enriched_outputs],
                indent=2,
            ),
            encoding="utf-8",
        )
        detections = sum(len(frame.tracked_objects) for frame in outputs)
        tracks = sorted(
            {obj.track_id for frame in outputs for obj in frame.tracked_objects}
        )
        predictions = sum(len(frame.predictions) for frame in outputs)
        frame_assessments = [
            frame.risk_assessment
            for frame in enriched_outputs
            if frame.risk_assessment is not None
            and frame.risk_assessment.get("available") is True
        ]
        risk_levels = [
            str(assessment["risk_level"])
            for assessment in frame_assessments
            if assessment.get("risk_level") in {"SAFE", "CAUTION", "DANGER"}
        ]
        risk_rank = {"SAFE": 0, "CAUTION": 1, "DANGER": 2}
        aggregate_risk_level = (
            max(risk_levels, key=risk_rank.__getitem__) if risk_levels else None
        )
        risk_uncertainty = [
            "Job-level classification reports the highest observed frame-level image-space proxy; it is not a continuous physical risk estimate.",
            "Camera calibration, lane boundaries, physical distance, relative speed, and TTC are unavailable.",
        ]
        if not frame_assessments:
            risk_uncertainty.append(
                "No frame contained a current active vehicle or pedestrian track to assess."
            )
        risk_assessment = {
            "available": bool(frame_assessments),
            "status": "evaluated_visual_proxy" if frame_assessments else "unavailable",
            "mode": "image_space_ego_corridor_proxy",
            "risk_level": aggregate_risk_level,
            "physical_risk_available": False,
            "assessed_frame_count": len(frame_assessments),
            "warning_frame_count": sum(
                assessment.get("risk_level") in {"CAUTION", "DANGER"}
                for assessment in frame_assessments
            ),
            "uncertainty": risk_uncertainty,
        }
        _update_job(
            job_id,
            status="complete",
            stage="Complete",
            percent=100.0,
            processed_frames=len(outputs),
            output_video=output_video.name,
            result_json=output_json.name,
            fps=fps,
            frame_count=frame_count,
            width=width,
            height=height,
            detection_count=detections,
            track_count=len(tracks),
            prediction_count=predictions,
            prediction_sequence_length=settings.prediction.sequence_length,
            risk_available=risk_assessment["available"],
            risk_assessment=risk_assessment,
            risk_status=(
                f"Image-space corridor proxy: {aggregate_risk_level}; "
                f"visual warning in {risk_assessment['warning_frame_count']} frame(s). "
                "Not a calibrated physical risk or TTC estimate."
                if risk_assessment["available"]
                else "Unavailable: no current active vehicle or pedestrian tracks were available."
            ),
        )
    except Exception as exc:  # noqa: BLE001 - job API must persist readable failures
        _update_job(
            job_id, status="error", stage="Failed", percent=100.0, error=str(exc)
        )


@app.post("/api/jobs")
async def create_job(
    request: Request,
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File()],
):
    if not file.filename:
        raise HTTPException(400, "A video filename is required")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise HTTPException(400, "Supported formats: MP4, AVI, MOV, MKV")

    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    413,
                    f"Upload exceeds the {MAX_UPLOAD_BYTES // 1024 // 1024} MB server limit",
                )
        except ValueError:
            pass

    job_id = uuid.uuid4().hex
    destination = UPLOAD_DIR / f"{job_id}{suffix}"
    bytes_written = 0
    try:
        with destination.open("wb") as output:
            while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                bytes_written += len(chunk)
                if bytes_written > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        413,
                        f"Upload exceeds the {MAX_UPLOAD_BYTES // 1024 // 1024} MB server limit",
                    )
                output.write(chunk)
    except HTTPException:
        destination.unlink(missing_ok=True)
        raise
    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "stage": "Queued",
            "percent": 0.0,
            "processed_frames": 0,
            "source_frame": 0,
            "total_frames": 0,
            "timestamp": 0.0,
            "video_path": str(destination),
            "filename": file.filename,
        }
    background_tasks.add_task(_process_job, job_id)
    await asyncio.sleep(0)
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(404, "Job not found")
        return dict(jobs[job_id])


@app.get("/api/jobs/{job_id}/results")
def get_results(job_id: str) -> list[dict[str, Any]]:
    with jobs_lock:
        job = dict(jobs.get(job_id, {}))
    if job.get("status") != "complete":
        raise HTTPException(409, "Job is not complete")
    path = OUTPUT_DIR / str(job["result_json"])
    frames = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(frames, list) or not all(
        isinstance(frame, dict) for frame in frames
    ):
        raise TypeError("Job result JSON must contain a list of frame records")
    return _enrich_missing_frame_xai(
        frames,
        width=int(job.get("width", 0)),
        height=int(job.get("height", 0)),
        minimum_prediction_history=int(
            job.get("prediction_sequence_length", DASHBOARD_PREDICTION_HISTORY)
        ),
    )


@app.get("/api/jobs/{job_id}/video")
def get_video(job_id: str) -> FileResponse:
    with jobs_lock:
        job = dict(jobs.get(job_id, {}))
    if job.get("status") != "complete":
        raise HTTPException(409, "Job is not complete")
    return FileResponse(OUTPUT_DIR / str(job["output_video"]), media_type="video/mp4")


@app.get("/api/jobs/{job_id}/download/json")
def download_json(job_id: str) -> JSONResponse:
    with jobs_lock:
        job = dict(jobs.get(job_id, {}))
    if job.get("status") != "complete":
        raise HTTPException(409, "Job is not complete")
    filename = Path(str(job["result_json"])).name
    return JSONResponse(
        content=get_results(job_id),
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


frontend_dir = ROOT / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


@app.get("/")
def frontend() -> FileResponse:
    index = frontend_dir / "index.html"
    if not index.exists():
        raise HTTPException(404, "Frontend is not built")
    return FileResponse(index)
