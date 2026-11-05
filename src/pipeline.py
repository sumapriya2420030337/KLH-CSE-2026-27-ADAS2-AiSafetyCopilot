from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2

from .config import AppSettings
from .tracking.schemas import Detection, TrackingFrameOutput
from .tracking.track_manager import TrackManager
from .tracking.visualizer import draw_tracking
from .trajectory.predictor import TrajectoryPredictor

Perception = Callable[[Any, int, float], list[Detection]]


def make_browser_playable(output_video: Path) -> None:
    if not output_video.exists() or output_video.stat().st_size == 0:
        raise OSError(f"annotated video was not rendered: {output_video}")
    try:
        from imageio_ffmpeg import get_ffmpeg_exe  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "imageio-ffmpeg is required to encode browser video"
        ) from exc

    temporary = output_video.with_name(f"{output_video.stem}.h264{output_video.suffix}")
    command = [
        get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(output_video),
        "-an",
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"browser MP4 encoding failed: {completed.stderr.strip()}")
    if not temporary.exists() or temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("browser MP4 encoding produced an empty file")
    temporary.replace(output_video)


def run_video(
    video_path: Path,
    perception: Perception,
    settings: AppSettings,
    output_video: Path | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> list[TrackingFrameOutput]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"unable to open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    source_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    frame_skip = max(1, settings.video.frame_skip)
    processed_frame_count = (
        source_frame_count
        if settings.video.max_frames is None
        else min(source_frame_count, settings.video.max_frames * frame_skip)
    )
    effective_fps = fps / frame_skip
    manager = TrackManager(settings.tracking)
    predictor = TrajectoryPredictor(
        effective_fps,
        settings.prediction.horizon_seconds,
        settings.prediction.sequence_length,
        settings.prediction.model_path,
        mode=settings.prediction.mode,
        scaler_path=settings.prediction.scaler_path,
    )
    writer = None
    written_frame_count = 0
    render_error: str | None = None
    outputs: list[TrackingFrameOutput] = []
    source_frame_id = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frame_id = source_frame_id
            source_frame_id += 1
            if frame_id % frame_skip != 0:
                continue
            if (
                settings.video.max_frames is not None
                and len(outputs) >= settings.video.max_frames
            ):
                break
            timestamp = frame_id / fps
            detections = perception(frame, frame_id, timestamp)
            tracked = manager.update(detections)
            predictions = [
                prediction
                for state in manager.active_states.values()
                if state.status == "active"
                if (prediction := predictor.predict(state)) is not None
            ]
            predictions_by_track = {
                prediction.track_id: prediction for prediction in predictions
            }
            tracked = [
                (
                    item.model_copy(
                        update={
                            "predicted_trajectory": predictions_by_track[
                                item.track_id
                            ].predicted_trajectory
                        }
                    )
                    if item.track_id in predictions_by_track
                    else item
                )
                for item in tracked
            ]
            result = TrackingFrameOutput(
                frame_id=frame_id,
                timestamp=timestamp,
                output_frame_index=len(outputs),
                output_timestamp=len(outputs) / effective_fps,
                tracked_objects=tracked,
                predictions=predictions,
            )
            outputs.append(result)
            if progress is not None:
                progress(
                    {
                        "processed_frames": len(outputs),
                        "source_frame": frame_id,
                        "total_frames": processed_frame_count,
                        "percent": round(
                            min(99.0, 100.0 * frame_id / max(1, processed_frame_count)),
                            1,
                        ),
                        "timestamp": timestamp,
                    }
                )
            if (
                settings.video.progress_interval
                and len(outputs) % settings.video.progress_interval == 0
            ):
                print(f"Processed {len(outputs)} frames (source frame {frame_id})")
            if output_video is not None:
                if writer is None:
                    output_video.parent.mkdir(parents=True, exist_ok=True)
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(output_video),
                        cv2.VideoWriter_fourcc(*"mp4v"),  # type: ignore[attr-defined]
                        effective_fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise OSError(
                            f"OpenCV could not open annotated video writer: {output_video}"
                        )
                annotated = draw_tracking(frame, manager.active_states, predictions)
                writer.write(annotated)
                written_frame_count += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if output_video is not None:
        if render_error is not None or written_frame_count == 0:
            raise OSError(render_error or "No annotated frames were written")
        make_browser_playable(output_video)
    return outputs


def write_outputs(outputs: list[TrackingFrameOutput], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([output.model_dump(by_alias=True) for output in outputs], indent=2),
        encoding="utf-8",
    )
