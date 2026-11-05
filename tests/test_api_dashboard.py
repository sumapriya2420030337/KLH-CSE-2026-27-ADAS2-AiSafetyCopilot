import json

from fastapi.testclient import TestClient

from src import api
from src.api import app, jobs


def test_frontend_and_health_routes():
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/health").json() == {
            "status": "ok",
            "module": "adas-safety-copilot",
        }


def test_capabilities_are_explicit_and_honest():
    with TestClient(app) as client:
        capabilities = client.get("/api/capabilities").json()
        assert capabilities["perception"]["lanes"] is False
        assert capabilities["perception"]["traffic_signs"] is True
        assert capabilities["perception"]["traffic_sign_classes"] == ["stop sign"]
        assert capabilities["tracking_prediction"]["trained_lstm"] is False
        assert capabilities["risk_xai"]["real_video_risk"] is False
        assert capabilities["risk_xai"]["image_space_visual_hazard_proxy"] is True
        assert capabilities["risk_xai"]["calibrated_physical_risk"] is False
        assert capabilities["risk_xai"]["deterministic_xai"] is True


def test_rejects_unsupported_upload():
    with TestClient(app) as client:
        response = client.post(
            "/api/jobs", files={"file": ("notes.txt", b"not a video", "text/plain")}
        )
        assert response.status_code == 400
        assert "Supported formats" in response.json()["detail"]


def test_rejects_oversized_upload_by_declared_size():
    with TestClient(app) as client:
        response = client.post(
            "/api/jobs",
            headers={"Content-Length": str(api.MAX_UPLOAD_BYTES + 1)},
            files={"file": ("large.mp4", b"sample", "video/mp4")},
        )
        assert response.status_code == 413
        assert "server limit" in response.json()["detail"]


def test_real_upload_job_workflow(monkeypatch, tmp_path):
    from src import api

    def complete_job(job_id: str) -> None:
        api._update_job(job_id, status="complete", stage="Complete", percent=100.0)

    monkeypatch.setattr(api, "_process_job", complete_job)
    jobs.clear()
    with TestClient(app) as client:
        response = client.post(
            "/api/jobs", files={"file": ("sample.mp4", b"sample", "video/mp4")}
        )
        assert response.status_code == 200
        job_id = response.json()["job_id"]
        job = client.get(f"/api/jobs/{job_id}").json()
        assert job["status"] == "complete"
        assert job["filename"] == "sample.mp4"


def test_results_api_backfills_xai_for_legacy_frames_without_predictions(
    monkeypatch, tmp_path
):
    job_id = "legacy-xai-job"
    result_path = tmp_path / "legacy_tracking.json"
    result_path.write_text(
        json.dumps(
            [
                {
                    "frame_id": 540,
                    "timestamp": 18.018,
                    "output_frame_index": 108,
                    "output_timestamp": 18.018,
                    "tracked_objects": [],
                    "predictions": [],
                },
                {
                    "frame_id": 720,
                    "timestamp": 24.024,
                    "output_frame_index": 144,
                    "output_timestamp": 24.024,
                    "tracked_objects": [
                        {
                            "track_id": 12,
                            "class": "bus",
                            "bbox": [100.0, 200.0, 300.0, 450.0],
                            "confidence": 0.827,
                            "center": [200.0, 325.0],
                            "velocity": [4.0, 2.0],
                            "speed": 4.472,
                            "speed_unit": "pixels/second",
                            "timestamp": 24.024,
                            "trajectory_history": [
                                {"frame_id": 715, "timestamp": 23.857},
                                {"frame_id": 720, "timestamp": 24.024},
                            ],
                        }
                    ],
                    "predictions": [],
                },
                {
                    "frame_id": 725,
                    "timestamp": 24.191,
                    "output_frame_index": 145,
                    "output_timestamp": 24.191,
                    "tracked_objects": [
                        {
                            "track_id": 13,
                            "class": "car",
                            "bbox": [10.0, 10.0, 40.0, 45.0],
                            "confidence": 0.91,
                        }
                    ],
                    "predictions": [
                        {
                            "track_id": 13,
                            "horizon_seconds": 1.0,
                            "predicted_positions": [[20.0, 25.0]],
                            "predicted_trajectory": [
                                {"timestamp": 25.191, "x": 20.0, "y": 25.0}
                            ],
                            "method": "constant_velocity",
                            "coordinate_units": "pixels",
                            "observation_frame_id": 725,
                            "observation_timestamp": 24.191,
                        }
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(api, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(
        api,
        "jobs",
        {
            job_id: {
                "status": "complete",
                "result_json": result_path.name,
                "width": 1920,
                "height": 1080,
                "prediction_sequence_length": 5,
            }
        },
    )

    with TestClient(app) as client:
        response = client.get(f"/api/jobs/{job_id}/results")
        download_response = client.get(f"/api/jobs/{job_id}/download/json")

    assert response.status_code == 200
    frames = response.json()
    empty_frame, bus_frame, prediction_frame = frames
    empty_advice = empty_frame["risk_assessment"]["advice"]
    assert empty_frame["frame_id"] == 540
    assert empty_frame["output_frame_index"] == 108
    assert empty_frame["timestamp"] == 18.018
    assert empty_frame["tracked_objects"] == []
    assert empty_frame["predictions"] == []
    assert empty_advice["risk_level"] == "INSUFFICIENT EVIDENCE"
    assert empty_advice["recommended_action"]
    assert empty_advice["explanation"]
    assert empty_advice["object_evidence"] == []
    assert empty_advice["trajectory_evidence"] == []
    assert empty_advice["frame_id"] == empty_frame["frame_id"]
    assert empty_advice["timestamp"] == empty_frame["timestamp"]
    bus_advice = bus_frame["risk_assessment"]["advice"]
    assert bus_frame["frame_id"] == 720
    assert bus_frame["output_frame_index"] == 144
    assert bus_frame["timestamp"] == 24.024
    assert bus_frame["predictions"] == []
    assert bus_advice["risk_level"] == "SAFE"
    assert bus_advice["status"] == "evaluated_visual_proxy"
    assert bus_advice["object_evidence"][0]["track_id"] == 12
    assert bus_advice["object_evidence"][0]["class"] == "bus"
    assert bus_advice["object_evidence"][0]["confidence"] == 0.827
    assert bus_advice["prediction_status"] == "insufficient_tracking_history"
    assert bus_advice["recommended_action"]
    assert bus_advice["explanation"]
    assert "2 history observation(s)" in bus_advice["explanation"]
    assert "requires at least 5" in bus_advice["explanation"]
    assert "not a confirmed physical collision" in bus_advice["explanation"]
    prediction_advice = prediction_frame["risk_assessment"]["advice"]
    assert prediction_advice["trajectory_evidence"][0]["track_id"] == 13
    assert prediction_advice["prediction_status"] == "available"
    assert prediction_advice["frame_id"] == prediction_frame["frame_id"]
    assert prediction_advice["timestamp"] == prediction_frame["timestamp"]
    assert prediction_advice["recommended_action"]
    assert prediction_advice["explanation"]
    assert download_response.status_code == 200
    assert download_response.json()[0]["risk_assessment"]["advice"]["track_ids"] == []
