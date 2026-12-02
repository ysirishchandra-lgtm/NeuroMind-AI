"""Smoke tests for FastAPI startup and initial endpoints."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root_endpoint() -> None:
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["message"] == "NeuroMind AI backend is running"
    assert data["health"] == "/api/health"
    assert data["dataset_inspect"] == "/api/dataset/inspect"


def test_health_endpoint() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["app_name"] == "NeuroMind AI API"
    assert data["version"] == "0.1.0"


def test_pipeline_status_endpoint() -> None:
    response = client.get("/api/pipeline/status")
    assert response.status_code == 200
    data = response.json()
    assert "Motor Imagery EEG" in data["project_title"]
    assert isinstance(data["dataset_loaded"], bool)
    assert isinstance(data["models_available"], list)
    assert len(data["stages"]) == 5
    dataset_stage = next(s for s in data["stages"] if s["id"] == "dataset_loading")
    assert dataset_stage["status"] in {"available", "ready"}
