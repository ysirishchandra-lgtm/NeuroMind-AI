"""Response schemas for health and pipeline status endpoints."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    app_name: str
    version: str
    environment: str


class PipelineStage(BaseModel):
    """Status of an individual ML pipeline milestone."""

    id: str
    name: str
    status: str
    description: str


class PipelineStatusResponse(BaseModel):
    """Overview of current NeuroMind AI pipeline readiness."""

    project_title: str
    dataset_loaded: bool
    models_available: list[str]
    stages: list[PipelineStage]
