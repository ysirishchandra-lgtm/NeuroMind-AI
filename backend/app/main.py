"""FastAPI application entrypoint for NeuroMind AI."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import comparison, custom_upload, dataset, health, model_a, model_b, pipeline, preprocessing
from app.core.config import settings


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.saved_models_dir.mkdir(parents=True, exist_ok=True)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=settings.project_title,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router, prefix="/api")
    app.include_router(pipeline.router, prefix="/api")
    app.include_router(dataset.router, prefix="/api")
    app.include_router(preprocessing.router, prefix="/api")
    app.include_router(model_a.router, prefix="/api")
    app.include_router(model_b.router, prefix="/api")
    app.include_router(comparison.router, prefix="/api")
    app.include_router(custom_upload.router, prefix="/api")

    @app.get("/", tags=["Root"])
    def read_root() -> dict[str, str]:
        return {
            "message": "NeuroMind AI backend is running",
            "docs": "/docs",
            "health": "/api/health",
            "dataset_inspect": "/api/dataset/inspect",
            "preprocessing_config": "/api/preprocessing/config",
        }

    return app


app = create_app()
