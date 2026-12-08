import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

logger = logging.getLogger(__name__)
PROJECT_DIR = Path(__file__).resolve().parent.parent
BUNDLE_PATH = PROJECT_DIR / "models" / "workload_bundle.joblib"

RANGE_FIELDS = {
    "Requested_Memory(MB)": "requested_memory_mb",
    "Node_Count": "node_count",
    "Interarrival_Time": "interarrival_time",
}


class WorkloadInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requested_cpus: FiniteFloat = Field(gt=0)
    requested_memory_mb: FiniteFloat = Field(gt=0)
    job_type: Literal["batch", "interactive", "MPI", "GPU"]
    priority_level: Literal["low", "medium", "high"]
    node_count: int = Field(gt=0)
    interarrival_time: FiniteFloat = Field(ge=0)
    submit_hour: int = Field(ge=0, le=23)
    submit_dayofweek: int = Field(ge=0, le=6)
    submit_day: int = Field(ge=1, le=31)
    submit_month: int = Field(ge=1, le=12)


def load_bundle(path):
    if not path.is_file():
        raise RuntimeError(f"Missing model bundle: {path}. Run p12.py first.")

    # Load only the bundle produced by p12.py or obtained from trusted storage.
    bundle = joblib.load(path)

    if bundle["schema_version"] != 1:
        raise RuntimeError("Unsupported workload bundle schema.")

    trained_version = bundle["versions"]["scikit_learn"]
    if trained_version != sklearn.__version__:
        raise RuntimeError(
            f"The bundle was trained with scikit-learn {trained_version}; "
            f"this environment is running {sklearn.__version__}."
        )

    pipeline_columns = list(bundle["cpu_pipeline"].feature_names_in_)
    if pipeline_columns != bundle["feature_columns"]:
        raise RuntimeError("The recorded feature order does not match the CPU pipeline.")

    return bundle


def build_features(payload, columns):
    hour_angle = 2 * np.pi * payload.submit_hour / 24
    day_angle = 2 * np.pi * payload.submit_dayofweek / 7

    row = {
        "Requested_CPUs": payload.requested_cpus,
        "Requested_Memory(MB)": payload.requested_memory_mb,
        "Job_Type": payload.job_type,
        "Priority_Level": payload.priority_level,
        "Node_Count": payload.node_count,
        "Interarrival_Time": payload.interarrival_time,
        "Submit_Hour": payload.submit_hour,
        "Submit_DayOfWeek": payload.submit_dayofweek,
        "Submit_Day": payload.submit_day,
        "Submit_Month": payload.submit_month,
        "Hour_Sin": np.sin(hour_angle),
        "Hour_Cos": np.cos(hour_angle),
        "Day_Sin": np.sin(day_angle),
        "Day_Cos": np.cos(day_angle),
    }

    return pd.DataFrame([[row[column] for column in columns]], columns=columns)


def input_warnings(payload, bundle):
    warnings = []
    if payload.requested_cpus not in bundle["known_cpu_values"]:
        warnings.append("requested_cpus was absent from the fitting data.")

    for column, field in RANGE_FIELDS.items():
        low, high = bundle["ranges"][column]
        value = getattr(payload, field)
        if not low <= value <= high:
            warnings.append(f"{field}={value:g} is outside the fitting range [{low:g}, {high:g}].")

    return warnings


def create_app(bundle_path=BUNDLE_PATH):
    @asynccontextmanager
    async def lifespan(app):
        app.state.bundle = load_bundle(bundle_path)
        yield

    app = FastAPI(
        title="Cloud Workload Prediction API",
        description="CPU utilization estimate and historical memory utilization baseline.",
        version="4.0.0",
        lifespan=lifespan,
    )

    @app.get("/")
    def home():
        return {
            "message": "Cloud Workload Prediction API is running",
            "docs": "/docs",
            "health": "/health",
            "predict": "/predict",
        }

    @app.get("/health")
    def health(request: Request):
        bundle = request.app.state.bundle
        return {
            "status": "healthy",
            "model_loaded": True,
            "range_checks_enabled": True,
            "bundle_schema_version": bundle["schema_version"],
            "cpu_model": bundle["cpu_model"],
            "memory_model": bundle["memory_model"],
        }

    @app.post("/predict")
    def predict(payload: WorkloadInput, request: Request):
        bundle = request.app.state.bundle

        try:
            features = build_features(payload, bundle["feature_columns"])
            ratio = float(bundle["cpu_pipeline"].predict(features)[0])
            if not np.isfinite(ratio):
                raise ValueError("The CPU model produced a non-finite prediction.")
        except Exception:
            logger.exception("CPU prediction failed")
            raise HTTPException(status_code=500, detail="Prediction failed.") from None

        cpu_metrics = bundle["test_metrics"]["CPU_Utilization"]
        memory_metrics = bundle["test_metrics"]["Memory_Utilization"]

        return {
            "cpu": {
                "model": bundle["cpu_model"],
                "predicted_utilization_percent": round(100 * max(0.0, ratio), 2),
                "final_test_mae_pp": round(cpu_metrics["MAE_pp"], 6),
                "final_test_r2": round(cpu_metrics["R2"], 6),
            },
            "memory": {
                "model": bundle["memory_model"],
                "typical_utilization_percent": round(100 * bundle["memory_mean"], 4),
                "typical_range_percent": [
                    round(100 * bundle["memory_p05"], 2),
                    round(100 * bundle["memory_p95"], 2),
                ],
                "range_description": "Historical 5th–95th percentile of fitting jobs.",
                "final_test_mae_pp": round(memory_metrics["MAE_pp"], 6),
            },
            "final_test_jobs": bundle["test_jobs"],
            "warnings": input_warnings(payload, bundle),
        }

    return app


app = create_app()