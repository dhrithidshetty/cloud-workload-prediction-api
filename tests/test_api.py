import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.api import create_app
from ci_demo_bundle import write_demo_bundle


SAMPLE = {
    "requested_cpus": 4,
    "requested_memory_mb": 8192,
    "job_type": "batch",
    "priority_level": "low",
    "node_count": 1,
    "interarrival_time": 5,
    "submit_hour": 12,
    "submit_dayofweek": 0,
    "submit_day": 12,
    "submit_month": 2,
}


@pytest.fixture(scope="module")
def serving(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "workload_bundle.joblib"
    bundle = write_demo_bundle(path)
    with TestClient(create_app(path)) as client:
        yield client, bundle


def test_health(serving):
    client, _ = serving
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True
    assert response.json()["bundle_schema_version"] == 1
    assert response.json()["cpu_model"] == "Random forest"
    assert response.json()["memory_model"] == "Historical mean"


def test_prediction_matches_saved_pipeline(serving):
    client, bundle = serving
    expected_features = pd.DataFrame([{
        "Requested_CPUs": 4,
        "Requested_Memory(MB)": 8192,
        "Job_Type": "batch",
        "Priority_Level": "low",
        "Node_Count": 1,
        "Interarrival_Time": 5,
        "Submit_Hour": 12,
        "Submit_DayOfWeek": 0,
        "Submit_Day": 12,
        "Submit_Month": 2,
        "Hour_Sin": np.sin(np.pi),
        "Hour_Cos": np.cos(np.pi),
        "Day_Sin": 0.0,
        "Day_Cos": 1.0,
    }], columns=bundle["feature_columns"])

    expected_ratio = bundle["cpu_pipeline"].predict(expected_features)[0]
    response = client.post("/predict", json=SAMPLE)

    assert response.status_code == 200
    result = response.json()
    assert result["cpu"]["predicted_utilization_percent"] == pytest.approx(
        round(100 * expected_ratio, 2)
    )
    assert result["cpu"]["final_test_mae_pp"] == 1.25
    assert result["memory"]["typical_utilization_percent"] == 80.0
    assert result["memory"]["typical_range_percent"] == [70.0, 90.0]
    assert result["memory"]["final_test_mae_pp"] == 4.0
    assert result["final_test_jobs"] == 8
    assert result["warnings"] == []


def test_memory_outside_training_range_warns(serving):
    client, _ = serving
    response = client.post("/predict", json={**SAMPLE, "requested_memory_mb": 1})

    assert response.status_code == 200
    assert any("requested_memory_mb" in warning for warning in response.json()["warnings"])


@pytest.mark.parametrize("changes", [
    {"requested_cpus": 0},
    {"submit_hour": 24},
    {"job_type": "unknown"},
    {"unexpected_field": 1},
])
def test_invalid_requests_are_rejected(serving, changes):
    client, _ = serving
    response = client.post("/predict", json={**SAMPLE, **changes})
    assert response.status_code == 422


def test_startup_requires_bundle(tmp_path):
    with pytest.raises(RuntimeError, match="Missing model bundle"):
        with TestClient(create_app(tmp_path / "missing.joblib")):
            pass