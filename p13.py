import argparse
import json
import math
from urllib.error import HTTPError
from urllib.request import Request, urlopen


BASE_URL = "http://127.0.0.1:8001"

SAMPLE_JOB = {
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


def call_api(base_url, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        base_url.rstrip("/") + path,
        data=data,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        with error:
            return error.code, json.load(error)


def expect(label, actual, expected):
    if actual != expected:
        raise RuntimeError(f"{label}: expected {expected!r}, got {actual!r}")


def expect_number(label, actual, expected):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-6):
        raise RuntimeError(f"{label}: expected {expected}, got {actual}")


def smoke_test(base_url):
    status, health = call_api(base_url, "/health")
    expect("GET /health status", status, 200)
    expect("Model loaded", health["model_loaded"], True)
    expect("Bundle schema", health["bundle_schema_version"], 1)
    expect("CPU model", health["cpu_model"], "Random forest")
    expect("Memory model", health["memory_model"], "Historical mean")
    print("PASS: /health loaded the expected bundle.")

    status, result = call_api(base_url, "/predict", SAMPLE_JOB)
    expect("Valid prediction status", status, 200)
    expect("Final test jobs", result["final_test_jobs"], 713)
    expect("Valid request warnings", result["warnings"], [])
    expect_number("Sample CPU prediction (%)", result["cpu"]["predicted_utilization_percent"], 75)
    expect_number("CPU test MAE (pp)", result["cpu"]["final_test_mae_pp"], 0.881224)
    expect_number("CPU test R²", result["cpu"]["final_test_r2"], 0.983471)
    expect_number("Typical memory (%)", result["memory"]["typical_utilization_percent"], 92.5957)
    expect_number("Memory test MAE (pp)", result["memory"]["final_test_mae_pp"], 3.752067)
    print("PASS: /predict matches the verified model and memory baseline.")

    outside_range = {**SAMPLE_JOB, "requested_memory_mb": 1}
    status, result = call_api(base_url, "/predict", outside_range)
    expect("Out-of-range prediction status", status, 200)
    if not any("requested_memory_mb" in warning for warning in result["warnings"]):
        raise RuntimeError("Expected a requested_memory_mb range warning.")
    print("PASS: An out-of-range memory request returns a warning.")

    invalid = {**SAMPLE_JOB, "submit_hour": 24}
    status, _ = call_api(base_url, "/predict", invalid)
    expect("Invalid submission hour status", status, 422)
    print("PASS: An invalid submission hour is rejected.")

    print(f"\nAll smoke checks passed against {base_url}")


def main():
    parser = argparse.ArgumentParser(description="Smoke-test the workload API.")
    parser.add_argument("--base-url", default=BASE_URL)
    args = parser.parse_args()
    smoke_test(args.base_url)


if __name__ == "__main__":
    main()