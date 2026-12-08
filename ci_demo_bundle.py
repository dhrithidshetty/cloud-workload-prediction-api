import argparse
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline

from p4 import FEATURES
from p5 import make_preprocessor


def write_demo_bundle(output):
    if output.exists():
        raise FileExistsError(f"Refusing to replace an existing bundle: {output}")

    rows = []
    targets = []

    for index in range(32):
        cpus = [2, 4, 8, 16][index % 4]
        hour = index % 24
        weekday = index % 7
        hour_angle = 2 * np.pi * hour / 24
        day_angle = 2 * np.pi * weekday / 7

        rows.append({
            "Requested_CPUs": cpus,
            "Requested_Memory(MB)": 4096 if index % 2 == 0 else 8192,
            "Job_Type": "batch" if index % 2 == 0 else "interactive",
            "Priority_Level": "low" if index % 3 == 0 else "medium",
            "Node_Count": 1 + index % 3,
            "Interarrival_Time": 5,
            "Submit_Hour": hour,
            "Submit_DayOfWeek": weekday,
            "Submit_Day": 1 + index % 28,
            "Submit_Month": 2,
            "Hour_Sin": np.sin(hour_angle),
            "Hour_Cos": np.cos(hour_angle),
            "Day_Sin": np.sin(day_angle),
            "Day_Cos": np.cos(day_angle),
        })
        targets.append(0.50 + cpus / 40)

    features = pd.DataFrame(rows, columns=FEATURES)
    pipeline = make_pipeline(
        make_preprocessor("passthrough"),
        RandomForestRegressor(n_estimators=8, random_state=42),
    )
    pipeline.fit(features, targets)

    bundle = {
        "schema_version": 1,
        "feature_columns": list(FEATURES),
        "cpu_pipeline": pipeline,
        "cpu_model": "Random forest",
        "memory_model": "Historical mean",
        "memory_mean": 0.80,
        "memory_p05": 0.70,
        "memory_p95": 0.90,
        "known_cpu_values": [2, 4, 8, 16],
        "ranges": {
            "Requested_Memory(MB)": [4096, 8192],
            "Node_Count": [1, 3],
            "Interarrival_Time": [5, 5],
        },
        "fit_jobs": len(features),
        "test_jobs": 8,
        # Synthetic metadata for verifying that the API reads the bundle.
        "test_metrics": {
            "CPU_Utilization": {"MAE_pp": 1.25, "RMSE_pp": 2.0, "R2": 0.9},
            "Memory_Utilization": {"MAE_pp": 4.0, "RMSE_pp": 5.0, "R2": 0.0},
        },
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "joblib": joblib.__version__,
        },
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output, compress=3)
    return bundle


def main():
    parser = argparse.ArgumentParser(description="Create a synthetic bundle for CI.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    write_demo_bundle(args.output)
    print(f"Saved synthetic bundle: {args.output}")


if __name__ == "__main__":
    main()