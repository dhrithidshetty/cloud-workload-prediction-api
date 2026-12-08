import platform
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

from p4 import FEATURES
from p11 import SELECTED_MODELS, evaluate, fit_selected_models


RANGE_COLUMNS = ["Requested_Memory(MB)", "Node_Count", "Interarrival_Time"]
METRIC_COLUMNS = ["MAE_pp", "RMSE_pp", "R2"]


def main():
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / "data" / "model_dataset_temporal.csv"
    metrics_path = project_dir / "results" / "p11_final_test_results.csv"
    bundle_path = project_dir / "models" / "workload_bundle.joblib"

    data = pd.read_csv(data_path)
    fit = data.loc[data["Split"].eq("fit")]
    test = data.loc[data["Split"].eq("test")]

    if fit.empty or len(test) < 2:
        raise ValueError("Run p4.py first and check the fitting and test counts.")

    saved = pd.read_csv(metrics_path)
    selected_rows = saved.loc[saved["Role"].eq("Selected on validation")]
    selected_rows = selected_rows.set_index(["Target", "Model"], verify_integrity=True)

    models = fit_selected_models(fit)
    verified_metrics = {}

    for target, name in SELECTED_MODELS.items():
        replay = evaluate(models[target], test, target, name, "Selected on validation")
        recorded = selected_rows.loc[(target, name), METRIC_COLUMNS].to_numpy(dtype=float)
        current = np.array([replay[column] for column in METRIC_COLUMNS], dtype=float)

        if not np.allclose(current, recorded, rtol=0, atol=1e-7, equal_nan=True):
            raise RuntimeError(
                f"{target} scores differ from p11_final_test_results.csv. "
                "Run p11.py with the current data and Python environment first."
            )

        verified_metrics[target] = {
            "model": name,
            **{column: float(replay[column]) for column in METRIC_COLUMNS},
        }

    memory = fit["Memory_Utilization"]
    memory_mean = float(memory.mean())

    bundle = {
        "schema_version": 1,
        "feature_columns": list(FEATURES),
        "cpu_pipeline": models["CPU_Utilization"],
        "cpu_model": SELECTED_MODELS["CPU_Utilization"],
        "memory_model": SELECTED_MODELS["Memory_Utilization"],
        "memory_mean": memory_mean,
        "memory_p05": float(memory.quantile(0.05)),
        "memory_p95": float(memory.quantile(0.95)),
        "known_cpu_values": sorted(float(value) for value in fit["Requested_CPUs"].unique()),
        "ranges": {
            column: [float(fit[column].min()), float(fit[column].max())]
            for column in RANGE_COLUMNS
        },
        "fit_jobs": len(fit),
        "test_jobs": len(test),
        "test_metrics": verified_metrics,
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "joblib": joblib.__version__,
        },
    }

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=bundle_path.parent,
        prefix="workload_bundle_",
        suffix=".tmp",
        delete=False,
    ) as temporary:
        staged_path = Path(temporary.name)

    try:
        joblib.dump(bundle, staged_path, compress=3)
        restored = joblib.load(staged_path)

        sample = test[FEATURES].iloc[:5]
        expected = bundle["cpu_pipeline"].predict(sample)
        actual = restored["cpu_pipeline"].predict(sample)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

        staged_path.replace(bundle_path)
    finally:
        staged_path.unlink(missing_ok=True)

    cpu = verified_metrics["CPU_Utilization"]
    memory_test = verified_metrics["Memory_Utilization"]

    print(f"Verified final test on {len(test):,} jobs.")
    print(f"CPU test MAE: {cpu['MAE_pp']:.6f} pp")
    print(f"CPU test R2: {cpu['R2']:.6f}")
    print(f"Memory baseline served by the bundle: {100 * memory_mean:.4f}%")
    print(f"Memory test MAE: {memory_test['MAE_pp']:.6f} pp")
    print(f"Training versions: {bundle['versions']}")
    print(f"Saved and reload-checked: {bundle_path}")


if __name__ == "__main__":
    main()