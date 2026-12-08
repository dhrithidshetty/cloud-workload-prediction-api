from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from p4 import FEATURES, TARGETS
from p5 import make_models


SELECTED_MODELS = {
    "CPU_Utilization": "Random forest",
    "Memory_Utilization": "Historical mean",
}


def fit_selected_models(fit):
    models = {}
    for target, name in SELECTED_MODELS.items():
        model = make_models()[name]
        model.fit(fit[FEATURES], fit[target])
        models[target] = model
    return models


def evaluate(model, test, target, name, role):
    actual = test[target]
    prediction = np.maximum(model.predict(test[FEATURES]), 0.0)

    return {
        "Target": target,
        "Model": name,
        "Role": role,
        "MAE_pp": 100 * mean_absolute_error(actual, prediction),
        "RMSE_pp": 100 * np.sqrt(mean_squared_error(actual, prediction)),
        "R2": r2_score(actual, prediction) if actual.nunique() > 1 else np.nan,
    }


def main():
    project_dir = Path(__file__).resolve().parent
    input_path = project_dir / "data" / "model_dataset_temporal.csv"
    output_path = project_dir / "results" / "p11_final_test_results.csv"

    data = pd.read_csv(
        input_path,
        usecols=["Submit_Time", "End_Time", "Split", *FEATURES, *TARGETS],
    )

    fit = data.loc[data["Split"].eq("fit")]
    validation = data.loc[data["Split"].eq("validation")]
    test = data.loc[data["Split"].eq("test")]

    if fit.empty or validation.empty or len(test) < 2:
        raise ValueError("Run p4.py first and check the chronological split counts.")

    fit_end = pd.to_datetime(fit["End_Time"], format="mixed", utc=True)
    validation_submit = pd.to_datetime(
        validation["Submit_Time"], format="mixed", utc=True
    )
    validation_end = pd.to_datetime(
        validation["End_Time"], format="mixed", utc=True
    )
    test_submit = pd.to_datetime(test["Submit_Time"], format="mixed", utc=True)

    if fit_end.max() >= validation_submit.min():
        raise ValueError("Some fitting outcomes were unavailable when validation started.")
    if validation_end.max() >= test_submit.min():
        raise ValueError("Some validation outcomes were unavailable when testing started.")

    selected = fit_selected_models(fit)
    rows = [
        evaluate(selected[target], test, target, name, "Selected on validation")
        for target, name in SELECTED_MODELS.items()
    ]

    cpu_baseline = make_models()["Historical mean"]
    cpu_baseline.fit(fit[FEATURES], fit["CPU_Utilization"])
    rows.insert(
        1,
        evaluate(
            cpu_baseline,
            test,
            "CPU_Utilization",
            "Historical mean",
            "Reference baseline",
        ),
    )

    results = pd.DataFrame(rows)
    print(f"Fitting jobs: {len(fit):,}")
    print(f"Final test jobs: {len(test):,}")
    print(f"First test submission: {test_submit.min().isoformat()}")
    print("\nFinal test results")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.6f}"))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False, float_format="%.8f")
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()