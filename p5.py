from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from p4 import CATEGORICAL_FEATURES, FEATURES, TARGETS


NUMERICAL_FEATURES = [
    column for column in FEATURES if column not in CATEGORICAL_FEATURES
]


def make_preprocessor(numerical_transformer):
    return ColumnTransformer([
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            CATEGORICAL_FEATURES,
        ),
        ("numerical", numerical_transformer, NUMERICAL_FEATURES),
    ])


def make_models():
    return {
        "Historical mean": DummyRegressor(strategy="mean"),
        "Ridge": make_pipeline(
            make_preprocessor(StandardScaler()),
            Ridge(alpha=1.0),
        ),
        "Random forest": make_pipeline(
            make_preprocessor("passthrough"),
            RandomForestRegressor(
                n_estimators=300,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    }


def main():
    project_dir = Path(__file__).resolve().parent
    input_path = project_dir / "data" / "model_dataset_temporal.csv"
    output_path = project_dir / "results" / "p5_validation_results.csv"

    data = pd.read_csv(input_path, usecols=["Split", *FEATURES, *TARGETS])
    fit = data.loc[data["Split"].eq("fit")]
    validation = data.loc[data["Split"].eq("validation")]

    if fit.empty or len(validation) < 2:
        raise ValueError("Run p4.py first and check the fitting and validation counts.")

    x_fit = fit[FEATURES]
    x_validation = validation[FEATURES]
    rows = []

    for target in TARGETS:
        y_fit = fit[target]
        y_validation = validation[target]

        for name, model in make_models().items():
            model.fit(x_fit, y_fit)
            prediction = np.maximum(model.predict(x_validation), 0.0)

            rows.append({
                "Target": target,
                "Model": name,
                "MAE_pp": 100 * mean_absolute_error(y_validation, prediction),
                "RMSE_pp": 100 * np.sqrt(mean_squared_error(y_validation, prediction)),
                "R2": (
                    r2_score(y_validation, prediction)
                    if y_validation.nunique() > 1
                    else np.nan
                ),
            })

    results = pd.DataFrame(rows)
    baseline_mae = (
        results.loc[results["Model"].eq("Historical mean")]
        .set_index("Target")["MAE_pp"]
    )
    results["MAE_gain_vs_mean_pp"] = (
        results["Target"].map(baseline_mae) - results["MAE_pp"]
    )
    results = results.sort_values(["Target", "MAE_pp"]).reset_index(drop=True)

    print(f"Fitting jobs: {len(fit):,}")
    print(f"Validation jobs: {len(validation):,}")
    print("\nValidation results, sorted by MAE within each target")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("\nA positive MAE gain means the model beat the historical mean.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False, float_format="%.8f")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()