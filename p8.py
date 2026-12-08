
# ============================================================
# P8 - Compare Random Forest, XGBoost and LSTM
# ============================================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ------------------------------------------------------------
# 1. Define paths
# ------------------------------------------------------------

results_folder = r"C:\CCDL\results"
plots_folder = r"C:\CCDL\plots"

os.makedirs(results_folder, exist_ok=True)
os.makedirs(plots_folder, exist_ok=True)

# ------------------------------------------------------------
# 2. Load model results
# ------------------------------------------------------------

rf_path = os.path.join(
    results_folder, "random_forest_results.csv"
)

xgb_path = os.path.join(
    results_folder, "xgboost_results.csv"
)

lstm_path = os.path.join(
    results_folder, "lstm_results.csv"
)

rf = pd.read_csv(rf_path)
xgb = pd.read_csv(xgb_path)
lstm = pd.read_csv(lstm_path)

rf["Model"] = "Random Forest"
xgb["Model"] = "XGBoost"
lstm["Model"] = "LSTM"

# ------------------------------------------------------------
# 3. Combine results
# ------------------------------------------------------------

comparison = pd.concat(
    [rf, xgb, lstm],
    ignore_index=True
)

print("\n========================================")
print("MODEL COMPARISON RESULTS")
print("========================================")

print(comparison.to_string(index=False))

# Save full comparison
comparison_path = os.path.join(
    results_folder, "model_comparison.csv"
)

comparison.to_csv(comparison_path, index=False)

print("\nComparison table saved to:")
print(comparison_path)

# ------------------------------------------------------------
# 4. Create separate comparison graphs
# ------------------------------------------------------------

metrics = ["MAE", "RMSE", "R2"]

for target in comparison["Target"].unique():

    target_data = comparison[
        comparison["Target"] == target
    ].copy()

    for metric in metrics:

        plt.figure(figsize=(8, 5))

        plt.bar(
            target_data["Model"],
            target_data[metric]
        )

        plt.title(f"{metric} Comparison - {target}")
        plt.xlabel("Model")
        plt.ylabel(metric)
        plt.xticks(rotation=15)
        plt.tight_layout()

        filename = f"{target}_{metric}_comparison.png"

        plt.savefig(
            os.path.join(plots_folder, filename),
            dpi=300
        )

        plt.show()
        plt.close()

# ------------------------------------------------------------
# 5. Identify best model for each target
# ------------------------------------------------------------

print("\n========================================")
print("BEST MODEL BY TARGET")
print("========================================")

for target in comparison["Target"].unique():

    target_data = comparison[
        comparison["Target"] == target
    ]

    # Lower MAE and RMSE are better
    best_mae = target_data.loc[
        target_data["MAE"].idxmin()
    ]

    best_rmse = target_data.loc[
        target_data["RMSE"].idxmin()
    ]

    # Higher R2 is better
    best_r2 = target_data.loc[
        target_data["R2"].idxmax()
    ]

    print(f"\nTarget: {target}")
    print("Best MAE :", best_mae["Model"],
          "-", round(best_mae["MAE"], 5))
    print("Best RMSE:", best_rmse["Model"],
          "-", round(best_rmse["RMSE"], 5))
    print("Best R2  :", best_r2["Model"],
          "-", round(best_r2["R2"], 5))

print("\nP8 COMPLETED SUCCESSFULLY")
