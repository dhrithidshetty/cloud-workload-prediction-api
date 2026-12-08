# -*- coding: utf-8 -*-
"""
P6 - XGBoost Regression
Cloud Server Workload Prediction
"""

import pandas as pd
import numpy as np
import joblib
import os

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. LOAD DATASET
# ============================================================

file_path = r"C:\CCDL\data\model_dataset.csv"

df = pd.read_csv(file_path)

print("=" * 70)
print("P6 - XGBOOST")
print("=" * 70)

print("\nDataset shape:")
print(df.shape)


# ============================================================
# 2. INPUT FEATURES
# ============================================================

X = df.drop(
    [
        "CPU_Utilization",
        "Memory_Utilization"
    ],
    axis=1
)


# ============================================================
# 3. TARGET VARIABLES
# ============================================================

y_cpu = df["CPU_Utilization"]

y_memory = df["Memory_Utilization"]


# ============================================================
# 4. CHRONOLOGICAL TRAIN/TEST SPLIT
# ============================================================

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_cpu_train = y_cpu.iloc[:split_index]
y_cpu_test = y_cpu.iloc[split_index:]

y_memory_train = y_memory.iloc[:split_index]
y_memory_test = y_memory.iloc[split_index:]


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# 5. CATEGORICAL FEATURES
# ============================================================

categorical_features = [
    "Job_Type",
    "Priority_Level"
]


# ============================================================
# 6. NUMERICAL FEATURES
# ============================================================

numerical_features = [
    column
    for column in X.columns
    if column not in categorical_features
]


# ============================================================
# 7. PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[

        (
            "categorical",

            OneHotEncoder(
                handle_unknown="ignore"
            ),

            categorical_features
        ),

        (
            "numerical",

            "passthrough",

            numerical_features
        )
    ]
)


# ============================================================
# 8. FIT PREPROCESSOR
# ============================================================

X_train_processed = (
    preprocessor.fit_transform(
        X_train
    )
)


# ============================================================
# 9. TRANSFORM TEST DATA
# ============================================================

X_test_processed = (
    preprocessor.transform(
        X_test
    )
)


print("\nProcessed training shape:")
print(X_train_processed.shape)

print("\nProcessed testing shape:")
print(X_test_processed.shape)


# ============================================================
# 10. CPU XGBOOST MODEL
# ============================================================

print("\nTraining XGBoost CPU model...")

cpu_model = XGBRegressor(

    n_estimators=300,

    max_depth=6,

    learning_rate=0.05,

    subsample=0.8,

    colsample_bytree=0.8,

    objective="reg:squarederror",

    random_state=42
)


cpu_model.fit(
    X_train_processed,
    y_cpu_train
)

print("CPU model training completed.")


# ============================================================
# 11. MEMORY XGBOOST MODEL
# ============================================================

print("\nTraining XGBoost Memory model...")

memory_model = XGBRegressor(

    n_estimators=300,

    max_depth=6,

    learning_rate=0.05,

    subsample=0.8,

    colsample_bytree=0.8,

    objective="reg:squarederror",

    random_state=42
)


memory_model.fit(
    X_train_processed,
    y_memory_train
)

print("Memory model training completed.")


# ============================================================
# 12. CPU PREDICTIONS
# ============================================================

cpu_predictions = cpu_model.predict(
    X_test_processed
)


# ============================================================
# 13. MEMORY PREDICTIONS
# ============================================================

memory_predictions = memory_model.predict(
    X_test_processed
)


# ============================================================
# 14. CPU EVALUATION
# ============================================================

cpu_mae = mean_absolute_error(
    y_cpu_test,
    cpu_predictions
)

cpu_rmse = np.sqrt(
    mean_squared_error(
        y_cpu_test,
        cpu_predictions
    )
)

cpu_r2 = r2_score(
    y_cpu_test,
    cpu_predictions
)


# ============================================================
# 15. MEMORY EVALUATION
# ============================================================

memory_mae = mean_absolute_error(
    y_memory_test,
    memory_predictions
)

memory_rmse = np.sqrt(
    mean_squared_error(
        y_memory_test,
        memory_predictions
    )
)

memory_r2 = r2_score(
    y_memory_test,
    memory_predictions
)


# ============================================================
# 16. DISPLAY CPU RESULTS
# ============================================================

print("\n" + "=" * 70)
print("CPU UTILIZATION - XGBOOST")
print("=" * 70)

print("MAE  :", cpu_mae)
print("RMSE :", cpu_rmse)
print("R2   :", cpu_r2)


# ============================================================
# 17. DISPLAY MEMORY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("MEMORY UTILIZATION - XGBOOST")
print("=" * 70)

print("MAE  :", memory_mae)
print("RMSE :", memory_rmse)
print("R2   :", memory_r2)


# ============================================================
# 18. DISPLAY SAMPLE PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("FIRST 10 PREDICTIONS")
print("=" * 70)

prediction_results = pd.DataFrame({

    "Actual_CPU":
        y_cpu_test.iloc[:10].values,

    "Predicted_CPU":
        cpu_predictions[:10],

    "Actual_Memory":
        y_memory_test.iloc[:10].values,

    "Predicted_Memory":
        memory_predictions[:10]
})

print(prediction_results)


# ============================================================
# 19. CREATE MODELS FOLDER
# ============================================================

models_folder = r"C:\CCDL\models"

os.makedirs(
    models_folder,
    exist_ok=True
)


# ============================================================
# 20. SAVE CPU MODEL
# ============================================================

cpu_model_path = (
    r"C:\CCDL\models\xgboost_cpu.pkl"
)

joblib.dump(
    cpu_model,
    cpu_model_path
)


# ============================================================
# 21. SAVE MEMORY MODEL
# ============================================================

memory_model_path = (
    r"C:\CCDL\models\xgboost_memory.pkl"
)

joblib.dump(
    memory_model,
    memory_model_path
)


# ============================================================
# 22. SAVE PREPROCESSOR
# ============================================================

preprocessor_path = (
    r"C:\CCDL\models\xgboost_preprocessor.pkl"
)

joblib.dump(
    preprocessor,
    preprocessor_path
)


# ============================================================
# 23. SAVE RESULTS
# ============================================================

results_folder = r"C:\CCDL\results"

os.makedirs(
    results_folder,
    exist_ok=True
)

results = pd.DataFrame({

    "Target": [
        "CPU_Utilization",
        "Memory_Utilization"
    ],

    "MAE": [
        cpu_mae,
        memory_mae
    ],

    "RMSE": [
        cpu_rmse,
        memory_rmse
    ],

    "R2": [
        cpu_r2,
        memory_r2
    ]
})

results_path = (
    r"C:\CCDL\results\xgboost_results.csv"
)

results.to_csv(
    results_path,
    index=False
)


# ============================================================
# 24. FINISHED
# ============================================================

print("\n" + "=" * 70)
print("P6 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nCPU model:")
print(cpu_model_path)

print("\nMemory model:")
print(memory_model_path)

print("\nPreprocessor:")
print(preprocessor_path)

print("\nResults:")
print(results_path)