
# ============================================================
# P9 - Cloud Server Workload Prediction Program
# Model: Random Forest
# ============================================================

import os
import joblib
import pandas as pd

# ------------------------------------------------------------
# 1. File paths
# ------------------------------------------------------------

model_path = r"C:\CCDL\models\random_forest.pkl"
preprocessor_path = r"C:\CCDL\models\random_forest_preprocessor.pkl"

# ------------------------------------------------------------
# 2. Load trained model and preprocessor
# ------------------------------------------------------------

if not os.path.exists(model_path):
    raise FileNotFoundError(
        f"Random Forest model not found: {model_path}"
    )

if not os.path.exists(preprocessor_path):
    raise FileNotFoundError(
        f"Preprocessor not found: {preprocessor_path}"
    )

model = joblib.load(model_path)
preprocessor = joblib.load(preprocessor_path)

print("Random Forest model loaded successfully!")
print("Preprocessor loaded successfully!")

# ------------------------------------------------------------
# 3. Input workload details
# ------------------------------------------------------------

print("\n========================================")
print("CLOUD WORKLOAD PREDICTION")
print("========================================")

requested_cpus = float(
    input("Enter requested CPUs: ")
)

requested_memory = float(
    input("Enter requested memory (MB): ")
)

job_type = input(
    "Enter job type (batch/interactive/MPI/GPU): "
).strip()

priority = input(
    "Enter priority (low/medium/high): "
).strip()

node_count = int(
    input("Enter node count: ")
)

interarrival_time = float(
    input("Enter interarrival time: ")
)

submit_hour = int(
    input("Enter submission hour (0-23): ")
)

submit_dayofweek = int(
    input("Enter day of week (Monday=0, Sunday=6): ")
)

submit_day = int(
    input("Enter day of month (1-31): ")
)

submit_month = int(
    input("Enter month (1-12): ")
)

# ------------------------------------------------------------
# 4. Validate basic input values
# ------------------------------------------------------------

if requested_cpus <= 0:
    raise ValueError("Requested CPUs must be greater than zero.")

if requested_memory <= 0:
    raise ValueError("Requested memory must be greater than zero.")

if node_count <= 0:
    raise ValueError("Node count must be greater than zero.")

if interarrival_time < 0:
    raise ValueError("Interarrival time cannot be negative.")

if not 0 <= submit_hour <= 23:
    raise ValueError("Submission hour must be between 0 and 23.")

if not 0 <= submit_dayofweek <= 6:
    raise ValueError("Day of week must be between 0 and 6.")

if not 1 <= submit_day <= 31:
    raise ValueError("Day of month must be between 1 and 31.")

if not 1 <= submit_month <= 12:
    raise ValueError("Month must be between 1 and 12.")

if job_type not in ["batch", "interactive", "MPI", "GPU"]:
    raise ValueError("Invalid job type.")

if priority not in ["low", "medium", "high"]:
    raise ValueError("Invalid priority.")

# ------------------------------------------------------------
# 5. Feature engineering
# ------------------------------------------------------------

import numpy as np

hour_sin = np.sin(2 * np.pi * submit_hour / 24)
hour_cos = np.cos(2 * np.pi * submit_hour / 24)

day_sin = np.sin(2 * np.pi * submit_dayofweek / 7)
day_cos = np.cos(2 * np.pi * submit_dayofweek / 7)

input_data = pd.DataFrame([{
    "Requested_CPUs": requested_cpus,
    "Requested_Memory(MB)": requested_memory,
    "Job_Type": job_type,
    "Priority_Level": priority,
    "Node_Count": node_count,
    "Interarrival_Time": interarrival_time,
    "Submit_Hour": submit_hour,
    "Submit_DayOfWeek": submit_dayofweek,
    "Submit_Day": submit_day,
    "Submit_Month": submit_month,
    "Hour_Sin": hour_sin,
    "Hour_Cos": hour_cos,
    "Day_Sin": day_sin,
    "Day_Cos": day_cos
}])

# ------------------------------------------------------------
# 6. Preprocess and predict
# ------------------------------------------------------------

processed_input = preprocessor.transform(input_data)

prediction = model.predict(processed_input)

cpu_utilization = float(prediction[0][0])
memory_utilization = float(prediction[0][1])

# ------------------------------------------------------------
# 7. Display predictions
# ------------------------------------------------------------

print("\n========================================")
print("PREDICTION RESULTS")
print("========================================")

print(
    f"Predicted CPU utilization: "
    f"{cpu_utilization * 100:.2f}%"
)

print(
    f"Predicted memory utilization: "
    f"{memory_utilization * 100:.2f}%"
)

print("\nNote: Predictions are estimates, not guarantees.")

print("\nP9 COMPLETED SUCCESSFULLY")
