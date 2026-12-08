# ============================================================
# P7 - LSTM Model for Cloud Server Workload Prediction
# ============================================================

import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

import joblib


# ------------------------------------------------------------
# 1. Load dataset
# ------------------------------------------------------------

data_path = r"C:\CCDL\data\model_dataset.csv"

df = pd.read_csv(data_path)

print("Dataset loaded successfully.")
print("Shape:", df.shape)


# ------------------------------------------------------------
# 2. Sort data chronologically
# ------------------------------------------------------------

# Load original timestamp information
original_path = r"C:\CCDL\data\cloud_workload_with_targets.csv"

time_df = pd.read_csv(original_path)

time_df["Submit_Time"] = pd.to_datetime(time_df["Submit_Time"])

# Sort model dataset using Submit_Time
df["Submit_Time"] = time_df["Submit_Time"]

df = df.sort_values("Submit_Time").reset_index(drop=True)


# ------------------------------------------------------------
# 3. Define features and targets
# ------------------------------------------------------------

features = [
    "Requested_CPUs",
    "Requested_Memory(MB)",
    "Job_Type",
    "Priority_Level",
    "Node_Count",
    "Interarrival_Time",
    "Submit_Hour",
    "Submit_DayOfWeek",
    "Submit_Day",
    "Submit_Month",
    "Hour_Sin",
    "Hour_Cos",
    "Day_Sin",
    "Day_Cos"
]

targets = [
    "CPU_Utilization",
    "Memory_Utilization"
]


# ------------------------------------------------------------
# 4. Chronological train-test split
# ------------------------------------------------------------

split_index = int(len(df) * 0.80)

train_df = df.iloc[:split_index].copy()
test_df = df.iloc[split_index:].copy()

print("\nTraining samples:", len(train_df))
print("Testing samples:", len(test_df))


# ------------------------------------------------------------
# 5. Separate numerical and categorical features
# ------------------------------------------------------------

categorical_features = [
    "Job_Type",
    "Priority_Level"
]

numerical_features = [
    col for col in features
    if col not in categorical_features
]


# ------------------------------------------------------------
# 6. Preprocess training data
# ------------------------------------------------------------

# One-hot encode categorical variables
encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

X_train_cat = encoder.fit_transform(
    train_df[categorical_features]
)

X_test_cat = encoder.transform(
    test_df[categorical_features]
)


# Scale numerical variables
scaler = StandardScaler()

X_train_num = scaler.fit_transform(
    train_df[numerical_features]
)

X_test_num = scaler.transform(
    test_df[numerical_features]
)


# Combine numerical + categorical features
X_train_processed = np.hstack(
    [X_train_num, X_train_cat]
)

X_test_processed = np.hstack(
    [X_test_num, X_test_cat]
)


# ------------------------------------------------------------
# 7. Prepare target values
# ------------------------------------------------------------

y_train = train_df[targets].values
y_test = test_df[targets].values


# ------------------------------------------------------------
# 8. Create sequences for LSTM
# ------------------------------------------------------------

sequence_length = 10


def create_sequences(X, y, sequence_length):
    
    X_sequences = []
    y_sequences = []
    
    for i in range(sequence_length, len(X)):
        
        X_sequences.append(
            X[i-sequence_length:i]
        )
        
        y_sequences.append(
            y[i]
        )
    
    return np.array(X_sequences), np.array(y_sequences)


X_train_seq, y_train_seq = create_sequences(
    X_train_processed,
    y_train,
    sequence_length
)


# For test data, include the final training observations
# so the first test prediction has historical context.

X_combined_processed = np.vstack(
    [X_train_processed[-sequence_length:], X_test_processed]
)

y_combined = np.vstack(
    [y_train[-sequence_length:], y_test]
)

X_test_seq, y_test_seq = create_sequences(
    X_combined_processed,
    y_combined,
    sequence_length
)


print("\nLSTM training shape:", X_train_seq.shape)
print("LSTM testing shape:", X_test_seq.shape)


# ------------------------------------------------------------
# 9. Build LSTM model
# ------------------------------------------------------------

model = Sequential()

model.add(
    LSTM(
        64,
        input_shape=(
            X_train_seq.shape[1],
            X_train_seq.shape[2]
        )
    )
)

model.add(
    Dropout(0.2)
)

model.add(
    Dense(
        32,
        activation="relu"
    )
)

model.add(
    Dense(
        2
    )
)


# ------------------------------------------------------------
# 10. Compile model
# ------------------------------------------------------------

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="mse"
)


# ------------------------------------------------------------
# 11. Early stopping
# ------------------------------------------------------------

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)


# ------------------------------------------------------------
# 12. Train LSTM
# ------------------------------------------------------------

print("\nTraining LSTM model...")

history = model.fit(
    X_train_seq,
    y_train_seq,
    epochs=100,
    batch_size=32,
    validation_split=0.20,
    callbacks=[early_stopping],
    verbose=1,
    shuffle=False
)


# ------------------------------------------------------------
# 13. Make predictions
# ------------------------------------------------------------

print("\nMaking predictions...")

predictions = model.predict(
    X_test_seq
)


cpu_actual = y_test_seq[:, 0]
memory_actual = y_test_seq[:, 1]

cpu_predicted = predictions[:, 0]
memory_predicted = predictions[:, 1]


# ------------------------------------------------------------
# 14. Calculate evaluation metrics
# ------------------------------------------------------------

cpu_mae = mean_absolute_error(
    cpu_actual,
    cpu_predicted
)

cpu_rmse = np.sqrt(
    mean_squared_error(
        cpu_actual,
        cpu_predicted
    )
)

cpu_r2 = r2_score(
    cpu_actual,
    cpu_predicted
)


memory_mae = mean_absolute_error(
    memory_actual,
    memory_predicted
)

memory_rmse = np.sqrt(
    mean_squared_error(
        memory_actual,
        memory_predicted
    )
)

memory_r2 = r2_score(
    memory_actual,
    memory_predicted
)


# ------------------------------------------------------------
# 15. Display results
# ------------------------------------------------------------

print("\n========================================")
print("LSTM MODEL RESULTS")
print("========================================")

print("\nCPU Utilization:")
print("MAE  :", cpu_mae)
print("RMSE :", cpu_rmse)
print("R2   :", cpu_r2)

print("\nMemory Utilization:")
print("MAE  :", memory_mae)
print("RMSE :", memory_rmse)
print("R2   :", memory_r2)


# ------------------------------------------------------------
# 16. Save model
# ------------------------------------------------------------

model_path = r"C:\CCDL\models\lstm_model.keras"

model.save(model_path)

print("\nLSTM model saved to:")
print(model_path)


# ------------------------------------------------------------
# 17. Save preprocessing objects
# ------------------------------------------------------------

encoder_path = r"C:\CCDL\models\lstm_encoder.pkl"

scaler_path = r"C:\CCDL\models\lstm_scaler.pkl"

joblib.dump(
    encoder,
    encoder_path
)

joblib.dump(
    scaler,
    scaler_path
)

print("\nPreprocessing objects saved.")


# ------------------------------------------------------------
# 18. Save results
# ------------------------------------------------------------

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


results_path = r"C:\CCDL\results\lstm_results.csv"

results.to_csv(
    results_path,
    index=False
)

print("\nResults saved to:")
print(results_path)


# ------------------------------------------------------------
# 19. Save training history
# ------------------------------------------------------------

history_df = pd.DataFrame(
    history.history
)

history_path = r"C:\CCDL\results\lstm_training_history.csv"

history_df.to_csv(
    history_path,
    index=False
)

print("\nTraining history saved to:")
print(history_path)


print("\n========================================")
print("P7 COMPLETED SUCCESSFULLY")
print("========================================")