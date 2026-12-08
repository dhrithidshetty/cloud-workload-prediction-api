from pathlib import Path

import numpy as np
import pandas as pd


BASE_FEATURES = [
    "Requested_CPUs",
    "Requested_Memory(MB)",
    "Job_Type",
    "Priority_Level",
    "Node_Count",
    "Interarrival_Time",
]

CATEGORICAL_FEATURES = ["Job_Type", "Priority_Level"]

FEATURES = BASE_FEATURES + [
    "Submit_Hour",
    "Submit_DayOfWeek",
    "Submit_Day",
    "Submit_Month",
    "Hour_Sin",
    "Hour_Cos",
    "Day_Sin",
    "Day_Cos",
]

TARGETS = ["CPU_Utilization", "Memory_Utilization"]
TIMESTAMPS = ["Submit_Time", "End_Time"]
SPLITS = ["fit", "validation", "test", "purged"]


def main():
    data_dir = Path(__file__).resolve().parent / "data"
    source = data_dir / "cloud_workload_with_targets.csv"

    df = pd.read_csv(source)
    required = BASE_FEATURES + TARGETS + TIMESTAMPS
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if len(df) < 10:
        raise ValueError("At least 10 jobs are needed for a chronological split.")

    for column in TIMESTAMPS:
        df[column] = pd.to_datetime(
            df[column], format="mixed", errors="coerce", utc=True
        )

    if df[TIMESTAMPS].isna().any().any():
        raise ValueError("Submit_Time or End_Time contains missing or invalid timestamps.")
    if df["End_Time"].lt(df["Submit_Time"]).any():
        raise ValueError("Some jobs end before submission.")

    numeric_columns = [
        name for name in BASE_FEATURES if name not in CATEGORICAL_FEATURES
    ] + TARGETS

    numeric = df[numeric_columns].apply(pd.to_numeric, errors="coerce")
    invalid = (~np.isfinite(numeric)).sum()
    if invalid.any():
        raise ValueError(f"Invalid numeric values by column:\n{invalid[invalid.gt(0)]}")

    df[numeric_columns] = numeric

    for column in CATEGORICAL_FEATURES:
        values = df[column].astype("string").str.strip()
        if values.isna().any() or values.eq("").any():
            raise ValueError(f"{column} contains missing or empty values.")
        df[column] = values

    if df["Node_Count"].le(0).any() or df["Node_Count"].mod(1).ne(0).any():
        raise ValueError("Node_Count must contain positive integers.")
    if df["Interarrival_Time"].lt(0).any():
        raise ValueError("Interarrival_Time contains negative values.")

    df = df.sort_values("Submit_Time", kind="stable", ignore_index=True)
    submit = df["Submit_Time"]
    end = df["End_Time"]

    df["Submit_Hour"] = submit.dt.hour
    df["Submit_DayOfWeek"] = submit.dt.dayofweek
    df["Submit_Day"] = submit.dt.day
    df["Submit_Month"] = submit.dt.month

    hour_angle = 2 * np.pi * df["Submit_Hour"] / 24
    day_angle = 2 * np.pi * df["Submit_DayOfWeek"] / 7

    df["Hour_Sin"] = np.sin(hour_angle)
    df["Hour_Cos"] = np.cos(hour_angle)
    df["Day_Sin"] = np.sin(day_angle)
    df["Day_Cos"] = np.cos(day_angle)

    validation_start = submit.iloc[int(0.60 * len(df))]
    test_start = submit.iloc[int(0.80 * len(df))]

    fit = submit.lt(validation_start) & end.lt(validation_start)
    validation = (
        submit.ge(validation_start) & submit.lt(test_start) & end.lt(test_start)
    )
    test = submit.ge(test_start)

    df["Split"] = np.select(
        [fit, validation, test],
        ["fit", "validation", "test"],
        default="purged",
    )

    counts = df["Split"].value_counts().reindex(SPLITS, fill_value=0)
    if counts.loc[["fit", "validation", "test"]].min() < 2:
        raise ValueError(f"Too few jobs in a chronological partition:\n{counts}")

    legacy_path = data_dir / "model_dataset.csv"
    temporal_path = data_dir / "model_dataset_temporal.csv"

    df[FEATURES + TARGETS].to_csv(legacy_path, index=False)
    df[TIMESTAMPS + ["Split"] + FEATURES + TARGETS].to_csv(
        temporal_path, index=False
    )

    print(f"Prepared {len(df):,} jobs with {len(FEATURES)} input features.")
    print(f"Validation starts: {validation_start.isoformat()}")
    print(f"Final test starts: {test_start.isoformat()}")
    print("\nJobs by split")
    print(counts.to_string())
    print(f"\nSaved: {legacy_path}")
    print(f"Saved: {temporal_path}")


if __name__ == "__main__":
    main()