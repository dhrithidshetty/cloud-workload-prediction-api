from pathlib import Path

import numpy as np
import pandas as pd


def main():
    project_dir = Path(__file__).resolve().parent
    input_path = project_dir / "cloud_workload_dataset.csv"
    output_path = project_dir / "data" / "cloud_workload_with_targets.csv"

    resource_columns = [
        "Requested_CPUs",
        "Used_CPUs",
        "Requested_Memory(MB)",
        "Used_Memory(MB)",
    ]
    required_columns = resource_columns + ["Submit_Time", "End_Time"]

    df = pd.read_csv(input_path)
    missing = sorted(set(required_columns) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("The CSV contains no jobs.")

    print(f"Jobs: {len(df):,}")
    print(f"Exact duplicate rows: {int(df.duplicated().sum()):,}")

    resources = df[resource_columns].apply(pd.to_numeric, errors="coerce")
    requested = resources[["Requested_CPUs", "Requested_Memory(MB)"]]
    used = resources[["Used_CPUs", "Used_Memory(MB)"]]

    submit = pd.to_datetime(
        df["Submit_Time"], format="mixed", errors="coerce", utc=True
    )
    end = pd.to_datetime(
        df["End_Time"], format="mixed", errors="coerce", utc=True
    )

    checks = {
        "Missing, non-numeric, or infinite resource values": int(
            (~np.isfinite(resources.to_numpy(dtype=float))).any(axis=1).sum()
        ),
        "Requested CPU or memory <= 0": int((requested <= 0).any(axis=1).sum()),
        "Used CPU or memory < 0": int((used < 0).any(axis=1).sum()),
        "Missing or invalid timestamps": int((submit.isna() | end.isna()).sum()),
        "End time before submission": int(end.lt(submit).sum()),
    }

    print("\nData checks (affected jobs)")
    for name, count in checks.items():
        print(f"  {name}: {count:,}")

    if any(checks.values()):
        raise ValueError("Resolve the data checks above before training. No CSV was written.")

    df[resource_columns] = resources
    df["CPU_Utilization"] = resources["Used_CPUs"] / resources["Requested_CPUs"]
    df["Memory_Utilization"] = (
        resources["Used_Memory(MB)"] / resources["Requested_Memory(MB)"]
    )
    df["CPU_Utilization_Percent"] = 100 * df["CPU_Utilization"]
    df["Memory_Utilization_Percent"] = 100 * df["Memory_Utilization"]

    target_columns = ["CPU_Utilization_Percent", "Memory_Utilization_Percent"]
    if not np.isfinite(df[target_columns].to_numpy(dtype=float)).all():
        raise ValueError("A calculated utilization value is infinite. No CSV was written.")

    print("\nUtilization summary (%)")
    print(df[target_columns].describe(percentiles=[0.05, 0.5, 0.95]).round(4))

    for column in target_columns:
        above_100 = int(df[column].gt(100).sum())
        print(f"{column} above 100%: {above_100:,}")

    # Use only early data for this diagnostic, leaving the final block unused.
    ordered_submit = submit.sort_values(kind="stable")
    val_start = ordered_submit.iloc[int(0.60 * len(df))]
    holdout_start = ordered_submit.iloc[int(0.80 * len(df))]
    fit_mask = submit.lt(val_start) & end.lt(val_start)
    val_mask = submit.ge(val_start) & submit.lt(holdout_start) & end.lt(holdout_start)

    fit_memory = df.loc[fit_mask, "Memory_Utilization_Percent"]
    val_memory = df.loc[val_mask, "Memory_Utilization_Percent"]

    print("\nMemory baseline diagnostic")
    print(f"  Fit jobs: {len(fit_memory):,}")
    print(f"  Validation jobs: {len(val_memory):,}")

    if not fit_memory.empty and not val_memory.empty:
        mean_memory = float(fit_memory.mean())
        baseline_mae = float((val_memory - mean_memory).abs().mean())
        print(f"  Training mean: {mean_memory:.4f}%")
        print(f"  Validation mean: {val_memory.mean():.4f}%")
        print(f"  Validation standard deviation: {val_memory.std(ddof=0):.4f} pp")
        print(f"  Mean-baseline validation MAE: {baseline_mae:.4f} pp")
    else:
        print("  Too few completed jobs for this diagnostic.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()