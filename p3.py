# -*- coding: utf-8 -*-
"""
P3 - Exploratory Data Analysis
Cloud Server Workload Prediction
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


# ============================================================
# 1. LOAD PROCESSED DATASET
# ============================================================

file_path = r"C:\CCDL\data\cloud_workload_with_targets.csv"

df = pd.read_csv(file_path)

print("=" * 70)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 70)

print("\nDataset shape:")
print(df.shape)


# ============================================================
# 2. CREATE PLOTS FOLDER
# ============================================================

plots_folder = r"C:\CCDL\plots"

os.makedirs(plots_folder, exist_ok=True)


# ============================================================
# 3. CONVERT TIME COLUMNS
# ============================================================

df["Submit_Time"] = pd.to_datetime(df["Submit_Time"])
df["Start_Time"] = pd.to_datetime(df["Start_Time"])
df["End_Time"] = pd.to_datetime(df["End_Time"])


# ============================================================
# 4. DISPLAY BASIC INFORMATION
# ============================================================

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())


# ============================================================
# 5. JOB TYPE DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Job_Type"
)

plt.title("Distribution of Job Types")
plt.xlabel("Job Type")
plt.ylabel("Number of Jobs")

plt.tight_layout()

plt.savefig(
    os.path.join(
        plots_folder,
        "01_job_type_distribution.png"
    )
)

plt.show()


# ============================================================
# 6. PRIORITY LEVEL DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Priority_Level"
)

plt.title("Distribution of Priority Levels")
plt.xlabel("Priority Level")
plt.ylabel("Number of Jobs")

plt.tight_layout()

plt.savefig(
    os.path.join(
        plots_folder,
        "02_priority_distribution.png"
    )
)

plt.show()


# ============================================================
# 7. CPU UTILIZATION DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

sns.histplot(
    df["CPU_Utilization_Percent"],
    bins=20,
    kde=True
)

plt.title("CPU Utilization Distribution")
plt.xlabel("CPU Utilization (%)")
plt.ylabel("Number of Jobs")

plt.tight_layout()

plt.savefig(
    os.path.join(
        plots_folder,
        "03_cpu_utilization_distribution.png"
    )
)

plt.show()


# ============================================================
# 8. MEMORY UTILIZATION DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

sns.histplot(
    df["Memory_Utilization_Percent"],
    bins=20,
    kde=True
)

plt.title("Memory Utilization Distribution")
plt.xlabel("Memory Utilization (%)")
plt.ylabel("Number of Jobs")

plt.tight_layout()

plt.savefig(
    os.path.join(
        plots_folder,
        "04_memory_utilization_distribution.png"
    )
)

plt.show()


# ============================================================
# 9. CPU UTILIZATION BY JOB TYPE
# ============================================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Job_Type",
    y="CPU_Utilization_Percent"
)

plt.title("CPU Utilization by Job Type")
plt.xlabel("Job Type")
plt.ylabel("CPU Utilization (%)")

plt.tight_layout()

plt.savefig(
    os.path.join(
        plots_folder,
        "05_cpu_by_job_type.png"
    )
)

plt.show()


# ============================================================
# 10. MEMORY UTILIZATION BY JOB TYPE
# ============================================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Job_Type",
    y="Memory_Utilization_Percent"
)

plt.title("Memory Utilization by Job Type")
plt.xlabel("Job Type")
plt.ylabel("Memory Utilization (%)")

plt.tight_layout()

plt.savefig(
    os.path.join(
        plots_folder,
        "06_memory_by_job_type.png"
    )
)

plt.show()


# ============================================================
# 11. CPU VS MEMORY UTILIZATION
# ============================================================

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="CPU_Utilization_Percent",
    y="Memory_Utilization_Percent",
    hue="Job_Type"
)

plt.title("CPU Utilization vs Memory Utilization")
plt.xlabel("CPU Utilization (%)")
plt.ylabel("Memory Utilization (%)")

plt.tight_layout()

plt.savefig(
    os.path.join(
        plots_folder,
        "07_cpu_vs_memory.png"
    )
)

plt.show()


# ============================================================
# 12. CORRELATION HEATMAP
# ============================================================

numeric_df = df.select_dtypes(
    include=["int64", "float64"]
)

plt.figure(figsize=(13, 9))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    os.path.join(
        plots_folder,
        "08_correlation_heatmap.png"
    )
)

plt.show()


# ============================================================
# 13. CPU UTILIZATION BY PRIORITY
# ============================================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Priority_Level",
    y="CPU_Utilization_Percent"
)

plt.title("CPU Utilization by Priority Level")
plt.xlabel("Priority Level")
plt.ylabel("CPU Utilization (%)")

plt.tight_layout()

plt.savefig(
    os.path.join(
        plots_folder,
        "09_cpu_by_priority.png"
    )
)

plt.show()


# ============================================================
# 14. MEMORY UTILIZATION BY PRIORITY
# ============================================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Priority_Level",
    y="Memory_Utilization_Percent"
)

plt.title("Memory Utilization by Priority Level")
plt.xlabel("Priority Level")
plt.ylabel("Memory Utilization (%)")

plt.tight_layout()

plt.savefig(
    os.path.join(
        plots_folder,
        "10_memory_by_priority.png"
    )
)

plt.show()


# ============================================================
# 15. CPU UTILIZATION OVER TIME
# ============================================================

daily_cpu = (
    df.groupby(
        df["Submit_Time"].dt.date
    )["CPU_Utilization_Percent"]
    .mean()
)

plt.figure(figsize=(12, 5))

plt.plot(
    daily_cpu.index,
    daily_cpu.values
)

plt.title("Average CPU Utilization Over Time")
plt.xlabel("Date")
plt.ylabel("Average CPU Utilization (%)")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    os.path.join(
        plots_folder,
        "11_cpu_over_time.png"
    )
)

plt.show()


# ============================================================
# 16. MEMORY UTILIZATION OVER TIME
# ============================================================

daily_memory = (
    df.groupby(
        df["Submit_Time"].dt.date
    )["Memory_Utilization_Percent"]
    .mean()
)

plt.figure(figsize=(12, 5))

plt.plot(
    daily_memory.index,
    daily_memory.values
)

plt.title("Average Memory Utilization Over Time")
plt.xlabel("Date")
plt.ylabel("Average Memory Utilization (%)")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    os.path.join(
        plots_folder,
        "12_memory_over_time.png"
    )
)

plt.show()


# ============================================================
# 17. NUMERICAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("NUMERICAL SUMMARY")
print("=" * 70)

print(
    df[
        [
            "Requested_CPUs",
            "Used_CPUs",
            "Requested_Memory(MB)",
            "Used_Memory(MB)",
            "Execution_Time(Seconds)",
            "Queue_Wait_Time(Seconds)",
            "Node_Count",
            "Interarrival_Time",
            "CPU_Utilization_Percent",
            "Memory_Utilization_Percent"
        ]
    ].describe()
)


# ============================================================
# 18. AVERAGE UTILIZATION BY JOB TYPE
# ============================================================

print("\n" + "=" * 70)
print("AVERAGE UTILIZATION BY JOB TYPE")
print("=" * 70)

job_type_summary = df.groupby("Job_Type")[
    [
        "CPU_Utilization_Percent",
        "Memory_Utilization_Percent"
    ]
].mean()

print(job_type_summary)


# ============================================================
# 19. AVERAGE UTILIZATION BY PRIORITY
# ============================================================

print("\n" + "=" * 70)
print("AVERAGE UTILIZATION BY PRIORITY")
print("=" * 70)

priority_summary = df.groupby("Priority_Level")[
    [
        "CPU_Utilization_Percent",
        "Memory_Utilization_Percent"
    ]
].mean()

print(priority_summary)


# ============================================================
# 20. FINISHED
# ============================================================

print("\n" + "=" * 70)
print("P3 EDA COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nAll graphs have been saved to:")
print(plots_folder)