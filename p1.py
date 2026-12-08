# -*- coding: utf-8 -*-
"""
Step 1: Dataset Check
Cloud Server Workload Prediction
"""

import pandas as pd

# ============================================================
# LOAD DATASET
# ============================================================

file_path = r"C:\CCDL\cloud_workload_dataset.csv"

df = pd.read_csv(file_path)

# ============================================================
# BASIC INFORMATION
# ============================================================

print("=" * 70)
print("CLOUD WORKLOAD DATASET")
print("=" * 70)

print("\nNumber of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

# ============================================================
# COLUMN NAMES
# ============================================================

print("\nCOLUMN NAMES")
print("-" * 70)

for i, column in enumerate(df.columns, start=1):
    print(i, ".", column)

# ============================================================
# FIRST 5 ROWS
# ============================================================

print("\nFIRST 5 ROWS")
print("-" * 70)

print(df.head())

# ============================================================
# DATA TYPES
# ============================================================

print("\nDATA TYPES")
print("-" * 70)

print(df.dtypes)

# ============================================================
# MISSING VALUES
# ============================================================

print("\nMISSING VALUES")
print("-" * 70)

print(df.isnull().sum())

# ============================================================
# DUPLICATE ROWS
# ============================================================

print("\nDUPLICATE ROWS")
print("-" * 70)

print(df.duplicated().sum())

# ============================================================
# STATISTICAL SUMMARY
# ============================================================

print("\nSTATISTICAL SUMMARY")
print("-" * 70)

print(df.describe())

# ============================================================
# JOB TYPES
# ============================================================

print("\nJOB TYPES")
print("-" * 70)

print(df["Job_Type"].value_counts())

# ============================================================
# PRIORITY LEVELS
# ============================================================

print("\nPRIORITY LEVELS")
print("-" * 70)

print(df["Priority_Level"].value_counts())

print("\n" + "=" * 70)
print("DATASET CHECK COMPLETED")
print("=" * 70)