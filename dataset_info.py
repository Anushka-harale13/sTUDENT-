# dataset_info.py

"""
Dataset Information & Exploratory Analysis Script
-------------------------------------------------
This script loads the dropout prediction dataset
and prints key information such as:

✔ Dataset size (rows, columns)
✔ Column names
✔ Summary statistics
✔ Missing values count
✔ Data types
✔ Correlation matrix (numeric columns only)
✔ Human-readable explanation of each feature

Run this file before training your ML model.
"""

import pandas as pd

# CHANGE PATH IF NEEDED
DATA_PATH = r"D:\StudentDropoutProject\data\student_dropout.csv"


def explain_features(df):
    print("\n" + "="*60)
    print("📝 FEATURE EXPLANATION")
    print("="*60)

    descriptions = {
        "attendance": "Overall class attendance percentage of the student.",
        "cgpa": "Student's cumulative grade point average (0–10 scale).",
        "backlogs": "Number of subjects the student has failed previously.",
        "study_hours": "Average daily study duration in hours.",
        "attendance_study": "Feature-engineered metric: Attendance × Study Hours.",
        "cgpa_backlogs": "Feature-engineered metric: CGPA / (backlogs + 1).",
        "interest": "Student's interest in learning (self-rated on a scale).",
        "health": "Student's health condition (self-rated).",
        "dropout": "Target variable: 1 = dropout, 0 = not dropout."
    }

    for col in df.columns:
        desc = descriptions.get(col, "No description available.")
        print(f"- {col}: {desc}")


def main():
    print("="*60)
    print("📘 STUDENT DROPOUT DATASET ANALYSIS")
    print("="*60)

    # Load dataset
    try:
        df = pd.read_csv(DATA_PATH)
        print(f"\n✔ Dataset loaded successfully from: {DATA_PATH}")
    except Exception as e:
        print("\n❌ ERROR: Could not load dataset.")
        print(e)
        return

    # Dataset size
    print("\n" + "="*60)
    print("📊 DATASET SIZE")
    print("="*60)
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    # Columns
    print("\n" + "="*60)
    print("📌 COLUMN NAMES")
    print("="*60)
    print(df.columns.tolist())

    # Data types
    print("\n" + "="*60)
    print("🔤 DATA TYPES")
    print("="*60)
    print(df.dtypes)

    # Missing values
    print("\n" + "="*60)
    print("❗ MISSING VALUES")
    print("="*60)
    print(df.isnull().sum())

    # Summary statistics
    print("\n" + "="*60)
    print("📈 SUMMARY STATISTICS")
    print("="*60)
    print(df.describe(include='all'))  # includes non-numeric too

    # Correlation matrix (safe version)
    print("\n" + "="*60)
    print("🔗 CORRELATION MATRIX (Numeric Columns Only)")
    print("="*60)

    numeric_df = df.select_dtypes(include=['number'])

    if numeric_df.shape[1] > 1:
        print(numeric_df.corr())
    else:
        print("⚠ No numeric columns found for correlation.")

    # Feature explanation
    explain_features(df)

    print("\n" + "="*60)
    print("✔ Completed dataset analysis.")
    print("="*60)


if __name__ == "__main__":
    main()
# dataset_info.py

"""
Dataset Information & Exploratory Analysis Script
-------------------------------------------------
This script loads the dropout prediction dataset
and prints key information such as:

✔ Dataset size (rows, columns)
✔ Column names
✔ Summary statistics
✔ Missing values count
✔ Data types
✔ Correlation matrix (numeric columns only)
✔ Human-readable explanation of each feature

Run this file before training your ML model.
"""

import pandas as pd

# CHANGE PATH IF NEEDED
DATA_PATH = r"D:\StudentDropoutProject\data\student_dropout.csv"


def explain_features(df):
    print("\n" + "="*60)
    print("📝 FEATURE EXPLANATION")
    print("="*60)

    descriptions = {
        "attendance": "Overall class attendance percentage of the student.",
        "cgpa": "Student's cumulative grade point average (0–10 scale).",
        "backlogs": "Number of subjects the student has failed previously.",
        "study_hours": "Average daily study duration in hours.",
        "attendance_study": "Feature-engineered metric: Attendance × Study Hours.",
        "cgpa_backlogs": "Feature-engineered metric: CGPA / (backlogs + 1).",
        "interest": "Student's interest in learning (self-rated on a scale).",
        "health": "Student's health condition (self-rated).",
        "dropout": "Target variable: 1 = dropout, 0 = not dropout."
    }

    for col in df.columns:
        desc = descriptions.get(col, "No description available.")
        print(f"- {col}: {desc}")


def main():
    print("="*60)
    print("📘 STUDENT DROPOUT DATASET ANALYSIS")
    print("="*60)

    # Load dataset
    try:
        df = pd.read_csv(DATA_PATH)
        print(f"\n✔ Dataset loaded successfully from: {DATA_PATH}")
    except Exception as e:
        print("\n❌ ERROR: Could not load dataset.")
        print(e)
        return

    # Dataset size
    print("\n" + "="*60)
    print("📊 DATASET SIZE")
    print("="*60)
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    # Columns
    print("\n" + "="*60)
    print("📌 COLUMN NAMES")
    print("="*60)
    print(df.columns.tolist())

    # Data types
    print("\n" + "="*60)
    print("🔤 DATA TYPES")
    print("="*60)
    print(df.dtypes)

    # Missing values
    print("\n" + "="*60)
    print("❗ MISSING VALUES")
    print("="*60)
    print(df.isnull().sum())

    # Summary statistics
    print("\n" + "="*60)
    print("📈 SUMMARY STATISTICS")
    print("="*60)
    print(df.describe(include='all'))  # includes non-numeric too

    # Correlation matrix (safe version)
    print("\n" + "="*60)
    print("🔗 CORRELATION MATRIX (Numeric Columns Only)")
    print("="*60)

    numeric_df = df.select_dtypes(include=['number'])

    if numeric_df.shape[1] > 1:
        print(numeric_df.corr())
    else:
        print("⚠ No numeric columns found for correlation.")

    # Feature explanation
    explain_features(df)

    print("\n" + "="*60)
    print("✔ Completed dataset analysis.")
    print("="*60)


if __name__ == "__main__":
    main()
