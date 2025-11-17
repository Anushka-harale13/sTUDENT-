import pandas as pd
import os

# Paths
RAW_PATH = "D:/StudentDropoutProject/data/student_dropout.csv"
CLEAN_PATH = "D:/StudentDropoutProject/data/clean_student_dropout.csv"


def preprocess():
    print("\n=== Student Dropout Preprocessor ===")

    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(f"ERROR: Dataset not found at {RAW_PATH}")

    print("Loading dataset...")
    df = pd.read_csv(RAW_PATH)
    print(f"Rows loaded: {len(df)}")

    # ============================
    # Clean data
    # ============================
    print("Cleaning dataset...")
    initial_rows = len(df)
    df = df.drop_duplicates().dropna().reset_index(drop=True)
    print(f"Removed {initial_rows - len(df)} rows (duplicates/NaN).")

    # ============================
    # Keep only important features
    # ============================
    required_columns = ["Attendance", "CGPA", "Backlogs", "Study_Hours", "Dropped_Out"]

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"ERROR: Missing required columns: {missing}")

    df = df[required_columns]

    # ============================
    # Fix Dropped_Out: map yes/no → 1/0
    # ============================
    df["Dropped_Out"] = (
        df["Dropped_Out"]
        .astype(str)
        .str.lower()
        .map({"yes": 1, "no": 0})
    )

    # ERROR CHECK
    if df["Dropped_Out"].isna().any():
        raise ValueError("ERROR: Dropped_Out contains invalid values. Allowed: yes/no or 1/0.")

    # Convert numerical columns
    df["Attendance"] = df["Attendance"].astype(float)
    df["CGPA"] = df["CGPA"].astype(float)
    df["Backlogs"] = df["Backlogs"].astype(int)
    df["Study_Hours"] = df["Study_Hours"].astype(float)

    # ============================
    # Save Clean CSV
    # ============================
    print("Saving cleaned dataset...")
    os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"✔ Clean data saved at: {CLEAN_PATH}")

    print("\n=== Preprocessing Complete ===\n")


if __name__ == "__main__":
    preprocess()
