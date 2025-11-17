# # train_model.py

# import pandas as pd
# import pickle
# import os
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.ensemble import RandomForestClassifier, VotingClassifier
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import (
#     accuracy_score, precision_score, recall_score, f1_score,
#     confusion_matrix, classification_report
# )
# from imblearn.over_sampling import SMOTE

# # ---------------- PATHS ----------------
# DATA_PATH = "D:/StudentDropoutProject/data/clean_student_dropout.csv"
# MODEL_PATH = "D:/StudentDropoutProject/models/student_dropout_model.pkl"

# def train_model():
#     print("Loading dataset...")
#     df = pd.read_csv(DATA_PATH)

#     # Feature engineering (syllabus-friendly)
#     df["Attendance_Study"] = df["Attendance"] * df["Study_Hours"]
#     df["CGPA_Backlogs"] = df["CGPA"] / (df["Backlogs"] + 1)

#     # Features and target
#     features = ["Attendance", "CGPA", "Backlogs", "Study_Hours", "Attendance_Study", "CGPA_Backlogs"]
#     target = "Dropped_Out"

#     X = df[features]
#     y = df[target]

#     # Scale numeric values
#     scaler = StandardScaler()
#     X_scaled = scaler.fit_transform(X)

#     # Handle class imbalance
#     smote = SMOTE(random_state=42)
#     X_res, y_res = smote.fit_resample(X_scaled, y)

#     # Train-test split
#     X_train, X_test, y_train, y_test = train_test_split(
#         X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
#     )

#     # Define two Random Forests and one Logistic Regression
#     rf1 = RandomForestClassifier(
#         n_estimators=300, max_depth=None, min_samples_split=2,
#         max_features="sqrt", class_weight="balanced", random_state=42
#     )

#     rf2 = RandomForestClassifier(
#         n_estimators=200, max_depth=10, min_samples_split=4,
#         max_features="log2", class_weight="balanced", random_state=24
#     )

#     lr = LogisticRegression(
#         solver='liblinear', class_weight='balanced', random_state=42
#     )

#     # Voting Ensemble
#     ensemble = VotingClassifier(
#         estimators=[('rf1', rf1), ('rf2', rf2), ('lr', lr)],
#         voting='soft'
#     )

#     print("Training ensemble model...")
#     ensemble.fit(X_train, y_train)

#     # Predictions
#     y_pred = ensemble.predict(X_test)

#     # Metrics
#     acc = accuracy_score(y_test, y_pred)
#     precision = precision_score(y_test, y_pred)
#     recall = recall_score(y_test, y_pred)
#     f1 = f1_score(y_test, y_pred)
#     cm = confusion_matrix(y_test, y_pred)

#     print("\n=== MODEL PERFORMANCE ===")
#     print(f"Accuracy  : {acc*100:.2f}%")
#     print(f"Precision : {precision:.4f}")
#     print(f"Recall    : {recall:.4f}")
#     print(f"F1 Score  : {f1:.4f}")
#     print("\nConfusion Matrix:")
#     print(cm)
#     print("\nClassification Report:")
#     print(classification_report(y_test, y_pred))

#     # Save model and scaler
#     os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
#     with open(MODEL_PATH, "wb") as f:
#         pickle.dump({"model": ensemble, "scaler": scaler}, f)

#     print(f"\n✔ Model saved at: {MODEL_PATH}")


# if __name__ == "__main__":
#     train_model()





# train_model.py — XGBoost Implementation

import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb

# ---------------- PATHS ----------------
DATA_PATH = "D:/StudentDropoutProject/data/clean_student_dropout.csv"
MODEL_PATH = "D:/StudentDropoutProject/models/student_dropout_xgb_model.pkl"

def train_model():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    # ---------------- FEATURE ENGINEERING ----------------
    df["Attendance_Study"] = df["Attendance"] * df["Study_Hours"]
    df["CGPA_Backlogs"] = df["CGPA"] / (df["Backlogs"] + 1)

    features = ["Attendance", "CGPA", "Backlogs", "Study_Hours", "Attendance_Study", "CGPA_Backlogs"]
    target = "Dropped_Out"

    X = df[features]
    y = df[target]

    # ---------------- SCALING ----------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ---------------- HANDLE CLASS IMBALANCE ----------------
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_scaled, y)

    # ---------------- TRAIN-TEST SPLIT ----------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
    )

    # ---------------- XGBOOST MODEL ----------------
    xgb_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=1,  # class balancing handled by SMOTE
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42
    )

    print("Training XGBoost model...")
    # Simple fit without early stopping (works for older version 3.1.1)
    xgb_model.fit(X_train, y_train)

    # ---------------- PREDICTIONS ----------------
    y_pred = xgb_model.predict(X_test)
    y_proba = xgb_model.predict_proba(X_test)[:, 1]

    # ---------------- METRICS ----------------
    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("\n=== MODEL PERFORMANCE ===")
    print(f"Accuracy  : {acc*100:.2f}%")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # ---------------- SAVE MODEL ----------------
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": xgb_model, "scaler": scaler}, f)

    print(f"\n✔ XGBoost model saved at: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
# import pandas as pd
# import pickle
# import os
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.svm import SVC
# from sklearn.metrics import (
#     accuracy_score, precision_score, recall_score, f1_score,
#     confusion_matrix, classification_report
# )
# from imblearn.over_sampling import SMOTE

# # ---------------- PATHS ----------------
# DATA_PATH = "D:/StudentDropoutProject/data/clean_student_dropout.csv"
# MODEL_PATH = "D:/StudentDropoutProject/models/student_dropout_svm_model.pkl"

# def train_model():
#     print("Loading dataset...")
#     df = pd.read_csv(DATA_PATH)

#     # ---------------- FEATURE ENGINEERING ----------------
#     df["Attendance_Study"] = df["Attendance"] * df["Study_Hours"]
#     df["CGPA_Backlogs"] = df["CGPA"] / (df["Backlogs"] + 1)

#     features = ["Attendance", "CGPA", "Backlogs", "Study_Hours", "Attendance_Study", "CGPA_Backlogs"]
#     target = "Dropped_Out"

#     X = df[features]
#     y = df[target]

#     # ---------------- SCALING ----------------
#     scaler = StandardScaler()
#     X_scaled = scaler.fit_transform(X)

#     # ---------------- HANDLE CLASS IMBALANCE ----------------
#     smote = SMOTE(random_state=42)
#     X_res, y_res = smote.fit_resample(X_scaled, y)

#     # ---------------- TRAIN-TEST SPLIT ----------------
#     X_train, X_test, y_train, y_test = train_test_split(
#         X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
#     )

#     # ---------------- SVM MODEL ----------------
#     svm_model = SVC(
#         kernel='rbf',          # Radial Basis Function kernel for non-linear data
#         C=1.0,                 # Regularization parameter
#         gamma='scale',         # Kernel coefficient
#         probability=True,      # Needed for predict_proba
#         random_state=42
#     )

#     print("Training SVM model...")
#     svm_model.fit(X_train, y_train)

#     # ---------------- PREDICTIONS ----------------
#     y_pred = svm_model.predict(X_test)
#     y_proba = svm_model.predict_proba(X_test)[:, 1]

#     # ---------------- METRICS ----------------
#     acc = accuracy_score(y_test, y_pred)
#     precision = precision_score(y_test, y_pred)
#     recall = recall_score(y_test, y_pred)
#     f1 = f1_score(y_test, y_pred)
#     cm = confusion_matrix(y_test, y_pred)

#     print("\n=== SVM MODEL PERFORMANCE ===")
#     print(f"Accuracy  : {acc*100:.2f}%")
#     print(f"Precision : {precision:.4f}")
#     print(f"Recall    : {recall:.4f}")
#     print(f"F1 Score  : {f1:.4f}")
#     print("\nConfusion Matrix:")
#     print(cm)
#     print("\nClassification Report:")
#     print(classification_report(y_test, y_pred))

#     # ---------------- SAVE MODEL ----------------
#     os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
#     with open(MODEL_PATH, "wb") as f:
#         pickle.dump({"model": svm_model, "scaler": scaler}, f)

#     print(f"\n✔ SVM model saved at: {MODEL_PATH}")


# if __name__ == "__main__":
#     train_model()
