"""Opsional: bangun ulang model dari CSV dataset UAS."""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

parser = argparse.ArgumentParser()
parser.add_argument("--csv", default="UAS_DS_BENGKOD.csv")
args = parser.parse_args()

df = pd.read_csv(args.csv)
df = df.dropna(subset=["ingin_pindah_kerja"])
X = df.drop(columns=["ingin_pindah_kerja", "id_peserta", "tanggal_daftar"], errors="ignore")
y = df["ingin_pindah_kerja"].astype(int)

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32))
    ]), cat_cols)
], sparse_threshold=1.0)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
pipeline = ImbPipeline([
    ("preprocessor", preprocessor),
    ("smote", SMOTE(random_state=42)),
    ("model", RandomForestClassifier(
        n_estimators=100, max_depth=None, min_samples_split=2,
        random_state=42, n_jobs=-1
    ))
])
pipeline.fit(X_train, y_train)
pred = pipeline.predict(X_test)
metrics = {
    "accuracy": accuracy_score(y_test, pred),
    "precision": precision_score(y_test, pred, zero_division=0),
    "recall": recall_score(y_test, pred, zero_division=0),
    "f1_score": f1_score(y_test, pred, zero_division=0),
    "confusion_matrix": confusion_matrix(y_test, pred).tolist()
}
joblib.dump(pipeline, "best_model_pindah_kerja.joblib", compress=3)
with open("model_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)
print("Model dan metrik berhasil dibuat.")
print(json.dumps(metrics, indent=2))
