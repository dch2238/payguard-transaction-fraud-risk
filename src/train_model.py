import json
from math import ceil
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


MODEL_VERSION = "0.2.0"
REVIEW_CAPACITY = 0.01

features = ["type", "amount"]
target = "isFraud"

train = pd.read_csv(
    "data/processed/train.csv",
    usecols=features + [target],
)
validation = pd.read_csv(
    "data/processed/validation.csv",
    usecols=features + [target],
)

preprocessor = ColumnTransformer(
    transformers=[
        ("type", OneHotEncoder(handle_unknown="ignore"), ["type"]),
        ("amount", StandardScaler(), ["amount"]),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        ),
    ]
)

model.fit(train[features], train[target])

validation_scores = model.predict_proba(validation[features])[:, 1]
alert_count = ceil(len(validation) * REVIEW_CAPACITY)
ranked_indices = validation_scores.argsort()[::-1]
review_threshold = float(validation_scores[ranked_indices[alert_count - 1]])

review_mask = validation_scores >= review_threshold
reviewed_count = int(review_mask.sum())
frauds_found = int(validation.loc[review_mask, target].sum())
total_frauds = int(validation[target].sum())

model_dir = Path("models")
model_dir.mkdir(parents=True, exist_ok=True)

model_path = model_dir / "fraud_model.joblib"
metadata_path = model_dir / "model_metadata.json"

joblib.dump(model, model_path)

metadata = {
    "model_version": MODEL_VERSION,
    "features": features,
    "class_weight": "balanced",
    "review_capacity_fraction": REVIEW_CAPACITY,
    "review_threshold": review_threshold,
    "training_rows": len(train),
    "training_frauds": int(train[target].sum()),
}

metadata_path.write_text(json.dumps(metadata, indent=2))

print(f"Model saved to: {model_path}")
print(f"Metadata saved to: {metadata_path}")
print(f"Training rows: {len(train):,}")
print(f"Validation review threshold: {review_threshold:.6f}")
print(
    f"Validation alerts: {reviewed_count:,} / {len(validation):,} "
    f"({reviewed_count / len(validation):.2%})"
)
print(f"Frauds found: {frauds_found:,} / {total_frauds:,}")
print(f"Validation precision: {frauds_found / reviewed_count:.2%}")
print(f"Validation recall: {frauds_found / total_frauds:.2%}")