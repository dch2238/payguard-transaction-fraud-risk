from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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

training_data = pd.concat([train, validation], ignore_index=True)
X_train = training_data[features]
y_train = training_data[target]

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

model.fit(X_train, y_train)

model_path = Path("models/fraud_model.joblib")
model_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, model_path)

print(f"Model saved to: {model_path}")
print(f"Training rows: {len(training_data):,}")
print(f"Training frauds: {int(y_train.sum()):,}")
print(f"Training fraud rate: {y_train.mean():.4%}")