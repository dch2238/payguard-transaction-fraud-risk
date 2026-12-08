from math import ceil
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


train_path = Path("data/processed/train.csv")
validation_path = Path("data/processed/validation.csv")

features = ["type", "amount"]
target = "isFraud"

train = pd.read_csv(train_path, usecols=features + [target])
validation = pd.read_csv(validation_path, usecols=features + [target])

X_train = train[features]
y_train = train[target]
X_validation = validation[features]
y_validation = validation[target]

dummy = DummyClassifier(strategy="prior")
dummy.fit(X_train, y_train)
dummy_scores = dummy.predict_proba(X_validation)[:, 1]

print(f"Training fraud rate: {y_train.mean():.4%}")
print(f"Validation fraud rate: {y_validation.mean():.4%}")
print(
    "Dummy average precision: "
    f"{average_precision_score(y_validation, dummy_scores):.6f}"
)

for model_name, class_weight in [
    ("Unweighted", None),
    ("Class weighted", "balanced"),
]:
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
                LogisticRegression(
                    max_iter=1000,
                    class_weight=class_weight,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    fraud_scores = model.predict_proba(X_validation)[:, 1]

    print(f"\n{model_name}")
    print(
        "Average precision: "
        f"{average_precision_score(y_validation, fraud_scores):.6f}"
    )

    ranked_indices = fraud_scores.argsort()[::-1]
    total_frauds = int(y_validation.sum())

    for review_fraction in [0.001, 0.005, 0.01]:
        alert_count = ceil(len(y_validation) * review_fraction)
        reviewed_labels = y_validation.iloc[ranked_indices[:alert_count]]
        frauds_found = int(reviewed_labels.sum())

        print(
            f"Top {review_fraction:.1%} queue ({alert_count:,} alerts): "
            f"frauds found={frauds_found:,}, "
            f"precision={frauds_found / alert_count:.2%}, "
            f"recall={frauds_found / total_frauds:.2%}"
        )