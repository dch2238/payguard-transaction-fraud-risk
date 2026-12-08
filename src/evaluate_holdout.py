from math import ceil
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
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
test = pd.read_csv(
    "data/processed/test.csv",
    usecols=["step"] + features + [target],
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
test_scores = model.predict_proba(test[features])[:, 1]


def evaluate_window(name, mask):
    rows = test.loc[mask]
    labels = rows[target]
    scores = test_scores[mask.to_numpy()]

    print(f"\n{name}")
    print(f"Rows: {len(rows):,}")
    print(f"Frauds: {int(labels.sum()):,}")
    print(f"Fraud rate: {labels.mean():.4%}")
    print(f"Average precision: {average_precision_score(labels, scores):.6f}")

    ranked_indices = scores.argsort()[::-1]
    total_frauds = int(labels.sum())

    for review_fraction in [0.001, 0.005, 0.01]:
        alert_count = ceil(len(rows) * review_fraction)
        reviewed_labels = labels.iloc[ranked_indices[:alert_count]]
        frauds_found = int(reviewed_labels.sum())

        print(
            f"Top {review_fraction:.1%} queue ({alert_count:,} alerts): "
            f"frauds found={frauds_found:,}, "
            f"precision={frauds_found / alert_count:.2%}, "
            f"recall={frauds_found / total_frauds:.2%}"
        )


evaluate_window("Full out-of-time holdout", pd.Series(True, index=test.index))
evaluate_window("Excluding steps 719–743", test["step"] < 719)