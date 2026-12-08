import json
from math import ceil
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"

model = joblib.load(MODEL_PATH)
metadata = json.loads(METADATA_PATH.read_text())

features = metadata["features"]
target = "isFraud"
review_threshold = float(metadata["review_threshold"])

test = pd.read_csv(TEST_PATH, usecols=["step"] + features + [target])
test_scores = model.predict_proba(test[features])[:, 1]


def evaluate_window(name, mask):
    rows = test.loc[mask]
    labels = rows[target]
    scores = test_scores[mask.to_numpy()]
    total_frauds = int(labels.sum())

    print(f"\n{name}")
    print(f"Rows: {len(rows):,}")
    print(f"Frauds: {total_frauds:,}")
    print(f"Fraud rate: {labels.mean():.4%}")
    print(f"Average precision: {average_precision_score(labels, scores):.6f}")

    # Apply the same threshold the API uses.
    threshold_mask = scores >= review_threshold
    alert_count = int(threshold_mask.sum())
    threshold_frauds = int(labels.iloc[threshold_mask].sum())

    print(
        f"Saved threshold ({review_threshold:.6f}): "
        f"alerts={alert_count:,} ({alert_count / len(rows):.2%}), "
        f"frauds found={threshold_frauds:,}, "
        f"precision={threshold_frauds / alert_count:.2%}, "
        f"recall={threshold_frauds / total_frauds:.2%}"
        if alert_count and total_frauds
        else (
            f"Saved threshold ({review_threshold:.6f}): "
            f"alerts={alert_count:,}, frauds found={threshold_frauds:,}"
        )
    )

    # Compare alternative queue sizes. These rank all rows in this window.
    ranked_indices = scores.argsort()[::-1]

    for review_fraction in [0.001, 0.005, 0.01]:
        queue_size = ceil(len(rows) * review_fraction)
        reviewed_labels = labels.iloc[ranked_indices[:queue_size]]
        frauds_found = int(reviewed_labels.sum())

        print(
            f"Top {review_fraction:.1%} queue ({queue_size:,} alerts): "
            f"frauds found={frauds_found:,}, "
            f"precision={frauds_found / queue_size:.2%}, "
            f"recall={frauds_found / total_frauds:.2%}"
        )


evaluate_window("Full out-of-time holdout", pd.Series(True, index=test.index))
evaluate_window("Excluding steps 719–743", test["step"] < 719)