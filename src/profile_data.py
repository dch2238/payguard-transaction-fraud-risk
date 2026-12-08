from collections import Counter
from pathlib import Path

import pandas as pd


data_path = Path("data/raw/PS_20174392719_1491204439457_log.csv")

row_count = 0
fraud_count = 0
flagged_count = 0
min_step = None
max_step = None
transaction_types = Counter()
fraud_types = Counter()
missing_values = Counter()

for chunk in pd.read_csv(data_path, chunksize=250_000):
    row_count += len(chunk)
    fraud_count += int(chunk["isFraud"].sum())
    flagged_count += int(chunk["isFlaggedFraud"].sum())

    transaction_types.update(chunk["type"].value_counts().to_dict())
    fraud_types.update(
        chunk.loc[chunk["isFraud"] == 1, "type"].value_counts().to_dict()
    )
    missing_values.update(chunk.isna().sum().to_dict())

    chunk_min = int(chunk["step"].min())
    chunk_max = int(chunk["step"].max())
    min_step = chunk_min if min_step is None else min(min_step, chunk_min)
    max_step = chunk_max if max_step is None else max(max_step, chunk_max)

print(f"Rows: {row_count:,}")
print(f"Fraud cases: {fraud_count:,}")
print(f"Fraud rate: {fraud_count / row_count:.4%}")
print(f"Existing rule flags: {flagged_count:,}")
print(f"Step range: {min_step}–{max_step}")
print(f"Transactions by type: {transaction_types}")
print(f"Fraud cases by type: {fraud_types}")
print(f"Missing values: {missing_values}")