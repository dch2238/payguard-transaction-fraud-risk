from pathlib import Path

import pandas as pd


data_path = Path("data/raw/PS_20174392719_1491204439457_log.csv")
daily = {}

for chunk in pd.read_csv(data_path, usecols=["step", "isFraud"], chunksize=250_000):
    # PaySim's step is one hour, so groups of 24 steps represent a day.
    chunk["day"] = ((chunk["step"] - 1) // 24) + 1

    grouped = chunk.groupby("day").agg(
        transactions=("isFraud", "size"),
        frauds=("isFraud", "sum"),
    )

    for day, row in grouped.iterrows():
        day = int(day)
        totals = daily.setdefault(day, {"transactions": 0, "frauds": 0})
        totals["transactions"] += int(row["transactions"])
        totals["frauds"] += int(row["frauds"])

print("day, transactions, frauds, fraud_rate")
for day, totals in sorted(daily.items()):
    rate = totals["frauds"] / totals["transactions"]
    print(f"{day}, {totals['transactions']:,}, {totals['frauds']:,}, {rate:.4%}")