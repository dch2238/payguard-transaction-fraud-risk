from pathlib import Path

import pandas as pd


source_path = Path("data/raw/PS_20174392719_1491204439457_log.csv")
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

columns = ["step", "type", "amount", "isFraud"]

split_rows = {"train": 0, "validation": 0, "test": 0}
split_frauds = {"train": 0, "validation": 0, "test": 0}
first_write = {"train": True, "validation": True, "test": True}

for chunk in pd.read_csv(source_path, usecols=columns, chunksize=250_000):
    parts = {
        "train": chunk[chunk["step"] <= 520],
        "validation": chunk[(chunk["step"] > 520) & (chunk["step"] <= 631)],
        "test": chunk[chunk["step"] > 631],
    }

    for split_name, part in parts.items():
        if part.empty:
            continue

        output_path = output_dir / f"{split_name}.csv"
        part.to_csv(
            output_path,
            index=False,
            mode="w" if first_write[split_name] else "a",
            header=first_write[split_name],
        )

        first_write[split_name] = False
        split_rows[split_name] += len(part)
        split_frauds[split_name] += int(part["isFraud"].sum())

for split_name in split_rows:
    rows = split_rows[split_name]
    frauds = split_frauds[split_name]
    rate = frauds / rows if rows else 0

    print(
        f"{split_name}: rows={rows:,}, "
        f"frauds={frauds:,}, fraud_rate={rate:.4%}"
    )