from pathlib import Path

import pandas as pd

data_path = Path("data/raw/PS_20174392719_1491204439457_log.csv")

sample = pd.read_csv(data_path, nrows=5)

print("Columns:")
print(sample.columns.tolist())

print("\nFirst five rows:")
print(sample.to_string(index=False))