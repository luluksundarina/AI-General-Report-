
import numpy as np
import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD MONTHLY ANOMALY DATA
# ==========================================

file_path = Path("results/nino34_monthly_data.csv")

df = pd.read_csv(file_path, parse_dates=["date"])

anomalies = df["anomaly_celsius"].to_numpy(
    dtype=np.float32
)

dates = df["date"].to_numpy()

print("Loaded monthly anomaly data:", len(anomalies))

# ==========================================
# 2. CREATE SLIDING WINDOWS
# ==========================================

INPUT_MONTHS = 18
TARGET_MONTHS = 6
WINDOW_SIZE = INPUT_MONTHS + TARGET_MONTHS

X = []
y = []
target_dates = []

for i in range(len(anomalies) - WINDOW_SIZE + 1):

    # Previous 18 months
    input_data = anomalies[i:i + INPUT_MONTHS]

    # Following 6 months
    target_data = anomalies[
        i + INPUT_MONTHS:i + WINDOW_SIZE
    ]

    X.append(input_data)
    y.append(target_data)

    target_dates.append(
        dates[i + INPUT_MONTHS:
              i + WINDOW_SIZE]
    )

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)

# ==========================================
# 3. CHECK ARRAY SHAPES
# ==========================================

print("\nTraining data information")

print("Input shape:", X.shape)
print("Target shape:", y.shape)

print("\nExpected:")
print("Input:  (529, 18)")
print("Target: (529, 6)")

assert X.shape == (529, 18)
assert y.shape == (529, 6)

# ==========================================
# 4. SAVE TRAINING DATA
# ==========================================

output_folder = Path("results")
output_folder.mkdir(exist_ok=True)

np.save(output_folder / "X_mlp.npy", X)
np.save(output_folder / "y_mlp.npy", y)

print("\nTraining arrays saved successfully!")

# ==========================================
# 5. DISPLAY FIRST AND LAST EXAMPLES
# ==========================================

print("\nFirst example:")
print("Input:", dates[0], "to", dates[17])
print("Target:", dates[18], "to", dates[23])

print("\nLast training example:")
print("Input:", dates[528], "to", dates[545])
print("Target:", dates[546], "to", dates[551])

print("\nProcessing completed!")
