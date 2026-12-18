
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path

# ============================================================
# 1. FILE PATHS
# ============================================================

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

HISTORICAL_FILE = RESULTS_DIR / "nino34_monthly_data.csv"
FORECAST_FILE = RESULTS_DIR / "mlp_forecast_2026.csv"
VERIFICATION_FILE = DATA_DIR / "6bln.nc"

# ============================================================
# 2. LOAD HISTORICAL CLIMATOLOGY AND FROZEN FORECAST
# ============================================================

historical = pd.read_csv(
    HISTORICAL_FILE,
    parse_dates=["date"]
)

forecast = pd.read_csv(
    FORECAST_FILE,
    parse_dates=["date"]
)

print("Historical climatology loaded.")
print("Saved 2026 forecast loaded.")

# Get the fixed 1991-2020 monthly climatology
monthly_climatology = (
    historical.groupby(historical["date"].dt.month)[
        "climatology_celsius"
    ].first()
)

# ============================================================
# 3. LOAD SEPARATE 2026 ERA5 VERIFICATION DATA
# ============================================================

print("\nLoading 2026 verification data...")

ds = xr.open_dataset(VERIFICATION_FILE)

if "valid_time" in ds.dims or "valid_time" in ds.coords:
    ds = ds.rename({"valid_time": "time"})

if "sst" not in ds.data_vars:
    raise ValueError("Cannot find the SST variable in the NetCDF file.")

sst = ds["sst"]

print("Verification dimensions:", dict(ds.sizes))
print("SST variable:", sst.name)

# Convert Kelvin to Celsius
sst_celsius = sst - 273.15

# ============================================================
# 4. CALCULATE AREA-WEIGHTED NIÑO 3.4 SST
# ============================================================

# Cosine latitude weighting
latitude_weights = np.cos(
    np.deg2rad(sst_celsius["latitude"])
)

# Ignore missing grid cells in both numerator and denominator
valid_weights = latitude_weights.where(
    sst_celsius.notnull()
)

weighted_sum = (
    sst_celsius * latitude_weights
).sum(
    dim=("latitude", "longitude"),
    skipna=True
)

weight_sum = valid_weights.sum(
    dim=("latitude", "longitude"),
    skipna=True
)

regional_sst = weighted_sum / weight_sum

# Convert to a pandas DataFrame
actual_df = regional_sst.to_dataframe(
    name="actual_sst_celsius"
).reset_index()

actual_df["date"] = pd.to_datetime(actual_df["time"])

actual_df = actual_df[[
    "date",
    "actual_sst_celsius"
]]

# ============================================================
# 5. CALCULATE ACTUAL 2026 SST ANOMALIES
# ============================================================

actual_df["month"] = actual_df["date"].dt.month

actual_df["climatology_celsius"] = (
    actual_df["month"].map(monthly_climatology)
)

actual_df["actual_anomaly_celsius"] = (
    actual_df["actual_sst_celsius"]
    - actual_df["climatology_celsius"]
)

# ============================================================
# 6. CHECK DATE ALIGNMENT
# ============================================================

comparison = forecast.merge(
    actual_df,
    on="date",
    how="inner",
    validate="one_to_one"
)

if len(comparison) != 6:
    raise ValueError(
        f"Expected 6 matching months, found {len(comparison)}. "
        "Check the forecast and verification dates."
    )

comparison = comparison.sort_values("date").reset_index(drop=True)

print("\nDate alignment successful.")
print("Matched months:", len(comparison))

# ============================================================
# 7. CALCULATE FORECAST ERRORS
# ============================================================

def calculate_metrics(actual, predicted):
    errors = predicted - actual

    return {
        "Bias": np.mean(errors),
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2))
    }


actual = comparison["actual_anomaly_celsius"].to_numpy()

mlp_prediction = comparison[
    "mlp_anomaly_celsius"
].to_numpy()

persistence_prediction = comparison[
    "persistence_anomaly_celsius"
].to_numpy()

mlp_metrics = calculate_metrics(actual, mlp_prediction)

persistence_metrics = calculate_metrics(
    actual,
    persistence_prediction
)

# ============================================================
# 8. DISPLAY MONTHLY COMPARISON
# ============================================================

print("\n========================================")
print("2026 FORECAST VS ACTUAL ERA5")
print("========================================")

display_columns = [
    "date",
    "actual_sst_celsius",
    "actual_anomaly_celsius",
    "mlp_anomaly_celsius",
    "persistence_anomaly_celsius"
]

print(
    comparison[display_columns].round(3).to_string(index=False)
)

# ============================================================
# 9. DISPLAY VERIFICATION METRICS
# ============================================================

print("\n========================================")
print("2026 VERIFICATION METRICS")
print("========================================")

metrics_df = pd.DataFrame([
    {"Model": "MLP", **mlp_metrics},
    {"Model": "Persistence", **persistence_metrics}
])

print(metrics_df.round(4).to_string(index=False))

# ============================================================
# 10. CALCULATE THREE-MONTH MEAN ANOMALIES
# ============================================================

# Four overlapping three-month periods:
# January-March, February-April,
# March-May, April-June.

period_names = [
    "JFM", "FMA", "MAM", "AMJ"
]

seasonal_rows = []

for i, period_name in enumerate(period_names):

    actual_three_month = np.mean(actual[i:i + 3])
    mlp_three_month = np.mean(mlp_prediction[i:i + 3])

    seasonal_rows.append({
        "Period": period_name,
        "Actual_3month_anomaly": actual_three_month,
        "MLP_3month_anomaly": mlp_three_month,
        "Actual_above_0.5C": actual_three_month >= 0.5,
        "MLP_above_0.5C": mlp_three_month >= 0.5
    })

seasonal_df = pd.DataFrame(seasonal_rows)

print("\n========================================")
print("THREE-MONTH MEAN ANOMALIES")
print("========================================")

print(seasonal_df.round(3).to_string(index=False))



# Include December 2025 to calculate DJF
december_2025 = historical.loc[
    historical["date"] == pd.Timestamp("2025-12-01"),
    "anomaly_celsius"
].iloc[0]

extended_actual = np.concatenate([
    [december_2025],
    actual
])

extended_mlp = np.concatenate([
    [december_2025],
    mlp_prediction
])

period_names = ["DJF", "JFM", "FMA", "MAM", "AMJ"]

seasonal_rows = []

for i, period_name in enumerate(period_names):

    actual_mean = np.mean(extended_actual[i:i + 3])
    mlp_mean = np.mean(extended_mlp[i:i + 3])

    seasonal_rows.append({
        "Period": period_name,
        "Actual_3month_anomaly": actual_mean,
        "MLP_3month_anomaly": mlp_mean,
        "Actual_above_0.5C": actual_mean >= 0.5,
        "MLP_above_0.5C": mlp_mean >= 0.5
    })

seasonal_df = pd.DataFrame(seasonal_rows)

print("\nTHREE-MONTH MEAN ANOMALIES INCLUDING DJF")
print(seasonal_df.round(3).to_string(index=False))

seasonal_df.to_csv(
    RESULTS_DIR / "mlp_three_month_2026.csv",
    index=False
)


# ============================================================
# 11. SAVE VERIFICATION RESULTS
# ============================================================

comparison.to_csv(
    RESULTS_DIR / "mlp_verification_2026.csv",
    index=False
)

metrics_df.to_csv(
    RESULTS_DIR / "mlp_verification_metrics_2026.csv",
    index=False
)

seasonal_df.to_csv(
    RESULTS_DIR / "mlp_three_month_2026.csv",
    index=False
)

print("\n========================================")
print("VERIFICATION COMPLETED")
print("========================================")

print("Saved:")
print("- results/mlp_verification_2026.csv")
print("- results/mlp_verification_metrics_2026.csv")
print("- results/mlp_three_month_2026.csv")

print("\nNote:")
print("The three-month threshold is +0.5 C.")
print("Four periods alone cannot establish the traditional")
print("five-consecutive-overlapping-season persistence rule.")

ds.close()
