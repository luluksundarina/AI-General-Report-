
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

# ==========================================
# 1. FILE LOCATIONS
# ==========================================

DATA_FILE = Path("data/1980-2025.nc")
OUTPUT_FOLDER = Path("results")

OUTPUT_FOLDER.mkdir(exist_ok=True)

# ==========================================
# 2. LOAD HISTORICAL ERA5 DATA
# ==========================================

print("Loading historical ERA5 data...")

ds = xr.open_dataset(DATA_FILE)

print(ds)

# Identify time coordinate
time_name = (
    "valid_time" if "valid_time" in ds.coords else "time"
)

sst = ds["sst"]

# Rename time coordinate for easier processing
if time_name != "time":
    sst = sst.rename({time_name: "time"})

# ==========================================
# 3. CHECK DATA
# ==========================================

print("\nChecking historical data...")

print("Number of months:", sst.sizes["time"])
print("Latitude points:", sst.sizes["latitude"])
print("Longitude points:", sst.sizes["longitude"])

assert sst.sizes["time"] == 552
assert sst.sizes["latitude"] == 41
assert sst.sizes["longitude"] == 201

# ==========================================
# 4. CONVERT KELVIN TO CELSIUS
# ==========================================

sst_celsius = sst - 273.15

# ==========================================
# 5. COSINE-LATITUDE WEIGHTING
# ==========================================

print("\nCalculating Niño 3.4 regional SST...")

latitude_weights = np.cos(
    np.deg2rad(sst_celsius.latitude)
)

# Exclude missing cells from numerator and denominator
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

# ==========================================
# 6. CALCULATE MONTHLY CLIMATOLOGY
# ==========================================

print("\nCalculating 1991-2020 climatology...")

reference_period = regional_sst.sel(
    time=slice("1991-01-01", "2020-12-31")
)

climatology = reference_period.groupby(
    "time.month"
).mean("time")

# ==========================================
# 7. CALCULATE SST ANOMALIES
# ==========================================

print("\nCalculating monthly anomalies...")

anomalies = (
    regional_sst.groupby("time.month")
    - climatology
)

# ==========================================
# 8. SAVE RESULTS
# ==========================================

df = pd.DataFrame({
    "date": pd.to_datetime(regional_sst.time.values),
    "sst_celsius": regional_sst.values,
    "climatology_celsius": (
        climatology.sel(
            month=regional_sst.time.dt.month
        ).values
    ),
    "anomaly_celsius": anomalies.values
})

df.to_csv(
    OUTPUT_FOLDER / "nino34_monthly_data.csv",
    index=False
)

print("\nSaved monthly regional data.")

# Save climatology separately
clim_df = pd.DataFrame({
    "month": np.arange(1, 13),
    "climatology_celsius": climatology.values
})

clim_df.to_csv(
    OUTPUT_FOLDER / "nino34_climatology.csv",
    index=False
)

# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

print("\nFirst five records:")
print(df.head())

print("\nLast five records:")
print(df.tail())

print("\nData shape:", df.shape)

print("\nProcessing completed successfully!")

ds.close()
