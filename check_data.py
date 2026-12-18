
from pathlib import Path
import xarray as xr

# Location of downloaded data
DATA_FOLDER = Path("data")

print("=" * 55)
print("ERA5 DATA INSPECTION")
print("=" * 55)

# Find all files, including files in subfolders
files = [f for f in DATA_FOLDER.rglob("*") if f.is_file()]

if not files:
    print("No files found in the data folder.")
    raise SystemExit

print(f"\nTotal files found: {len(files)}")

for file in files:
    print(f"{file.name} ({file.suffix})")

# Find NetCDF files
nc_files = list(DATA_FOLDER.rglob("*.nc"))

if not nc_files:
    print("\nNo .nc files found.")
    print("Check whether your download is ZIP or GRIB.")
    raise SystemExit

# Inspect the first NetCDF file
file_path = nc_files[0]

print("\n" + "=" * 55)
print("INSPECTING:", file_path.name)
print("=" * 55)

with xr.open_dataset(file_path) as ds:

    print("\nDataset information:")
    print(ds)

    print("\nData variables:")
    print(list(ds.data_vars))

    print("\nCoordinates:")
    print(list(ds.coords))

    # Identify common coordinate names
    time_name = next(
        (n for n in ["valid_time", "time"] if n in ds.coords),
        None
    )

    lat_name = next(
        (n for n in ["latitude", "lat"] if n in ds.coords),
        None
    )

    lon_name = next(
        (n for n in ["longitude", "lon"] if n in ds.coords),
        None
    )

    if time_name:
        print("\nTime information:")
        print("Number of time records:", ds.sizes[time_name])
        print("First date:", ds[time_name].values[0])
        print("Last date:", ds[time_name].values[-1])

    if lat_name:
        print("\nLatitude information:")
        print("Number of latitude points:", ds.sizes[lat_name])
        print("Range:", ds[lat_name].values.min(),
              "to", ds[lat_name].values.max())

    if lon_name:
        print("\nLongitude information:")
        print("Number of longitude points:", ds.sizes[lon_name])
        print("Range:", ds[lon_name].values.min(),
              "to", ds[lon_name].values.max())

    print("\nInspection completed.")
