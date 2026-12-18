import argparse
import copy
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import xarray as xr

DATA = Path("data")
HISTORY_FILE = DATA / "1980-2025.nc"
VERIFY_FILE = DATA / "6bln.nc"


def read_grid_file(path, first_month, last_month):
    if not path.exists():
        raise FileNotFoundError(f"Cannot find data file: {path}")
    with xr.open_dataset(path) as ds:
        if "sst" not in ds:
            raise ValueError(f"'sst' variable was not found in {path}")
        a = ds["sst"]
        time_dims = [d for d in a.dims if d not in ("latitude", "longitude")]
        if len(time_dims) != 1:
            raise ValueError(f"Cannot identify time dimension: {a.dims}")
        time_name = time_dims[0]
        a = a.assign_coords(longitude=a.longitude % 360)
        a = a.sortby("latitude").sortby("longitude")
        a = a.sel(latitude=slice(-5, 5), longitude=slice(190, 240))
        a = a.transpose(time_name, "latitude", "longitude")
        if not (
            np.allclose(a.latitude.values, np.linspace(-5, 5, 41))
            and np.allclose(a.longitude.values, np.linspace(190, 240, 201))
        ):
            raise ValueError("Expected the complete 41 x 201 Niño 3.4 grid.")
        values = a.values.astype(np.float32)
        units = str(a.attrs.get("units", "")).strip().lower()
        if units in {"k", "kelvin", "degrees_k"} or (
            not units and np.nanmean(values) > 100
        ):
            values -= 273.15
        elif units in {"c", "degc", "degree_celsius", "degrees_celsius"}:
            pass
        elif units:
            raise ValueError(f"Unrecognized SST units: {units}")
        dates = pd.PeriodIndex(a[time_name].values, freq="M")
    expected = pd.period_range(first_month, last_month, freq="M")
    if not dates.equals(expected):
        raise ValueError(
            f"Unexpected dates in {path}: {dates[0]} to {dates[-1]}, "
            f"expected {first_month} to {last_month}."
        )
    return values, dates


def read_history():
    print(f"Reading {HISTORY_FILE}")
    maps, dates = read_grid_file(HISTORY_FILE, "1980-01", "2025-12")
    print(f"Historical data shape: {maps.shape}")
    return maps, dates


def read_verification():
    print(f"Reading {VERIFY_FILE}")
    maps, dates = read_grid_file(VERIFY_FILE, "2026-01", "2026-06")
    print(f"Verification data shape: {maps.shape}")
    return maps, dates


def regional(maps, mask):
    latitudes = np.linspace(-5, 5, 41)
    weights = np.cos(np.deg2rad(latitudes))[:, None] * mask
    if not mask.any() or not np.isfinite(maps[:, mask]).all():
        raise ValueError("Missing SST on the fixed training ocean mask.")
    values = np.where(mask[None, :, :], maps, 0.0)
    return (values * weights[None, :, :]).sum((1, 2)) / weights.sum()


def prepare(maps, dates, cutoff):
    train = maps[:cutoff]
    mask = np.isfinite(train).all(axis=0)
    mean_sst = regional(maps, mask)
    ref = np.asarray((dates.year >= 1991) & (dates.year <= 2020), dtype=bool)
    ref[cutoff:] = False
    month = dates.month.to_numpy() - 1
    normal = np.array([
        mean_sst[ref & (month == m)].mean() for m in range(12)
    ])
    center = train[:, mask].mean(dtype=np.float64)
    scale = train[:, mask].std(dtype=np.float64)
    if scale <= 0 or not np.isfinite(normal).all():
        raise ValueError("Cannot fit SST scaling or monthly climatology.")
    x = np.where(mask[None, :, :], (maps - center) / scale, 0.0).astype("float32")
    y = (mean_sst - normal[month]).astype("float32")
    return torch.from_numpy(x), torch.from_numpy(y), normal, mask


class Windows(Dataset):
    def __init__(self, x, y, starts):
        self.x, self.y, self.starts = x, y, list(starts)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        i = self.starts[index]
        return self.x[i:i + 18], self.y[i + 18:i + 24]


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(18, 8, 3, padding=1)
        self.head = nn.Linear(16, 6)

    def forward(self, x):
        z = torch.relu(self.conv(x))
        west = z[..., :100].mean(dim=(2, 3))
        east = z[..., 100:].mean(dim=(2, 3))
        return self.head(torch.cat((west, east), dim=1))


def train_model(x, y, fit_end, epochs, batch, seed, live_csv, validation=False):
    torch.manual_seed(seed)
    model = CNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()
    train_set = Windows(x, y, range(fit_end - 23))
    train_loader = DataLoader(
        train_set, batch_size=batch, shuffle=True,
        generator=torch.Generator().manual_seed(seed)
    )
    valid_loader = None
    if validation:
        valid_set = Windows(x, y, range(fit_end - 18, len(y) - 23))
        valid_loader = DataLoader(valid_set, batch_size=batch)

    rows = []
    best, best_epoch, best_weights = float("inf"), epochs, None
    columns = ["epoch", "train_mse", "val_mse", "seconds"]
    live_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=columns).to_csv(live_csv, index=False)

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        model.train()
        total = 0.0
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            value = loss_fn(model(inputs), targets)
            value.backward()
            optimizer.step()
            total += value.item() * len(inputs)
        train_mse = total / len(train_loader.dataset)
        val_mse = np.nan
        if valid_loader is not None:
            model.eval()
            with torch.no_grad():
                val_mse = sum(
                    loss_fn(model(a), b).item() * len(a)
                    for a, b in valid_loader
                ) / len(valid_loader.dataset)
            if val_mse < best:
                best, best_epoch = val_mse, epoch
                best_weights = copy.deepcopy(model.state_dict())

        seconds = time.perf_counter() - start
        rows.append((epoch, train_mse, val_mse, seconds))
        pd.DataFrame(rows, columns=columns).to_csv(live_csv, index=False)
        print(
            f"Epoch {epoch:3d} | train {train_mse:.5f} | "
            f"val {val_mse:.5f} | {seconds:.1f} s", flush=True
        )
        if valid_loader is not None and epoch - best_epoch >= 15:
            print("Early stopping: validation loss did not improve.")
            break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    return model, best_epoch, pd.DataFrame(rows, columns=columns)


def plot_loss(log, best, folder):
    log.to_csv(folder / "loss_history.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(log.epoch, log.train_mse, label="Training")
    if log.val_mse.notna().any():
        ax.plot(log.epoch, log.val_mse, label="Validation")
    ax.axvline(best, linestyle="--", color="gray", label=f"Selected epoch {best}")
    ax.set(xlabel="Epoch", ylabel="MSE (°C²)", title="CNN training and validation loss")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(folder / "loss.png", dpi=160)
    plt.close(fig)


def save_metrics(frame, folder):
    rows = []
    groups = [("all", frame)] + list(frame.groupby("lead"))
    for lead, group in groups:
        for name in ("cnn", "persistence"):
            error = group[f"{name}_c"] - group["era5_c"]
            rows.append((
                lead, name, len(error), error.mean(),
                error.abs().mean(), np.sqrt((error ** 2).mean())
            ))
    pd.DataFrame(
        rows, columns=["lead", "model", "n", "bias", "mae", "rmse"]
    ).to_csv(folder / "scores.csv", index=False)


def forecast(maps, dates, year, args, folder):
    end = int((dates.year < year).sum())
    history, months = maps[:end], dates[:end]
    fit = end - 36
    x, y, _, _ = prepare(history, months, fit)
    selected, best_epoch, log = train_model(
        x, y, fit, args.epochs, args.batch, args.seed,
        folder / "selection_epochs.csv", validation=True
    )
    plot_loss(log, best_epoch, folder)
    torch.save(selected.state_dict(), folder / "selected_weights.pt")

    x, y, normal, mask = prepare(history, months, end)
    model, _, refit_log = train_model(
        x, y, end, best_epoch, args.batch, args.seed,
        folder / "refit_epochs.csv"
    )
    refit_log.to_csv(folder / "refit_history.csv", index=False)
    torch.save(model.state_dict(), folder / "refit_weights.pt")
    np.save(folder / "ocean_mask.npy", mask)
    model.eval()
    with torch.no_grad():
        predicted = model(x[-18:].unsqueeze(0)).numpy()[0]

    frame = pd.DataFrame({
        "lead": np.arange(1, 7),
        "normal_c": normal[:6],
        "cnn_c": predicted + normal[:6],
        "persistence_c": y[-1].item() + normal[:6],
        "dec_anom": y[-1].item(),
    }, index=pd.period_range(f"{year}-01", periods=6, freq="M"))
    frame.to_csv(folder / "forecast.csv", index_label="month")
    return frame, mask


def verify(frame, actual, folder, draw=False):
    frame = frame.assign(era5_c=actual)
    frame.to_csv(folder / "verification.csv", index_label="month")
    if not draw:
        return frame

    save_metrics(frame, folder)
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), layout="constrained")
    smooth = pd.DataFrame(index=frame.index[1:])
    for name, label in [
        ("cnn", "CNN"), ("persistence", "Persistence"),
        ("era5", "ERA5 reference")
    ]:
        sst = frame[f"{name}_c"]
        anomaly = sst - frame.normal_c
        axes[0].plot(frame.index.astype(str), sst, "o-", label=label)
        axes[1].plot(frame.index.astype(str), anomaly, "o-", label=label)
        smooth[name] = np.convolve(
            np.r_[frame.dec_anom.iloc[0], anomaly],
            np.ones(3) / 3, mode="valid"
        )
        axes[2].plot(smooth.index.astype(str), smooth[name], "o-", label=label)

    axes[2].axhline(0.5, linestyle="--", color="gray")
    for ax, title in zip(
        axes, ("Monthly SST", "Monthly anomaly", "Three-month anomaly by window end")
    ):
        ax.set(title=title, ylabel="°C")
        ax.grid(alpha=0.25)
    axes[0].legend()
    axes[2].legend()
    smooth.to_csv(folder / "three_month_anomalies.csv", index_label="end_month")
    fig.savefig(folder / "verification.png", dpi=160)
    plt.close(fig)
    return frame



def compare_leads(root, mlp_file):
    cnn_file = root / "scores.csv"

    if not cnn_file.exists():
        raise FileNotFoundError(
            f"{cnn_file} not found. Run hindcast first."
        )

    if not mlp_file.exists():
        raise FileNotFoundError(
            f"MLP metrics file not found: {mlp_file}"
        )

    cnn = pd.read_csv(cnn_file)
    mlp = pd.read_csv(mlp_file)

    # Standardize column names
    cnn.columns = [str(c).strip().lower() for c in cnn.columns]
    mlp.columns = [str(c).strip().lower() for c in mlp.columns]

    # Convert lead columns to numeric values.
    # The overall row named "all" becomes NaN and is excluded.
    cnn["lead"] = pd.to_numeric(cnn["lead"], errors="coerce")
    mlp["lead_month"] = pd.to_numeric(
        mlp["lead_month"], errors="coerce"
    )

    if not {"lead", "model", "rmse"}.issubset(cnn.columns):
        raise ValueError("CNN CSV needs lead, model, and rmse columns.")

    if not {"lead_month", "model", "rmse"}.issubset(mlp.columns):
        raise ValueError(
            "MLP CSV needs Lead_month, Model, and RMSE columns."
        )

    cnn["model"] = cnn["model"].astype(str).str.strip().str.lower()
    mlp["model"] = mlp["model"].astype(str).str.strip().str.lower()

    cnn["rmse"] = pd.to_numeric(cnn["rmse"], errors="coerce")
    mlp["rmse"] = pd.to_numeric(mlp["rmse"], errors="coerce")

    leads = np.arange(1, 7)

    def get_values(data, lead_column, model_name):
        selected = data.loc[data["model"] == model_name]
        selected = selected.dropna(subset=[lead_column, "rmse"])
        selected = selected.drop_duplicates(
            subset=[lead_column], keep="last"
        )
        return (
            selected.set_index(lead_column)["rmse"]
            .reindex(leads)
            .to_numpy()
        )

    cnn_rmse = get_values(cnn, "lead", "cnn")
    persistence_rmse = get_values(cnn, "lead", "persistence")
    mlp_rmse = get_values(mlp, "lead_month", "mlp")

    # Check that all six values exist
    for name, values in [
        ("CNN", cnn_rmse),
        ("MLP", mlp_rmse),
        ("Persistence", persistence_rmse)
    ]:
        if not np.isfinite(values).all():
            raise ValueError(
                f"Missing {name} RMSE values. Check the corresponding CSV."
            )

    fig, ax = plt.subplots(
        figsize=(8, 5), layout="constrained"
    )

    ax.plot(leads, cnn_rmse, "o-", label="Grid CNN")
    ax.plot(leads, mlp_rmse, "o-", label="Mean SST MLP")
    ax.plot(leads, persistence_rmse, "o-", label="Persistence")

    ax.set(
        xlabel="Lead month",
        ylabel="RMSE (°C)",
        xticks=leads,
        title="Forecast error by lead month"
    )

    ax.legend()
    ax.grid(alpha=0.25)

    fig.savefig(root / "lead_comparison.png", dpi=160)
    plt.close(fig)

    pd.DataFrame({
        "lead": leads,
        "cnn_rmse": cnn_rmse,
        "mlp_rmse": mlp_rmse,
        "persistence_rmse": persistence_rmse
    }).to_csv(root / "lead_comparison.csv", index=False)

    print("Comparison results:")
    print(pd.read_csv(root / "lead_comparison.csv").to_string(index=False))
    print(f"\nSaved comparison in {root}")



def main():
    parser = argparse.ArgumentParser(description="ERA5 Niño 3.4 gridded SST CNN")
    parser.add_argument(
        "stage",
        choices=["check-data", "hindcast", "forecast", "verify", "compare-leads"]
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--year", type=int, choices=range(2021, 2026))
    parser.add_argument("--run", default="full")
    parser.add_argument("--mlp", default="results/mlp_lead_metrics.csv")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.threads) < 1:
        parser.error("epochs, batch and threads must be positive")

    root = Path("cnn_results") / args.run

    if args.stage == "check-data":
        history, history_dates = read_history()
        verification, verification_dates = read_verification()
        print("\nData check successful.")
        print("Historical:", history.shape, history_dates[0], "to", history_dates[-1])
        print("Verification:", verification.shape, verification_dates[0], "to", verification_dates[-1])
        return

    if args.stage == "compare-leads":
        compare_leads(root, Path(args.mlp))
        return

    if args.stage == "verify":
        folder = root / "2026"
        forecast_file = folder / "forecast.csv"
        mask_file = folder / "ocean_mask.npy"
        if not forecast_file.exists() or not mask_file.exists():
            raise FileNotFoundError("Run forecast first; forecast.csv or ocean_mask.npy is missing.")
        frame = pd.read_csv(forecast_file, index_col="month")
        frame.index = pd.PeriodIndex(frame.index, freq="M")
        maps, dates = read_verification()
        if not dates.equals(frame.index):
            raise ValueError("Verification months do not match forecast months.")
        actual = regional(maps, np.load(mask_file))
        verify(frame, actual, folder, draw=True)
        print(f"Verification complete. Results saved in {folder}")
        return

    maps, dates = read_history()
    years = [2026] if args.stage == "forecast" else (
        [args.year] if args.year else list(range(2021, 2026))
    )
    folders = [root / str(year) for year in years]
    if any((folder / "forecast.csv").exists() for folder in folders):
        parser.error("Forecast files already exist. Choose a new --run name.")
    torch.set_num_threads(args.threads)
    runs = []
    for year, folder in zip(years, folders):
        folder.mkdir(parents=True, exist_ok=True)
        print(f"\nForecast year {year}: selecting epoch, then refitting.")
        frame, mask = forecast(maps, dates, year, args, folder)
        if year < 2026:
            use = (dates.year == year) & (dates.month <= 6)
            runs.append(verify(frame, regional(maps[use], mask), folder))
    if runs:
        save_metrics(pd.concat(runs), root)
        print(f"\nHindcast complete. Metrics saved in {root / 'scores.csv'}")


if __name__ == "__main__":
    main()
