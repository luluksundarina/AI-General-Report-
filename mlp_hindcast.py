
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize

# ============================================================
# 1. SETTINGS
# ============================================================

INPUT_MONTHS = 18
TARGET_MONTHS = 6

HIDDEN_UNITS = 8
ALPHA = 1.0
RANDOM_SEED = 42
MAX_ITERATIONS = 1000

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# ============================================================
# 2. LOAD HISTORICAL DATA
# ============================================================

df = pd.read_csv(
    RESULTS_DIR / "nino34_monthly_data.csv",
    parse_dates=["date"]
)

dates = df["date"].to_numpy()
anomalies = df["anomaly_celsius"].to_numpy(dtype=np.float64)
climatology = df["climatology_celsius"].to_numpy(dtype=np.float64)

print("Historical data loaded:", len(anomalies), "months")

# ============================================================
# 3. CREATE TRAINING WINDOWS
# ============================================================

def create_windows(series):
    X, y = [], []

    window_size = INPUT_MONTHS + TARGET_MONTHS

    for i in range(len(series) - window_size + 1):
        X.append(series[i:i + INPUT_MONTHS])
        y.append(series[i + INPUT_MONTHS:i + window_size])

    return np.asarray(X), np.asarray(y)


# ============================================================
# 4. MLP MODEL: 18 INPUTS, 8 HIDDEN UNITS, 6 OUTPUTS
# ============================================================

def unpack_parameters(parameters):
    position = 0

    W1 = parameters[position:position + 18 * HIDDEN_UNITS]
    W1 = W1.reshape(INPUT_MONTHS, HIDDEN_UNITS)
    position += 18 * HIDDEN_UNITS

    b1 = parameters[position:position + HIDDEN_UNITS]
    position += HIDDEN_UNITS

    W2 = parameters[position:position + HIDDEN_UNITS * TARGET_MONTHS]
    W2 = W2.reshape(HIDDEN_UNITS, TARGET_MONTHS)
    position += HIDDEN_UNITS * TARGET_MONTHS

    b2 = parameters[position:position + TARGET_MONTHS]

    return W1, b1, W2, b2


def predict_mlp(parameters, X):
    W1, b1, W2, b2 = unpack_parameters(parameters)

    hidden = np.tanh(X @ W1 + b1)
    predictions = hidden @ W2 + b2

    return predictions


def loss_and_gradient(parameters, X, y):
    W1, b1, W2, b2 = unpack_parameters(parameters)

    n = len(X)

    # Forward calculation
    hidden = np.tanh(X @ W1 + b1)
    predictions = hidden @ W2 + b2

    error = predictions - y

    # Mean squared error plus L2 regularization
    loss = (
        0.5 * np.mean(error ** 2)
        + ALPHA / (2 * n) * (np.sum(W1 ** 2) + np.sum(W2 ** 2))
    )

    # Backpropagation
    d_output = error / error.size

    grad_W2 = hidden.T @ d_output + (ALPHA / n) * W2
    grad_b2 = np.sum(d_output, axis=0)

    d_hidden = d_output @ W2.T
    d_hidden = d_hidden * (1 - hidden ** 2)

    grad_W1 = X.T @ d_hidden + (ALPHA / n) * W1
    grad_b1 = np.sum(d_hidden, axis=0)

    gradient = np.concatenate([
        grad_W1.ravel(),
        grad_b1.ravel(),
        grad_W2.ravel(),
        grad_b2.ravel()
    ])

    return loss, gradient


def train_mlp(X, y):
    rng = np.random.default_rng(RANDOM_SEED)

    # Initialize weights
    W1 = rng.normal(
        0, np.sqrt(2 / (INPUT_MONTHS + HIDDEN_UNITS)),
        (INPUT_MONTHS, HIDDEN_UNITS)
    )

    b1 = np.zeros(HIDDEN_UNITS)

    W2 = rng.normal(
        0, np.sqrt(2 / (HIDDEN_UNITS + TARGET_MONTHS)),
        (HIDDEN_UNITS, TARGET_MONTHS)
    )

    b2 = np.zeros(TARGET_MONTHS)

    initial_parameters = np.concatenate([
        W1.ravel(), b1, W2.ravel(), b2
    ])

    result = minimize(
        loss_and_gradient,
        initial_parameters,
        args=(X, y),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": MAX_ITERATIONS}
    )

    return result


# ============================================================
# 5. HISTORICAL HINDCAST: 2021-2025
# ============================================================

forecast_rows = []

for forecast_year in range(2021, 2026):

    print("\n----------------------------------------")
    print("Forecast year:", forecast_year)
    print("----------------------------------------")

    # Training data must stop at the previous December
    origin_year = forecast_year - 1

    origin_indices = np.where(
        (pd.DatetimeIndex(dates).year == origin_year)
        & (pd.DatetimeIndex(dates).month == 12)
    )[0]

    if len(origin_indices) != 1:
        raise ValueError(f"Cannot find December {origin_year}")

    origin_index = origin_indices[0]

    available = anomalies[:origin_index + 1]

    # Calculate scaling using only data available at this origin
    mean_value = np.mean(available)
    std_value = np.std(available)

    if std_value == 0:
        raise ValueError("Standard deviation is zero")

    standardized = (available - mean_value) / std_value

    # Create historical training windows
    X_train, y_train = create_windows(standardized)

    print("Training examples:", len(X_train))
    print("Input shape:", X_train.shape)
    print("Target shape:", y_train.shape)

    # Train neural network
    result = train_mlp(X_train, y_train)

    print("Training completed:", result.success)
    print("Final loss:", result.fun)
    print("Iterations:", result.nit)

    # Forecast using the latest 18 months
    latest_input = standardized[-INPUT_MONTHS:]
    latest_input = latest_input.reshape(1, INPUT_MONTHS)

    predicted_standardized = predict_mlp(
        result.x, latest_input
    )[0]

    predicted_anomaly = (
        predicted_standardized * std_value + mean_value
    )

    # Persistence baseline: repeat the latest anomaly
    persistence_anomaly = np.repeat(
        available[-1], TARGET_MONTHS
    )

    # Actual six-month observations
    target_start = origin_index + 1
    target_end = target_start + TARGET_MONTHS

    actual_anomaly = anomalies[target_start:target_end]
    target_dates = dates[target_start:target_end]
    target_climatology = climatology[target_start:target_end]

    if len(actual_anomaly) != TARGET_MONTHS:
        raise ValueError("Not enough actual months for hindcast")

    # Convert anomaly forecasts into SST forecasts
    predicted_sst = predicted_anomaly + target_climatology
    persistence_sst = persistence_anomaly + target_climatology
    actual_sst = actual_anomaly + target_climatology

    # Save individual monthly predictions
    for lead in range(TARGET_MONTHS):
        forecast_rows.append({
            "forecast_year": forecast_year,
            "date": pd.Timestamp(target_dates[lead]),
            "lead_month": lead + 1,
            "actual_anomaly": actual_anomaly[lead],
            "mlp_anomaly": predicted_anomaly[lead],
            "persistence_anomaly": persistence_anomaly[lead],
            "actual_sst": actual_sst[lead],
            "mlp_sst": predicted_sst[lead],
            "persistence_sst": persistence_sst[lead]
        })

    print("Target period:",
          pd.Timestamp(target_dates[0]).strftime("%Y-%m"),
          "to",
          pd.Timestamp(target_dates[-1]).strftime("%Y-%m"))

# ============================================================
# 6. SAVE FORECAST RESULTS
# ============================================================

forecast_df = pd.DataFrame(forecast_rows)

forecast_df.to_csv(
    RESULTS_DIR / "mlp_hindcasts_2021_2025.csv",
    index=False
)

# ============================================================
# 7. CALCULATE PERFORMANCE METRICS
# ============================================================

def calculate_metrics(actual, predicted):
    errors = predicted - actual

    return {
        "Bias": np.mean(errors),
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2))
    }


print("\n========================================")
print("OVERALL HINDCAST PERFORMANCE")
print("========================================")

overall_results = []

for model_name, column in [
    ("MLP", "mlp_anomaly"),
    ("Persistence", "persistence_anomaly")
]:
    metrics = calculate_metrics(
        forecast_df["actual_anomaly"].to_numpy(),
        forecast_df[column].to_numpy()
    )

    overall_results.append({
        "Model": model_name,
        **metrics
    })

    print("\n", model_name)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f} °C")

overall_df = pd.DataFrame(overall_results)

overall_df.to_csv(
    RESULTS_DIR / "mlp_hindcast_metrics.csv",
    index=False
)

# ============================================================
# 8. PERFORMANCE BY FORECAST LEAD
# ============================================================

lead_results = []

for lead in range(1, TARGET_MONTHS + 1):

    subset = forecast_df[
        forecast_df["lead_month"] == lead
    ]

    for model_name, column in [
        ("MLP", "mlp_anomaly"),
        ("Persistence", "persistence_anomaly")
    ]:
        metrics = calculate_metrics(
            subset["actual_anomaly"].to_numpy(),
            subset[column].to_numpy()
        )

        lead_results.append({
            "Lead_month": lead,
            "Model": model_name,
            **metrics
        })

lead_df = pd.DataFrame(lead_results)

lead_df.to_csv(
    RESULTS_DIR / "mlp_lead_metrics.csv",
    index=False
)

print("\n========================================")
print("PERFORMANCE BY LEAD MONTH")
print("========================================")
print(lead_df.to_string(index=False))

print("\n========================================")
print("PROCESSING COMPLETED")
print("========================================")
print("Saved:")
print("- results/mlp_hindcasts_2021_2025.csv")
print("- results/mlp_hindcast_metrics.csv")
print("- results/mlp_lead_metrics.csv")
