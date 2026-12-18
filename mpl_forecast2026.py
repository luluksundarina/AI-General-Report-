
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize

# ============================================================
# 1. SELECTED CONFIGURATION
# ============================================================

INPUT_MONTHS = 18
TARGET_MONTHS = 6

HIDDEN_UNITS = 4
ALPHA = 10.0
RANDOM_SEED = 7
MAX_ITERATIONS = 1000

RESULTS_DIR = Path("results")

# ============================================================
# 2. LOAD HISTORICAL DATA ONLY
# ============================================================

df = pd.read_csv(
    RESULTS_DIR / "nino34_monthly_data.csv",
    parse_dates=["date"]
)

anomalies = df["anomaly_celsius"].to_numpy(dtype=np.float64)

print("Historical months:", len(anomalies))
print("Last historical month:", df["date"].iloc[-1].strftime("%Y-%m"))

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
# 4. MLP MODEL
# ============================================================

def unpack_parameters(parameters):
    position = 0

    W1 = parameters[position:position + INPUT_MONTHS * HIDDEN_UNITS]
    W1 = W1.reshape(INPUT_MONTHS, HIDDEN_UNITS)
    position += INPUT_MONTHS * HIDDEN_UNITS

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
    return hidden @ W2 + b2


def loss_and_gradient(parameters, X, y):
    W1, b1, W2, b2 = unpack_parameters(parameters)

    n = len(X)

    hidden = np.tanh(X @ W1 + b1)
    predictions = hidden @ W2 + b2

    error = predictions - y

    loss = (
        0.5 * np.mean(error ** 2)
        + ALPHA / (2 * n) * (
            np.sum(W1 ** 2) + np.sum(W2 ** 2)
        )
    )

    d_output = error / error.size

    grad_W2 = hidden.T @ d_output + (ALPHA / n) * W2
    grad_b2 = np.sum(d_output, axis=0)

    d_hidden = d_output @ W2.T
    d_hidden *= (1 - hidden ** 2)

    grad_W1 = X.T @ d_hidden + (ALPHA / n) * W1
    grad_b1 = np.sum(d_hidden, axis=0)

    gradient = np.concatenate([
        grad_W1.ravel(),
        grad_b1.ravel(),
        grad_W2.ravel(),
        grad_b2.ravel()
    ])

    return loss, gradient


# ============================================================
# 5. STANDARDIZE HISTORICAL DATA
# ============================================================

mean_value = np.mean(anomalies)
std_value = np.std(anomalies)

if std_value == 0:
    raise ValueError("Standard deviation is zero")

standardized = (anomalies - mean_value) / std_value

# Create all available historical training examples
X_train, y_train = create_windows(standardized)

print("\nTraining information")
print("Input shape:", X_train.shape)
print("Target shape:", y_train.shape)
print("Hidden units:", HIDDEN_UNITS)
print("Alpha:", ALPHA)
print("Random seed:", RANDOM_SEED)

# ============================================================
# 6. INITIALIZE AND TRAIN THE FINAL MODEL
# ============================================================

rng = np.random.default_rng(RANDOM_SEED)

W1 = rng.normal(
    0,
    np.sqrt(2 / (INPUT_MONTHS + HIDDEN_UNITS)),
    (INPUT_MONTHS, HIDDEN_UNITS)
)

b1 = np.zeros(HIDDEN_UNITS)

W2 = rng.normal(
    0,
    np.sqrt(2 / (HIDDEN_UNITS + TARGET_MONTHS)),
    (HIDDEN_UNITS, TARGET_MONTHS)
)

b2 = np.zeros(TARGET_MONTHS)

initial_parameters = np.concatenate([
    W1.ravel(), b1, W2.ravel(), b2
])

result = minimize(
    loss_and_gradient,
    initial_parameters,
    args=(X_train, y_train),
    method="L-BFGS-B",
    jac=True,
    options={"maxiter": MAX_ITERATIONS}
)

print("\nModel training completed:", result.success)
print("Final training loss:", result.fun)
print("Iterations:", result.nit)

# ============================================================
# 7. FORECAST JANUARY-JUNE 2026
# ============================================================

# The latest 18 months are July 2024-December 2025
latest_input = standardized[-INPUT_MONTHS:]
latest_input = latest_input.reshape(1, INPUT_MONTHS)

prediction_standardized = predict_mlp(
    result.x,
    latest_input
)[0]

predicted_anomaly = (
    prediction_standardized * std_value + mean_value
)

# Persistence baseline
persistence_anomaly = np.repeat(
    anomalies[-1],
    TARGET_MONTHS
)

# Forecast dates
forecast_dates = pd.date_range(
    start="2026-01-01",
    periods=TARGET_MONTHS,
    freq="MS"
)

# Obtain the fixed 1991-2020 monthly climatology
monthly_climatology = (
    df.groupby(df["date"].dt.month)["climatology_celsius"]
    .first()
)

forecast_climatology = np.array([
    monthly_climatology.loc[month]
    for month in forecast_dates.month
])

# Convert anomalies to absolute SST
predicted_sst = predicted_anomaly + forecast_climatology
persistence_sst = persistence_anomaly + forecast_climatology

# ============================================================
# 8. SAVE FINAL FORECAST
# ============================================================

forecast_df = pd.DataFrame({
    "date": forecast_dates,
    "climatology_celsius": forecast_climatology,
    "mlp_anomaly_celsius": predicted_anomaly,
    "mlp_sst_celsius": predicted_sst,
    "persistence_anomaly_celsius": persistence_anomaly,
    "persistence_sst_celsius": persistence_sst
})

forecast_df.to_csv(
    RESULTS_DIR / "mlp_forecast_2026.csv",
    index=False
)

print("\n========================================")
print("FINAL 2026 FORECAST")
print("========================================")

print(forecast_df.round(3).to_string(index=False))

print("\nForecast saved:")
print("results/mlp_forecast_2026.csv")

print("\nIMPORTANT:")
print("This forecast was created using historical data only.")
print("The 2026 verification dataset was not loaded.")
