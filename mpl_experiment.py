
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize

# ============================================================
# 1. GENERAL SETTINGS
# ============================================================

INPUT_MONTHS = 18
TARGET_MONTHS = 6
MAX_ITERATIONS = 1000

RESULTS_DIR = Path("results")

# Five configurations to compare
CONFIGURATIONS = [
    {"name": "Baseline", "units": 8, "alpha": 1.0, "seed": 42},
    {"name": "Fewer units", "units": 4, "alpha": 1.0, "seed": 42},
    {"name": "Stronger regularization", "units": 8, "alpha": 10.0, "seed": 42},
    {"name": "Different seed", "units": 8, "alpha": 1.0, "seed": 7},
    {"name": "Combined changes", "units": 4, "alpha": 10.0, "seed": 7},
]

# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(
    RESULTS_DIR / "nino34_monthly_data.csv",
    parse_dates=["date"]
)

dates = df["date"].to_numpy()
anomalies = df["anomaly_celsius"].to_numpy(dtype=np.float64)

print("Loaded historical data:", len(anomalies), "months")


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

def unpack_parameters(parameters, units):
    position = 0

    W1 = parameters[position:position + INPUT_MONTHS * units]
    W1 = W1.reshape(INPUT_MONTHS, units)
    position += INPUT_MONTHS * units

    b1 = parameters[position:position + units]
    position += units

    W2 = parameters[position:position + units * TARGET_MONTHS]
    W2 = W2.reshape(units, TARGET_MONTHS)
    position += units * TARGET_MONTHS

    b2 = parameters[position:position + TARGET_MONTHS]

    return W1, b1, W2, b2


def predict_mlp(parameters, X, units):
    W1, b1, W2, b2 = unpack_parameters(parameters, units)

    hidden = np.tanh(X @ W1 + b1)
    return hidden @ W2 + b2


def loss_and_gradient(parameters, X, y, units, alpha):
    W1, b1, W2, b2 = unpack_parameters(parameters, units)

    n = len(X)

    # Forward propagation
    hidden = np.tanh(X @ W1 + b1)
    predictions = hidden @ W2 + b2

    error = predictions - y

    # MSE + L2 regularization
    loss = (
        0.5 * np.mean(error ** 2)
        + alpha / (2 * n) * (
            np.sum(W1 ** 2) + np.sum(W2 ** 2)
        )
    )

    # Backpropagation
    d_output = error / error.size

    grad_W2 = hidden.T @ d_output + (alpha / n) * W2
    grad_b2 = np.sum(d_output, axis=0)

    d_hidden = d_output @ W2.T
    d_hidden *= (1 - hidden ** 2)

    grad_W1 = X.T @ d_hidden + (alpha / n) * W1
    grad_b1 = np.sum(d_hidden, axis=0)

    gradient = np.concatenate([
        grad_W1.ravel(),
        grad_b1.ravel(),
        grad_W2.ravel(),
        grad_b2.ravel()
    ])

    return loss, gradient


def train_mlp(X, y, units, alpha, seed):
    rng = np.random.default_rng(seed)

    W1 = rng.normal(
        0,
        np.sqrt(2 / (INPUT_MONTHS + units)),
        (INPUT_MONTHS, units)
    )

    b1 = np.zeros(units)

    W2 = rng.normal(
        0,
        np.sqrt(2 / (units + TARGET_MONTHS)),
        (units, TARGET_MONTHS)
    )

    b2 = np.zeros(TARGET_MONTHS)

    initial_parameters = np.concatenate([
        W1.ravel(), b1, W2.ravel(), b2
    ])

    result = minimize(
        loss_and_gradient,
        initial_parameters,
        args=(X, y, units, alpha),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": MAX_ITERATIONS}
    )

    return result


# ============================================================
# 5. EVALUATION METRICS
# ============================================================

def calculate_metrics(actual, predicted):
    errors = predicted - actual

    return {
        "Bias": np.mean(errors),
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2))
    }


# ============================================================
# 6. TEST ALL CONFIGURATIONS
# ============================================================

all_results = []
monthly_results = []

for config in CONFIGURATIONS:

    name = config["name"]
    units = config["units"]
    alpha = config["alpha"]
    seed = config["seed"]

    print("\n========================================")
    print("Configuration:", name)
    print("Hidden units:", units)
    print("Alpha:", alpha)
    print("Random seed:", seed)
    print("========================================")

    actual_all = []
    predicted_all = []

    for forecast_year in range(2021, 2026):

        origin_year = forecast_year - 1

        origin_indices = np.where(
            (pd.DatetimeIndex(dates).year == origin_year)
            & (pd.DatetimeIndex(dates).month == 12)
        )[0]

        if len(origin_indices) != 1:
            raise ValueError(f"Cannot find December {origin_year}")

        origin_index = origin_indices[0]

        # Use only data available before the forecast year
        available = anomalies[:origin_index + 1]

        # Standardize using available data only
        mean_value = np.mean(available)
        std_value = np.std(available)

        if std_value == 0:
            raise ValueError("Standard deviation is zero")

        standardized = (available - mean_value) / std_value

        # Create training windows
        X_train, y_train = create_windows(standardized)

        # Train this configuration
        model = train_mlp(
            X_train,
            y_train,
            units,
            alpha,
            seed
        )

        # Forecast the next six months
        latest_input = standardized[-INPUT_MONTHS:]
        latest_input = latest_input.reshape(1, INPUT_MONTHS)

        prediction_standardized = predict_mlp(
            model.x,
            latest_input,
            units
        )[0]

        prediction = (
            prediction_standardized * std_value + mean_value
        )

        # Actual values for comparison
        start = origin_index + 1
        end = start + TARGET_MONTHS

        actual = anomalies[start:end]

        if len(actual) != TARGET_MONTHS:
            raise ValueError("Not enough actual target months")

        actual_all.extend(actual)
        predicted_all.extend(prediction)

        # Store each forecast month
        for lead in range(TARGET_MONTHS):
            monthly_results.append({
                "Configuration": name,
                "Forecast_year": forecast_year,
                "Lead_month": lead + 1,
                "Actual_anomaly": actual[lead],
                "Predicted_anomaly": prediction[lead],
                "Training_loss": model.fun,
                "Training_success": model.success
            })

        print(
            f"{forecast_year}: "
            f"training examples={len(X_train)}, "
            f"loss={model.fun:.5f}, "
            f"success={model.success}"
        )

    # Calculate overall scores for this configuration
    metrics = calculate_metrics(
        np.asarray(actual_all),
        np.asarray(predicted_all)
    )

    all_results.append({
        "Configuration": name,
        "Hidden_units": units,
        "Alpha": alpha,
        "Random_seed": seed,
        "Parameters": 18 * units + units + units * 6 + 6,
        **metrics
    })

    print("Overall MAE:", round(metrics["MAE"], 4))
    print("Overall RMSE:", round(metrics["RMSE"], 4))


# ============================================================
# 7. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)
monthly_df = pd.DataFrame(monthly_results)

results_df = results_df.sort_values("RMSE")

results_df.to_csv(
    RESULTS_DIR / "mlp_experiment_comparison.csv",
    index=False
)

monthly_df.to_csv(
    RESULTS_DIR / "mlp_experiment_monthly_results.csv",
    index=False
)

# ============================================================
# 8. DISPLAY FINAL COMPARISON
# ============================================================

print("\n========================================")
print("FINAL CONFIGURATION COMPARISON")
print("========================================")

print(results_df.to_string(index=False))

best = results_df.iloc[0]

print("\n========================================")
print("BEST CONFIGURATION BY RMSE")
print("========================================")

print("Configuration:", best["Configuration"])
print("Hidden units:", best["Hidden_units"])
print("Alpha:", best["Alpha"])
print("Random seed:", best["Random_seed"])
print("MAE:", round(best["MAE"], 4), "°C")
print("RMSE:", round(best["RMSE"], 4), "°C")

print("\nSaved:")
print("- results/mlp_experiment_comparison.csv")
print("- results/mlp_experiment_monthly_results.csv")

print("\nExperiment completed!")
