# ------------------------------
# train.py - Improved GRU Stock Forecasting with Hyperparameter Tuning
# ------------------------------

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import keras_tuner as kt

# ------------------------------
# 1. Load dataset
# ------------------------------
DATA_PATH = "data/stock_prices.csv"
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"{DATA_PATH} not found!")

df = pd.read_csv(DATA_PATH)
df.columns = [c.strip() for c in df.columns]

# Ensure Close is numeric
df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
df = df.dropna(subset=['Close']).reset_index(drop=True)

# ------------------------------
# 2. Scale data
# ------------------------------
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(df[['Close']])

# ------------------------------
# 3. Create sequences
# ------------------------------
sequence_length = 60
X, y = [], []
for i in range(sequence_length, len(scaled_data)):
    X.append(scaled_data[i-sequence_length:i, 0])
    y.append(scaled_data[i, 0])

X, y = np.array(X), np.array(y)
X = X.reshape((X.shape[0], X.shape[1], 1))

# Train/test split
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# ------------------------------
# 4. Hyperparameter Tuning
# ------------------------------
def build_model(hp):
    model = Sequential()

    # Choose number of GRU layers once
    num_layers = hp.Int("num_layers", 1, 3)

    for i in range(num_layers):
        return_seq = (i < num_layers - 1)
        model.add(GRU(
            units=hp.Int(f"gru_units_{i}", min_value=32, max_value=256, step=32),
            return_sequences=return_seq,
            input_shape=(X.shape[1], 1) if i == 0 else None
        ))
        model.add(Dropout(rate=hp.Float(f"dropout_{i}", 0.1, 0.5, step=0.1)))

    model.add(Dense(1))

    # Compile
    model.compile(
        optimizer="adam",
        loss="mean_squared_error"
    )
    return model

tuner = kt.BayesianOptimization(
    build_model,
    objective="val_loss",
    max_trials=10,
    executions_per_trial=1,
    directory="results",
    project_name="gru_stock_tuning"
)

print("🔎 Starting hyperparameter search...")
tuner.search(X_train, y_train, epochs=15, validation_split=0.2, batch_size=32, verbose=1)

best_hps = tuner.get_best_hyperparameters(1)[0]
print(f"✅ Best parameters found: {best_hps.values}")

# ------------------------------
# 5. Train best model
# ------------------------------
batch_size = best_hps.values.get("batch_size", 32)  # ✅ fixed here
best_model = tuner.hypermodel.build(best_hps)

early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

history = best_model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=batch_size,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# ------------------------------
# 6. Predictions & Evaluation
# ------------------------------
y_pred = best_model.predict(X_test)
y_test_scaled = scaler.inverse_transform(y_test.reshape(-1, 1))
y_pred_scaled = scaler.inverse_transform(y_pred)

rmse = np.sqrt(mean_squared_error(y_test_scaled, y_pred_scaled))
print(f"📉 RMSE: {rmse:.2f}")

plt.figure(figsize=(12,6))
plt.plot(y_test_scaled, label="Actual Price")
plt.plot(y_pred_scaled, label="Predicted Price")
plt.title("Stock Price Prediction (Improved GRU)")
plt.xlabel("Time")
plt.ylabel("Stock Price")
plt.legend()
plt.show()

# ------------------------------
# 7. Future Predictions (Improved)
# ------------------------------
future_days = 30
last_sequence = scaled_data[-sequence_length:]
future_predictions = []
current_seq = last_sequence.copy()

for _ in range(future_days):
    input_seq = current_seq.reshape((1, sequence_length, 1))
    next_pred = best_model.predict(input_seq, verbose=0)[0, 0]
    future_predictions.append(next_pred)
    current_seq = np.append(current_seq[1:], next_pred)

# Inverse transform predictions
future_predictions_scaled = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1))

# ------------------------------
# 8. Plot historical + test + future with confidence bands
# ------------------------------
plt.figure(figsize=(14,7))

# Plot training history
plt.plot(range(len(df)), df['Close'], label="Historical Close", color="blue")

# Plot test predictions
test_range = range(len(df) - len(y_test_scaled), len(df))
plt.plot(test_range, y_pred_scaled, label="Test Prediction", color="green")

# Plot future forecast
future_range = range(len(df), len(df) + future_days)
plt.plot(future_range, future_predictions_scaled, label="Future Forecast", color="red")

# Add confidence interval (±RMSE)
ci_upper = future_predictions_scaled.flatten() + rmse
ci_lower = future_predictions_scaled.flatten() - rmse
plt.fill_between(future_range, ci_lower, ci_upper, color="red", alpha=0.2, label="Confidence Interval (±RMSE)")

plt.axvline(x=len(df), linestyle="--", color="black", label="Forecast Start")

plt.title("📈 Stock Price Forecast (Next 30 Days)")
plt.xlabel("Days")
plt.ylabel("Stock Price")
plt.legend()
plt.show()
