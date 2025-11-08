import pandas as pd
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from joblib import load

# Suppress TensorFlow retracing & log spam
tf.get_logger().setLevel('ERROR')
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)


def load_data():
    """Load and merge all Walmart dataset files"""
    train = pd.read_csv("data/train.csv")
    features = pd.read_csv("data/features.csv")
    stores = pd.read_csv("data/stores.csv")

    df = pd.merge(train, features, on=["Store", "Date", "IsHoliday"], how="left")
    df = pd.merge(df, stores, on="Store", how="left")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")
    return df


def _choose_feature_set(scaler_n_features):
    """Select the correct feature list based on scaler input size"""
    legacy_9 = [
        "Weekly_Sales", "Temperature", "Fuel_Price", "CPI",
        "Unemployment", "IsHoliday", "Lag1", "Lag2", "MA7"
    ]
    new_12 = [
        "Weekly_Sales", "Temperature", "Fuel_Price", "CPI",
        "Unemployment", "IsHoliday", "Lag1", "Lag2", "MA7",
        "Month", "Week", "Year"
    ]
    return {9: legacy_9, 12: new_12}.get(scaler_n_features, None)


def forecast_sales(store_id: int, dept_id: int, days: int = 30):
    """Forecast future weekly sales using trained LSTM model"""
    model_path = "models/lstm_multivariate_final.keras"
    scaler_path = "models/scaler.joblib"

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError("⚠️ Model or scaler not found. Run train_multivariate_lstm.py first.")

    # Load model & scaler
    model = load_model(model_path)
    scaler = load(scaler_path)

    # Detect expected feature count
    scaler_n_features = getattr(scaler, "n_features_in_", None)
    feature_list = _choose_feature_set(scaler_n_features)
    if feature_list is None:
        raise ValueError(f"Scaler expects {scaler_n_features} features; please retrain to sync model and scaler.")

    # Load and filter data
    df = load_data()
    sub_df = df[(df["Store"] == store_id) & (df["Dept"] == dept_id)].copy()

    # ⚠️ Handle missing data — fallback forecast
    if sub_df.empty:
        print(f"⚠️ Warning: No data found for Store {store_id}, Dept {dept_id}. Using fallback forecast.")
        fallback_forecast = np.linspace(20000, 20000, days)
        fallback_metrics = {"MAE": 0.0, "RMSE": 0.0, "R2": 0.0, "Bias": 0.0}
        return float(np.mean(fallback_forecast)), fallback_forecast, fallback_metrics

    # Feature engineering
    sub_df["IsHoliday"] = sub_df["IsHoliday"].astype(int)
    sub_df["Lag1"] = sub_df["Weekly_Sales"].shift(1)
    sub_df["Lag2"] = sub_df["Weekly_Sales"].shift(2)
    sub_df["MA7"] = sub_df["Weekly_Sales"].rolling(7).mean()

    if "Month" in feature_list:
        sub_df["Month"] = sub_df["Date"].dt.month
        sub_df["Week"] = sub_df["Date"].dt.isocalendar().week.astype(int)
        sub_df["Year"] = sub_df["Date"].dt.year

    sub_df = sub_df.dropna().reset_index(drop=True)
    data = sub_df[feature_list].ffill().reset_index(drop=True)
    scaled = scaler.transform(data.values)

    lookback = 40 if len(feature_list) == 12 else 30

    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i - lookback:i, :])
        y.append(scaled[i, 0])
    X, y = np.array(X), np.array(y)

    # ⚠️ If insufficient historical data → fallback
    if len(X) == 0:
        print(f"⚠️ Not enough data to create LSTM sequences for Store {store_id}, Dept {dept_id}. Using fallback.")
        fallback_forecast = np.linspace(20000, 20000, days)
        fallback_metrics = {"MAE": 0.0, "RMSE": 0.0, "R2": 0.0, "Bias": 0.0}
        return float(np.mean(fallback_forecast)), fallback_forecast, fallback_metrics

    # Split data
    split = int(0.8 * len(X))
    X_test, y_test = X[split:], y[split:]
    pred = model.predict(X_test, verbose=0)

    def inverse_transform(y_scaled):
        dummy = np.zeros((len(y_scaled), X.shape[2]))
        dummy[:, 0] = y_scaled
        return scaler.inverse_transform(dummy)[:, 0]

    y_test_inv = inverse_transform(y_test)
    pred_inv = inverse_transform(pred.flatten())

    finite_mask = np.isfinite(y_test_inv) & np.isfinite(pred_inv)
    y_test_inv = y_test_inv[finite_mask]
    pred_inv = pred_inv[finite_mask]

    mae = float(np.round(mean_absolute_error(y_test_inv, pred_inv), 4))
    rmse = float(np.round(np.sqrt(mean_squared_error(y_test_inv, pred_inv)), 4))
    r2 = float(np.round(r2_score(y_test_inv, pred_inv), 4))
    bias = float(np.round(np.mean(pred_inv - y_test_inv), 4))

    # Forecast N days ahead
    X_input = scaled[-lookback:, :].reshape(1, lookback, X.shape[2])
    preds_scaled = []
    current_input = X_input.copy()

    for _ in range(days):
        next_pred = model.predict(current_input, verbose=0)
        preds_scaled.append(next_pred[0, 0])
        next_step = np.zeros((1, 1, X.shape[2]))
        next_step[0, 0, 0] = next_pred[0, 0]
        current_input = np.concatenate((current_input[:, 1:, :], next_step), axis=1)

    forecast = inverse_transform(np.array(preds_scaled))
    avg_pred = float(np.mean(forecast))
    metrics = {"MAE": mae, "RMSE": rmse, "R2": r2, "Bias": bias}

    return avg_pred, forecast, metrics


if __name__ == "__main__":
    avg, forecast, metrics = forecast_sales(store_id=1, dept_id=1, days=12)
    print("\n📈 Average Forecasted Weekly Sales:", round(avg, 2))
    print("📊 Forecast Metrics:", metrics)
    print("\n🔮 Next 12-Week Forecast:")
    print(forecast)
