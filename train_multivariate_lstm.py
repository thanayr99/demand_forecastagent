import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from joblib import dump
import matplotlib.pyplot as plt
import shutil

# ===============================================================
# 1️⃣ CLEAN OLD MODELS (OPTIONAL)
# ===============================================================
if os.path.exists("models"):
    shutil.rmtree("models")
os.makedirs("models", exist_ok=True)

# ===============================================================
# 2️⃣ LOAD & MERGE DATA
# ===============================================================
train = pd.read_csv("data/train.csv")
features = pd.read_csv("data/features.csv")
stores = pd.read_csv("data/stores.csv")

df = pd.merge(train, features, on=["Store", "Date", "IsHoliday"], how="left")
df = pd.merge(df, stores, on="Store", how="left")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")

# Use all stores for a specific department to get more data
dept_id = 1
sub_df = df[df["Dept"] == dept_id].copy()
if sub_df.empty:
    raise ValueError("No data found for this department.")

# ===============================================================
# 3️⃣ FEATURE ENGINEERING
# ===============================================================
sub_df["IsHoliday"] = sub_df["IsHoliday"].astype(int)
sub_df["Lag1"] = sub_df["Weekly_Sales"].shift(1)
sub_df["Lag2"] = sub_df["Weekly_Sales"].shift(2)
sub_df["MA7"] = sub_df["Weekly_Sales"].rolling(7).mean()
sub_df["MA14"] = sub_df["Weekly_Sales"].rolling(14).mean()
sub_df = sub_df.dropna().reset_index(drop=True)

features_used = [
    "Weekly_Sales", "Temperature", "Fuel_Price", "CPI",
    "Unemployment", "IsHoliday", "Lag1", "Lag2", "MA7"
]
data = sub_df[features_used].fillna(method="ffill")

# ===============================================================
# 4️⃣ SCALING
# ===============================================================
scaler = MinMaxScaler(feature_range=(0, 1))
scaled = scaler.fit_transform(data.values)

# ===============================================================
# 5️⃣ CREATE SEQUENCES
# ===============================================================
lookback = 30  # gives 30 weeks of context
X, y = [], []
for i in range(lookback, len(scaled)):
    X.append(scaled[i - lookback:i, :])
    y.append(scaled[i, 0])  # Weekly_Sales
X, y = np.array(X), np.array(y)

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"✅ Data ready: X_train={X_train.shape}, X_test={X_test.shape}")

# ===============================================================
# 6️⃣ BUILD IMPROVED LSTM MODEL
# ===============================================================
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(lookback, X.shape[2])),
    Dropout(0.2),
    LSTM(64),
    Dense(32, activation='relu'),
    Dense(1)
])

model.compile(optimizer=Adam(learning_rate=0.0005), loss='mse')

# ===============================================================
# 7️⃣ TRAINING CONFIGURATION
# ===============================================================
callbacks = [
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
    ModelCheckpoint("models/best_lstm.keras", save_best_only=True, monitor="val_loss"),
    ReduceLROnPlateau(monitor='val_loss', patience=3, factor=0.5, min_lr=1e-5)
]

history = model.fit(
    X_train, y_train,
    epochs=60,
    batch_size=16,
    validation_split=0.1,
    callbacks=callbacks,
    verbose=1
)

# ===============================================================
# 8️⃣ EVALUATE MODEL
# ===============================================================
pred = model.predict(X_test)

def inverse_transform(y_scaled):
    dummy = np.zeros((len(y_scaled), X.shape[2]))
    dummy[:, 0] = y_scaled
    return scaler.inverse_transform(dummy)[:, 0]

y_test_inv = inverse_transform(y_test)
pred_inv = inverse_transform(pred.flatten())

mae = mean_absolute_error(y_test_inv, pred_inv)
rmse = np.sqrt(mean_squared_error(y_test_inv, pred_inv))
r2 = r2_score(y_test_inv, pred_inv)

print(f"\n📊 Final Model Performance:")
print(f"MAE  = {mae:.4f}")
print(f"RMSE = {rmse:.4f}")
print(f"R²   = {r2:.4f}")

# ===============================================================
# 9️⃣ SAVE MODEL & SCALER
# ===============================================================
model.save("models/lstm_multivariate_final.keras")
dump(scaler, "models/scaler.joblib")
print("✅ Final model and scaler saved successfully!")

# ===============================================================
# 🔟 VISUALIZE RESULTS
# ===============================================================
plt.figure(figsize=(10, 5))
plt.plot(y_test_inv, label="Actual Sales", linewidth=2)
plt.plot(pred_inv, linestyle='--', label="Predicted Sales", linewidth=2)
plt.legend()
plt.title(f"Dept {dept_id} | Multivariate LSTM (Stable Version)")
plt.xlabel("Time Steps")
plt.ylabel("Weekly Sales")
plt.tight_layout()
plt.show()
