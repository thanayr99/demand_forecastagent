# train_lstm_forecast.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import matplotlib.pyplot as plt
import os

# 1️⃣ Load Data
train = pd.read_csv("data/train.csv")
features = pd.read_csv("data/features.csv")
stores = pd.read_csv("data/stores.csv")

df = pd.merge(train, features, on=["Store", "Date", "IsHoliday"], how="left")
df = pd.merge(df, stores, on="Store", how="left")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")

# 2️⃣ Filter a specific store & department
store_id = 1
dept_id = 1
sub_df = df[(df["Store"] == store_id) & (df["Dept"] == dept_id)]
if sub_df.empty:
    raise ValueError("No data found for this store/department.")

data = sub_df["Weekly_Sales"].values.reshape(-1, 1)

# 3️⃣ Scale data
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# 4️⃣ Create sequences
lookback = 10
X, y = [], []
for i in range(lookback, len(scaled_data)):
    X.append(scaled_data[i - lookback:i, 0])
    y.append(scaled_data[i, 0])
X, y = np.array(X), np.array(y)
X = np.reshape(X, (X.shape[0], X.shape[1], 1))

# 5️⃣ Train/test split
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 6️⃣ Build LSTM model
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
    Dropout(0.2),
    LSTM(64, return_sequences=False),
    Dense(32, activation='relu'),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')

# 7️⃣ Train model
history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.1, verbose=1)

# 8️⃣ Evaluate
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print(f"📊 LSTM Model Evaluation for Store {store_id}, Dept {dept_id}")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")

# 9️⃣ Plot
plt.figure(figsize=(10, 5))
plt.plot(y_test, label="Actual")
plt.plot(predictions, label="Predicted", linestyle="--")
plt.legend()
plt.title(f"Store {store_id}, Dept {dept_id} - LSTM Forecast Results")
plt.show()

# 🔟 Save model
os.makedirs("models", exist_ok=True)
model.save("models/lstm_model1.keras")
print("✅ Model saved to models/lstm_model1.keras")
