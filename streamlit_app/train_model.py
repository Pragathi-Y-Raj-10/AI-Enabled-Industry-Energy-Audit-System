import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
import joblib

# ------------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------------
data = pd.read_csv('data/Steel_industry_data.csv')

# Remove columns not used
X = data.drop(columns=['Usage_kWh', 'date', 'Date', 'DateTime', 'Timestamp'], errors='ignore')
y = data['Usage_kWh']

# One-hot encode categorical data
X = pd.get_dummies(X)

# ------------------------------------------------------------
# 2. TRAIN-TEST SPLIT (THIS IS THE MOST IMPORTANT FIX)
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

print("Train size:", X_train.shape)
print("Test size:", X_test.shape)

# ------------------------------------------------------------
# 3. RANDOM FOREST
# ------------------------------------------------------------
rf_model = RandomForestRegressor(n_estimators=300, random_state=42)
rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("\nRANDOM FOREST RESULTS")
print("R² Score:", r2_score(y_test, rf_pred))
print("MAE:", mean_absolute_error(y_test, rf_pred))

joblib.dump(rf_model, 'models/energy_model.pkl')

# ------------------------------------------------------------
# 4. ANN (Neural Network)
# ------------------------------------------------------------
# Scaling needed for ANN
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, 'models/scaler.pkl')

# ANN architecture
ann_model = Sequential([
    Dense(64, activation='relu', input_dim=X_train_scaled.shape[1]),
    Dense(32, activation='relu'),
    Dense(16, activation='relu'),
    Dense(1, activation='linear')
])

ann_model.compile(optimizer=Adam(0.001), loss='mse', metrics=['mae'])

# Train ANN
ann_model.fit(X_train_scaled, y_train, epochs=60, batch_size=32,
              validation_split=0.1, verbose=1)

# Evaluate on TEST SET
ann_pred = ann_model.predict(X_test_scaled)

print("\nANN RESULTS")
print("R² Score:", r2_score(y_test, ann_pred))
print("MAE:", mean_absolute_error(y_test, ann_pred))

# Save ANN model
ann_model.save('models/ann_energy_model.h5')

# ------------------------------------------------------------
# 5. SAVE METRICS FOR STREAMLIT DISPLAY
# ------------------------------------------------------------
metrics = {
    "rf_r2": r2_score(y_test, rf_pred),
    "rf_mae": mean_absolute_error(y_test, rf_pred),
    "ann_r2": r2_score(y_test, ann_pred),
    "ann_mae": mean_absolute_error(y_test, ann_pred)
}

joblib.dump(metrics, "models/metrics.pkl")
print("\nSaved metrics to models/metrics.pkl")

print("\nAll models trained & saved successfully with train-test split!")
