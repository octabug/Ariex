import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("data/calibration_data.csv")

# Use gaze direction only
features = ["gaze_x", "gaze_y"]

X = df[features]
y = df[["target_x", "target_y"]]

model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", Ridge(alpha=0.01))
])

model.fit(X, y)

predictions = model.predict(X)

mae_x = mean_absolute_error(y["target_x"], predictions[:, 0])
mae_y = mean_absolute_error(y["target_y"], predictions[:, 1])

euclidean_error = np.sqrt(
    (y["target_x"].values - predictions[:, 0]) ** 2
    + (y["target_y"].values - predictions[:, 1]) ** 2
)

print("\n========== ARIEX CALIBRATION ==========")
print(f"Samples: {len(df)}")
print(f"Training X MAE: {mae_x:.2f} pixels")
print(f"Training Y MAE: {mae_y:.2f} pixels")
print(f"Mean positional error: {euclidean_error.mean():.2f} pixels")

Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/screen_calibration.joblib")

print("\nSaved: models/screen_calibration.joblib")