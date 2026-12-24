import pandas as pd
import numpy as np
import joblib

df = pd.read_csv("data/calibration_data.csv")
model = joblib.load("models/screen_calibration.joblib")

features = [
    "gaze_x", "gaze_y", "gaze_z",
    "yaw", "pitch", "roll"
]

X = df[features]
predictions = model.predict(X)

df["predicted_x"] = predictions[:, 0]
df["predicted_y"] = predictions[:, 1]

df["error"] = np.sqrt(
    (df["target_x"] - df["predicted_x"]) ** 2
    + (df["target_y"] - df["predicted_y"]) ** 2
)

labels = {
    1: "Top-left",
    2: "Top-right",
    3: "Bottom-left",
    4: "Bottom-right"
}

print("\n========== ERROR BY CALIBRATION POINT ==========")

for point, label in labels.items():
    subset = df[df["point"] == point]

    print(f"\n{label}")
    print(f"Mean error: {subset['error'].mean():.2f} pixels")
    print(f"X error: {np.mean(np.abs(subset['target_x'] - subset['predicted_x'])):.2f} pixels")
    print(f"Y error: {np.mean(np.abs(subset['target_y'] - subset['predicted_y'])):.2f} pixels")

    print(
        f"Average predicted position: "
        f"({subset['predicted_x'].mean():.1f}, "
        f"{subset['predicted_y'].mean():.1f})"
    )

print("\n========== ACTUAL TARGETS ==========")
print(
    df.groupby("point")[["target_x", "target_y"]]
    .first()
)