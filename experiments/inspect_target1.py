import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("data/calibration_data.csv")

target = data[data["point"] == 1].copy()
target = target.sort_values("timestamp")

target["elapsed"] = target["timestamp"] - target["timestamp"].iloc[0]

fig, axes = plt.subplots(2, 1, figsize=(10, 7))

axes[0].plot(target["elapsed"], target["gaze_x"], marker="o", label="Gaze X")
axes[0].plot(target["elapsed"], target["gaze_y"], marker="o", label="Gaze Y")
axes[0].set_title("Target 1 - Gaze over time")
axes[0].set_xlabel("Elapsed time (seconds)")
axes[0].set_ylabel("Gaze value")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(target["elapsed"], target["yaw"], marker="o", label="Yaw")
axes[1].plot(target["elapsed"], target["pitch"], marker="o", label="Pitch")
axes[1].plot(target["elapsed"], target["roll"], marker="o", label="Roll")
axes[1].set_title("Target 1 - Head pose over time")
axes[1].set_xlabel("Elapsed time (seconds)")
axes[1].set_ylabel("Angle (degrees)")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

print("\nTarget 1 head-pose statistics:")
print(target[["yaw", "pitch", "roll"]].describe())