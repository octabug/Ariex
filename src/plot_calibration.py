import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("data/calibration_data.csv")

for point in sorted(data["point"].unique()):
    subset = data[data["point"] == point]

    plt.scatter(
        subset["gaze_x"],
        subset["gaze_y"],
        label=f"Target {point}",
        alpha=0.7
    )

    plt.scatter(
        subset["gaze_x"].mean(),
        subset["gaze_y"].mean(),
        marker="x",
        s=150
    )

plt.xlabel("Gaze X")
plt.ylabel("Gaze Y")
plt.title("Ariex - Calibration Gaze Clusters")
plt.legend()
plt.grid(True)
plt.show()