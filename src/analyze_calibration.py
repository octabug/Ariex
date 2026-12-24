import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load calibration data
df = pd.read_csv("data/calibration_data.csv")

# Create output directory
Path("outputs").mkdir(exist_ok=True)

# Point labels
labels = {
    1: "Top-left",
    2: "Top-right",
    3: "Bottom-left",
    4: "Bottom-right"
}

# 1. Plot gaze X vs gaze Y
plt.figure(figsize=(9, 7))

for point, label in labels.items():
    subset = df[df["point"] == point]

    plt.scatter(
        subset["gaze_x"],
        subset["gaze_y"],
        label=label,
        alpha=0.65
    )

    # Mark the group's average
    plt.scatter(
        subset["gaze_x"].mean(),
        subset["gaze_y"].mean(),
        marker="X",
        s=180,
        edgecolors="black"
    )

plt.xlabel("Gaze X")
plt.ylabel("Gaze Y")
plt.title("Ariex Calibration: Gaze Distribution")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/calibration_gaze_distribution.png", dpi=150)
plt.show()

# 2. Print group statistics
print("\n========== CALIBRATION SUMMARY ==========")

summary = df.groupby("point").agg(
    samples=("gaze_x", "count"),
    gaze_x_mean=("gaze_x", "mean"),
    gaze_y_mean=("gaze_y", "mean"),
    gaze_x_std=("gaze_x", "std"),
    gaze_y_std=("gaze_y", "std")
)

for point, label in labels.items():
    print(f"\n{label} (Point {point})")
    print(summary.loc[point].round(4))

# 3. Plot head pose distribution
fig, axes = plt.subplots(1, 3, figsize=(13, 4))

for ax, column in zip(axes, ["yaw", "pitch", "roll"]):
    for point, label in labels.items():
        subset = df[df["point"] == point]
        ax.scatter(
            [point] * len(subset),
            subset[column],
            alpha=0.5,
            label=label
        )

    ax.set_title(column.capitalize())
    ax.set_xlabel("Calibration point")
    ax.set_xticks([1, 2, 3, 4])
    ax.grid(alpha=0.3)

axes[0].set_ylabel("Angle (degrees)")
plt.tight_layout()
plt.savefig("outputs/calibration_head_pose.png", dpi=150)
plt.show()

print("\nPlots saved in the outputs/ folder.")