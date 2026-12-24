import pandas as pd
import numpy as np

data = pd.read_csv("data/calibration_data.csv")

print("\nDATASET OVERVIEW")
print("----------------")
print("Shape:", data.shape)
print("\nSamples per target:")
print(data["point"].value_counts().sort_index())

print("\nMISSING VALUES")
print("--------------")
print(data.isnull().sum())

print("\nGAZE VECTOR STATISTICS")
print("----------------------")
gaze_columns = ["gaze_x", "gaze_y", "gaze_z"]
print(data[gaze_columns].describe())

print("\nAVERAGE GAZE VECTOR PER TARGET")
print("------------------------------")
print(data.groupby("point")[gaze_columns].mean())

print("\nGAZE VARIATION PER TARGET")
print("-------------------------")
print(data.groupby("point")[gaze_columns].std())

print("\nINVALID VALUES")
print("--------------")
print("Infinite values:", np.isinf(data[gaze_columns]).sum().sum())
print("Zero-length gaze vectors:",
      (np.linalg.norm(data[gaze_columns].values, axis=1) == 0).sum())