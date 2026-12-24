import numpy as np
from openvino import Core

core = Core()

model_path = "models/gaze-estimation-adas-0002/gaze-estimation-adas-0002.xml"

# Load and compile the model on CPU
model = core.read_model(model_path)
compiled_model = core.compile_model(model, "CPU")

print("Model compiled successfully!")

# Create placeholder inputs
left_eye = np.zeros((1, 3, 60, 60), dtype=np.float32)
right_eye = np.zeros((1, 3, 60, 60), dtype=np.float32)
head_pose = np.zeros((1, 3), dtype=np.float32)

# Run inference
results = compiled_model({
    "left_eye_image": left_eye,
    "right_eye_image": right_eye,
    "head_pose_angles": head_pose
})

# Extract gaze vector
gaze_vector = results[compiled_model.output(0)]

print("\nPredicted gaze vector:")
print(gaze_vector)

print("\nOutput shape:", gaze_vector.shape)