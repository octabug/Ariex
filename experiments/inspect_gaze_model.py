from openvino import Core

# Initialize OpenVINO
core = Core()

# Load the model
model_path = "models/gaze-estimation-adas-0002/gaze-estimation-adas-0002.xml"

model = core.read_model(model_path)

print("Gaze estimation model loaded successfully!")

# Inspect inputs
print("\n========== MODEL INPUTS ==========")

for input_layer in model.inputs:
    print("Name:", input_layer.get_any_name())
    print("Shape:", input_layer.partial_shape)
    print("Type:", input_layer.element_type)

# Inspect outputs
print("\n========== MODEL OUTPUTS ==========")

for output_layer in model.outputs:
    print("Name:", output_layer.get_any_name())
    print("Shape:", output_layer.partial_shape)
    print("Type:", output_layer.element_type)