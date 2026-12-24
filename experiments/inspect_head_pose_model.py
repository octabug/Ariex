from openvino import Core

core = Core()

model_path = (
    "models/head-pose-estimation-adas-0001/"
    "head-pose-estimation-adas-0001.xml"
)

model = core.read_model(model_path)

print("MODEL INPUTS")
for inp in model.inputs:
    print(inp.get_any_name(), inp.shape)

print("\nMODEL OUTPUTS")
for out in model.outputs:
    print(out.get_any_name(), out.shape)

compiled_model = core.compile_model(model, "CPU")

print("\nHead-pose model loaded successfully!")