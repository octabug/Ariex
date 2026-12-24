from openvino import Core

core = Core()

print("Available OpenVINO devices:")

for device in core.available_devices:
    print("\nDevice:", device)

    try:
        print(
            "Name:",
            core.get_property(device, "FULL_DEVICE_NAME")
        )
    except Exception as e:
        print("Could not retrieve device name:", e)