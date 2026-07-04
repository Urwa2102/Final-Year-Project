import openvino as ov

core = ov.Core()

for device in core.available_devices:
    print(f"\nDevice: {device}")

    try:
        print(
            core.get_property(
                device,
                "FULL_DEVICE_NAME"
            )
        )
    except Exception as e:
        print(e)