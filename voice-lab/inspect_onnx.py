import onnxruntime as ort

models = {
    "RAVEN": r"D:\RAVEN\voice-lab\models\raven.onnx",
    "HEY_JARVIS": r"D:\RAVEN\voice-lab\.venv\Lib\site-packages\openwakeword\resources\models\hey_jarvis_v0.1.onnx",
}

for name, path in models.items():
    print(f"\n========== {name} ==========")

    session = ort.InferenceSession(
        path,
        providers=["CPUExecutionProvider"]
    )

    print("INPUT:")
    for item in session.get_inputs():
        print("  Name:", item.name)
        print("  Shape:", item.shape)
        print("  Type:", item.type)

    print("OUTPUT:")
    for item in session.get_outputs():
        print("  Name:", item.name)
        print("  Shape:", item.shape)
        print("  Type:", item.type)

    print("METADATA:")
    print(session.get_modelmeta().custom_metadata_map)
