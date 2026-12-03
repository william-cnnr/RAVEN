import numpy as np
import onnxruntime as ort

models = {
    "RAVEN": r"D:\RAVEN\voice-lab\models\raven.onnx",
    "HEY_JARVIS": r"D:\RAVEN\voice-lab\.venv\Lib\site-packages\openwakeword\resources\models\hey_jarvis_v0.1.onnx",
}

tests = {
    "ZERO FEATURES": np.zeros((1, 16, 96), dtype=np.float32),
    "SMALL FEATURES": np.full((1, 16, 96), 0.01, dtype=np.float32),
    "RANDOM FEATURES": np.random.default_rng(42).normal(
        0, 0.1, (1, 16, 96)
    ).astype(np.float32),
}

for model_name, path in models.items():
    session = ort.InferenceSession(
        path,
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name

    print(f"\n========== {model_name} ==========")

    for test_name, features in tests.items():
        output = session.run(
            None,
            {input_name: features}
        )[0]

        print(f"{test_name}: {float(output.reshape(-1)[0]):.8f}")
