import numpy as np
from openwakeword.model import Model

CUSTOM_MODEL = r"D:\RAVEN\voice-lab\models\raven.onnx"
BUILTIN_MODEL = r"D:\RAVEN\voice-lab\.venv\Lib\site-packages\openwakeword\resources\models\hey_jarvis_v0.1.onnx"

silence = np.zeros(1280, dtype=np.int16)

tests = [
    ("RAVEN CUSTOM", CUSTOM_MODEL),
    ("HEY JARVIS BUILT-IN", BUILTIN_MODEL),
]

for label, model_path in tests:
    print(f"\n===== {label} =====")

    model = Model(
        wakeword_models=[model_path],
        inference_framework="onnx",
    )

    for i in range(15):
        predictions = model.predict(silence)
        scores = list(predictions.values())
        score = float(scores[0]) if scores else 0.0
        print(f"Test {i + 1:02d}: {score:.6f}")

    del model
