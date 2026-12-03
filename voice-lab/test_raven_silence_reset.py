
import numpy as np
from openwakeword.model import Model

MODEL_PATH = r"D:\RAVEN\voice-lab\models\raven.onnx"

for run in range(3):
    print(f"\n--- Run {run + 1} ---")

    model = Model(
        wakeword_models=[MODEL_PATH],
        inference_framework="onnx",
    )

    silence = np.zeros(1280, dtype=np.int16)

    for i in range(10):
        predictions = model.predict(silence)
        score = float(predictions.get("raven", 0.0))
        print(f"Test {i + 1:02d}: {score:.6f}")

