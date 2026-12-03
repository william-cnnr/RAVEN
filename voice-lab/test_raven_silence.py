
import numpy as np
from openwakeword.model import Model

MODEL_PATH = r"D:\RAVEN\voice-lab\models\raven.onnx"

model = Model(
    wakeword_models=[MODEL_PATH],
    inference_framework="onnx",
)

print("Testing RAVEN with silence...")

# Audio kosong: 16 kHz, mono, format int16
silence = np.zeros(1280, dtype=np.int16)

for i in range(20):
    predictions = model.predict(silence)
    score = float(predictions.get("raven", 0.0))
    print(f"Test {i + 1:02d}: {score:.6f}")

print("\nSilence test completed.")
