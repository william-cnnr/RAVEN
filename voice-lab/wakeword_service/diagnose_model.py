
import numpy as np
from openwakeword.model import Model

MODEL_PATH = (
    r"D:\RAVEN\voice-lab\models_raven_silence_test\raven.onnx"
)

CHUNK_SIZE = 1280

model = Model(
    wakeword_models=[MODEL_PATH],
    inference_framework="onnx"
)

silence = np.zeros(CHUNK_SIZE, dtype=np.int16)

print("=== TES HENING BERURUTAN ===")
print("Memasukkan 50 potongan audio hening.\n")

scores = []

for i in range(50):
    prediction = model.predict(silence.copy())

    score = float(
        np.asarray(
            prediction.get("raven", 0.0)
        ).reshape(-1)[-1]
    )

    scores.append(score)

    print(f"Chunk {i + 1:02d}: {score:.8f}")

print("\n=== RINGKASAN ===")
print(f"Minimum : {min(scores):.8f}")
print(f"Maksimum: {max(scores):.8f}")
print(f"Rata-rata: {np.mean(scores):.8f}")
