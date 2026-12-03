import numpy as np
import onnxruntime as ort
from pathlib import Path

cache = Path(r"C:\Users\user\AppData\Local\wakeword-trainer\Cache\features\audio_negatives_2bb76cac60ad2c694d70.npy")
model = Path("models/raven.onnx")

X = np.load(cache)
print("Bentuk fitur:", X.shape)
print("Tipe data:", X.dtype)

session = ort.InferenceSession(
    str(model),
    providers=["CPUExecutionProvider"]
)

scores = []
for i in range(len(X)):
    batch = X[i:i+1].astype(np.float32)
    result = session.run(None, {"input": batch})[0]
    scores.append(float(np.asarray(result).reshape(-1)[0]))

scores = np.array(scores)

print("\n=== SKOR MODEL LAMA PADA DATA NEGATIF ===")
print("Jumlah sampel :", len(scores))
print("Minimum       :", scores.min())
print("Maksimum      :", scores.max())
print("Rata-rata     :", scores.mean())
print("Median        :", np.median(scores))
print("Skor >= 0.5   :", np.sum(scores >= 0.5))
print("Skor >= 0.9   :", np.sum(scores >= 0.9))
