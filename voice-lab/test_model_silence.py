
import numpy as np
from openwakeword.model import Model

MODEL_PATH = r"D:\RAVEN\voice-lab\models\raven.onnx"

print("Memuat model...")
model = Model(
    wakeword_models=[MODEL_PATH],
    inference_framework="onnx"
)

print("Model berhasil dimuat.")
print("\n=== TES AUDIO KOSONG ===")

model.reset()

# Audio kosong: tidak ada suara sama sekali
silence = np.zeros(1280, dtype=np.int16)

for i in range(10):
    prediction = model.predict(silence)
    print(f"Tes {i + 1}: {prediction}")

print("\n=== TES SELESAI ===")
