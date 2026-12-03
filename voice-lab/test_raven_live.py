
import time
import queue
import numpy as np
import sounddevice as sd

from scipy.signal import resample_poly
from openwakeword.model import Model

MODEL_PATH = r"D:\RAVEN\voice-lab\models_raven_silence_test\raven.onnx"

SAMPLE_RATE = 44100
TARGET_RATE = 16000
CHUNK_SIZE = 1280
THRESHOLD = 0.50

audio_queue = queue.Queue()

print("Memuat model RAVEN...")
model = Model(
    wakeword_models=[MODEL_PATH],
    inference_framework="onnx"
)

def audio_callback(indata, frames, time_info, status):
    if status:
        print("Audio:", status)

    audio_queue.put(indata[:, 0].copy())

print("\nModel berhasil dimuat.")
print("Mikrofon aktif.")
print("Ucapkan: RAVEN")
print("Tekan CTRL+C untuk berhenti.\n")

try:
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=3528,
        callback=audio_callback
    ):
        while True:
            audio = audio_queue.get()

            # Konversi 44.1 kHz menjadi 16 kHz
            audio_16k = resample_poly(
                audio.astype(np.float32),
                160,
                441
            )

            audio_16k = np.clip(
                audio_16k, -32768, 32767
            ).astype(np.int16)

            if len(audio_16k) != CHUNK_SIZE:
                continue

            prediction = model.predict(audio_16k)

            score = float(
                np.asarray(
                    prediction.get("raven", 0.0)
                ).reshape(-1)[-1]
            )

            print(f"\rSkor RAVEN: {score:.6f}", end="")

            if score >= THRESHOLD:
                print("\n\n[DETEKSI] RAVEN TERPANGGIL!")
                print("Model berhasil menghasilkan deteksi.")
                print("Lanjutkan pengujian suara...\n")

except KeyboardInterrupt:
    print("\n\nPengujian dihentikan.")
except Exception as e:
    print("\nTerjadi kesalahan:", e)
