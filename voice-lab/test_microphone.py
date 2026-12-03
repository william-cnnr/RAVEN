
import time
import numpy as np
import sounddevice as sd
from openwakeword.model import Model

MODEL_PATH = r"D:\RAVEN\voice-lab\models\raven.onnx"

SAMPLE_RATE = 16000
CHUNK_SIZE = 1280

print("Memuat model RAVEN...")
model = Model(
    wakeword_models=[MODEL_PATH],
    inference_framework="onnx"
)
model.reset()

print("\n=== INFORMASI MIKROFON ===")
print(sd.query_devices(kind="input"))

print("\n=== TES MIKROFON RAVEN ===")
print("1. Diam selama 5 detik.")
print("2. Ucapkan: halo, tes, komputer.")
print("3. Ucapkan: RAVEN.")
print("Tekan Ctrl+C untuk berhenti.\n")

last_print = 0

try:
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=CHUNK_SIZE
    ) as stream:

        while True:
            audio, overflowed = stream.read(CHUNK_SIZE)

            samples = np.asarray(audio, dtype=np.int16).reshape(-1)

            rms = float(
                np.sqrt(
                    np.mean(samples.astype(np.float32) ** 2)
                )
            )

            peak = int(
                np.max(np.abs(samples.astype(np.int32)))
            )

            prediction = model.predict(samples)
            score = float(prediction.get("raven", 0))

            now = time.time()

            if now - last_print >= 0.5:
                print(
                    f"\rRMS: {rms:8.2f} | "
                    f"Peak: {peak:6d} | "
                    f"Score: {score:.4f}",
                    end="",
                    flush=True
                )
                last_print = now

except KeyboardInterrupt:
    print("\n\nTes selesai.")
