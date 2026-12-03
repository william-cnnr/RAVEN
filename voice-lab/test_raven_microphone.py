
import time
import numpy as np
import sounddevice as sd

from openwakeword.model import Model

MODEL_PATH = r"D:\RAVEN\voice-lab\models\raven.onnx"

SAMPLE_RATE = 16000
CHUNK_SIZE = 1280
THRESHOLD = 0.5
COOLDOWN_SECONDS = 2.0

print("Loading RAVEN wake word model...")

model = Model(
    wakeword_models=[MODEL_PATH],
    inference_framework="onnx",
)

print("RAVEN model loaded.")
print("Available microphones:")

devices = sd.query_devices()

for index, device in enumerate(devices):
    if device["max_input_channels"] > 0:
        print(f"[{index}] {device['name']}")

device_input = input(
    "\nMicrophone device number (Enter for default): "
).strip()

device_id = int(device_input) if device_input else None

last_detection = 0.0

print("\nRAVEN microphone test is active.")
print("Say: RAVEN")
print("Press Ctrl+C to stop.\n")

try:
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        blocksize=CHUNK_SIZE,
        device=device_id,
        channels=1,
        dtype="int16",
    ) as stream:

        while True:
            audio, overflowed = stream.read(CHUNK_SIZE)

            if overflowed:
                print("Warning: microphone buffer overflow")

            audio = np.squeeze(audio)

            predictions = model.predict(audio)

            raven_score = float(
                predictions.get("raven", 0.0)
            )

            bar_length = 30
            filled = int(raven_score * bar_length)
            bar = "#" * filled + "-" * (bar_length - filled)

            print(
                f"\rRAVEN [{bar}] {raven_score:.4f}",
                end="",
                flush=True,
            )

            now = time.monotonic()

            if (
                raven_score >= THRESHOLD
                and now - last_detection >= COOLDOWN_SECONDS
            ):
                last_detection = now
                print("\n\nRAVEN DETECTED!")
                print("Yes, Sir?\n")

except KeyboardInterrupt:
    print("\n\nMicrophone test stopped.")

except Exception as exc:
    print(f"\nMicrophone error: {type(exc).__name__}: {exc}")

finally:
    print("Test ended.")
