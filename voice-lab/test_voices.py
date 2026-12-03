from kokoro_onnx import Kokoro
import soundfile as sf
from pathlib import Path

BASE = Path(__file__).parent

MODEL = BASE / "kokoro-v1.0.int8.onnx"
VOICES = BASE / "voices-v1.0.bin"

kokoro = Kokoro(str(MODEL), str(VOICES))

text = (
    "System online. I am RAVEN. "
    "All systems are operational. "
    "How may I assist you today?"
)

voices = [
    "am_onyx",
    "am_adam",
    "am_michael",
]

for voice in voices:
    print(f"Generating voice: {voice}")

    samples, sample_rate = kokoro.create(
        text,
        voice=voice,
        speed=0.9,
        lang="en-us",
    )

    output = BASE / f"raven_{voice}.wav"
    sf.write(output, samples, sample_rate)

    print(f"Saved: {output}")

print("ALL VOICE TESTS COMPLETED")
