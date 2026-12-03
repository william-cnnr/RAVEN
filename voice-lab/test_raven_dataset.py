import wave
import numpy as np
from pathlib import Path
from openwakeword.model import Model

ROOT = Path(r"D:\RAVEN\voice-lab\wakeword-data")
POSITIVE = ROOT / "positive"
NEGATIVE = ROOT / "negative_2s"

def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        sample_width = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())

    if sample_width != 2:
        raise ValueError(f"Format bukan PCM 16-bit: {path.name}")

    audio = np.frombuffer(frames, dtype=np.int16)

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1).astype(np.int16)

    if sample_rate != 16000:
        raise ValueError(
            f"{path.name}: sample rate {sample_rate} Hz, "
            "perlu resampling ke 16000 Hz"
        )

    return audio

def test_folder(folder, label):
    print(f"\n========== {label} ==========")

    files = sorted(folder.glob("*.wav"))[:10]
    scores = []

    for path in files:
        audio = read_wav(path)

        # Model baru untuk setiap file agar riwayat prediksi tidak terbawa.
        model = Model(
            wakeword_models=[
                r"D:\RAVEN\voice-lab\models\raven.onnx"
            ],
            inference_framework="onnx",
        )

        chunk_scores = []

        for start in range(0, len(audio), 1280):
            chunk = audio[start:start + 1280]

            if len(chunk) < 1280:
                chunk = np.pad(chunk, (0, 1280 - len(chunk)))

            prediction = model.predict(chunk.astype(np.int16))
            chunk_scores.append(float(prediction.get("raven", 0.0)))

        maximum = max(chunk_scores)
        average = float(np.mean(chunk_scores))
        scores.append(maximum)

        print(
            f"{path.name:15} "
            f"durasi={len(audio)/16000:.2f}s | "
            f"max={maximum:.6f} | "
            f"rata-rata={average:.6f}"
        )

    if scores:
        print(
            f"\nRingkasan {label}: "
            f"min={min(scores):.6f}, "
            f"max={max(scores):.6f}, "
            f"mean={np.mean(scores):.6f}"
        )

test_folder(POSITIVE, "REKAMAN POSITIF - RAVEN")
test_folder(NEGATIVE, "REKAMAN NEGATIF - BUKAN RAVEN")
