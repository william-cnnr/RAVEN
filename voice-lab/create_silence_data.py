from pathlib import Path
import wave

folder = Path("wakeword-data/negative_silence")
folder.mkdir(parents=True, exist_ok=True)

sample_rate = 16000
duration = 2
samples = sample_rate * duration

for i in range(100):
    path = folder / f"silence_{i:03d}.wav"

    if path.exists():
        continue

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * samples)

print("Selesai membuat data keheningan.")
print("Lokasi:", folder.resolve())
print("Jumlah file:", len(list(folder.glob("*.wav"))))
