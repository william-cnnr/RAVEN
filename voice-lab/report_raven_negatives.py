from pathlib import Path
import numpy as np
import onnxruntime as ort

base = Path(r"D:\RAVEN\voice-lab")
audio_dir = base / "wakeword-data" / "negative_combined"
cache = Path.home() / "AppData/Local/wakeword-trainer/Cache/features/audio_negatives_2bb76cac60ad2c694d70.npy"
model_path = base / "models" / "raven.onnx"

files = sorted(
    p for p in audio_dir.rglob("*")
    if p.is_file() and p.suffix.lower() in {
        ".wav", ".flac", ".ogg", ".mp3", ".m4a"
    }
)

X = np.load(cache)
session = ort.InferenceSession(str(model_path))
input_name = session.get_inputs()[0].name

print("Jumlah file :", len(files))
print("Jumlah fitur:", len(X))

if len(files) != len(X):
    raise RuntimeError("Jumlah file dan fitur berbeda. Jangan lanjutkan pencocokan.")

scores = session.run(
    None, {input_name: X.astype(np.float32)}
)[0].reshape(-1)

rows = []
for file, score in zip(files, scores):
    category = (
        "POSITIF PALSU" if score >= 0.5 else "AMAN"
    )
    rows.append((file.name, float(score), category))

print("\n=== HASIL PER FILE ===")
for name, score, category in rows:
    print(f"{category:15} {score:.6f}  {name}")

print("\n=== RINGKASAN ===")
for prefix in ["old_", "silence_"]:
    group = [r for r in rows if r[0].startswith(prefix)]
    if group:
        false_count = sum(r[1] >= 0.5 for r in group)
        print(
            f"{prefix}: {len(group)} file | "
            f"{false_count} positif palsu | "
            f"{len(group)-false_count} aman"
        )
