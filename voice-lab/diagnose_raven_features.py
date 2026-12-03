from pathlib import Path
import numpy as np
import onnxruntime as ort

from wakeword_trainer.audio.features import FeatureExtractor
from wakeword_trainer.audio.io import load_audio, trim_silence

ROOT = Path(r"D:\RAVEN\voice-lab")
MODEL = ROOT / "models" / "raven.onnx"
POSITIVE = ROOT / "wakeword-data" / "positive"
NEGATIVE = ROOT / "wakeword-data" / "negative_2s"

CLIP_SAMPLES = 32000

extractor = FeatureExtractor()
session = ort.InferenceSession(
    str(MODEL),
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

def prepare_audio(audio, positive=False):
    audio = np.asarray(audio, dtype=np.int16)

    if positive:
        trimmed = trim_silence(audio, 40)
        if trimmed.size >= 2400:
            audio = trimmed

    if audio.size > CLIP_SAMPLES:
        start = (audio.size - CLIP_SAMPLES) // 2 if positive else 0
        audio = audio[start:start + CLIP_SAMPLES]

    if audio.size < CLIP_SAMPLES:
        missing = CLIP_SAMPLES - audio.size
        left = missing // 2
        audio = np.pad(audio, (left, missing - left))

    return audio

def test_audio(label, audio):
    features = np.asarray(
        extractor.embeddings(audio),
        dtype=np.float32
    )

    if features.ndim == 2:
        features = features[None, ...]

    score = session.run(
        [output_name],
        {input_name: features}
    )[0]

    print(
        f"{label:25} "
        f"score={float(score.reshape(-1)[0]):.6f} | "
        f"feature min={features.min():.4f} "
        f"max={features.max():.4f} "
        f"mean={features.mean():.4f} "
        f"std={features.std():.4f}"
    )

print("\n=== RAVEN: TRAINER FEATURE PIPELINE ===")

test_audio(
    "Digital silence",
    np.zeros(CLIP_SAMPLES, dtype=np.int16)
)

negative_files = sorted(
    p for p in NEGATIVE.rglob("*")
    if p.suffix.lower() == ".wav"
)[:10]

positive_files = sorted(
    p for p in POSITIVE.rglob("*")
    if p.suffix.lower() == ".wav"
)[:10]

print("\n--- NEGATIVE AUDIO ---")
for path in negative_files:
    audio = prepare_audio(load_audio(path), positive=False)
    test_audio(path.name, audio)

print("\n--- POSITIVE AUDIO ---")
for path in positive_files:
    audio = prepare_audio(load_audio(path), positive=True)
    test_audio(path.name, audio)

print("\n=== SELESAI ===")
