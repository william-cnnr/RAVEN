import json
import torch
import torchaudio
from pathlib import Path
from chatterbox.tts import ChatterboxTTS

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "voice_profile_v1.json"

with open(CONFIG_PATH, "r", encoding="utf-8-sig") as f:
    config = json.load(f)

REFERENCE = Path(config["voice_reference"])
OUTPUT_DIR = Path(config["output_directory"])
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not REFERENCE.exists():
    raise FileNotFoundError(f"Voice reference tidak ditemukan: {REFERENCE}")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA tidak tersedia. Periksa GPU sebelum menjalankan RAVEN Voice.")

print("=" * 45)
print(config["profile_name"])
print("=" * 45)
print("Memuat Chatterbox...")
model = ChatterboxTTS.from_pretrained(device=config["device"])

def generate_voice(text, filename=None):
    if not text or not text.strip():
        raise ValueError("Teks tidak boleh kosong.")

    filename = filename or config["default_output"]
    if not filename.lower().endswith(".wav"):
        filename += ".wav"

    output_path = OUTPUT_DIR / filename

    print("Menghasilkan suara RAVEN...")
    with torch.inference_mode():
        wav = model.generate(
            text.strip(),
            audio_prompt_path=str(REFERENCE)
        )

    torchaudio.save(str(output_path), wav.cpu(), config["sample_rate"])

    print("Selesai!")
    print("Output:", output_path)
    print("Durasi:", round(wav.shape[-1] / config["sample_rate"], 2), "detik")

    return output_path

if __name__ == "__main__":
    print("RAVEN Voice V1 siap.")
    text = input("\nMasukkan kalimat bahasa Inggris: ")

    if text.strip():
        generate_voice(text)
    else:
        print("Tidak ada teks yang dimasukkan.")
