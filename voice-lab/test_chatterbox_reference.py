import torch
import torchaudio
from chatterbox.tts import ChatterboxTTS

reference = r"D:\RAVEN\voice-lab\references\ultron_reference.wav"
output = r"D:\RAVEN\voice-lab\outputs\raven_reference_test.wav"

print("Memuat model...")
model = ChatterboxTTS.from_pretrained(device="cuda")

print("Memproses referensi suara...")
print("Referensi:", reference)

text = (
    "RAVEN systems online. "
    "I have analyzed your request. "
    "Awaiting your next command."
)

print("Menghasilkan suara dengan referensi...")
with torch.inference_mode():
    wav = model.generate(
        text,
        audio_prompt_path=reference
    )

torchaudio.save(output, wav.cpu(), model.sr)

print("\nBERHASIL")
print("File:", output)
print("Durasi:", round(wav.shape[-1] / model.sr, 2), "detik")
