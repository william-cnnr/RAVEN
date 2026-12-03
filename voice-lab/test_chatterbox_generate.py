import torch
import torchaudio
from chatterbox.tts import ChatterboxTTS

print("Memuat model...")
model = ChatterboxTTS.from_pretrained(device="cuda")

text = (
    "RAVEN systems online. "
    "All systems are operational. "
    "I am ready and waiting for your command."
)

print("Menghasilkan suara...")
with torch.inference_mode():
    wav = model.generate(text)

output = r"D:\RAVEN\voice-lab\outputs\raven_chatterbox_test.wav"
torchaudio.save(output, wav.cpu(), model.sr)

print("BERHASIL")
print("File:", output)
print("Durasi:", round(wav.shape[-1] / model.sr, 2), "detik")
print("VRAM:", round(torch.cuda.memory_allocated(0) / 1024**3, 2), "GB")
