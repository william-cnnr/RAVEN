import torch
from chatterbox.tts import ChatterboxTTS

print("Memuat Chatterbox...")
print("GPU:", torch.cuda.get_device_name(0))

model = ChatterboxTTS.from_pretrained(device="cuda")

print("\nMODEL BERHASIL DIMUAT")
print("Sample rate:", model.sr)
print("VRAM terpakai:", round(torch.cuda.memory_allocated(0) / 1024**3, 2), "GB")
