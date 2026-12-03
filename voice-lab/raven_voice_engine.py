import sys
import torch
import gc
from pathlib import Path

from raven_voice import generate_voice

print("=" * 50)
print("             RAVEN VOICE ENGINE V1")
print("=" * 50)
print("Voice Profile : V1")
print("Engine        : Chatterbox")
print("Device        : CUDA")
print("Mode          : Persistent")
print("=" * 50)

counter = 1

print("\nRAVEN Voice Engine siap.")
print("Ketik kalimat bahasa Inggris untuk menghasilkan suara.")
print("Ketik /exit untuk keluar.\n")

while True:
    try:
        text = input("RAVEN > ").strip()

        if text.lower() == "/exit":
            print("\nMematikan RAVEN Voice Engine...")
            break

        if not text:
            continue

        filename = f"raven_voice_{counter:03d}.wav"

        output = generate_voice(text, filename)

        print(f"Audio tersimpan: {output}\n")
        counter += 1

    except KeyboardInterrupt:
        print("\nRAVEN Voice Engine dihentikan.")
        break

    except Exception as error:
        print(f"\nTerjadi kesalahan: {error}\n")

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print("RAVEN Voice Engine offline.")
