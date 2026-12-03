from pathlib import Path
import numpy as np

cache = Path.home() / "AppData/Local/wakeword-trainer/Cache/features/audio_negatives_2bb76cac60ad2c694d70.npy"
X = np.load(cache).astype(np.float32)

old = X[:94]
silence = X[94:]

print("OLD NEGATIVE")
print("Mean:", old.mean())
print("Std :", old.std())
print("Min :", old.min())
print("Max :", old.max())

print("\nSILENCE")
print("Mean:", silence.mean())
print("Std :", silence.std())
print("Min :", silence.min())
print("Max :", silence.max())

print("\nPERBANDINGAN SILENCE")
print("Jumlah fitur unik:", len(np.unique(silence.reshape(100, -1), axis=0)))
print("Perbedaan maksimum antar-sampel:", np.max(np.abs(silence - silence[0])))
