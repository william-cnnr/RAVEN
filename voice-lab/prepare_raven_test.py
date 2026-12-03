import json
from pathlib import Path
from wakeword_trainer.config import TrainerConfig
from wakeword_trainer.training.trainer import Trainer

config_path = Path("models/trainer_config.json")
negative_dir = Path("wakeword-data/negative_combined")
output_dir = Path("models_raven_silence_test")

if not config_path.is_file():
    raise FileNotFoundError(config_path)

if not negative_dir.is_dir():
    raise FileNotFoundError(negative_dir)

negative_files = list(negative_dir.glob("*.wav"))
print(f"File negatif ditemukan: {len(negative_files)}")

if len(negative_files) != 194:
    raise RuntimeError("Jumlah file negatif bukan 194. Proses dibatalkan.")

if output_dir.exists():
    raise FileExistsError(
        f"{output_dir} sudah ada. Tidak akan ditimpa."
    )

# Baca JSON menggunakan utf-8-sig agar BOM dikenali.
data = json.loads(config_path.read_text(encoding="utf-8-sig"))

# Buat konfigurasi dari data lama tanpa mengubah file aslinya.
config = TrainerConfig.from_dict(data)
config.negatives.source = negative_dir
config.output_dir = output_dir

print(f"Wake word       : {config.word}")
print(f"Dataset positif : {config.dataset}")
print(f"Dataset negatif : {config.negatives.source}")
print(f"Output baru     : {config.output_dir}")

# Hanya persiapan dataset, bukan training.
trainer = Trainer(config)
prepared = trainer.prepare()

print("\n=== HASIL PERSIAPAN DATASET ===")
print(json.dumps(prepared.summary(), indent=2, ensure_ascii=False))
