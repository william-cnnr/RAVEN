import json
from pathlib import Path

from wakeword_trainer.config import TrainerConfig
from wakeword_trainer.training.trainer import Trainer

BASE = Path(r"D:\RAVEN\voice-lab")

config_path = BASE / "models" / "trainer_config.json"
negative_dir = BASE / "wakeword-data" / "negative_combined"
output_dir = BASE / "models_raven_silence_test"

# Baca konfigurasi, termasuk jika file memiliki UTF-8 BOM.
data = json.loads(config_path.read_text(encoding="utf-8-sig"))

config = TrainerConfig.from_dict(data)

# Pastikan sumber negatif dan output benar.
config.negatives.source = str(negative_dir)
config.output_dir = output_dir

assert negative_dir.is_dir(), "Folder negatif tidak ditemukan!"
assert output_dir.resolve() != (BASE / "models").resolve()

print("=== KONFIGURASI TRAINING ===")
print("Wake word :", config.word)
print("Positive  :", config.dataset)
print("Negative  :", config.negatives.source)
print("Output    :", config.output_dir)
print("Steps     :", config.train.steps)
print("Batch     :", config.train.batch_size)
print("Device    :", config.train.device)

input("\nTekan ENTER untuk mulai training...")

trainer = Trainer(config)

result = trainer.train(
    export=True,
    resume=False
)

print("\n=== TRAINING SELESAI ===")
print(result)