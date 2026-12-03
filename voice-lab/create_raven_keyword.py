from pathlib import Path
import sentencepiece as spm

model_dir = Path("models-sherpa/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01")

processor = spm.SentencePieceProcessor(
    model_file=str(model_dir / "bpe.model")
)

keyword = "RAVEN"
tokens = processor.encode(keyword, out_type=str)

raw = f"{keyword} @{keyword}"
encoded = f"{' '.join(tokens)} @{keyword}"

(model_dir / "keywords_raven_raw.txt").write_text(
    raw + "\n", encoding="utf-8"
)

(model_dir / "keywords_raven.txt").write_text(
    encoded + "\n", encoding="utf-8"
)

print("Keyword berhasil dibuat")
print("Raw:", raw)
print("Encoded:", encoded)
