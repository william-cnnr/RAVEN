from pathlib import Path
import sherpa_onnx

base = Path("models-sherpa/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01")

kws = sherpa_onnx.KeywordSpotter(
    tokens=str(base / "tokens.txt"),
    encoder=str(base / "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"),
    decoder=str(base / "decoder-epoch-12-avg-2-chunk-16-left-64.onnx"),
    joiner=str(base / "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"),
    keywords_file=str(base / "keywords_raven.txt"),
    num_threads=1,
    provider="cpu",
)

stream = kws.create_stream()

print("MODEL BERHASIL DIMUAT")
print("KEYWORD:", kws.get_result(stream) or "Menunggu RAVEN")
print("CPU THREAD: 1")
print("PROVIDER: CPU")
