from pathlib import Path
import sounddevice as sd
import sherpa_onnx

BASE = Path(__file__).parent
MODEL = BASE / "models-sherpa" / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"

# Pastikan file keyword UTF-8 tanpa BOM
keyword_file = MODEL / "keywords_raven.txt"
keyword_file.write_text("▁RA VE N\n", encoding="utf-8")

# Model int8 untuk encoder dan joiner
spotter = sherpa_onnx.KeywordSpotter(
    tokens=str(MODEL / "tokens.txt"),
    encoder=str(MODEL / "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"),
    decoder=str(MODEL / "decoder-epoch-12-avg-2-chunk-16-left-64.onnx"),
    joiner=str(MODEL / "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"),
    keywords_file=str(keyword_file),
    num_threads=1,
    provider="cpu",
)

stream = spotter.create_stream()

DEVICE = 1
SAMPLE_RATE = 16000
BLOCK_SIZE = 1600

print("=" * 45)
print("RAVEN - SHERPA ONNX WAKE WORD TEST")
print("=" * 45)

try:
    device_info = sd.query_devices(DEVICE)
    print("Mikrofon :", device_info["name"])
    print("Device   :", DEVICE)
    print("Sample   :", SAMPLE_RATE, "Hz")

    sd.check_input_settings(
        device=DEVICE,
        channels=1,
        dtype="float32",
        samplerate=SAMPLE_RATE,
    )

    print("\nSTATUS: MENUNGGU KATA RAVEN")
    print("Silakan ucapkan: RAVEN")
    print("Tekan CTRL+C untuk berhenti.\n")

    with sd.InputStream(
        device=DEVICE,
        channels=1,
        samplerate=SAMPLE_RATE,
        dtype="float32",
        blocksize=BLOCK_SIZE,
    ) as mic:

        while True:
            samples, overflowed = mic.read(BLOCK_SIZE)
            samples = samples.reshape(-1)

            stream.accept_waveform(SAMPLE_RATE, samples)

            while spotter.is_ready(stream):
                spotter.decode_stream(stream)
                result = spotter.get_result(stream)

                if result and result.strip():
                    print("\n[WAKE WORD TERDETEKSI]")
                    print("Hasil:", result)
                    print("RAVEN SIAP MENERIMA PERINTAH\n")

                    spotter.reset_stream(stream)

except KeyboardInterrupt:
    print("\nPengujian dihentikan.")

except Exception as error:
    print("\nTERJADI KESALAHAN:")
    print(type(error).__name__, error)

    print("\nJika masalahnya pada perangkat audio,")
    print("kita akan mencoba mikrofon nomor 1 (MME).")

