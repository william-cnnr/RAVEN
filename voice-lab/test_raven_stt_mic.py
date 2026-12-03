from pathlib import Path
import queue
import numpy as np
import sounddevice as sd
import sherpa_onnx

BASE = Path(__file__).resolve().parent
MODEL = BASE / "models-sherpa" / "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"

DEVICE = 1
SAMPLE_RATE = 16000
BLOCK_SIZE = 1600

recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
    tokens=str(MODEL / "tokens.txt"),
    encoder=str(MODEL / "encoder-epoch-99-avg-1.int8.onnx"),
    decoder=str(MODEL / "decoder-epoch-99-avg-1.int8.onnx"),
    joiner=str(MODEL / "joiner-epoch-99-avg-1.int8.onnx"),
    num_threads=1,
    sample_rate=SAMPLE_RATE,
    enable_endpoint_detection=True,
    decoding_method="greedy_search",
    provider="cpu",
)

stream = recognizer.create_stream()
audio_queue = queue.Queue(maxsize=20)
last_text = ""

def audio_callback(indata, frames, time_info, status):
    if status:
        print("[AUDIO]", status)

    try:
        audio_queue.put_nowait(indata[:, 0].copy())
    except queue.Full:
        pass

print("RAVEN STT TEST")
print("Speak in English.")
print("Say: Hello RAVEN, how are you today?")
print("Press CTRL+C to stop.")
print("-" * 45)

try:
    with sd.InputStream(
        device=DEVICE,
        channels=1,
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        dtype="float32",
        callback=audio_callback,
    ):
        while True:
            try:
                samples = audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            stream.accept_waveform(
                SAMPLE_RATE,
                np.asarray(samples, dtype=np.float32),
            )

            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)

            text = recognizer.get_result(stream).strip()

            if text and text != last_text:
                print("\rLIVE:", text, flush=True)
                last_text = text

            if recognizer.is_endpoint(stream):
                if text:
                    print("\nFINAL:", text, flush=True)

                recognizer.reset(stream)
                last_text = ""

except KeyboardInterrupt:
    print("\nSTT test stopped.")
