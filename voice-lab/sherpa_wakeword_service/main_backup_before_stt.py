
from pathlib import Path
from collections import deque
from contextlib import asynccontextmanager
import threading
import time
import queue

import numpy as np
import sounddevice as sd
import sherpa_onnx

from fastapi import FastAPI
from fastapi.responses import JSONResponse


# =========================================================
# KONFIGURASI
# =========================================================

BASE = Path(__file__).resolve().parent.parent

MODEL = (
    BASE
    / "models-sherpa"
    / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
)

KEYWORD_FILE = MODEL / "keywords_raven.txt"

ENCODER = MODEL / "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
DECODER = MODEL / "decoder-epoch-12-avg-2-chunk-16-left-64.onnx"
JOINER = MODEL / "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"

DEVICE = 1
SAMPLE_RATE = 16000
BLOCK_SIZE = 1600

SERVICE_NAME = "RAVEN Sherpa Wake Word"
PORT = 8002


# =========================================================
# STATE
# =========================================================

state = {
    "service": "online",
    "listener": "stopped",
    "score": 0.0,
    "armed": False,
    "last_detection": None,
    "total_detections": 0,
    "last_error": None,
}

events = deque(maxlen=50)

audio_queue = queue.Queue(maxsize=8)

state_lock = threading.Lock()
listener_thread = None
stop_event = threading.Event()

spotter = None


# =========================================================
# LOAD MODEL
# =========================================================

def load_model():
    global spotter

    if not KEYWORD_FILE.exists():
        KEYWORD_FILE.write_text(
            "▁RA VE N\n",
            encoding="utf-8"
        )

    spotter = sherpa_onnx.KeywordSpotter(
        tokens=str(MODEL / "tokens.txt"),
        encoder=str(ENCODER),
        decoder=str(DECODER),
        joiner=str(JOINER),
        keywords_file=str(KEYWORD_FILE),
        num_threads=1,
        provider="cpu",
    )

    print("[SHERPA] Model berhasil dimuat.")


# =========================================================
# AUDIO CALLBACK
# =========================================================

def audio_callback(indata, frames, callback_time, status):
    if status:
        print("[AUDIO]", status)

    try:
        audio_queue.put_nowait(indata[:, 0].copy())
    except queue.Full:
        # Buang blok tertua agar audio tetap real-time.
        try:
            audio_queue.get_nowait()
            audio_queue.put_nowait(indata[:, 0].copy())
        except queue.Empty:
            pass


# =========================================================
# DETECTION LOOP
# =========================================================

def detection_loop():
    global state

    stream = spotter.create_stream()

    try:
        with sd.InputStream(
            device=DEVICE,
            channels=1,
            samplerate=SAMPLE_RATE,
            dtype="float32",
            blocksize=BLOCK_SIZE,
            callback=audio_callback,
        ):

            with state_lock:
                state["listener"] = "running"
                state["armed"] = True
                state["last_error"] = None

            print("[SHERPA] Menunggu kata RAVEN...")

            while not stop_event.is_set():

                try:
                    samples = audio_queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                samples = np.asarray(samples, dtype=np.float32)

                stream.accept_waveform(SAMPLE_RATE, samples)

                while spotter.is_ready(stream):
                    spotter.decode_stream(stream)

                    result = spotter.get_result(stream)

                    if result and result.strip():

                        detected_at = time.time()

                        event = {
                            "wake_word": "RAVEN",
                            "score": 1.0,
                            "timestamp": detected_at,
                        }

                        with state_lock:
                            state["score"] = 1.0
                            state["last_detection"] = detected_at
                            state["total_detections"] += 1

                            events.append(event)

                        print("[WAKE WORD TERDETEKSI] RAVEN")

                        spotter.reset_stream(stream)

    except Exception as error:
        with state_lock:
            state["last_error"] = f"{type(error).__name__}: {error}"

        print("[SHERPA ERROR]", error)

    finally:
        with state_lock:
            state["listener"] = "stopped"
            state["armed"] = False

        print("[SHERPA] Listener berhenti.")


# =========================================================
# START / STOP
# =========================================================

def start_listener():
    global listener_thread

    with state_lock:
        if listener_thread and listener_thread.is_alive():
            return False

        stop_event.clear()

        while not audio_queue.empty():
            try:
                audio_queue.get_nowait()
            except queue.Empty:
                break

        listener_thread = threading.Thread(
            target=detection_loop,
            daemon=True,
            name="RAVEN-Sherpa-Listener",
        )

        listener_thread.start()

    return True


def stop_listener():
    stop_event.set()

    global listener_thread

    if listener_thread and listener_thread.is_alive():
        listener_thread.join(timeout=3)

    with state_lock:
        state["listener"] = "stopped"
        state["armed"] = False

    return True


# =========================================================
# FASTAPI
# =========================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()

    with state_lock:
        state["service"] = "online"

    yield

    stop_listener()

    with state_lock:
        state["service"] = "offline"


app = FastAPI(
    title=SERVICE_NAME,
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {
        "service": SERVICE_NAME,
        "engine": "sherpa-onnx",
        "keyword": "RAVEN",
        "port": PORT,
    }


@app.get("/health")
def health():
    return {
        "status": state["service"],
        "engine": "sherpa-onnx",
    }


@app.get("/status")
def get_status():
    with state_lock:
        return dict(state)


@app.post("/listener/start")
def listener_start():
    try:
        started = start_listener()

        return {
            "success": True,
            "message": (
                "Listener started"
                if started
                else "Listener already running"
            ),
            "status": state["listener"],
        }

    except Exception as error:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(error),
            },
        )


@app.post("/listener/stop")
def listener_stop():
    stop_listener()

    return {
        "success": True,
        "message": "Listener stopped",
        "status": "stopped",
    }


@app.get("/events")
def get_events():
    with state_lock:
        return list(events)
