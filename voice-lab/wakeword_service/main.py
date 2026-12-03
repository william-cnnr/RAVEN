
import logging
import queue
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from fastapi import FastAPI, HTTPException
from openwakeword.model import Model


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "voice-lab"
    / "models_raven_silence_test"
    / "raven.onnx"
)

SAMPLE_RATE = 44100
TARGET_RATE = 16000

BLOCK_SIZE = 3528
CHUNK_SIZE = 1280

THRESHOLD = 0.50
RESET_THRESHOLD = 0.20

ARMING_DURATION = 1.0
COOLDOWN_SECONDS = 2.0

# Audio preprocessing
NOISE_GATE_LEVEL = 2

# Startup protection
MODEL_WARMUP_CHUNKS = 40
MIC_STABILIZATION_SECONDS = 1.5

# Diagnostic logging
LOG_AUDIO_DETAILS = True

LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# LOGGING
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "wakeword_service.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("RAVEN.WAKEWORD")


# =========================================================
# GLOBAL STATE
# =========================================================

audio_queue = queue.Queue(maxsize=8)

state_lock = threading.Lock()

listener_thread = None
listener_stop = threading.Event()

model = None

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


# =========================================================
# MODEL
# =========================================================

def load_model():
    global model

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    logger.info("Memuat model RAVEN: %s", MODEL_PATH)

    model = Model(
        wakeword_models=[str(MODEL_PATH)],
        inference_framework="onnx"
    )

    logger.info("Model RAVEN berhasil dimuat.")


def warmup_model():
    if model is None:
        raise RuntimeError("Model belum dimuat.")

    logger.info("Memulai pemanasan model...")

    silence = np.zeros(
        CHUNK_SIZE,
        dtype=np.int16
    )

    for _ in range(MODEL_WARMUP_CHUNKS):
        model.predict(silence)

    logger.info("Pemanasan model selesai.")


# =========================================================
# AUDIO PREPROCESSING
# =========================================================

def preprocess_audio(audio):
    audio_16k = resample_poly(
        audio.astype(np.float32),
        TARGET_RATE,
        SAMPLE_RATE
    )

    audio_16k = np.clip(
        audio_16k,
        -32768,
        32767
    ).astype(np.int16)

    if len(audio_16k) != CHUNK_SIZE:
        raise ValueError(
            f"Ukuran audio tidak sesuai: {len(audio_16k)}"
        )

    # Noise gate
    audio_int32 = audio_16k.astype(np.int32)

    audio_int32[
        np.abs(audio_int32) <= NOISE_GATE_LEVEL
    ] = 0

    return audio_int32.astype(np.int16)


# =========================================================
# AUDIO DIAGNOSTICS
# =========================================================

def get_audio_metrics(audio):
    audio_float = audio.astype(np.float32)

    rms = float(
        np.sqrt(np.mean(audio_float ** 2))
    )

    peak = int(
        np.max(np.abs(audio.astype(np.int32)))
    )

    return rms, peak


# =========================================================
# AUDIO CALLBACK
# =========================================================

def audio_callback(indata, frames, time_info, status):
    if status:
        logger.warning(
            "Audio input status: %s",
            status
        )

    audio = indata[:, 0].copy()

    try:
        audio_queue.put_nowait(audio)

    except queue.Full:
        # Buang blok paling lama.
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            audio_queue.put_nowait(audio)
        except queue.Full:
            pass


# =========================================================
# DETECTION LOOP
# =========================================================

def detection_loop():
    logger.info("RAVEN wake-word listener dimulai.")

    low_score_since = None
    armed = False

    last_detection_time = 0.0
    stabilization_until = 0.0

    try:
        # Warmup model sebelum membuka mikrofon.
        warmup_model()

        if listener_stop.is_set():
            return

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=BLOCK_SIZE,
            callback=audio_callback
        ):

            stabilization_until = (
                time.monotonic()
                + MIC_STABILIZATION_SECONDS
            )

            with state_lock:
                state["listener"] = "running"
                state["last_error"] = None
                state["score"] = 0.0
                state["armed"] = False

            logger.info(
                "Mikrofon aktif. Sample rate: %s",
                SAMPLE_RATE
            )

            logger.info(
                "Stabilisasi mikrofon selama %.1f detik.",
                MIC_STABILIZATION_SECONDS
            )

            while not listener_stop.is_set():

                try:
                    audio = audio_queue.get(
                        timeout=0.5
                    )

                except queue.Empty:
                    continue

                # Preprocessing
                audio_16k = preprocess_audio(audio)

                # Diagnostic metrics
                rms, peak = get_audio_metrics(audio_16k)

                if LOG_AUDIO_DETAILS:
                    logger.info(
                        "MIC | RMS: %.2f | PEAK: %d",
                        rms,
                        peak
                    )

                # Model inference
                prediction = model.predict(audio_16k)

                score = float(
                    np.asarray(
                        prediction.get("raven", 0.0)
                    ).reshape(-1)[-1]
                )

                now = time.monotonic()

                with state_lock:
                    state["score"] = score

                logger.info(
                    "Skor RAVEN: %.6f",
                    score
                )

                # -------------------------------------------------
                # MICROPHONE STABILIZATION
                # -------------------------------------------------

                if now < stabilization_until:
                    continue

                # -------------------------------------------------
                # ARMING
                # -------------------------------------------------

                if score <= RESET_THRESHOLD:

                    if low_score_since is None:
                        low_score_since = now

                    if (
                        not armed
                        and now - low_score_since
                        >= ARMING_DURATION
                    ):
                        armed = True

                        with state_lock:
                            state["armed"] = True

                        logger.info(
                            "Listener siap menerima wake word."
                        )

                else:
                    low_score_since = None

                # -------------------------------------------------
                # WAKE WORD DETECTION
                # -------------------------------------------------

                if armed and score >= THRESHOLD:

                    if (
                        now - last_detection_time
                        >= COOLDOWN_SECONDS
                    ):

                        last_detection_time = now

                        armed = False
                        low_score_since = None

                        detection = {
                            "wake_word": "RAVEN",
                            "score": score,
                            "timestamp": time.time()
                        }

                        with state_lock:
                            state["armed"] = False
                            state["last_detection"] = detection
                            state["total_detections"] += 1

                        events.append(detection)

                        logger.warning(
                            "WAKE WORD RAVEN TERDETEKSI | score=%.6f",
                            score
                        )

    except Exception as error:

        logger.exception(
            "Wake-word listener mengalami kesalahan."
        )

        with state_lock:
            state["last_error"] = str(error)

    finally:

        with state_lock:
            state["listener"] = "stopped"
            state["armed"] = False

        logger.info(
            "RAVEN wake-word listener berhenti."
        )


# =========================================================
# FASTAPI
# =========================================================

app = FastAPI(
    title="RAVEN Wake Word Service",
    description="Local microphone and wake-word detection service.",
    version="0.2.0"
)


@app.on_event("startup")
async def startup_event():
    load_model()

    logger.info(
        "RAVEN Wake Word Service ONLINE."
    )


@app.on_event("shutdown")
async def shutdown_event():
    stop_listener()

    logger.info(
        "RAVEN Wake Word Service shutdown."
    )


# =========================================================
# LISTENER CONTROL
# =========================================================

def start_listener():
    global listener_thread

    with state_lock:

        if state["listener"] == "running":
            return False

        if (
            listener_thread is not None
            and listener_thread.is_alive()
        ):
            return False

        listener_stop.clear()

        while not audio_queue.empty():
            try:
                audio_queue.get_nowait()
            except queue.Empty:
                break

        listener_thread = threading.Thread(
            target=detection_loop,
            daemon=True,
            name="RAVEN-WakeWord"
        )

        listener_thread.start()

    return True


def stop_listener():
    listener_stop.set()

    global listener_thread

    if listener_thread is not None:
        if listener_thread.is_alive():
            listener_thread.join(timeout=3)

    with state_lock:
        state["listener"] = "stopped"
        state["armed"] = False


# =========================================================
# API ENDPOINTS
# =========================================================

@app.get("/")
async def home():
    return {
        "service": "RAVEN Wake Word Service",
        "status": "online",
        "model": str(MODEL_PATH),
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "RAVEN Wake Word Service",
        "model_loaded": model is not None,
    }


@app.get("/status")
async def get_status():
    with state_lock:
        return dict(state)


@app.post("/listener/start")
async def start_listener_endpoint():

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="RAVEN model belum dimuat."
        )

    started = start_listener()

    return {
        "success": True,
        "message": (
            "Listener dimulai."
            if started
            else "Listener sudah berjalan."
        )
    }


@app.post("/listener/stop")
async def stop_listener_endpoint():

    stop_listener()

    return {
        "success": True,
        "message": "Listener dihentikan."
    }


@app.get("/events")
async def get_events():

    with state_lock:
        total = state["total_detections"]

    return {
        "total_detections": total,
        "events": list(events),
    }
