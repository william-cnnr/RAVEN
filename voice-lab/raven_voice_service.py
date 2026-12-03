
from __future__ import annotations

import io
import logging
import queue
import threading
import time
import wave
import urllib.request
import urllib.error
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
import sherpa_onnx

from fastapi import FastAPI, HTTPException


# ============================================================
# CONFIGURATION
# ============================================================

VOICE_LAB = Path(__file__).resolve().parent
MODEL_ROOT = VOICE_LAB / "models-sherpa"

KWS_MODEL = (
    MODEL_ROOT
    / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
)

STT_MODEL = (
    MODEL_ROOT
    / "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
)

KEYWORD_FILE = KWS_MODEL / "keywords_raven.txt"

KWS_ENCODER = KWS_MODEL / (
    "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
)
KWS_DECODER = KWS_MODEL / (
    "decoder-epoch-12-avg-2-chunk-16-left-64.onnx"
)
KWS_JOINER = KWS_MODEL / (
    "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
)

STT_ENCODER = STT_MODEL / "encoder-epoch-99-avg-1.int8.onnx"
STT_DECODER = STT_MODEL / "decoder-epoch-99-avg-1.onnx"
STT_JOINER = STT_MODEL / "joiner-epoch-99-avg-1.onnx"

DEVICE = 1
SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SIZE = 1600

# Waktu minimal untuk memberikan perintah setelah wake word.
COMMAND_TIMEOUT = 15.0

SPEECH_THRESHOLD = 0.0045
SPEECH_CONFIRM_BLOCKS = 2
ENDPOINT_SILENCE = 1.2
PRE_ROLL_BLOCKS = 10

MAX_TRANSCRIPT_HISTORY = 100
AUDIO_QUEUE_SIZE = 30
QUEUE_WARNING_INTERVAL = 5.0

# KOKORO VOICE API
VOICE_API_URL = "http://127.0.0.1:8001/generate"
WAKE_RESPONSE_TEXT = "Yes, Sir."
VOICE_API_TIMEOUT = 30


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("RAVEN-VOICE")


# ============================================================
# GLOBAL STATE
# ============================================================

state: dict[str, Any] = {
    "service": "RAVEN Voice Service",
    "status": "starting",
    "phase": "standby",
    "listening": False,
    "wake_word": "RAVEN",
    "last_transcript": "",
    "last_error": None,
    "microphone": None,
}

kws = None
recognizer = None

audio_queue: queue.Queue = queue.Queue(
    maxsize=AUDIO_QUEUE_SIZE
)

listener_thread: threading.Thread | None = None

listener_stop = threading.Event()

assistant_done = threading.Event()
assistant_done.set()

transcript_history = deque(
    maxlen=MAX_TRANSCRIPT_HISTORY
)

state_lock = threading.Lock()
listener_control_lock = threading.Lock()

last_queue_warning = 0.0
queue_warning_lock = threading.Lock()


# ============================================================
# KOKORO WAKE WORD RESPONSE
# ============================================================

def speak_wake_response():
    """
    Meminta Kokoro menghasilkan suara 'Yes, Sir.'
    kemudian memutarnya melalui speaker laptop.

    Menggunakan urllib dan wave agar tidak membutuhkan
    library HTTP atau audio tambahan.
    """

    logger.info("RAVEN menyiapkan respons wake word.")

    payload = (
        '{"text": "' + WAKE_RESPONSE_TEXT + '"}'
    ).encode("utf-8")

    request = urllib.request.Request(
        VOICE_API_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=VOICE_API_TIMEOUT,
        ) as response:
            wav_data = response.read()

        with wave.open(
            io.BytesIO(wav_data),
            "rb",
        ) as wav_file:

            channels = wav_file.getnchannels()
            sample_rate = wav_file.getframerate()
            sample_width = wav_file.getsampwidth()
            frame_count = wav_file.getnframes()
            audio_bytes = wav_file.readframes(frame_count)

        if sample_width == 2:
            audio = np.frombuffer(
                audio_bytes,
                dtype=np.int16,
            ).astype(np.float32) / 32768.0

        elif sample_width == 4:
            audio = np.frombuffer(
                audio_bytes,
                dtype=np.int32,
            ).astype(np.float32) / 2147483648.0

        else:
            raise RuntimeError(
                f"Format WAV tidak didukung: {sample_width * 8}-bit"
            )

        if channels > 1:
            audio = audio.reshape(-1, channels)

        logger.info(
            "RAVEN mengucapkan: %s",
            WAKE_RESPONSE_TEXT,
        )

        sd.play(
            audio,
            samplerate=sample_rate,
            device=None,
            blocking=True,
        )

        logger.info("Respons wake word selesai.")

    except urllib.error.URLError as exc:
        logger.error(
            "Kokoro Voice API tidak dapat diakses: %s",
            exc,
        )

    except Exception as exc:
        logger.exception(
            "Gagal memainkan respons wake word: %s",
            exc,
        )

    finally:
        try:
            sd.stop()
        except Exception:
            pass


# ============================================================
# KEYWORD FILE
# ============================================================

def prepare_keyword_file():
    if not KWS_MODEL.is_dir():
        raise FileNotFoundError(
            f"KWS model folder tidak ditemukan: {KWS_MODEL}"
        )

    if not KEYWORD_FILE.exists():
        KEYWORD_FILE.write_text(
            "▁RA VE N\n",
            encoding="utf-8",
        )

    if not KEYWORD_FILE.is_file():
        raise FileNotFoundError(
            f"Keyword file tidak valid: {KEYWORD_FILE}"
        )


# ============================================================
# VALIDATE MODEL FILES
# ============================================================

def validate_model_files():
    required_files = [
        KWS_ENCODER,
        KWS_DECODER,
        KWS_JOINER,
        KEYWORD_FILE,
        KWS_MODEL / "tokens.txt",
        STT_ENCODER,
        STT_DECODER,
        STT_JOINER,
        STT_MODEL / "tokens.txt",
    ]

    missing = [
        str(path)
        for path in required_files
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "File model berikut tidak ditemukan:\n"
            + "\n".join(missing)
        )


# ============================================================
# LOAD SHERPA ONNX MODELS
# ============================================================

def load_models():
    global kws, recognizer

    logger.info("Memeriksa folder model Sherpa ONNX...")

    prepare_keyword_file()
    validate_model_files()

    logger.info("Memuat Keyword Spotter...")

    kws = sherpa_onnx.KeywordSpotter(
        tokens=str(KWS_MODEL / "tokens.txt"),
        encoder=str(KWS_ENCODER),
        decoder=str(KWS_DECODER),
        joiner=str(KWS_JOINER),
        keywords_file=str(KEYWORD_FILE),
        num_threads=2,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
        max_active_paths=4,
        keywords_score=1.5,
        keywords_threshold=0.25,
        num_trailing_blanks=1,
        provider="cpu",
        device=0,
    )

    logger.info("Keyword Spotter berhasil dimuat.")

    logger.info("Memuat Speech Recognizer...")

    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(STT_MODEL / "tokens.txt"),
        encoder=str(STT_ENCODER),
        decoder=str(STT_DECODER),
        joiner=str(STT_JOINER),
        num_threads=2,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
        decoding_method="greedy_search",
        provider="cpu",
        enable_endpoint_detection=True,
        rule1_min_trailing_silence=ENDPOINT_SILENCE,
        rule2_min_trailing_silence=0.5,
        rule3_min_utterance_length=20.0,
    )

    logger.info("Speech Recognizer berhasil dimuat.")

    with state_lock:
        state["status"] = "online"
        state["phase"] = "standby"
        state["last_error"] = None

    logger.info("RAVEN VOICE SERVICE ONLINE.")


# ============================================================
# AUDIO QUEUE
# ============================================================

def clear_audio_queue():
    cleared = 0

    while True:
        try:
            audio_queue.get_nowait()
            cleared += 1

        except queue.Empty:
            break

    return cleared


def get_audio_block(timeout=0.5):
    try:
        return audio_queue.get(timeout=timeout)

    except queue.Empty:
        return None


def calculate_rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0

    samples = samples.astype(np.float32)

    return float(
        np.sqrt(np.mean(np.square(samples)))
    )


def log_queue_warning():
    global last_queue_warning

    now = time.monotonic()

    with queue_warning_lock:
        if now - last_queue_warning < QUEUE_WARNING_INTERVAL:
            return

        last_queue_warning = now

    logger.warning(
        "Audio queue penuh. Blok audio dibuang."
    )


# ============================================================
# MICROPHONE CALLBACK
# ============================================================

def microphone_callback(
    indata,
    frames,
    time_info,
    status,
):
    if status:
        logger.warning("Microphone: %s", status)

    if listener_stop.is_set():
        return

    if not assistant_done.is_set():
        return

    samples = indata[:, 0].copy()

    if listener_stop.is_set() or not assistant_done.is_set():
        return

    try:
        audio_queue.put_nowait(samples)

    except queue.Full:
        log_queue_warning()


# ============================================================
# STATE MANAGEMENT
# ============================================================

def set_phase(phase: str):
    with state_lock:
        state["phase"] = phase

        state["listening"] = phase in (
            "standby",
            "waiting_for_command",
            "listening",
        )


def publish_transcript(text: str):
    text = text.strip()

    if not text:
        return

    item = {
        "text": text,
        "timestamp": time.time(),
        "source": "sherpa_onnx",
    }

    transcript_history.append(item)

    with state_lock:
        state["last_transcript"] = text

    logger.info("PERINTAH TERDETEKSI: %s", text)


# ============================================================
# WAKE WORD DETECTION
# ============================================================

def detect_wake_word(stream, samples: np.ndarray) -> bool:
    stream.accept_waveform(
        SAMPLE_RATE,
        samples,
    )

    while kws.is_ready(stream):
        kws.decode_stream(stream)

    result = kws.get_result(stream)

    if result:
        logger.info(
            "WAKE WORD TERDETEKSI: %s",
            result,
        )

        kws.reset_stream(stream)

        return True

    return False


# ============================================================
# SPEECH RECOGNITION
# ============================================================

def recognize_command() -> str:
    stream = recognizer.create_stream()

    pre_roll = deque(maxlen=PRE_ROLL_BLOCKS)

    started = False
    speech_blocks = 0

    start_time = time.monotonic()

    set_phase("waiting_for_command")

    logger.info(
        "Menunggu perintah suara selama maksimal %.0f detik...",
        COMMAND_TIMEOUT,
    )

    while not listener_stop.is_set():

        if not assistant_done.is_set():
            set_phase("paused")
            return ""

        if time.monotonic() - start_time >= COMMAND_TIMEOUT:
            logger.info("Command timeout.")
            return ""

        samples = get_audio_block()

        if samples is None:
            continue

        if not assistant_done.is_set():
            clear_audio_queue()
            set_phase("paused")
            return ""

        rms = calculate_rms(samples)

        if not started:
            pre_roll.append(samples)

            if rms >= SPEECH_THRESHOLD:
                speech_blocks += 1
            else:
                speech_blocks = 0

            if speech_blocks >= SPEECH_CONFIRM_BLOCKS:

                started = True

                set_phase("listening")

                logger.info("Merekam perintah...")

                for old_samples in pre_roll:
                    stream.accept_waveform(
                        SAMPLE_RATE,
                        old_samples,
                    )

                pre_roll.clear()

        else:
            stream.accept_waveform(
                SAMPLE_RATE,
                samples,
            )

        if not started:
            continue

        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)

        if recognizer.is_endpoint(stream):

            text = recognizer.get_result(stream).strip()

            if text:
                return text

            logger.info(
                "Ucapan kosong, kembali menunggu."
            )

            recognizer.reset(stream)

            started = False
            speech_blocks = 0
            pre_roll.clear()

            start_time = time.monotonic()

            set_phase("waiting_for_command")

    return ""


# ============================================================
# LISTENER LOOP
# ============================================================

def listener_loop():
    logger.info("RAVEN LISTENER DIMULAI.")

    kws_stream = kws.create_stream()

    set_phase("standby")

    while not listener_stop.is_set():

        try:

            if not assistant_done.is_set():
                set_phase("paused")
                clear_audio_queue()
                time.sleep(0.1)
                continue

            set_phase("standby")

            samples = get_audio_block()

            if samples is None:
                continue

            if not assistant_done.is_set():
                clear_audio_queue()
                set_phase("paused")
                continue

            # ------------------------------------------------
            # DETECT RAVEN
            # ------------------------------------------------

            if detect_wake_word(kws_stream, samples):

                # Jeda mikrofon sebelum RAVEN berbicara.
                assistant_done.clear()

                clear_audio_queue()

                set_phase("speaking")

                logger.info(
                    "RAVEN dipanggil. Menyiapkan respons."
                )

                # ------------------------------------------------
                # SPEAK: YES SIR
                # ------------------------------------------------

                speak_wake_response()

                if listener_stop.is_set():
                    break

                # Buang audio selama RAVEN berbicara.
                clear_audio_queue()

                # Aktifkan mikrofon kembali.
                assistant_done.set()

                logger.info(
                    "RAVEN siap menerima perintah."
                )

                # ------------------------------------------------
                # RECOGNIZE COMMAND
                # ------------------------------------------------

                command = recognize_command()

                if not command:

                    logger.info(
                        "Tidak ada perintah dikenali."
                    )

                    clear_audio_queue()

                    set_phase("standby")

                    continue

                # ------------------------------------------------
                # PAUSE BEFORE PUBLISHING
                # ------------------------------------------------

                assistant_done.clear()

                clear_audio_queue()

                publish_transcript(command)

                set_phase("processing")

                logger.info(
                    "Menunggu AI Backend menyelesaikan perintah."
                )

        except Exception as exc:

            error = f"{type(exc).__name__}: {exc}"

            with state_lock:
                state["last_error"] = error

            logger.exception(
                "Kesalahan listener."
            )

            assistant_done.set()

            clear_audio_queue()

            time.sleep(1)


# ============================================================
# MICROPHONE CONTROL
# ============================================================

def run_microphone():

    logger.info(
        "Membuka microphone device %s...",
        DEVICE,
    )

    try:

        device_info = sd.query_devices(DEVICE)

        with state_lock:
            state["microphone"] = device_info["name"]

        logger.info(
            "Microphone: %s",
            device_info["name"],
        )

        with sd.InputStream(
            device=DEVICE,
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            blocksize=BLOCK_SIZE,
            callback=microphone_callback,
        ):

            listener_loop()

    except Exception as exc:

        error = f"{type(exc).__name__}: {exc}"

        with state_lock:
            state["status"] = "error"
            state["last_error"] = error

        logger.exception(
            "Gagal menjalankan microphone."
        )


def start_listener():

    global listener_thread

    if state["status"] != "online":
        raise RuntimeError(
            "Sherpa ONNX belum berhasil dimuat."
        )

    with listener_control_lock:

        if (
            listener_thread is not None
            and listener_thread.is_alive()
        ):
            return

        listener_stop.clear()
        assistant_done.set()

        clear_audio_queue()

        listener_thread = threading.Thread(
            target=run_microphone,
            name="RAVEN-Microphone",
            daemon=True,
        )

        listener_thread.start()

    logger.info("RAVEN LISTENER STARTED.")


def stop_listener():

    listener_stop.set()

    assistant_done.clear()

    clear_audio_queue()

    thread = listener_thread

    if thread is not None and thread.is_alive():
        thread.join(timeout=3)

    set_phase("stopped")

    logger.info("RAVEN LISTENER STOPPED.")


# ============================================================
# FASTAPI LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting RAVEN Voice Service...")

    try:
        load_models()

    except Exception as exc:

        error = f"{type(exc).__name__}: {exc}"

        with state_lock:
            state["status"] = "error"
            state["last_error"] = error

        logger.exception(
            "Gagal memuat model Sherpa ONNX."
        )

        raise

    yield

    stop_listener()

    logger.info("RAVEN Voice Service shutdown.")


app = FastAPI(
    title="RAVEN Voice Service",
    version="1.3.0",
    lifespan=lifespan,
)


# ============================================================
# API ENDPOINTS
# ============================================================

@app.get("/")
def root():

    return {
        "service": "RAVEN Voice Service",
        "status": state["status"],
        "wake_word": "RAVEN",
        "version": "1.3.0",
    }


@app.get("/health")
def health():

    with state_lock:
        return {
            "status": state["status"],
            "phase": state["phase"],
            "wake_word": "RAVEN",
            "microphone": state["microphone"],
            "listening": state["listening"],
        }


@app.get("/status")
def get_status():

    with state_lock:
        result = dict(state)

    result["audio_queue_size"] = audio_queue.qsize()
    result["assistant_ready"] = assistant_done.is_set()

    return result


@app.post("/listener/start")
def listener_start():

    try:

        start_listener()

        return {
            "success": True,
            "message": "RAVEN listener dimulai.",
            "phase": state["phase"],
        }

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


@app.post("/listener/stop")
def listener_stop_api():

    stop_listener()

    return {
        "success": True,
        "message": "RAVEN listener dihentikan.",
        "phase": state["phase"],
    }


@app.get("/transcripts/next")
def get_next_transcript():

    if not transcript_history:
        return {
            "available": False,
            "text": None,
        }

    item = transcript_history.popleft()

    return {
        "available": True,
        **item,
    }


@app.get("/transcripts/history")
def get_transcript_history():

    return {
        "count": len(transcript_history),
        "items": list(transcript_history),
    }


@app.post("/assistant/pause")
def assistant_pause():

    assistant_done.clear()

    clear_audio_queue()

    set_phase("paused")

    logger.info("Microphone paused by assistant.")

    return {
        "success": True,
        "phase": state["phase"],
    }


@app.post("/assistant/speaking")
def assistant_speaking():

    assistant_done.clear()

    clear_audio_queue()

    set_phase("speaking")

    logger.info("RAVEN sedang berbicara.")

    return {
        "success": True,
        "phase": state["phase"],
    }


@app.post("/assistant/complete")
def assistant_complete():

    clear_audio_queue()

    assistant_done.set()

    set_phase("standby")

    logger.info(
        "RAVEN kembali standby. Menunggu wake word."
    )

    return {
        "success": True,
        "message": (
            "RAVEN kembali standby. "
            "Menunggu wake word RAVEN."
        ),
        "phase": state["phase"],
    }


@app.get("/events")
def get_events():

    with state_lock:
        return {
            "service": state["service"],
            "status": state["status"],
            "phase": state["phase"],
            "wake_word": state["wake_word"],
            "last_transcript": state["last_transcript"],
            "last_error": state["last_error"],
        }


# ============================================================
# DIRECT EXECUTION
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "raven_voice_service:app",
        host="127.0.0.1",
        port=8002,
        reload=False,
    )
