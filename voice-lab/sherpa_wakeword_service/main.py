from pathlib import Path
from collections import deque
from contextlib import asynccontextmanager
from typing import Optional
import queue
import threading
import time
import logging

import numpy as np
import sounddevice as sd
import sherpa_onnx

from fastapi import FastAPI
from fastapi.responses import JSONResponse


# =========================================================
# CONFIGURATION
# =========================================================

BASE = Path(__file__).resolve().parent.parent

KWS_MODEL = (
    BASE
    / "models-sherpa"
    / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
)

STT_MODEL = (
    BASE
    / "models-sherpa"
    / "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
)

KEYWORD_FILE = KWS_MODEL / "keywords_raven.txt"

KWS_ENCODER = (
    KWS_MODEL
    / "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
)

KWS_DECODER = (
    KWS_MODEL
    / "decoder-epoch-12-avg-2-chunk-16-left-64.onnx"
)

KWS_JOINER = (
    KWS_MODEL
    / "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
)

STT_ENCODER = (
    STT_MODEL
    / "encoder-epoch-99-avg-1.int8.onnx"
)

STT_DECODER = (
    STT_MODEL
    / "decoder-epoch-99-avg-1.onnx"
)

STT_JOINER = (
    STT_MODEL
    / "joiner-epoch-99-avg-1.int8.onnx"
)

SERVICE_NAME = "RAVEN Voice Service"
SERVICE_VERSION = "3.0.0"

HOST = "127.0.0.1"
PORT = 8002

DEVICE = 1
SAMPLE_RATE = 16000
BLOCK_SIZE = 1600

COMMAND_TIMEOUT = 8.0

SPEECH_THRESHOLD = 0.0045
SPEECH_CONFIRM_BLOCKS = 2

ENDPOINT_SILENCE = 1.2

PRE_ROLL_BLOCKS = 10
MAX_EMPTY_RETRIES = 1

NUM_THREADS = 1
PROVIDER = "cpu"

KEYWORD_TEXT = "\u2581RA VE N"


# =========================================================
# LOGGING
# =========================================================

LOG_DIR = BASE / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "voice-service.log",
            encoding="utf-8",
        ),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger("RAVEN.VOICE")


# =========================================================
# SHARED STATE
# =========================================================

state = {
    "service": "starting",
    "listener": "stopped",
    "phase": "standby",
    "score": 0.0,
    "armed": False,
    "wake_word": "RAVEN",
    "last_detection": None,
    "total_detections": 0,
    "total_transcripts": 0,
    "last_transcript": None,
    "last_error": None,
    "microphone": None,
}

events = deque(maxlen=50)
transcripts = deque(maxlen=20)

audio_queue = queue.Queue(maxsize=50)

state_lock = threading.RLock()

listener_thread: Optional[threading.Thread] = None

stop_event = threading.Event()

# Set berarti assistant sedang tidak menggunakan mikrofon.
assistant_done = threading.Event()
assistant_done.set()

spotter = None
recognizer = None

transcript_counter = 0


# =========================================================
# MODEL LOADING
# =========================================================

def validate_model_files():

    required_files = [
        KWS_MODEL / "tokens.txt",
        KWS_ENCODER,
        KWS_DECODER,
        KWS_JOINER,

        KEYWORD_FILE,

        STT_MODEL / "tokens.txt",
        STT_ENCODER,
        STT_DECODER,
        STT_JOINER,
    ]

    missing = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Model files missing:\n"
            + "\n".join(missing)
        )


def load_models():

    global spotter, recognizer

    logger.info("Loading Sherpa ONNX models...")

    if not KEYWORD_FILE.exists():

        KEYWORD_FILE.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        KEYWORD_FILE.write_text(
            KEYWORD_TEXT + "\n",
            encoding="utf-8",
        )

    keyword_content = (
        KEYWORD_FILE
        .read_text(encoding="utf-8")
        .strip()
    )

    if keyword_content != KEYWORD_TEXT:
        raise ValueError(
            "keywords_raven.txt must contain exactly: "
            + KEYWORD_TEXT
        )

    validate_model_files()

    # ---------------------------------------------
    # WAKE WORD MODEL
    # ---------------------------------------------

    spotter = sherpa_onnx.KeywordSpotter(
        tokens=str(KWS_MODEL / "tokens.txt"),
        encoder=str(KWS_ENCODER),
        decoder=str(KWS_DECODER),
        joiner=str(KWS_JOINER),
        keywords_file=str(KEYWORD_FILE),
        num_threads=NUM_THREADS,
        provider=PROVIDER,
    )

    # ---------------------------------------------
    # ENGLISH STT MODEL
    # ---------------------------------------------

    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(STT_MODEL / "tokens.txt"),
        encoder=str(STT_ENCODER),
        decoder=str(STT_DECODER),
        joiner=str(STT_JOINER),

        num_threads=NUM_THREADS,
        sample_rate=SAMPLE_RATE,

        enable_endpoint_detection=True,

        rule1_min_trailing_silence=ENDPOINT_SILENCE,
        rule2_min_trailing_silence=ENDPOINT_SILENCE,
        rule3_min_utterance_length=20.0,

        decoding_method="greedy_search",
        provider=PROVIDER,
    )

    logger.info("Wake word model loaded.")
    logger.info("English STT model loaded.")
    logger.info("CPU inference enabled.")


# =========================================================
# AUDIO QUEUE
# =========================================================

def audio_callback(indata, frames, callback_time, status):

    if status:
        logger.warning("Audio status: %s", status)

    samples = indata[:, 0].copy()

    try:

        audio_queue.put_nowait(samples)

    except queue.Full:

        try:
            audio_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            audio_queue.put_nowait(samples)
        except queue.Full:
            pass


def clear_audio_queue():

    while True:

        try:
            audio_queue.get_nowait()

        except queue.Empty:
            break


# =========================================================
# STATE MANAGEMENT
# =========================================================

def set_phase(phase):

    with state_lock:

        state["phase"] = phase
        state["armed"] = phase == "standby"

    logger.info("RAVEN PHASE: %s", phase.upper())


def reset_to_standby():

    clear_audio_queue()

    set_phase("standby")

    logger.info("Waiting for wake word RAVEN...")


def set_error(error):

    message = f"{type(error).__name__}: {error}"

    with state_lock:
        state["last_error"] = message

    logger.exception("Voice service error: %s", message)


# =========================================================
# TRANSCRIPT MANAGEMENT
# =========================================================

def publish_transcript(text):

    global transcript_counter

    text = text.strip()

    if not text:
        return

    transcript_counter += 1

    item = {
        "id": transcript_counter,
        "transcript": text,
        "timestamp": time.time(),
        "status": "pending",
    }

    with state_lock:

        transcripts.append(item)

        state["total_transcripts"] += 1
        state["last_transcript"] = text

    logger.info("FINAL TRANSCRIPT: %s", text)


def get_next_transcript():

    with state_lock:

        if not transcripts:
            return None

        return transcripts.popleft()


# =========================================================
# WAKE WORD + STT WORKER
# =========================================================

def detection_loop():

    kws_stream = spotter.create_stream()

    stt_stream = None

    phase = "standby"

    command_deadline = 0.0

    speech_blocks = 0

    speech_buffer = deque(
        maxlen=PRE_ROLL_BLOCKS
    )

    empty_retries = 0

    try:

        # -----------------------------------------
        # OPEN MICROPHONE
        # -----------------------------------------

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
                state["phase"] = "standby"
                state["armed"] = True
                state["last_error"] = None

            logger.info("Microphone active.")
            logger.info("Waiting for RAVEN...")

            # -------------------------------------
            # MAIN LISTENER LOOP
            # -------------------------------------

            while not stop_event.is_set():

                # =================================
                # ASSISTANT PROCESSING / SPEAKING
                # =================================

                if not assistant_done.is_set():

                    if phase not in (
                        "processing",
                        "speaking",
                    ):

                        phase = "processing"
                        set_phase("processing")

                    if assistant_done.wait(timeout=0.15):

                        clear_audio_queue()

                        kws_stream = spotter.create_stream()

                        stt_stream = None

                        phase = "standby"

                        speech_blocks = 0
                        speech_buffer.clear()
                        empty_retries = 0

                        reset_to_standby()

                    continue

                # =================================
                # GET AUDIO BLOCK
                # =================================

                try:

                    samples = audio_queue.get(
                        timeout=0.15
                    )

                except queue.Empty:

                    if (
                        phase == "waiting_for_command"
                        and time.monotonic() >= command_deadline
                    ):

                        logger.info(
                            "Command timeout. Returning to standby."
                        )

                        kws_stream = spotter.create_stream()

                        stt_stream = None

                        phase = "standby"

                        speech_blocks = 0
                        speech_buffer.clear()
                        empty_retries = 0

                        reset_to_standby()

                    continue

                samples = np.asarray(
                    samples,
                    dtype=np.float32,
                )

                # =================================
                # STANDBY: WAKE WORD DETECTION
                # =================================

                if phase == "standby":

                    kws_stream.accept_waveform(
                        SAMPLE_RATE,
                        samples,
                    )

                    detected = False

                    while spotter.is_ready(kws_stream):

                        spotter.decode_stream(kws_stream)

                        result = spotter.get_result(
                            kws_stream
                        )

                        if result and result.strip():

                            detected = True
                            break

                    if detected:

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

                        logger.info(
                            "WAKE WORD DETECTED: RAVEN"
                        )

                        logger.info(
                            "Speak your command now."
                        )

                        stt_stream = recognizer.create_stream()

                        phase = "waiting_for_command"

                        command_deadline = (
                            time.monotonic()
                            + COMMAND_TIMEOUT
                        )

                        speech_blocks = 0
                        speech_buffer.clear()
                        empty_retries = 0

                        set_phase("waiting_for_command")

                        # Reset KWS so it cannot detect the same
                        # wake word again during this command.
                        kws_stream = spotter.create_stream()

                    continue

                # =================================
                # WAITING FOR COMMAND SPEECH
                # =================================

                if phase == "waiting_for_command":

                    if time.monotonic() >= command_deadline:

                        logger.info("Command timeout.")

                        kws_stream = spotter.create_stream()

                        stt_stream = None

                        phase = "standby"

                        speech_blocks = 0
                        speech_buffer.clear()
                        empty_retries = 0

                        reset_to_standby()

                        continue

                    speech_buffer.append(samples)

                    rms = float(
                        np.sqrt(
                            np.mean(
                                np.square(samples)
                            )
                        )
                    )

                    if rms >= SPEECH_THRESHOLD:

                        speech_blocks += 1

                    else:

                        speech_blocks = 0

                    if speech_blocks >= SPEECH_CONFIRM_BLOCKS:

                        phase = "listening"

                        set_phase("listening")

                        logger.info(
                            "Speech detected. Recognizing..."
                        )

                        # Feed pre-roll audio to retain
                        # the beginning of the sentence.
                        for buffered_samples in speech_buffer:

                            stt_stream.accept_waveform(
                                SAMPLE_RATE,
                                buffered_samples,
                            )

                        speech_buffer.clear()

                        while recognizer.is_ready(stt_stream):

                            recognizer.decode_stream(
                                stt_stream
                            )

                        current_text = (
                            recognizer
                            .get_result(stt_stream)
                            .strip()
                        )

                        if current_text:

                            logger.info(
                                "STT: %s",
                                current_text,
                            )

                    continue

                # =================================
                # LISTENING: STREAMING STT
                # =================================

                if phase == "listening" and stt_stream is not None:

                    stt_stream.accept_waveform(
                        SAMPLE_RATE,
                        samples,
                    )

                    while recognizer.is_ready(stt_stream):

                        recognizer.decode_stream(
                            stt_stream
                        )

                    current_text = (
                        recognizer
                        .get_result(stt_stream)
                        .strip()
                    )

                    if current_text:

                        logger.info(
                            "STT: %s",
                            current_text,
                        )

                    # ---------------------------------
                    # END OF SPEECH
                    # ---------------------------------

                    if recognizer.is_endpoint(stt_stream):

                        final_text = (
                            recognizer
                            .get_result(stt_stream)
                            .strip()
                        )

                        if final_text:

                            publish_transcript(final_text)

                            # Prevent another microphone
                            # command while AI is responding.
                            assistant_done.clear()

                            phase = "processing"

                            set_phase("processing")

                            stt_stream = None

                            speech_blocks = 0
                            speech_buffer.clear()

                        else:

                            empty_retries += 1

                            logger.warning(
                                "Empty transcription: %s/%s",
                                empty_retries,
                                MAX_EMPTY_RETRIES + 1,
                            )

                            stt_stream = None

                            speech_blocks = 0
                            speech_buffer.clear()

                            if empty_retries <= MAX_EMPTY_RETRIES:

                                stt_stream = recognizer.create_stream()

                                phase = "waiting_for_command"

                                command_deadline = (
                                    time.monotonic()
                                    + COMMAND_TIMEOUT
                                )

                                set_phase("waiting_for_command")

                                logger.info(
                                    "Please repeat your command."
                                )

                            else:

                                phase = "standby"

                                kws_stream = spotter.create_stream()

                                empty_retries = 0

                                reset_to_standby()

    except Exception as error:

        set_error(error)

    finally:

        with state_lock:

            state["listener"] = "stopped"
            state["phase"] = "standby"
            state["armed"] = False

        logger.info("Listener stopped.")


# =========================================================
# LISTENER CONTROL
# =========================================================

def start_listener():

    global listener_thread

    with state_lock:

        if (
            listener_thread
            and listener_thread.is_alive()
        ):

            return False

        stop_event.clear()

        assistant_done.set()

        clear_audio_queue()

        listener_thread = threading.Thread(
            target=detection_loop,
            daemon=True,
            name="RAVEN-Voice-Listener",
        )

        listener_thread.start()

    return True


def stop_listener():

    global listener_thread

    stop_event.set()

    assistant_done.set()

    clear_audio_queue()

    if (
        listener_thread
        and listener_thread.is_alive()
    ):

        listener_thread.join(timeout=5)

    with state_lock:

        state["listener"] = "stopped"
        state["phase"] = "standby"
        state["armed"] = False

    return True


# =========================================================
# FASTAPI LIFESPAN
# =========================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting %s...", SERVICE_NAME)

    try:

        load_models()

        with state_lock:
            state["service"] = "online"

        # Automatically activate the microphone listener.
        start_listener()

        logger.info("RAVEN Voice Service is ONLINE.")

    except Exception as error:

        set_error(error)

        with state_lock:
            state["service"] = "error"

    yield

    logger.info("Shutting down voice service...")

    stop_listener()

    with state_lock:
        state["service"] = "offline"

    logger.info("Voice service stopped.")


app = FastAPI(
    title=SERVICE_NAME,
    version=SERVICE_VERSION,
    lifespan=lifespan,
)


# =========================================================
# API: ROOT AND HEALTH
# =========================================================

@app.get("/")
def root():

    return {
        "service": SERVICE_NAME,
        "version": SERVICE_VERSION,
        "engine": "sherpa-onnx",
        "wake_word": "RAVEN",
        "stt_language": "English",
        "microphone_device": DEVICE,
        "sample_rate": SAMPLE_RATE,
        "port": PORT,
    }


@app.get("/health")
def health():

    with state_lock:

        return {
            "status": state["service"],
            "listener": state["listener"],
            "engine": "sherpa-onnx",
            "error": state["last_error"],
        }


@app.get("/status")
def get_status():

    with state_lock:

        return dict(state)


# =========================================================
# API: LISTENER CONTROL
# =========================================================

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


# =========================================================
# API: WAKE WORD EVENTS
# =========================================================

@app.get("/events")
def get_events():

    with state_lock:

        return list(events)


# =========================================================
# API: TRANSCRIPTS
# =========================================================

@app.get("/transcripts/next")
def get_next_transcript_api():

    item = get_next_transcript()

    if item is None:

        return {
            "available": False,
            "transcript": None,
        }

    return {
        "available": True,
        **item,
    }


# =========================================================
# API: ASSISTANT COORDINATION
# =========================================================

@app.post("/assistant/pause")
def assistant_pause():

    assistant_done.clear()

    with state_lock:

        state["phase"] = "processing"
        state["armed"] = False

    logger.info(
        "Listener paused for assistant response."
    )

    return {
        "success": True,
        "phase": "processing",
    }


@app.post("/assistant/speaking")
def assistant_speaking():

    with state_lock:

        if state["phase"] in (
            "processing",
            "speaking",
        ):

            state["phase"] = "speaking"
            state["armed"] = False

        current_phase = state["phase"]

    logger.info("Assistant speaking.")

    return {
        "success": True,
        "phase": current_phase,
    }


@app.post("/assistant/complete")
def assistant_complete():

    assistant_done.set()

    logger.info(
        "Assistant finished. Listener will resume."
    )

    return {
        "success": True,
        "message": "Assistant completed. Listener will resume.",
        "phase": "standby",
    }


# =========================================================
# API: RESET
# =========================================================

@app.post("/reset")
def reset_service():

    assistant_done.set()

    clear_audio_queue()

    with state_lock:

        state["score"] = 0.0
        state["last_error"] = None

    return {
        "success": True,
        "message": "Voice service state reset.",
    }