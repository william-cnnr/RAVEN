import json
import logging
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "voice_profile_v1.json"

with open(CONFIG_PATH, "r", encoding="utf-8-sig") as f:
    config = json.load(f)

OUTPUT_DIR = Path(config["output_directory"])
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PROFILE_NAME = config.get("profile_name", "RAVEN Voice Profile V1")
LANGUAGE = config.get("lang_code", "a")
VOICE = config.get("voice", "am_michael")
SPEED = float(config.get("speed", 0.90))
SAMPLE_RATE = int(config.get("sample_rate", 24000))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("raven.voice.engine")

logger.info("Loading Kokoro...")
logger.info("Profile: %s", PROFILE_NAME)
logger.info("Device: %s", DEVICE)
logger.info("Voice: %s", VOICE)

pipeline = KPipeline(lang_code=LANGUAGE, device=DEVICE)

logger.info("Kokoro successfully loaded.")


def generate_voice(text, filename=None):
    text = text.strip()

    if not text:
        raise ValueError("Text cannot be empty.")

    if filename is None:
        filename = config.get("default_output", "raven_voice.wav")

    output_path = OUTPUT_DIR / filename

    logger.info("Generating speech: %s", text[:100])

    audio_parts = []

    with torch.inference_mode():
        generator = pipeline(
            text,
            voice=VOICE,
            speed=SPEED,
        )

        for result in generator:
            if result.audio is not None:
                audio = result.audio.detach().float().cpu().numpy()
                audio_parts.append(audio)

    if not audio_parts:
        raise RuntimeError("Kokoro did not generate audio.")

    audio = np.concatenate(audio_parts)

    sf.write(
        str(output_path),
        audio,
        SAMPLE_RATE,
        subtype="PCM_16",
    )

    logger.info(
        "Audio generated: %s (%.2f seconds)",
        output_path,
        len(audio) / SAMPLE_RATE,
    )

    return output_path
