
import os
import sys
import torch
import soundfile as sf
import numpy as np

from kokoro import KPipeline


# ============================================================
# RAVEN - JARVIS NATURAL VOICE TEST
# ============================================================

VOICE = "am_michael"
LANGUAGE = "a"
SAMPLE_RATE = 24000

OUTPUT_DIR = r"D:\RAVEN\voice-lab\test-output"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# VOICE PROFILES
# ============================================================

PROFILES = {
    "jarvis_natural": {
        "speed": 0.94,
        "short_pause": 0.16,
        "medium_pause": 0.28,
        "long_pause": 0.40,
    },

    "jarvis_warm": {
        "speed": 0.96,
        "short_pause": 0.14,
        "medium_pause": 0.24,
        "long_pause": 0.36,
    },

    "jarvis_authoritative": {
        "speed": 0.92,
        "short_pause": 0.18,
        "medium_pause": 0.30,
        "long_pause": 0.45,
    },
}


# ============================================================
# GREETING SCRIPT
# ============================================================

GREETING_SENTENCES = [
    {
        "text": "Good morning, Sir.",
        "pause": "medium",
    },
    {
        "text": "RAVEN system is now online.",
        "pause": "short",
    },
    {
        "text": "All primary services are operational and ready.",
        "pause": "medium",
    },
    {
        "text": "I am standing by for your commands.",
        "pause": "long",
    },
]


# ============================================================
# CONVERSATION TEST
# ============================================================

CONVERSATION_TEST = [
    {
        "text": "Certainly, Sir. I can help you with that.",
        "pause": "medium",
    },
    {
        "text": "Let me check that for you.",
        "pause": "short",
    },
    {
        "text": "Everything appears to be working as expected.",
        "pause": "medium",
    },
    {
        "text": "Is there anything else you would like me to do?",
        "pause": "long",
    },
]


# ============================================================
# DEVICE
# ============================================================

def get_device():
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        print(f"[GPU] {device_name}")
        return "cuda"

    print("[INFO] CUDA unavailable. Using CPU.")
    return "cpu"


# ============================================================
# AUDIO GENERATION
# ============================================================

def generate_sentence(pipeline, text, speed):
    print(f"[TTS] {text}")

    chunks = []

    generator = pipeline(
        text,
        voice=VOICE,
        speed=speed,
    )

    for result in generator:
        audio = result.audio

        if audio is None:
            continue

        if isinstance(audio, torch.Tensor):
            audio = audio.detach().float().cpu().numpy()

        audio = np.asarray(audio, dtype=np.float32).reshape(-1)

        if audio.size > 0:
            chunks.append(audio)

    if not chunks:
        raise RuntimeError(
            f"Audio generation failed: {text}"
        )

    return np.concatenate(chunks)


# ============================================================
# SILENCE
# ============================================================

def create_silence(seconds):
    sample_count = int(SAMPLE_RATE * seconds)

    return np.zeros(
        sample_count,
        dtype=np.float32,
    )


# ============================================================
# BUILD AUDIO
# ============================================================

def build_audio(pipeline, profile_name, sentences):
    profile = PROFILES[profile_name]

    speed = profile["speed"]

    print("\n========================================")
    print(f"PROFILE: {profile_name.upper()}")
    print(f"VOICE: {VOICE}")
    print(f"SPEED: {speed}")
    print("========================================")

    audio_parts = []

    for index, sentence in enumerate(sentences):
        text = sentence["text"]
        pause_type = sentence["pause"]

        # Generate spoken sentence
        spoken_audio = generate_sentence(
            pipeline,
            text,
            speed,
        )

        audio_parts.append(spoken_audio)

        # Add silence between sentences
        if index < len(sentences) - 1:
            pause_duration = profile[
                f"{pause_type}_pause"
            ]

            audio_parts.append(
                create_silence(pause_duration)
            )

    final_audio = np.concatenate(audio_parts)

    return final_audio


# ============================================================
# SAVE WAV
# ============================================================

def save_audio(audio, filename):
    output_path = os.path.join(
        OUTPUT_DIR,
        filename,
    )

    sf.write(
        output_path,
        audio,
        SAMPLE_RATE,
        subtype="PCM_16",
    )

    duration = len(audio) / SAMPLE_RATE

    print("\n[SAVED]")
    print(output_path)
    print(f"Duration: {duration:.2f} seconds")


# ============================================================
# MAIN
# ============================================================

def main():
    print("========================================")
    print("       RAVEN JARVIS NATURAL VOICE")
    print("========================================")

    device = get_device()

    print("\n[INFO] Loading Kokoro model...")

    pipeline = KPipeline(
        lang_code=LANGUAGE,
        device=device,
    )

    print("[SUCCESS] Kokoro model loaded.")

    # Generate greeting comparison
    for profile_name in PROFILES:
        greeting_audio = build_audio(
            pipeline,
            profile_name,
            GREETING_SENTENCES,
        )

        save_audio(
            greeting_audio,
            f"{profile_name}_greeting.wav",
        )

    # Generate conversation comparison
    for profile_name in PROFILES:
        conversation_audio = build_audio(
            pipeline,
            profile_name,
            CONVERSATION_TEST,
        )

        save_audio(
            conversation_audio,
            f"{profile_name}_conversation.wav",
        )

    print("\n========================================")
    print("ALL TESTS COMPLETED")
    print("========================================")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        print("\n[STOP] Test cancelled.")

    except Exception as error:
        print("\n[ERROR]", error)
        raise
