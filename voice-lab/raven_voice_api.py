import os
import hmac
import logging

from pathlib import Path
from uuid import uuid4
from threading import Lock

from fastapi import (
    FastAPI,
    HTTPException,
    Header,
    Depends,
)

from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from raven_voice import generate_voice


# ============================================================
# CONFIGURATION
# ============================================================

app = FastAPI(
    title="RAVEN Voice API",
    version="2.0.0",
)

logger = logging.getLogger("raven.voice.api")

generation_lock = Lock()


# ============================================================
# INTERNAL AUTHENTICATION
# ============================================================

def get_internal_token() -> str:
    token = os.getenv(
        "RAVEN_VOICE_INTERNAL_TOKEN",
        "",
    ).strip()

    if not token:
        raise HTTPException(
            status_code=503,
            detail="Voice internal authentication is not configured.",
        )

    return token


def verify_internal_token(
    x_raven_voice_token: str | None = Header(
        default=None,
        alias="X-RAVEN-Voice-Token",
    ),
) -> None:

    expected_token = get_internal_token()

    if not x_raven_voice_token:
        raise HTTPException(
            status_code=401,
            detail="Voice service authentication required.",
        )

    if not hmac.compare_digest(
        x_raven_voice_token,
        expected_token,
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid voice service authentication.",
        )


# ============================================================
# REQUEST MODEL
# ============================================================

class VoiceRequest(BaseModel):

    text: str = Field(
        min_length=1,
        max_length=2000,
    )


# ============================================================
# HEALTH CHECK
# PUBLIC ENDPOINT
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "online",
        "service": "RAVEN Voice API",
        "profile": "RAVEN Voice Profile V1",
    }


# ============================================================
# VOICE GENERATION
# INTERNAL TOKEN REQUIRED
# ============================================================

@app.post("/generate")
def generate(
    request: VoiceRequest,
    _: None = Depends(verify_internal_token),
):

    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty.",
        )

    filename = f"raven_api_{uuid4().hex}.wav"

    try:

        # Chatterbox uses one shared CUDA model.
        with generation_lock:

            output_path = generate_voice(
                text,
                filename,
            )

        output_path = Path(output_path)

        if not output_path.is_file():
            raise RuntimeError(
                "Audio file was not generated."
            )

        return FileResponse(
            path=output_path,
            media_type="audio/wav",
            filename=filename,
        )

    except HTTPException:
        raise

    except Exception:

        logger.exception(
            "RAVEN Chatterbox audio generation failed."
        )

        raise HTTPException(
            status_code=500,
            detail="RAVEN audio generation failed.",
        )