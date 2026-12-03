
import logging
import os

import httpx

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.core.auth_dependencies import get_current_owner


# ============================================================
# CONFIGURATION
# ============================================================

logger = logging.getLogger("raven.voice")

router = APIRouter()

VOICE_API_URL = os.getenv(
    "RAVEN_VOICE_API_URL",
    "http://127.0.0.1:8001",
).rstrip("/")


# ============================================================
# INTERNAL TOKEN
# ============================================================

def get_voice_internal_token() -> str:
    token = os.getenv(
        "RAVEN_VOICE_INTERNAL_TOKEN",
        "",
    ).strip()

    if not token:
        raise HTTPException(
            status_code=503,
            detail="RAVEN Voice internal authentication is not configured.",
        )

    return token


# ============================================================
# REQUEST MODEL
# ============================================================

class VoiceRequest(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=2000,
    )


# ============================================================
# VOICE HEALTH
# PUBLIC ENDPOINT
# ============================================================

@router.get("/health")
async def voice_health():
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                f"{VOICE_API_URL}/health"
            )

            response.raise_for_status()

            return {
                "status": "online",
                "voice_engine": "Chatterbox",
                "profile": "RAVEN Voice Profile V1",
                "voice_service": response.json(),
            }

    except Exception as error:
        logger.exception(
            "RAVEN Voice service is unavailable."
        )

        raise HTTPException(
            status_code=503,
            detail="RAVEN Voice service is unavailable.",
        ) from error


# ============================================================
# GENERATE VOICE
# OWNER AUTHENTICATION REQUIRED
# ============================================================

@router.post(
    "/generate",
    dependencies=[
        Depends(get_current_owner)
    ],
)
async def generate_voice(
    request: VoiceRequest,
):
    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty.",
        )

    internal_token = get_voice_internal_token()

    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(
                f"{VOICE_API_URL}/generate",
                json={
                    "text": text,
                },
                headers={
                    "X-RAVEN-Voice-Token": internal_token,
                },
            )

            response.raise_for_status()

        if not response.content:
            raise RuntimeError(
                "Voice service returned empty audio."
            )

        return Response(
            content=response.content,
            media_type="audio/wav",
            headers={
                "Content-Disposition": (
                    'inline; filename="raven_voice.wav"'
                ),
            },
        )

    except httpx.TimeoutException as error:
        logger.error(
            "RAVEN Voice generation timed out."
        )

        raise HTTPException(
            status_code=504,
            detail="RAVEN Voice generation timed out.",
        ) from error

    except httpx.HTTPStatusError as error:
        logger.error(
            "Voice service returned HTTP status %s.",
            error.response.status_code,
        )

        raise HTTPException(
            status_code=502,
            detail="RAVEN Voice generation failed.",
        ) from error

    except Exception as error:
        logger.exception(
            "Failed to communicate with RAVEN Voice service."
        )

        raise HTTPException(
            status_code=503,
            detail="Unable to connect to RAVEN Voice service.",
        ) from error
