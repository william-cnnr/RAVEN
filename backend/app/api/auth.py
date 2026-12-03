from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from app.core.auth_dependencies import (
    get_bearer_token,
    get_current_owner,
)
from app.services.auth_service import (
    login_owner,
    revoke_session,
)

router = APIRouter(tags=["Authentication"])
logger = logging.getLogger("raven.auth.api")


class OwnerLoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    password: str = Field(
        min_length=1,
        max_length=1024,
    )

    session_hours: int = Field(
        default=12,
        ge=1,
        le=168,
    )


@router.post("/auth/login")
async def owner_login(request: OwnerLoginRequest):
    """
    Public login endpoint.
    Login attempts are controlled by the persistent rate limiter.
    """

    try:
        session = login_owner(
            password=request.password,
            session_hours=request.session_hours,
        )

        if not session:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid credentials or login temporarily unavailable.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        return {
            "status": "success",
            "access_token": session["access_token"],
            "token_type": session["token_type"],
            "session_id": session["session_id"],
            "owner_id": session["owner_id"],
            "role": session["role"],
            "expires_at": session["expires_at"],
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Owner login failed due to an internal error.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to process login.",
        ) from error


@router.get("/auth/me")
async def owner_identity(
    owner: dict = Depends(get_current_owner),
):
    """
    Return the identity associated with the active Owner session.
    """

    return {
        "status": "authenticated",
        "owner_id": owner["owner_id"],
        "role": owner["role"],
        "session_id": owner["session_id"],
    }


@router.post("/auth/logout")
async def owner_logout(
    token: str = Depends(get_bearer_token),
    owner: dict = Depends(get_current_owner),
):
    """
    Revoke the current Owner session.
    """

    try:
        revoked = revoke_session(token)

        if not revoked:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Session is no longer valid.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        return {
            "status": "success",
            "message": "Owner session revoked.",
            "session_id": owner["session_id"],
        }

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Owner logout failed.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to terminate session.",
        ) from error
