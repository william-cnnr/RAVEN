from __future__ import annotations

from fastapi import Depends, Header, HTTPException, status

from app.services.auth_service import validate_session


def get_bearer_token(
    authorization: str | None = Header(
        default=None,
        alias="Authorization",
    ),
) -> str:

    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    scheme, separator, token = authorization.partition(" ")

    if (
        not separator
        or scheme.lower() != "bearer"
        or not token
        or token.strip() != token
        or any(character.isspace() for character in token)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return token


def get_current_owner(
    token: str = Depends(get_bearer_token),
) -> dict:

    owner = validate_session(token)

    if not owner:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return owner