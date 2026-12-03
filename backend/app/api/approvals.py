
from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from app.core.auth_dependencies import get_current_owner

from app.services.permission_service import (
    ACTION_POLICIES,
    approval_requires_admin,
    decide_approval,
    list_approvals,
    list_audit_events,
    policy_for,
    request_approval,
)


router = APIRouter(
    dependencies=[Depends(get_current_owner)]
)

logger = logging.getLogger("raven.security.api")


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str = Field(
        min_length=1,
        max_length=100,
    )

    payload: dict[str, Any] = Field(
        default_factory=dict,
    )

    summary: str = Field(
        min_length=1,
        max_length=500,
    )

    ttl_minutes: int = Field(
        default=10,
        ge=1,
        le=60,
    )


class ApprovalDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: str = Field(
        pattern="^(approved|denied)$"
    )


@router.get("/security/policies")
async def get_policies():
    return {
        "status": "success",
        "policies": ACTION_POLICIES,
        "note": (
            "Policies classify actions; "
            "execution is not enabled by this module."
        ),
    }


@router.post("/approvals/request")
async def create_approval(
    request: ApprovalRequest,
    current_owner: dict = Depends(get_current_owner),
):
    try:
        policy_for(request.action)

        result = request_approval(
            request.action,
            request.payload,
            request.summary,
            request.ttl_minutes,
            actor_id=current_owner["owner_id"],
            actor_role=current_owner["role"],
        )

        return {
            "status": "success",
            "approval": result,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception(
            "Unable to create approval request."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to create approval request.",
        ) from error


@router.get("/approvals")
async def approvals(
    status: str | None = Query(
        default=None,
        pattern="^(pending|approved|denied|expired|consumed)$",
    ),
    limit: int = Query(
        default=100,
        ge=1,
        le=500,
    ),
):
    try:
        return {
            "status": "success",
            "items": list_approvals(
                status=status,
                limit=limit,
            ),
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error


@router.post("/approvals/{approval_id}/decision")
async def approval_decision(
    approval_id: str,
    request: ApprovalDecision,
    current_owner: dict = Depends(get_current_owner),
):
    try:
        # Admin-required operations remain blocked until a
        # separate, verifiable Admin identity exists.
        if (
            request.decision == "approved"
            and approval_requires_admin(approval_id)
        ):
            raise HTTPException(
                status_code=403,
                detail=(
                    "This operation requires a separate "
                    "Admin identity and approval mechanism. "
                    "Admin approvals are currently disabled."
                ),
            )

        result = decide_approval(
            approval_id,
            request.decision,
            admin_confirmed=False,
            actor_id=current_owner["owner_id"],
            actor_role=current_owner["role"],
        )

        return {
            "status": "success",
            "approval": result,
        }

    except HTTPException:
        raise

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error),
        ) from error

    except TimeoutError as error:
        raise HTTPException(
            status_code=410,
            detail=str(error),
        ) from error

    except PermissionError as error:
        raise HTTPException(
            status_code=403,
            detail=str(error),
        ) from error

    except ValueError as error:
        raise HTTPException(
            status_code=409,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception(
            "Unable to decide approval."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to decide approval.",
        ) from error


@router.get("/security/audit")
async def audit_events(
    limit: int = Query(
        default=100,
        ge=1,
        le=500,
    ),
):
    try:
        return {
            "status": "success",
            "events": list_audit_events(
                limit=limit,
            ),
        }

    except Exception as error:
        logger.exception(
            "Unable to retrieve security audit events."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve security audit events.",
        ) from error
