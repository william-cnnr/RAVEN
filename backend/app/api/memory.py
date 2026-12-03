
import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app.core.auth_dependencies import get_current_owner

from app.services.memory_service import (
    get_memories,
    get_memory_by_id,
    save_memory,
    update_memory,
    search_memories,
    delete_memory,
    create_backup,
    restore_backup,
    get_duplicate_memory_pairs,
    resolve_duplicate_pair,
)


# =========================================================
# ROUTER CONFIGURATION
# OWNER AUTHENTICATION REQUIRED FOR ALL MEMORY ENDPOINTS
# =========================================================

router = APIRouter(
    dependencies=[Depends(get_current_owner)]
)

logger = logging.getLogger("raven.memory")


# =========================================================
# REQUEST MODELS
# =========================================================

class MemoryRequest(BaseModel):
    content: str = Field(
        min_length=1,
        max_length=3000,
    )
    category: str = Field(
        default="general",
        max_length=50,
    )


class MemoryUpdateRequest(BaseModel):
    content: str = Field(
        min_length=1,
        max_length=3000,
    )
    category: str = Field(
        default="general",
        max_length=50,
    )


class DuplicateReviewRequest(BaseModel):
    memory_a_id: int = Field(gt=0)
    memory_b_id: int = Field(gt=0)
    action: str = Field(
        pattern="^(ignored|kept)$"
    )


# =========================================================
# LIST MEMORIES
# =========================================================

@router.get("/memory")
async def list_memories(
    limit: int = Query(
        default=100,
        ge=1,
        le=1000,
    ),
):
    try:
        memories = get_memories(limit)

        return {
            "status": "success",
            "total": len(memories),
            "memories": memories,
        }

    except Exception as error:
        logger.exception("Failed to retrieve memories.")

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve memories.",
        ) from error


# =========================================================
# SEARCH MEMORY
# Harus berada sebelum /memory/{memory_id}
# =========================================================

@router.get("/memory/search")
async def find_memories(
    q: str = Query(
        min_length=1,
        max_length=200,
    ),
    limit: int = Query(
        default=100,
        ge=1,
        le=100,
    ),
):
    try:
        results = search_memories(
            query=q,
            limit=limit,
        )

        return {
            "status": "success",
            "total": len(results),
            "results": results,
        }

    except Exception as error:
        logger.exception("Memory search failed.")

        raise HTTPException(
            status_code=500,
            detail="Unable to search memories.",
        ) from error


# =========================================================
# DETECT DUPLICATE MEMORIES
# =========================================================

@router.get("/memory/duplicates")
async def detect_duplicate_memories(
    min_similarity: float = Query(
        default=0.85,
        ge=0.0,
        le=1.0,
    ),
    limit: int = Query(
        default=100,
        ge=1,
        le=500,
    ),
):
    try:
        result = get_duplicate_memory_pairs(
            min_similarity=min_similarity,
            limit=limit,
        )

        return {
            "status": "success",
            "message": "Duplicate memory detection completed.",
            **result,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception(
            "Duplicate memory detection failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to detect duplicate memories.",
        ) from error


# =========================================================
# REVIEW DUPLICATE MEMORIES
# action:
#   ignored = Tandai pasangan sebagai sudah diperiksa
#   kept    = Pertahankan kedua memori
# =========================================================

@router.post("/memory/duplicates/review")
async def review_duplicate_memories(
    request: DuplicateReviewRequest,
):
    try:
        if request.memory_a_id == request.memory_b_id:
            raise HTTPException(
                status_code=400,
                detail="Memory IDs must be different.",
            )

        resolved = resolve_duplicate_pair(
            memory_a_id=request.memory_a_id,
            memory_b_id=request.memory_b_id,
            action=request.action,
        )

        if not resolved:
            raise HTTPException(
                status_code=404,
                detail="One or both memories were not found.",
            )

        action_messages = {
            "ignored": (
                "Duplicate pair marked as reviewed."
            ),
            "kept": (
                "Both memories have been kept."
            ),
        }

        logger.info(
            "Duplicate pair %s and %s reviewed with action: %s",
            request.memory_a_id,
            request.memory_b_id,
            request.action,
        )

        return {
            "status": "success",
            "message": action_messages[request.action],
            "memory_a_id": request.memory_a_id,
            "memory_b_id": request.memory_b_id,
            "action": request.action,
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception(
            "Failed to review duplicate memories."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to review duplicate memories.",
        ) from error


# =========================================================
# CREATE BACKUP
# =========================================================

@router.post("/memory/backup")
async def backup_memory():
    try:
        path = create_backup()

        logger.info(
            "Memory backup created successfully."
        )

        return {
            "status": "success",
            "message": "Memory backup created successfully.",
            "backup": path,
        }

    except Exception as error:
        logger.exception("Memory backup failed.")

        raise HTTPException(
            status_code=500,
            detail="Unable to create memory backup.",
        ) from error


# =========================================================
# RESTORE BACKUP
# =========================================================

@router.post("/memory/restore")
async def restore_memory():
    try:
        path = restore_backup()

        logger.info(
            "Memory backup restored successfully."
        )

        return {
            "status": "success",
            "message": "Memory backup restored successfully.",
            "database": path,
        }

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error),
        ) from error

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Memory restore failed.")

        raise HTTPException(
            status_code=500,
            detail="Unable to restore memory backup.",
        ) from error


# =========================================================
# ADD MEMORY
# =========================================================

@router.post("/memory")
async def add_memory(
    request: MemoryRequest,
):
    try:
        memory_id = save_memory(
            content=request.content,
            category=request.category,
            source="manual",
        )

        logger.info(
            "Manual memory %s was saved.",
            memory_id,
        )

        return {
            "status": "success",
            "message": "Memory saved successfully.",
            "memory_id": memory_id,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Failed to save memory.")

        raise HTTPException(
            status_code=500,
            detail="Unable to save memory.",
        ) from error


# =========================================================
# GET MEMORY DETAIL
# =========================================================

@router.get("/memory/{memory_id}")
async def memory_detail(
    memory_id: int,
):
    memory = get_memory_by_id(memory_id)

    if memory is None:
        raise HTTPException(
            status_code=404,
            detail="Memory not found.",
        )

    return {
        "status": "success",
        "memory": memory,
    }


# =========================================================
# UPDATE MEMORY
# =========================================================

@router.put("/memory/{memory_id}")
async def edit_memory(
    memory_id: int,
    request: MemoryUpdateRequest,
):
    try:
        updated = update_memory(
            memory_id=memory_id,
            content=request.content,
            category=request.category,
        )

        if not updated:
            raise HTTPException(
                status_code=404,
                detail="Memory not found.",
            )

        logger.info(
            "Memory %s was updated.",
            memory_id,
        )

        return {
            "status": "success",
            "message": "Memory updated successfully.",
            "memory_id": memory_id,
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=409,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Failed to update memory.")

        raise HTTPException(
            status_code=500,
            detail="Unable to update memory.",
        ) from error


# =========================================================
# DELETE MEMORY
# =========================================================

@router.delete("/memory/{memory_id}")
async def remove_memory(
    memory_id: int,
):
    try:
        deleted = delete_memory(memory_id)

        if not deleted:
            raise HTTPException(
                status_code=404,
                detail="Memory not found.",
            )

        logger.info(
            "Memory %s was deleted.",
            memory_id,
        )

        return {
            "status": "success",
            "message": "Memory deleted successfully.",
            "memory_id": memory_id,
        }

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Failed to delete memory.")

        raise HTTPException(
            status_code=500,
            detail="Unable to delete memory.",
        ) from error
