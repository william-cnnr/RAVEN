
import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app.core.auth_dependencies import get_current_owner

from app.services.filesystem_service import (
    get_available_drives,
    list_directory,
    search_files,
    read_text_file,
    create_directory,
    create_text_file,
    update_text_file,
    delete_text_file,
)

router = APIRouter(dependencies=[Depends(get_current_owner)])
logger = logging.getLogger("raven.filesystem.api")


class CreateDirectoryRequest(BaseModel):
    path: str = Field(min_length=3, max_length=1000)


class CreateFileRequest(BaseModel):
    path: str = Field(min_length=3, max_length=1000)
    content: str = Field(default="", max_length=1_000_000)


class UpdateFileRequest(BaseModel):
    path: str = Field(min_length=3, max_length=1000)
    content: str = Field(max_length=1_000_000)


class DeleteFileRequest(BaseModel):
    path: str = Field(min_length=3, max_length=1000)
    confirm: bool


@router.get("/filesystem/drives")
async def drives():
    return {
        "status": "success",
        "drives": get_available_drives(),
    }


@router.get("/filesystem/list")
async def directory_listing(
    path: str = Query(min_length=3, max_length=1000),
    limit: int = Query(default=200, ge=1, le=500),
):
    try:
        results = list_directory(path, limit)
        return {
            "status": "success",
            "path": path,
            "total": len(results),
            "items": results,
        }
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    except (ValueError, PermissionError) as error:
        raise HTTPException(403, str(error)) from error
    except NotADirectoryError as error:
        raise HTTPException(400, str(error)) from error
    except Exception as error:
        logger.exception("Directory listing failed.")
        raise HTTPException(500, "Unable to list directory.") from error


@router.get("/filesystem/search")
async def search(
    path: str = Query(min_length=3, max_length=1000),
    query: str = Query(default="", max_length=200),
    extension: str | None = Query(default=None, max_length=20),
    limit: int = Query(default=100, ge=1, le=500),
):
    try:
        results = search_files(path, query, extension, limit)
        return {
            "status": "success",
            "total": len(results),
            "results": results,
        }
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    except (ValueError, PermissionError) as error:
        raise HTTPException(403, str(error)) from error
    except Exception as error:
        logger.exception("File search failed.")
        raise HTTPException(500, "Unable to search files.") from error


@router.get("/filesystem/read")
async def read_file(
    path: str = Query(min_length=3, max_length=1000),
):
    try:
        return {
            "status": "success",
            "file": read_text_file(path),
        }
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    except (ValueError, PermissionError) as error:
        raise HTTPException(403, str(error)) from error
    except Exception as error:
        logger.exception("File reading failed.")
        raise HTTPException(500, "Unable to read file.") from error


@router.post("/filesystem/create-directory")
async def create_folder(request: CreateDirectoryRequest):
    try:
        result = create_directory(request.path)
        return {"status": "success", "result": result}
    except FileExistsError as error:
        raise HTTPException(409, str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    except (ValueError, PermissionError) as error:
        raise HTTPException(403, str(error)) from error
    except Exception as error:
        logger.exception("Directory creation failed.")
        raise HTTPException(500, "Unable to create directory.") from error


@router.post("/filesystem/create-file")
async def create_file(request: CreateFileRequest):
    try:
        result = create_text_file(request.path, request.content)
        return {"status": "success", "result": result}
    except FileExistsError as error:
        raise HTTPException(409, str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    except (ValueError, PermissionError) as error:
        raise HTTPException(403, str(error)) from error
    except Exception as error:
        logger.exception("File creation failed.")
        raise HTTPException(500, "Unable to create file.") from error


@router.put("/filesystem/update-file")
async def update_file(request: UpdateFileRequest):
    try:
        result = update_text_file(request.path, request.content)
        return {"status": "success", "result": result}
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    except (ValueError, PermissionError) as error:
        raise HTTPException(403, str(error)) from error
    except Exception as error:
        logger.exception("File update failed.")
        raise HTTPException(500, "Unable to update file.") from error


@router.delete("/filesystem/delete-file")
async def delete_file(request: DeleteFileRequest):
    if request.confirm is not True:
        raise HTTPException(
            400,
            "Explicit confirmation is required to delete a file.",
        )

    try:
        result = delete_text_file(request.path)
        return {"status": "success", "result": result}
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    except (ValueError, PermissionError) as error:
        raise HTTPException(403, str(error)) from error
    except Exception as error:
        logger.exception("File deletion failed.")
        raise HTTPException(500, "Unable to delete file.") from error
