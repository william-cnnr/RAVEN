
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

from app.security.path_guard import (
    validate_path,
    _is_sensitive_file,
    _is_reparse_point,
)

logger = logging.getLogger("raven.filesystem")

TEXT_EXTENSIONS = {
    ".txt", ".md", ".py", ".js", ".ts", ".tsx", ".jsx",
    ".dart", ".html", ".css", ".json", ".xml", ".yaml",
    ".yml", ".toml", ".ini", ".cfg", ".sql", ".ps1",
    ".bat", ".cmd", ".sh", ".java", ".cpp", ".c",
    ".h", ".cs", ".php", ".go", ".rs", ".log",
}

MAX_READ_SIZE = 1_000_000
MAX_WRITE_SIZE = 1_000_000
MAX_SEARCH_RESULTS = 500


def _validate_text_target(raw_path: str, allow_missing: bool = False):
    """Validate a supported text-file path and its parent directory."""
    path = validate_path(raw_path, allow_missing=allow_missing)

    if path.suffix.casefold() not in TEXT_EXTENSIONS:
        raise ValueError("This file type is not supported.")

    if _is_sensitive_file(path):
        raise PermissionError("Sensitive files cannot be accessed.")

    parent = validate_path(str(path.parent))

    if not parent.exists() or not parent.is_dir():
        raise FileNotFoundError("Parent directory not found.")

    if _is_reparse_point(parent):
        raise PermissionError("Symbolic links and junctions are not allowed.")

    if path.exists() and _is_reparse_point(path):
        raise PermissionError("Symbolic links and junctions are not allowed.")

    return path


def _validate_content(content: str):
    if not isinstance(content, str):
        raise ValueError("Content must be a string.")

    encoded = content.encode("utf-8")

    if len(encoded) > MAX_WRITE_SIZE:
        raise ValueError("Content exceeds the 1 MB limit.")

    return encoded


def get_available_drives():
    drives = []

    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        root = Path(f"{letter}:\\")
        try:
            if root.exists() and root.is_dir():
                drives.append({"drive": f"{letter}:", "path": str(root)})
        except OSError:
            continue

    return drives


def list_directory(raw_path: str, limit: int = 200):
    if not 1 <= int(limit) <= 500:
        raise ValueError("Limit must be between 1 and 500.")

    path = validate_path(raw_path)

    if not path.exists():
        raise FileNotFoundError("Directory not found.")

    if not path.is_dir():
        raise NotADirectoryError("The specified path is not a directory.")

    results = []

    with os.scandir(path) as entries:
        for entry in entries:
            if len(results) >= limit:
                break

            try:
                entry_path = Path(entry.path)

                if _is_reparse_point(entry_path):
                    continue

                if _is_sensitive_file(entry_path):
                    continue

                info = entry.stat(follow_symlinks=False)
                is_directory = entry.is_dir(follow_symlinks=False)

                results.append({
                    "name": entry.name,
                    "path": str(entry_path),
                    "type": "directory" if is_directory else "file",
                    "size": info.st_size,
                    "modified": info.st_mtime,
                })

            except OSError:
                logger.warning(
                    "Skipped inaccessible directory entry: %s",
                    entry.path,
                )

    return results


def search_files(
    raw_path: str,
    query: str = "",
    extension: Optional[str] = None,
    limit: int = 100,
):
    if not 1 <= int(limit) <= MAX_SEARCH_RESULTS:
        raise ValueError(
            f"Limit must be between 1 and {MAX_SEARCH_RESULTS}."
        )

    root = validate_path(raw_path)

    if not root.exists() or not root.is_dir():
        raise FileNotFoundError("Search directory not found.")

    query = (query or "").strip().casefold()

    if extension:
        extension = extension.strip().casefold()
        if not extension.startswith("."):
            extension = "." + extension

    results = []

    for current, directories, files in os.walk(
        root,
        topdown=True,
        followlinks=False,
        onerror=lambda error: logger.warning(
            "Directory search skipped: %s", error
        ),
    ):
        current_path = Path(current)
        safe_dirs = []

        for name in directories:
            child = current_path / name

            try:
                if name.casefold() in {
                    "$recycle.bin",
                    "system volume information",
                    "windows",
                    "programdata",
                    "recovery",
                    "config.msi",
                }:
                    continue

                if _is_reparse_point(child):
                    continue

                safe_dirs.append(name)

            except OSError:
                continue

        directories[:] = safe_dirs

        for filename in files:
            full_path = current_path / filename

            try:
                if _is_reparse_point(full_path):
                    continue

                if _is_sensitive_file(full_path):
                    continue

                if query and query not in filename.casefold():
                    continue

                if extension and full_path.suffix.casefold() != extension:
                    continue

                results.append({
                    "name": filename,
                    "path": str(full_path),
                    "extension": full_path.suffix.casefold(),
                })

                if len(results) >= limit:
                    return results

            except OSError:
                continue

    return results


def read_text_file(raw_path: str):
    path = _validate_text_target(raw_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError("File not found.")

    size = path.stat().st_size

    if size > MAX_READ_SIZE:
        raise ValueError("File is too large to read (maximum 1 MB).")

    content = path.read_text(encoding="utf-8", errors="replace")

    logger.info("Text file read: %s", path)

    return {
        "name": path.name,
        "path": str(path),
        "size": size,
        "content": content,
    }


def create_directory(raw_path: str):
    path = validate_path(raw_path, allow_missing=True)

    if path.exists():
        raise FileExistsError("The destination already exists.")

    parent = validate_path(str(path.parent))

    if not parent.exists() or not parent.is_dir():
        raise FileNotFoundError("Parent directory not found.")

    if _is_reparse_point(parent):
        raise PermissionError("Symbolic links and junctions are not allowed.")

    path.mkdir(parents=False, exist_ok=False)

    logger.info("Directory created: %s", path)

    return {
        "name": path.name,
        "path": str(path),
        "status": "created",
    }


def create_text_file(raw_path: str, content: str = ""):
    path = _validate_text_target(raw_path, allow_missing=True)
    encoded = _validate_content(content)

    # Exclusive creation: an existing file is never overwritten.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_BINARY", 0)

    descriptor = os.open(str(path), flags, 0o600)

    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(encoded)
    except Exception:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.exception("Failed to clean up incomplete new file.")
        raise

    logger.info("Text file created: %s", path)

    return {
        "name": path.name,
        "path": str(path),
        "size": len(encoded),
        "status": "created",
    }


def update_text_file(raw_path: str, content: str):
    path = _validate_text_target(raw_path)
    encoded = _validate_content(content)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError("File not found.")

    if path.stat().st_size > MAX_WRITE_SIZE:
        raise ValueError("Existing file exceeds the 1 MB update limit.")

    temp_path = None

    try:
        # Write a temporary file in the same directory, then replace
        # the destination only after the new content is fully written.
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".raven-tmp-",
            suffix=".tmp",
            dir=str(path.parent),
            delete=False,
        ) as temporary:
            temp_path = Path(temporary.name)
            temporary.write(encoded)
            temporary.flush()
            os.fsync(temporary.fileno())

        _validate_text_target(raw_path)

        if not path.exists() or not path.is_file():
            raise FileNotFoundError("Target file changed during update.")

        os.replace(temp_path, path)
        temp_path = None

    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                logger.exception("Temporary file cleanup failed.")

    logger.info("Text file updated: %s", path)

    return {
        "name": path.name,
        "path": str(path),
        "size": len(encoded),
        "status": "updated",
    }


def delete_text_file(raw_path: str):
    path = _validate_text_target(raw_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError("File not found.")

    path.unlink()

    logger.warning("Text file deleted: %s", path)

    return {
        "name": path.name,
        "path": str(path),
        "status": "deleted",
    }
