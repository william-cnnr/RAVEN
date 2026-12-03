"""Path validation for RAVEN's local filesystem tools.

This module is intentionally conservative. It is not a replacement for Windows ACLs
or UAC; RAVEN can only access resources available to the Windows account running it.
"""
from __future__ import annotations

import os
import re
import stat
from pathlib import Path

# Exact directory components that should never be traversed by the general-purpose
# filesystem API. Keep this list narrow enough not to block ordinary project folders.
BLOCKED_DIRECTORY_NAMES = {
    "$recycle.bin",
    "system volume information",
    "windows",
    "programdata",
    "recovery",
    "config.msi",
    "system volume information",
}

# Sensitive files are blocked even if their extension is otherwise text-readable.
BLOCKED_FILE_NAMES = {
    ".env",
    ".env.local",
    ".env.production",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "known_hosts",
    "credentials",
    "credentials.json",
    "secrets.json",
    "token.json",
}
BLOCKED_FILE_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".kdbx"}
SENSITIVE_NAME_PATTERNS = (
    re.compile(r"^\.env(?:\..*)?$", re.IGNORECASE),
    re.compile(r".*(?:credential|secret|password|token).*", re.IGNORECASE),
)

REPARSE_POINT_ATTRIBUTE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)


def _is_reparse_point(path: Path) -> bool:
    """Detect symlinks and Windows junction/reparse points where supported."""
    try:
        if path.is_symlink():
            return True
        attributes = getattr(path.stat(follow_symlinks=False), "st_file_attributes", 0)
        return bool(attributes & REPARSE_POINT_ATTRIBUTE)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        # Fail closed if metadata cannot be inspected.
        return True


def _is_sensitive_file(path: Path) -> bool:
    name = path.name.lower()
    if name in BLOCKED_FILE_NAMES:
        return True
    if path.suffix.lower() in BLOCKED_FILE_SUFFIXES:
        return True
    return any(pattern.fullmatch(name) for pattern in SENSITIVE_NAME_PATTERNS)


def _check_components(path: Path) -> None:
    for part in path.parts:
        lowered = part.rstrip("\\/").lower()
        if lowered in BLOCKED_DIRECTORY_NAMES:
            raise PermissionError("RAVEN is not allowed to access this protected system location.")
    if _is_sensitive_file(path):
        raise PermissionError("RAVEN is not allowed to read or modify credential or secret files.")


def _reject_unsupported_windows_paths(raw_path: str) -> None:
    # General-purpose tools only accept local drive paths on Windows. Reject UNC and
    # Win32 device namespaces to prevent network/device path traversal.
    normalized = raw_path.replace("/", "\\")
    if normalized.startswith("\\\\?\\") or normalized.startswith("\\\\.\\"):
        raise ValueError("Windows device paths are not supported.")
    if normalized.startswith("\\\\"):
        raise PermissionError("Network and UNC paths are disabled in this RAVEN filesystem module.")


def validate_path(raw_path: str, *, allow_missing: bool = False, reject_reparse: bool = True) -> Path:
    """Validate an absolute path and reject protected or redirected locations."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("Path cannot be empty.")
    if "\x00" in raw_path:
        raise ValueError("Path contains an invalid null character.")

    raw_path = raw_path.strip()
    if os.name == "nt":
        _reject_unsupported_windows_paths(raw_path)

    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        raise ValueError("An absolute path is required.")

    # Check the lexical path before resolving it, so a link itself cannot hide a
    # protected component. Also inspect each existing component for reparse points.
    _check_components(candidate)
    if reject_reparse:
        current = Path(candidate.anchor)
        for component in candidate.parts[1:]:
            current = current / component
            if _is_reparse_point(current):
                raise PermissionError("Symbolic links and Windows junctions are blocked.")

    try:
        resolved = candidate.resolve(strict=not allow_missing)
    except FileNotFoundError:
        if not allow_missing:
            raise
        resolved = candidate.resolve(strict=False)

    _check_components(resolved)
    return resolved
