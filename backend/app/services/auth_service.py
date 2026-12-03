
from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from argon2 import PasswordHasher
from argon2.exceptions import (
    InvalidHashError,
    VerificationError,
    VerifyMismatchError,
)

from .permission_service import DEFAULT_DB, initialize_security_database


# =========================================================
# CONFIGURATION
# =========================================================

PASSWORD_HASHER = PasswordHasher()

MIN_PASSWORD_LENGTH = 12
MAX_SESSION_HOURS = 168  # 7 days

# Login rate limiting
MAX_LOGIN_ATTEMPTS = 5
LOGIN_WINDOW_MINUTES = 15
LOGIN_LOCKOUT_MINUTES = 15


# =========================================================
# TIME HELPERS
# =========================================================

def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None

    try:
        parsed = datetime.fromisoformat(value)

        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)

        return parsed.astimezone(timezone.utc)

    except (TypeError, ValueError):
        return None


# =========================================================
# DATABASE CONNECTION
# =========================================================

def _connect(db_path: Path = DEFAULT_DB) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(
        str(db_path),
        timeout=15,
        isolation_level=None,
    )

    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 15000")

    return conn


@contextmanager
def _connection(
    db_path: Path = DEFAULT_DB,
) -> Iterator[sqlite3.Connection]:
    conn = _connect(db_path)

    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def _transaction(
    conn: sqlite3.Connection,
) -> Iterator[sqlite3.Connection]:
    conn.execute("BEGIN IMMEDIATE")

    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


# =========================================================
# AUDIT AND TOKEN HELPERS
# =========================================================

def _audit(
    conn: sqlite3.Connection,
    event_type: str,
    status: str,
    details: dict[str, Any],
    actor_id: int | None = None,
    actor_role: str | None = None,
) -> None:
    if actor_id is not None:
        if (
            isinstance(actor_id, bool)
            or not isinstance(actor_id, int)
            or actor_id < 1
        ):
            raise ValueError("Actor ID must be a positive integer.")

    if actor_role not in {None, "Owner", "System"}:
        raise ValueError("Unsupported actor role.")

    if actor_role == "Owner" and actor_id is None:
        raise ValueError("Owner actor requires an actor ID.")

    if actor_role == "System" and actor_id is not None:
        raise ValueError("System actor must not have an Owner ID.")

    conn.execute(
        """
        INSERT INTO audit_events (
            event_type,
            action,
            approval_id,
            status,
            details_json,
            created_at,
            actor_id,
            actor_role
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            event_type,
            "auth",
            None,
            status,
            json.dumps(
                details,
                ensure_ascii=False,
                sort_keys=True,
            ),
            _iso(_now()),
            actor_id,
            actor_role,
        ),
    )

def _hash_token(token: str) -> str:
    return hashlib.sha256(
        token.encode("utf-8")
    ).hexdigest()


# =========================================================
# DATABASE INITIALIZATION
# =========================================================

def initialize_auth_database(
    db_path: Path = DEFAULT_DB,
) -> None:
    # Preserve existing V1 security tables.
    initialize_security_database(db_path)

    with _connection(db_path) as conn:
        with _transaction(conn):

            # Single Owner account.
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS auth_owner (
                    owner_id INTEGER PRIMARY KEY
                        CHECK (owner_id = 1),
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    password_updated_at TEXT NOT NULL
                )
                """
            )

            # Owner login sessions.
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS auth_sessions (
                    session_id TEXT PRIMARY KEY,
                    owner_id INTEGER NOT NULL,
                    token_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    revoked_at TEXT,
                    FOREIGN KEY (owner_id)
                        REFERENCES auth_owner(owner_id)
                )
                """
            )

            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_auth_sessions_owner
                ON auth_sessions(owner_id, expires_at)
                """
            )

            # Persistent login rate limiter.
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS auth_login_rate_limit (
                    limiter_id INTEGER PRIMARY KEY
                        CHECK (limiter_id = 1),
                    failed_attempts INTEGER NOT NULL DEFAULT 0
                        CHECK (failed_attempts >= 0),
                    window_started_at TEXT,
                    locked_until TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )

            # Initialize the single Owner limiter.
            conn.execute(
                """
                INSERT OR IGNORE INTO auth_login_rate_limit (
                    limiter_id,
                    failed_attempts,
                    window_started_at,
                    locked_until,
                    updated_at
                )
                VALUES (1, 0, NULL, NULL, ?)
                """,
                (_iso(_now()),),
            )


# =========================================================
# OWNER REGISTRATION
# =========================================================

def create_owner(
    password: str,
    db_path: Path = DEFAULT_DB,
) -> dict[str, Any]:

    if not isinstance(password, str):
        raise ValueError("Password must be text.")

    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(
            f"Password must contain at least "
            f"{MIN_PASSWORD_LENGTH} characters."
        )

    if len(password) > 1024:
        raise ValueError("Password is too long.")

    initialize_auth_database(db_path)

    # Hash password before opening the write transaction.
    password_hash = PASSWORD_HASHER.hash(password)
    timestamp = _iso(_now())

    with _connection(db_path) as conn:
        with _transaction(conn):

            existing = conn.execute(
                """
                SELECT owner_id
                FROM auth_owner
                LIMIT 1
                """
            ).fetchone()

            if existing:
                raise RuntimeError(
                    "RAVEN Owner has already been registered."
                )

            conn.execute(
                """
                INSERT INTO auth_owner (
                    owner_id,
                    password_hash,
                    created_at,
                    password_updated_at
                )
                VALUES (1, ?, ?, ?)
                """,
                (
                    password_hash,
                    timestamp,
                    timestamp,
                ),
            )

            # Reset login rate limiter after Owner registration.
            conn.execute(
                """
                UPDATE auth_login_rate_limit
                SET failed_attempts = 0,
                    window_started_at = NULL,
                    locked_until = NULL,
                    updated_at = ?
                WHERE limiter_id = 1
                """,
                (timestamp,),
            )

            _audit(
                conn,
                "auth.owner_created",
                "success",
                {
                    "actor_id": 1,
                    "role": "Owner",
                },
                actor_id=None,
                actor_role="System",
            )

    return {
        "owner_id": 1,
        "role": "Owner",
        "created_at": timestamp,
    }


# =========================================================
# LOGIN RATE LIMITING
# =========================================================

def _check_login_rate_limit(
    db_path: Path,
) -> bool:
    """
    Return True when login is currently blocked.
    """

    now = _now()

    with _connection(db_path) as conn:
        with _transaction(conn):

            row = conn.execute(
                """
                SELECT
                    failed_attempts,
                    window_started_at,
                    locked_until
                FROM auth_login_rate_limit
                WHERE limiter_id = 1
                """
            ).fetchone()

            if not row:
                raise RuntimeError(
                    "Login rate limiter is not initialized."
                )

            locked_until = _parse_timestamp(
                row["locked_until"]
            )

            # Still inside lockout period.
            if locked_until and locked_until > now:
                return True

            window_started = _parse_timestamp(
                row["window_started_at"]
            )

            window_expired = (
                window_started is not None
                and now >= window_started + timedelta(
                    minutes=LOGIN_WINDOW_MINUTES
                )
            )

            # Reset expired lockout or expired attempt window.
            if locked_until is not None or window_expired:
                conn.execute(
                    """
                    UPDATE auth_login_rate_limit
                    SET failed_attempts = 0,
                        window_started_at = NULL,
                        locked_until = NULL,
                        updated_at = ?
                    WHERE limiter_id = 1
                    """,
                    (_iso(now),),
                )

    return False


def _record_failed_login(
    db_path: Path,
) -> bool:
    """
    Record one failed attempt.

    Return True if the account becomes locked.
    """

    now = _now()
    now_text = _iso(now)

    with _connection(db_path) as conn:
        with _transaction(conn):

            row = conn.execute(
                """
                SELECT
                    failed_attempts,
                    window_started_at,
                    locked_until
                FROM auth_login_rate_limit
                WHERE limiter_id = 1
                """
            ).fetchone()

            if not row:
                raise RuntimeError(
                    "Login rate limiter is not initialized."
                )

            locked_until = _parse_timestamp(
                row["locked_until"]
            )

            # Do not count additional attempts during lockout.
            if locked_until and locked_until > now:
                return True

            attempts = row["failed_attempts"]

            window_started = _parse_timestamp(
                row["window_started_at"]
            )

            window_expired = (
                window_started is not None
                and now >= window_started + timedelta(
                    minutes=LOGIN_WINDOW_MINUTES
                )
            )

            # Start a new attempt window when necessary.
            if (
                locked_until is not None
                or window_started is None
                or window_expired
            ):
                attempts = 0
                window_started = now

            attempts += 1

            new_locked_until = None

            if attempts >= MAX_LOGIN_ATTEMPTS:
                new_locked_until = now + timedelta(
                    minutes=LOGIN_LOCKOUT_MINUTES
                )

            conn.execute(
                """
                UPDATE auth_login_rate_limit
                SET failed_attempts = ?,
                    window_started_at = ?,
                    locked_until = ?,
                    updated_at = ?
                WHERE limiter_id = 1
                """,
                (
                    attempts,
                    _iso(window_started),
                    (
                        _iso(new_locked_until)
                        if new_locked_until
                        else None
                    ),
                    now_text,
                ),
            )

            _audit(
                conn,
                "auth.login_failed",
                "denied",
                {
                    "reason": "invalid_credentials",
                    "failed_attempts": attempts,
                },
            )

            if new_locked_until:
                _audit(
                    conn,
                    "auth.login_rate_limited",
                    "blocked",
                    {
                        "failed_attempts": attempts,
                        "max_attempts": MAX_LOGIN_ATTEMPTS,
                        "locked_until": _iso(
                            new_locked_until
                        ),
                    },
                )

            return new_locked_until is not None


# =========================================================
# OWNER LOGIN AND SESSION CREATION
# =========================================================

def login_owner(
    password: str,
    session_hours: int = 12,
    db_path: Path = DEFAULT_DB,
) -> dict[str, Any] | None:

    if not isinstance(password, str) or len(password) > 1024:
        return None

    if (
        not isinstance(session_hours, int)
        or isinstance(session_hours, bool)
        or not 1 <= session_hours <= MAX_SESSION_HOURS
    ):
        raise ValueError(
            f"Session duration must be between "
            f"1 and {MAX_SESSION_HOURS} hours."
        )

    initialize_auth_database(db_path)

    # Reject attempts during an active lockout.
    if _check_login_rate_limit(db_path):
        return None

    with _connection(db_path) as conn:
        owner = conn.execute(
            """
            SELECT owner_id, password_hash
            FROM auth_owner
            WHERE owner_id = 1
            """
        ).fetchone()

    # Count attempts even if Owner has not been registered.
    if not owner:
        _record_failed_login(db_path)
        return None

    # Verify password with Argon2id.
    try:
        password_valid = PASSWORD_HASHER.verify(
            owner["password_hash"],
            password,
        )

    except (
        VerifyMismatchError,
        VerificationError,
        InvalidHashError,
    ):
        password_valid = False

    if not password_valid:
        _record_failed_login(db_path)
        return None

    # Upgrade password hash when Argon2 parameters change.
    new_hash = None

    if PASSWORD_HASHER.check_needs_rehash(
        owner["password_hash"]
    ):
        new_hash = PASSWORD_HASHER.hash(password)

    # Generate a cryptographically secure session token.
    raw_token = secrets.token_urlsafe(32)
    token_hash = _hash_token(raw_token)
    session_id = secrets.token_urlsafe(16)

    created_at = _now()
    expires_at = created_at + timedelta(
        hours=session_hours
    )

    with _connection(db_path) as conn:
        with _transaction(conn):

            # Recheck lockout after password verification.
            # This protects against concurrent login attempts.
            limiter = conn.execute(
                """
                SELECT locked_until
                FROM auth_login_rate_limit
                WHERE limiter_id = 1
                """
            ).fetchone()

            locked_until = (
                _parse_timestamp(limiter["locked_until"])
                if limiter
                else None
            )

            if locked_until and locked_until > created_at:
                return None

            # Successful login resets rate limiting.
            conn.execute(
                """
                UPDATE auth_login_rate_limit
                SET failed_attempts = 0,
                    window_started_at = NULL,
                    locked_until = NULL,
                    updated_at = ?
                WHERE limiter_id = 1
                """,
                (_iso(created_at),),
            )

            if new_hash:
                conn.execute(
                    """
                    UPDATE auth_owner
                    SET password_hash = ?,
                        password_updated_at = ?
                    WHERE owner_id = 1
                    """,
                    (
                        new_hash,
                        _iso(created_at),
                    ),
                )

            conn.execute(
                """
                INSERT INTO auth_sessions (
                    session_id,
                    owner_id,
                    token_hash,
                    created_at,
                    expires_at,
                    last_seen_at,
                    revoked_at
                )
                VALUES (?, 1, ?, ?, ?, ?, NULL)
                """,
                (
                    session_id,
                    token_hash,
                    _iso(created_at),
                    _iso(expires_at),
                    _iso(created_at),
                ),
            )

            _audit(
                conn,
                "auth.login_success",
                "success",
                {
                    "actor_id": 1,
                    "role": "Owner",
                    "session_id": session_id,
                },
                actor_id=1,
                actor_role="Owner",
            )

    # Raw token is returned once.
    # Only its SHA-256 hash is stored in SQLite.
    return {
        "access_token": raw_token,
        "token_type": "Bearer",
        "session_id": session_id,
        "owner_id": 1,
        "role": "Owner",
        "expires_at": _iso(expires_at),
    }


# =========================================================
# SESSION VALIDATION
# =========================================================

def validate_session(
    token: str,
    db_path: Path = DEFAULT_DB,
) -> dict[str, Any] | None:

    if not isinstance(token, str) or not 20 <= len(token) <= 512:
        return None

    token_hash = _hash_token(token)
    now = _now()
    now_text = _iso(now)

    with _connection(db_path) as conn:
        with _transaction(conn):

            session = conn.execute(
                """
                SELECT
                    s.session_id,
                    s.owner_id,
                    s.expires_at,
                    s.revoked_at
                FROM auth_sessions AS s
                WHERE s.token_hash = ?
                """,
                (token_hash,),
            ).fetchone()

            if not session:
                return None

            if session["revoked_at"] is not None:
                return None

            expiry = _parse_timestamp(
                session["expires_at"]
            )

            if expiry is None or expiry <= now:
                return None

            conn.execute(
                """
                UPDATE auth_sessions
                SET last_seen_at = ?
                WHERE session_id = ?
                  AND revoked_at IS NULL
                """,
                (
                    now_text,
                    session["session_id"],
                ),
            )

            return {
                "owner_id": session["owner_id"],
                "role": "Owner",
                "session_id": session["session_id"],
            }


# =========================================================
# SESSION REVOCATION / LOGOUT
# =========================================================

def revoke_session(
    token: str,
    db_path: Path = DEFAULT_DB,
) -> bool:

    if not isinstance(token, str) or not 20 <= len(token) <= 512:
        return False

    token_hash = _hash_token(token)
    timestamp = _iso(_now())

    with _connection(db_path) as conn:
        with _transaction(conn):

            session = conn.execute(
                """
                SELECT session_id, owner_id
                FROM auth_sessions
                WHERE token_hash = ?
                  AND revoked_at IS NULL
                """,
                (token_hash,),
            ).fetchone()

            if not session:
                return False

            conn.execute(
                """
                UPDATE auth_sessions
                SET revoked_at = ?
                WHERE session_id = ?
                  AND revoked_at IS NULL
                """,
                (
                    timestamp,
                    session["session_id"],
                ),
            )

            _audit(
                conn,
                "auth.session_revoked",
                "success",
                {
                    "actor_id": session["owner_id"],
                    "role": "Owner",
                    "session_id": session["session_id"],
                },
                actor_id=session["owner_id"],
                actor_role="Owner",
            )

            return True
