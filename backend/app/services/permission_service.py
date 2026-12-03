
from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# Preserve V1 database location.
DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "raven_security.db"

ACTION_POLICIES: dict[str, dict[str, bool]] = {
    "filesystem.create": {"approval": True, "admin": False},
    "filesystem.edit": {"approval": True, "admin": False},
    "filesystem.move": {"approval": True, "admin": False},
    "filesystem.delete": {"approval": True, "admin": False},
    "download.start": {"approval": True, "admin": False},
    "application.install": {"approval": True, "admin": False},
    "steam.install": {"approval": True, "admin": False},
    "windows.admin": {"approval": True, "admin": True},
}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _connect(db_path: Path = DEFAULT_DB) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 15000")
    return conn


def _validate_actor(
    actor_id: int | None,
    actor_role: str | None,
) -> tuple[int | None, str | None]:
    if actor_id is not None:
        if isinstance(actor_id, bool) or not isinstance(actor_id, int) or actor_id < 1:
            raise ValueError("Actor ID must be a positive integer.")

    if actor_role not in {None, "Owner", "System"}:
        raise ValueError("Unsupported actor role.")

    if actor_role == "System" and actor_id is not None:
        raise ValueError("System actor must not have an Owner ID.")

    if actor_role == "Owner" and actor_id is None:
        raise ValueError("Owner actor requires an actor ID.")

    return actor_id, actor_role


def initialize_security_database(db_path: Path = DEFAULT_DB) -> None:
    with closing(_connect(db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS approval_requests (
                    approval_id TEXT PRIMARY KEY,
                    action TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    payload_hash TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    status TEXT NOT NULL,
                    requires_admin INTEGER NOT NULL DEFAULT 0,
                    admin_confirmed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    decided_at TEXT,
                    consumed_at TEXT
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS audit_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    action TEXT,
                    approval_id TEXT,
                    status TEXT,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)

            approval_columns = {
                row["name"]
                for row in conn.execute(
                    "PRAGMA table_info(approval_requests)"
                ).fetchall()
            }

            audit_columns = {
                row["name"]
                for row in conn.execute(
                    "PRAGMA table_info(audit_events)"
                ).fetchall()
            }

            approval_migrations = {
                "admin_confirmed":
                    "INTEGER NOT NULL DEFAULT 0",
                "created_by_actor_id": "INTEGER",
                "created_by_actor_role": "TEXT",
                "decided_by_actor_id": "INTEGER",
                "decided_by_actor_role": "TEXT",
                "consumed_by_actor_id": "INTEGER",
                "consumed_by_actor_role": "TEXT",
            }

            audit_migrations = {
                "actor_id": "INTEGER",
                "actor_role": "TEXT",
            }

            for column, definition in approval_migrations.items():
                if column not in approval_columns:
                    conn.execute(
                        f"ALTER TABLE approval_requests "
                        f"ADD COLUMN {column} {definition}"
                    )

            for column, definition in audit_migrations.items():
                if column not in audit_columns:
                    conn.execute(
                        f"ALTER TABLE audit_events "
                        f"ADD COLUMN {column} {definition}"
                    )

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_audit_created
                ON audit_events(created_at)
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_audit_actor
                ON audit_events(actor_id, actor_role)
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_approval_status_created
                ON approval_requests(status, created_at)
            """)

            conn.commit()

        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise


def _audit(
    conn: sqlite3.Connection,
    event_type: str,
    action: str | None,
    approval_id: str | None,
    status: str | None,
    details: dict[str, Any],
    actor_id: int | None = None,
    actor_role: str | None = None,
) -> None:
    actor_id, actor_role = _validate_actor(actor_id, actor_role)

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
            action,
            approval_id,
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


def policy_for(action: str) -> dict[str, bool]:
    policy = ACTION_POLICIES.get(action)
    if not policy:
        raise ValueError(
            "Action is not registered in RAVEN's permission policy."
        )
    return dict(policy)


def _canonical_payload(
    payload: dict[str, Any],
) -> tuple[str, str]:
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object.")

    try:
        text = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Payload must contain JSON-compatible values."
        ) from error

    return text, hashlib.sha256(text.encode("utf-8")).hexdigest()


def _expire_if_needed(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    now: datetime,
) -> bool:
    if (
        row["status"] in {"pending", "approved"}
        and now >= datetime.fromisoformat(row["expires_at"])
    ):
        updated = conn.execute(
            """
            UPDATE approval_requests
            SET status = 'expired',
                decided_at = COALESCE(decided_at, ?)
            WHERE approval_id = ? AND status = ?
            """,
            (
                _iso(now),
                row["approval_id"],
                row["status"],
            ),
        )

        if updated.rowcount == 1:
            _audit(
                conn,
                "approval.expired",
                row["action"],
                row["approval_id"],
                "expired",
                {},
                actor_id=None,
                actor_role="System",
            )
            return True

    return False


def request_approval(
    action: str,
    payload: dict[str, Any],
    summary: str,
    ttl_minutes: int = 10,
    db_path: Path = DEFAULT_DB,
    actor_id: int | None = None,
    actor_role: str | None = None,
) -> dict[str, Any]:
    actor_id, actor_role = _validate_actor(actor_id, actor_role)
    policy = policy_for(action)

    if not isinstance(summary, str) or not summary.strip() or len(summary.strip()) > 500:
        raise ValueError("Summary must contain 1-500 characters.")

    if (
        not isinstance(ttl_minutes, int)
        or isinstance(ttl_minutes, bool)
        or not 1 <= ttl_minutes <= 60
    ):
        raise ValueError(
            "Approval lifetime must be between 1 and 60 minutes."
        )

    payload_json, payload_hash = _canonical_payload(payload)
    approval_id = secrets.token_urlsafe(24)
    created = _now()
    expires = created + timedelta(minutes=ttl_minutes)

    with closing(_connect(db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                INSERT INTO approval_requests (
                    approval_id,
                    action,
                    payload_json,
                    payload_hash,
                    summary,
                    status,
                    requires_admin,
                    admin_confirmed,
                    created_at,
                    expires_at,
                    created_by_actor_id,
                    created_by_actor_role
                )
                VALUES (?, ?, ?, ?, ?, 'pending', ?, 0, ?, ?, ?, ?)
                """,
                (
                    approval_id,
                    action,
                    payload_json,
                    payload_hash,
                    summary.strip(),
                    int(policy["admin"]),
                    _iso(created),
                    _iso(expires),
                    actor_id,
                    actor_role,
                ),
            )

            _audit(
                conn,
                "approval.requested",
                action,
                approval_id,
                "pending",
                {
                    "summary": summary.strip(),
                    "requires_admin": policy["admin"],
                    "payload_hash": payload_hash,
                },
                actor_id,
                actor_role,
            )

            conn.commit()

        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise

    return {
        "approval_id": approval_id,
        "action": action,
        "summary": summary.strip(),
        "status": "pending",
        "requires_admin": policy["admin"],
        "created_at": _iso(created),
        "expires_at": _iso(expires),
        "payload_hash": payload_hash,
    }


def approval_requires_admin(
    approval_id: str,
    db_path: Path = DEFAULT_DB,
) -> bool:
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            """
            SELECT requires_admin
            FROM approval_requests
            WHERE approval_id = ?
            """,
            (approval_id,),
        ).fetchone()

    if row is None:
        raise FileNotFoundError("Approval request not found.")

    return bool(row["requires_admin"])


def decide_approval(
    approval_id: str,
    decision: str,
    admin_confirmed: bool = False,
    db_path: Path = DEFAULT_DB,
    actor_id: int | None = None,
    actor_role: str | None = None,
) -> dict[str, Any]:
    actor_id, actor_role = _validate_actor(actor_id, actor_role)

    if decision not in {"approved", "denied"}:
        raise ValueError("Decision must be approved or denied.")

    if not isinstance(admin_confirmed, bool):
        raise ValueError("admin_confirmed must be a boolean.")

    with closing(_connect(db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                """
                SELECT *
                FROM approval_requests
                WHERE approval_id = ?
                """,
                (approval_id,),
            ).fetchone()

            if row is None:
                raise FileNotFoundError(
                    "Approval request not found."
                )

            if row["status"] != "pending":
                raise ValueError(
                    f"Approval request is already {row['status']}."
                )

            now = _now()

            if _expire_if_needed(conn, row, now):
                conn.commit()
                raise TimeoutError(
                    "Approval request has expired."
                )

            if (
                decision == "approved"
                and bool(row["requires_admin"])
                and not admin_confirmed
            ):
                raise PermissionError(
                    "This action requires a separate administrator confirmation."
                )

            updated = conn.execute(
                """
                UPDATE approval_requests
                SET status = ?,
                    decided_at = ?,
                    admin_confirmed = ?,
                    decided_by_actor_id = ?,
                    decided_by_actor_role = ?
                WHERE approval_id = ? AND status = 'pending'
                """,
                (
                    decision,
                    _iso(now),
                    int(admin_confirmed),
                    actor_id,
                    actor_role,
                    approval_id,
                ),
            )

            if updated.rowcount != 1:
                raise ValueError(
                    "Approval state changed; reload and try again."
                )

            _audit(
                conn,
                f"approval.{decision}",
                row["action"],
                approval_id,
                decision,
                {
                    "requires_admin": bool(row["requires_admin"]),
                    "admin_confirmed": admin_confirmed,
                },
                actor_id,
                actor_role,
            )

            conn.commit()

        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise

    return {
        "approval_id": approval_id,
        "status": decision,
        "admin_confirmed": admin_confirmed,
        "decided_at": _iso(now),
    }


def consume_approval(
    approval_id: str,
    action: str,
    payload: dict[str, Any],
    admin_confirmed: bool = False,
    db_path: Path = DEFAULT_DB,
    actor_id: int | None = None,
    actor_role: str | None = None,
) -> dict[str, Any]:
    """Atomically validates and consumes a ticket. Never executes the requested action."""
    actor_id, actor_role = _validate_actor(actor_id, actor_role)
    policy = policy_for(action)
    _, payload_hash = _canonical_payload(payload)

    with closing(_connect(db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                """
                SELECT *
                FROM approval_requests
                WHERE approval_id = ?
                """,
                (approval_id,),
            ).fetchone()

            if row is None:
                raise FileNotFoundError(
                    "Approval request not found."
                )

            if _expire_if_needed(conn, row, _now()):
                conn.commit()
                raise TimeoutError(
                    "Approval request has expired."
                )

            if row["status"] != "approved":
                raise PermissionError(
                    "A matching approved request is required."
                )

            if (
                row["action"] != action
                or not secrets.compare_digest(
                    row["payload_hash"],
                    payload_hash,
                )
            ):
                raise PermissionError(
                    "Approval does not match this exact action and payload."
                )

            if bool(row["requires_admin"]) or policy["admin"]:
                if (
                    not bool(row["admin_confirmed"])
                    or not admin_confirmed
                ):
                    raise PermissionError(
                        "Administrator approval and separate admin execution confirmation are required."
                    )

            consumed_at = _iso(_now())

            updated = conn.execute(
                """
                UPDATE approval_requests
                SET consumed_at = ?,
                    status = 'consumed',
                    consumed_by_actor_id = ?,
                    consumed_by_actor_role = ?
                WHERE approval_id = ?
                  AND status = 'approved'
                  AND consumed_at IS NULL
                """,
                (
                    consumed_at,
                    actor_id,
                    actor_role,
                    approval_id,
                ),
            )

            if updated.rowcount != 1:
                raise PermissionError(
                    "Approval has already been consumed or changed."
                )

            _audit(
                conn,
                "approval.consumed",
                action,
                approval_id,
                "consumed",
                {
                    "payload_hash": payload_hash,
                    "requires_admin": bool(row["requires_admin"]),
                },
                actor_id,
                actor_role,
            )

            conn.commit()

        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise

    return {
        "approval_id": approval_id,
        "status": "consumed",
        "validated": True,
    }


def list_approvals(
    status: str | None = None,
    limit: int = 100,
    db_path: Path = DEFAULT_DB,
) -> list[dict[str, Any]]:
    if not 1 <= limit <= 500:
        raise ValueError("Limit must be between 1 and 500.")

    with closing(_connect(db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            now = _now()

            rows = conn.execute(
                """
                SELECT *
                FROM approval_requests
                WHERE status IN ('pending', 'approved')
                """
            ).fetchall()

            for row in rows:
                _expire_if_needed(conn, row, now)

            columns = """
                approval_id, action, summary, status,
                requires_admin, admin_confirmed,
                created_at, expires_at, decided_at, consumed_at,
                created_by_actor_id, created_by_actor_role,
                decided_by_actor_id, decided_by_actor_role,
                consumed_by_actor_id, consumed_by_actor_role
            """

            if status:
                result_rows = conn.execute(
                    f"""
                    SELECT {columns}
                    FROM approval_requests
                    WHERE status = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (status, limit),
                ).fetchall()
            else:
                result_rows = conn.execute(
                    f"""
                    SELECT {columns}
                    FROM approval_requests
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

            conn.commit()

        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise

    return [dict(row) for row in result_rows]


def list_audit_events(
    limit: int = 100,
    db_path: Path = DEFAULT_DB,
) -> list[dict[str, Any]]:
    if not 1 <= limit <= 500:
        raise ValueError("Limit must be between 1 and 500.")

    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT
                event_id,
                event_type,
                action,
                approval_id,
                status,
                details_json,
                created_at,
                actor_id,
                actor_role
            FROM audit_events
            ORDER BY event_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    result = []

    for row in rows:
        item = dict(row)
        item["details"] = json.loads(
            item.pop("details_json")
        )
        result.append(item)

    return result
