
import json
import shutil
import sqlite3
import math

from itertools import combinations
from datetime import datetime, timezone
from pathlib import Path


# =========================================================
# PATH CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data"
BACKUP_DIR = DATA_DIR / "backups"

DATABASE_PATH = DATA_DIR / "raven_memory.db"
BACKUP_PATH = BACKUP_DIR / "raven_memory_backup.db"

DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"


# =========================================================
# GENERAL HELPERS
# =========================================================

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30,
    )

    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")

    return connection


# =========================================================
# DATABASE INITIALIZATION
# =========================================================

def initialize_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL UNIQUE,
                title TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,

                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(conversation_id)
                    ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
            ON messages(conversation_id, id)
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL DEFAULT 'general',
                content TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'manual',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,

                UNIQUE(category, content)
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_memories_category
            ON memories(category)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_memories_updated
            ON memories(updated_at)
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS memory_embeddings (
                memory_id INTEGER PRIMARY KEY,
                model TEXT NOT NULL,
                embedding TEXT NOT NULL,
                created_at TEXT NOT NULL,

                FOREIGN KEY (memory_id)
                    REFERENCES memories(id)
                    ON DELETE CASCADE
            )
        """)

        # Menyimpan pasangan memori yang sudah diperiksa.
        connection.execute("""
            CREATE TABLE IF NOT EXISTS memory_duplicate_reviews (
                memory_a_id INTEGER NOT NULL,
                memory_b_id INTEGER NOT NULL,

                action TEXT NOT NULL CHECK (
                    action IN ('ignored', 'kept')
                ),

                created_at TEXT NOT NULL,

                PRIMARY KEY (memory_a_id, memory_b_id),

                FOREIGN KEY (memory_a_id)
                    REFERENCES memories(id)
                    ON DELETE CASCADE,

                FOREIGN KEY (memory_b_id)
                    REFERENCES memories(id)
                    ON DELETE CASCADE
            )
        """)

        connection.commit()


# =========================================================
# CONVERSATION AND MESSAGE MANAGEMENT
# =========================================================

def save_message(
    conversation_id: str,
    role: str,
    content: str,
):

    now = utc_now()

    with get_connection() as connection:

        connection.execute("""
            INSERT OR IGNORE INTO conversations (
                conversation_id,
                title,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?)
        """, (
            conversation_id,
            content[:80],
            now,
            now,
        ))

        connection.execute("""
            UPDATE conversations
            SET updated_at = ?
            WHERE conversation_id = ?
        """, (
            now,
            conversation_id,
        ))

        connection.execute("""
            INSERT INTO messages (
                conversation_id,
                role,
                content,
                created_at
            )
            VALUES (?, ?, ?, ?)
        """, (
            conversation_id,
            role,
            content,
            now,
        ))


def get_recent_messages(
    conversation_id: str,
    limit: int = 12,
):

    limit = max(1, min(limit, 100))

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT role, content
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id DESC
            LIMIT ?
        """, (
            conversation_id,
            limit,
        )).fetchall()

    return [
        {
            "role": row["role"],
            "content": row["content"],
        }
        for row in reversed(rows)
    ]


# =========================================================
# SAVE MEMORY
# =========================================================

def save_memory(
    content: str,
    category: str = "general",
    source: str = "manual",
) -> int:

    content = content.strip()
    category = category.strip().lower() or "general"
    source = source.strip().lower() or "manual"

    if not content:
        raise ValueError("Memory content cannot be empty.")

    if len(content) > 3000:
        raise ValueError("Memory content exceeds 3000 characters.")

    if len(category) > 50:
        raise ValueError("Memory category exceeds 50 characters.")

    now = utc_now()

    with get_connection() as connection:

        connection.execute("""
            INSERT INTO memories (
                category,
                content,
                source,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?)

            ON CONFLICT(category, content)
            DO UPDATE SET
                source = excluded.source,
                updated_at = excluded.updated_at
        """, (
            category,
            content,
            source,
            now,
            now,
        ))

        row = connection.execute("""
            SELECT id
            FROM memories
            WHERE category = ?
              AND content = ?
        """, (
            category,
            content,
        )).fetchone()

        if row is None:
            raise RuntimeError(
                "Unable to retrieve saved memory ID."
            )

        return int(row["id"])


# =========================================================
# UPDATE MEMORY
# =========================================================

def update_memory(
    memory_id: int,
    content: str,
    category: str = "general",
) -> bool:

    content = content.strip()
    category = category.strip().lower() or "general"

    if not content:
        raise ValueError("Memory content cannot be empty.")

    if len(content) > 3000:
        raise ValueError("Memory content exceeds 3000 characters.")

    if len(category) > 50:
        raise ValueError("Memory category exceeds 50 characters.")

    now = utc_now()

    with get_connection() as connection:

        existing = connection.execute("""
            SELECT id
            FROM memories
            WHERE id = ?
        """, (memory_id,)).fetchone()

        if existing is None:
            return False

        duplicate = connection.execute("""
            SELECT id
            FROM memories
            WHERE category = ?
              AND content = ?
              AND id != ?
        """, (
            category,
            content,
            memory_id,
        )).fetchone()

        if duplicate is not None:
            raise ValueError(
                "Another memory with the same category "
                "and content already exists."
            )

        cursor = connection.execute("""
            UPDATE memories
            SET
                content = ?,
                category = ?,
                updated_at = ?
            WHERE id = ?
        """, (
            content,
            category,
            now,
            memory_id,
        ))

        if cursor.rowcount == 0:
            return False

        # Embedding lama tidak lagi sesuai dengan isi memori.
        connection.execute("""
            DELETE FROM memory_embeddings
            WHERE memory_id = ?
        """, (memory_id,))

        return True


# =========================================================
# GET ALL MEMORIES
# =========================================================

def get_memories(limit: int = 100):

    limit = max(1, min(limit, 1000))

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                id,
                category,
                content,
                source,
                created_at,
                updated_at
            FROM memories
            ORDER BY updated_at DESC, id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


# =========================================================
# GET MEMORY BY ID
# =========================================================

def get_memory_by_id(memory_id: int):

    with get_connection() as connection:

        row = connection.execute("""
            SELECT
                id,
                category,
                content,
                source,
                created_at,
                updated_at
            FROM memories
            WHERE id = ?
        """, (memory_id,)).fetchone()

    return dict(row) if row else None


# =========================================================
# SEARCH MEMORIES
# =========================================================

def search_memories(
    query: str,
    limit: int = 10,
):

    query = query.strip()
    limit = max(1, min(limit, 100))

    if not query:
        return []

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                id,
                category,
                content,
                source,
                created_at,
                updated_at
            FROM memories
            WHERE
                content LIKE ? COLLATE NOCASE
                OR category LIKE ? COLLATE NOCASE
            ORDER BY updated_at DESC, id DESC
            LIMIT ?
        """, (
            f"%{query}%",
            f"%{query}%",
            limit,
        )).fetchall()

    return [dict(row) for row in rows]


# =========================================================
# DELETE MEMORY
# =========================================================

def delete_memory(memory_id: int) -> bool:

    with get_connection() as connection:

        cursor = connection.execute("""
            DELETE FROM memories
            WHERE id = ?
        """, (memory_id,))

        # Embedding dan catatan pemeriksaan duplikat
        # ikut terhapus melalui ON DELETE CASCADE.
        return cursor.rowcount > 0


# =========================================================
# SAVE SEMANTIC EMBEDDING
# =========================================================

def save_memory_embedding(
    memory_id: int,
    embedding: list,
    model: str = DEFAULT_EMBEDDING_MODEL,
):

    if not isinstance(embedding, list) or not embedding:
        raise ValueError("Embedding must be a non-empty list.")

    now = utc_now()

    serialized_embedding = json.dumps(embedding)

    with get_connection() as connection:

        memory = connection.execute("""
            SELECT id
            FROM memories
            WHERE id = ?
        """, (memory_id,)).fetchone()

        if memory is None:
            raise ValueError(
                f"Memory ID {memory_id} does not exist."
            )

        connection.execute("""
            INSERT INTO memory_embeddings (
                memory_id,
                model,
                embedding,
                created_at
            )
            VALUES (?, ?, ?, ?)

            ON CONFLICT(memory_id)
            DO UPDATE SET
                model = excluded.model,
                embedding = excluded.embedding,
                created_at = excluded.created_at
        """, (
            memory_id,
            model,
            serialized_embedding,
            now,
        ))


# =========================================================
# GET MEMORIES WITHOUT EMBEDDINGS
# =========================================================

def get_memories_without_embeddings(
    model: str = DEFAULT_EMBEDDING_MODEL,
    limit: int = 1000,
):

    limit = max(1, min(limit, 10000))

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                m.id,
                m.category,
                m.content
            FROM memories m

            LEFT JOIN memory_embeddings e
                ON m.id = e.memory_id
                AND e.model = ?

            WHERE e.memory_id IS NULL

            ORDER BY m.id ASC
            LIMIT ?
        """, (
            model,
            limit,
        )).fetchall()

    return [dict(row) for row in rows]


# =========================================================
# GET STORED MEMORY EMBEDDINGS
# =========================================================

def get_memory_embeddings(
    model: str = DEFAULT_EMBEDDING_MODEL,
):

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                m.id,
                m.category,
                m.content,
                m.source,
                m.updated_at,
                e.embedding
            FROM memories m

            INNER JOIN memory_embeddings e
                ON m.id = e.memory_id

            WHERE e.model = ?

            ORDER BY m.updated_at DESC, m.id DESC
        """, (model,)).fetchall()

    results = []

    for row in rows:

        item = dict(row)

        try:
            parsed_embedding = json.loads(
                item["embedding"]
            )

            if not isinstance(parsed_embedding, list):
                continue

            item["embedding"] = parsed_embedding
            results.append(item)

        except (
            json.JSONDecodeError,
            TypeError,
            ValueError,
        ):
            continue

    return results


# =========================================================
# COSINE SIMILARITY
# =========================================================

def calculate_cosine_similarity(
    vector_a: list,
    vector_b: list,
) -> float:

    if not isinstance(vector_a, list):
        return 0.0

    if not isinstance(vector_b, list):
        return 0.0

    if not vector_a or not vector_b:
        return 0.0

    if len(vector_a) != len(vector_b):
        return 0.0

    try:
        a = [float(value) for value in vector_a]
        b = [float(value) for value in vector_b]

        if not all(
            math.isfinite(value)
            for value in a + b
        ):
            return 0.0

        dot_product = sum(
            x * y for x, y in zip(a, b)
        )

        magnitude_a = math.sqrt(
            sum(x * x for x in a)
        )

        magnitude_b = math.sqrt(
            sum(y * y for y in b)
        )

        if magnitude_a == 0 or magnitude_b == 0:
            return 0.0

        similarity = dot_product / (
            magnitude_a * magnitude_b
        )

        return max(-1.0, min(1.0, similarity))

    except (
        TypeError,
        ValueError,
        OverflowError,
    ):
        return 0.0


# =========================================================
# RESOLVE DUPLICATE MEMORY PAIR
# =========================================================

def resolve_duplicate_pair(
    memory_a_id: int,
    memory_b_id: int,
    action: str,
) -> bool:

    if memory_a_id == memory_b_id:
        raise ValueError(
            "Memory IDs must be different."
        )

    if action not in ("ignored", "kept"):
        raise ValueError(
            "Invalid duplicate review action."
        )

    first_id = min(memory_a_id, memory_b_id)
    second_id = max(memory_a_id, memory_b_id)

    now = utc_now()

    with get_connection() as connection:

        memories = connection.execute("""
            SELECT id
            FROM memories
            WHERE id IN (?, ?)
        """, (
            first_id,
            second_id,
        )).fetchall()

        if len(memories) != 2:
            return False

        connection.execute("""
            INSERT INTO memory_duplicate_reviews (
                memory_a_id,
                memory_b_id,
                action,
                created_at
            )
            VALUES (?, ?, ?, ?)

            ON CONFLICT(memory_a_id, memory_b_id)
            DO UPDATE SET
                action = excluded.action,
                created_at = excluded.created_at
        """, (
            first_id,
            second_id,
            action,
            now,
        ))

        connection.commit()

    return True


# =========================================================
# DUPLICATE MEMORY DETECTION
# =========================================================

def get_duplicate_memory_pairs(
    model: str = DEFAULT_EMBEDDING_MODEL,
    min_similarity: float = 0.85,
    limit: int = 100,
):

    if not 0.0 <= min_similarity <= 1.0:
        raise ValueError(
            "Minimum similarity must be between 0 and 1."
        )

    limit = max(1, min(limit, 500))

    memories = get_memory_embeddings(model)

    # Ambil semua pasangan yang sudah ditangani.
    with get_connection() as connection:

        reviewed_rows = connection.execute("""
            SELECT
                memory_a_id,
                memory_b_id
            FROM memory_duplicate_reviews
        """).fetchall()

    reviewed_pairs = {
        (
            row["memory_a_id"],
            row["memory_b_id"],
        )
        for row in reviewed_rows
    }

    pairs = []
    compared = 0

    for memory_a, memory_b in combinations(memories, 2):

        # Pastikan urutan ID selalu konsisten.
        pair_key = (
            min(memory_a["id"], memory_b["id"]),
            max(memory_a["id"], memory_b["id"]),
        )

        # Jangan tampilkan pasangan yang sudah ditangani.
        if pair_key in reviewed_pairs:
            continue

        similarity = calculate_cosine_similarity(
            memory_a["embedding"],
            memory_b["embedding"],
        )

        compared += 1

        if similarity >= min_similarity:

            pairs.append({
                "similarity": round(similarity, 6),

                "similarity_percent": round(
                    similarity * 100,
                    2,
                ),

                "memory_a": {
                    "id": memory_a["id"],
                    "category": memory_a["category"],
                    "content": memory_a["content"],
                    "source": memory_a["source"],
                    "updated_at": memory_a["updated_at"],
                },

                "memory_b": {
                    "id": memory_b["id"],
                    "category": memory_b["category"],
                    "content": memory_b["content"],
                    "source": memory_b["source"],
                    "updated_at": memory_b["updated_at"],
                },
            })

    pairs.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    return {
        "model": model,
        "threshold": min_similarity,
        "total_memories_with_embeddings": len(memories),
        "total_comparisons": compared,
        "total_duplicates": len(pairs),
        "duplicates": pairs[:limit],
    }


# =========================================================
# BACKUP DATABASE
# =========================================================

def create_backup():

    initialize_database()

    BACKUP_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    source = sqlite3.connect(
        DATABASE_PATH,
        timeout=30,
    )

    destination = sqlite3.connect(
        BACKUP_PATH,
        timeout=30,
    )

    try:
        source.backup(destination)

        result = destination.execute(
            "PRAGMA integrity_check"
        ).fetchone()

        if not result or result[0] != "ok":
            raise RuntimeError(
                "Created backup failed integrity check."
            )

    finally:
        destination.close()
        source.close()

    return str(BACKUP_PATH)


# =========================================================
# RESTORE DATABASE
# =========================================================

def restore_backup():

    if not BACKUP_PATH.exists():
        raise FileNotFoundError(
            "RAVEN memory backup does not exist."
        )

    # Periksa integritas backup sebelum memulihkan.
    with sqlite3.connect(BACKUP_PATH) as backup:

        result = backup.execute(
            "PRAGMA integrity_check"
        ).fetchone()

        if not result or result[0] != "ok":
            raise ValueError(
                "Backup database is corrupted."
            )

        tables = {
            row[0]
            for row in backup.execute("""
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
            """).fetchall()
        }

        required_tables = {
            "memories",
            "memory_embeddings",
            "messages",
            "conversations",
        }

        if not required_tables.issubset(tables):
            raise ValueError(
                "Backup does not contain all required RAVEN tables."
            )

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    BACKUP_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Simpan salinan database saat ini sebelum restore.
    if DATABASE_PATH.exists():

        safety_path = BACKUP_DIR / (
            f"before_restore_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
        )

        shutil.copy2(
            DATABASE_PATH,
            safety_path,
        )

    shutil.copy2(
        BACKUP_PATH,
        DATABASE_PATH,
    )

    # Membuat tabel tambahan jika backup berasal
    # dari versi RAVEN yang lebih lama.
    initialize_database()

    return str(DATABASE_PATH)
