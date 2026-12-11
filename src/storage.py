"""Persistence layer supporting local SQLite and Turso (libSQL HTTP) with vector search."""

from __future__ import annotations

import base64
import math
import re
import sqlite3
from array import array
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import requests

_WORD_RE = re.compile(r"[a-zA-Zа-яА-ЯіїєґІЇЄҐ0-9]{3,}")


@dataclass(frozen=True)
class StoredPost:
    """Represents a channel post stored in the database."""

    id: int
    chat_id: int
    message_id: int
    posted_at: str
    text: str
    message_link: str | None


@dataclass(frozen=True)
class _ExecResult:
    rows: list[dict[str, Any]]
    rowcount: int
    lastrowid: int | None


class _SQLBackend(Protocol):
    name: str

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> _ExecResult:
        ...


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def encode_embedding(vector: list[float]) -> str:
    """Pack a float vector into a compact base64 float32 string."""
    arr = array("f", vector)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def decode_embedding(raw: str) -> list[float]:
    """Unpack a base64 float32 string back into a list of floats."""
    arr = array("f")
    arr.frombytes(base64.b64decode(raw.encode("ascii")))
    return list(arr)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denom == 0.0:
        return 0.0
    return dot / denom


def _tokenize(text: str) -> set[str]:
    return {token.lower() for token in _WORD_RE.findall(text)}


class _SQLiteBackend:
    """Local SQLite backend."""

    name = "SQLite (local)"

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.execute("PRAGMA journal_mode=WAL;")

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> _ExecResult:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                cursor = conn.execute(sql, params)
                rows = [dict(row) for row in cursor.fetchall()] if cursor.description else []
                return _ExecResult(
                    rows=rows,
                    rowcount=cursor.rowcount,
                    lastrowid=cursor.lastrowid,
                )
        finally:
            conn.close()


class _TursoHTTPBackend:
    """Turso (libSQL) backend using the official Hrana v2 HTTP pipeline API."""

    name = "Turso (cloud)"

    def __init__(
        self,
        database_url: str,
        auth_token: str | None = None,
        session: requests.Session | None = None,
    ) -> None:
        http_base = database_url.strip().rstrip("/")
        if http_base.startswith("libsql://"):
            http_base = "https://" + http_base[len("libsql://") :]
        self.pipeline_url = f"{http_base}/v2/pipeline"
        self.auth_token = auth_token
        self._session = session if session is not None else requests.Session()

    @staticmethod
    def _encode_arg(value: Any) -> dict[str, Any]:
        if value is None:
            return {"type": "null"}
        if isinstance(value, bool):
            return {"type": "integer", "value": "1" if value else "0"}
        if isinstance(value, int):
            return {"type": "integer", "value": str(value)}
        if isinstance(value, float):
            return {"type": "float", "value": value}
        return {"type": "text", "value": str(value)}

    @staticmethod
    def _decode_cell(cell: dict[str, Any]) -> Any:
        cell_type = cell.get("type")
        if cell_type == "null":
            return None
        if cell_type == "integer":
            return int(cell["value"])
        if cell_type == "float":
            return float(cell["value"])
        if cell_type == "text":
            return str(cell["value"])
        if cell_type == "blob":
            return cell.get("base64")
        return cell.get("value")

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> _ExecResult:
        headers = {"Content-Type": "application/json"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"

        payload = {
            "requests": [
                {
                    "type": "execute",
                    "stmt": {
                        "sql": sql,
                        "args": [self._encode_arg(param) for param in params],
                    },
                },
                {"type": "close"},
            ]
        }

        response = self._session.post(
            self.pipeline_url,
            json=payload,
            headers=headers,
            timeout=25.0,
        )
        response.raise_for_status()
        body = response.json()

        results = body.get("results") or []
        if not results:
            raise RuntimeError("Turso returned empty pipeline results")

        first = results[0]
        if first.get("type") != "ok":
            error_info = first.get("error") or first
            raise RuntimeError(f"Turso SQL error: {error_info}")

        res = first["response"]["result"]
        col_names = [col["name"] for col in res.get("cols", [])]
        decoded_rows: list[dict[str, Any]] = []
        for raw_row in res.get("rows", []):
            decoded_rows.append(
                {col: self._decode_cell(cell) for col, cell in zip(col_names, raw_row)}
            )

        raw_last_id = res.get("last_insert_rowid")
        lastrowid = int(raw_last_id) if raw_last_id is not None else None
        rowcount = int(res.get("affected_row_count", 0))
        return _ExecResult(rows=decoded_rows, rowcount=rowcount, lastrowid=lastrowid)


class Storage:
    """Unified storage for posts, digests, strict cutoffs, and Knowledge Base search."""

    def __init__(
        self,
        db_path: Path | str,
        turso_url: str | None = None,
        turso_auth_token: str | None = None,
        backend: _SQLBackend | None = None,
    ) -> None:
        if backend is not None:
            self._backend: _SQLBackend = backend
        elif turso_url:
            self._backend = _TursoHTTPBackend(turso_url, turso_auth_token)
        else:
            self._backend = _SQLiteBackend(db_path)
        self._init_db()

    @property
    def backend_name(self) -> str:
        return self._backend.name

    def _init_db(self) -> None:
        self._backend.execute(
            """
            CREATE TABLE IF NOT EXISTS posts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                message_id INTEGER NOT NULL,
                posted_at TEXT NOT NULL,
                text TEXT NOT NULL,
                message_link TEXT,
                summarized_at TEXT DEFAULT NULL,
                summary_id INTEGER DEFAULT NULL,
                embedding TEXT DEFAULT NULL,
                UNIQUE(chat_id, message_id)
            );
            """
        )
        # Safe migration for databases created before the embedding column existed.
        try:
            self._backend.execute("ALTER TABLE posts ADD COLUMN embedding TEXT DEFAULT NULL;")
        except Exception as exc:
            if "duplicate column" not in str(exc).lower():
                raise

        self._backend.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_posts_unsummarized
            ON posts (chat_id, summarized_at, message_id);
            """
        )
        self._backend.execute(
            """
            CREATE TABLE IF NOT EXISTS summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                post_count INTEGER NOT NULL,
                first_message_id INTEGER,
                last_message_id INTEGER,
                content TEXT NOT NULL,
                trigger_type TEXT NOT NULL
            );
            """
        )

    @staticmethod
    def _row_to_post(row: dict[str, Any]) -> StoredPost:
        return StoredPost(
            id=int(row["id"]),
            chat_id=int(row["chat_id"]),
            message_id=int(row["message_id"]),
            posted_at=str(row["posted_at"]),
            text=str(row["text"]),
            message_link=str(row["message_link"]) if row.get("message_link") is not None else None,
        )

    def save_post(
        self,
        chat_id: int,
        message_id: int,
        posted_at: str,
        text: str,
        message_link: str | None = None,
    ) -> bool:
        """Store a new post if not already present. Returns True when inserted."""
        res = self._backend.execute(
            """
            INSERT OR IGNORE INTO posts (chat_id, message_id, posted_at, text, message_link)
            VALUES (?, ?, ?, ?, ?);
            """,
            (chat_id, message_id, posted_at, text, message_link),
        )
        return res.rowcount > 0

    def save_post_embedding(
        self,
        chat_id: int,
        message_id: int,
        embedding: list[float],
    ) -> bool:
        """Store encoded vector embedding for a saved post."""
        encoded = encode_embedding(embedding)
        res = self._backend.execute(
            """
            UPDATE posts
            SET embedding = ?
            WHERE chat_id = ? AND message_id = ?;
            """,
            (encoded, chat_id, message_id),
        )
        return res.rowcount > 0

    def update_unsummarized_post(self, chat_id: int, message_id: int, text: str) -> bool:
        """Update text of a post only if it has not been summarized yet; resets embedding."""
        res = self._backend.execute(
            """
            UPDATE posts
            SET text = ?, embedding = NULL
            WHERE chat_id = ? AND message_id = ? AND summarized_at IS NULL;
            """,
            (text, chat_id, message_id),
        )
        return res.rowcount > 0

    def get_unsummarized_posts(self, chat_id: int | None = None) -> list[StoredPost]:
        """Return all posts collected since the previous digest/cutoff, ordered chronologically."""
        if chat_id is None:
            res = self._backend.execute(
                """
                SELECT id, chat_id, message_id, posted_at, text, message_link
                FROM posts
                WHERE summarized_at IS NULL
                ORDER BY message_id ASC, id ASC;
                """
            )
        else:
            res = self._backend.execute(
                """
                SELECT id, chat_id, message_id, posted_at, text, message_link
                FROM posts
                WHERE chat_id = ? AND summarized_at IS NULL
                ORDER BY message_id ASC, id ASC;
                """,
                (chat_id,),
            )
        return [self._row_to_post(row) for row in res.rows]

    def get_unembedded_posts(
        self,
        chat_id: int | None = None,
        limit: int = 50,
    ) -> list[StoredPost]:
        """Return posts that do not have a vector embedding yet (newest first)."""
        if chat_id is None:
            res = self._backend.execute(
                """
                SELECT id, chat_id, message_id, posted_at, text, message_link
                FROM posts
                WHERE embedding IS NULL
                ORDER BY id DESC
                LIMIT ?;
                """,
                (limit,),
            )
        else:
            res = self._backend.execute(
                """
                SELECT id, chat_id, message_id, posted_at, text, message_link
                FROM posts
                WHERE chat_id = ? AND embedding IS NULL
                ORDER BY id DESC
                LIMIT ?;
                """,
                (chat_id, limit),
            )
        return [self._row_to_post(row) for row in res.rows]

    def count_unsummarized_posts(self, chat_id: int | None = None) -> int:
        """Return how many posts are waiting for the next digest."""
        if chat_id is None:
            res = self._backend.execute(
                "SELECT COUNT(*) AS cnt FROM posts WHERE summarized_at IS NULL;"
            )
        else:
            res = self._backend.execute(
                "SELECT COUNT(*) AS cnt FROM posts WHERE chat_id = ? AND summarized_at IS NULL;",
                (chat_id,),
            )
        return int(res.rows[0]["cnt"]) if res.rows else 0

    def count_total_posts(self, chat_id: int | None = None) -> int:
        """Return total number of cached posts in the Knowledge Base."""
        if chat_id is None:
            res = self._backend.execute("SELECT COUNT(*) AS cnt FROM posts;")
        else:
            res = self._backend.execute(
                "SELECT COUNT(*) AS cnt FROM posts WHERE chat_id = ?;",
                (chat_id,),
            )
        return int(res.rows[0]["cnt"]) if res.rows else 0

    def count_embedded_posts(self, chat_id: int | None = None) -> int:
        """Return how many cached posts have vector embeddings indexed."""
        if chat_id is None:
            res = self._backend.execute(
                "SELECT COUNT(*) AS cnt FROM posts WHERE embedding IS NOT NULL;"
            )
        else:
            res = self._backend.execute(
                "SELECT COUNT(*) AS cnt FROM posts WHERE chat_id = ? AND embedding IS NOT NULL;",
                (chat_id,),
            )
        return int(res.rows[0]["cnt"]) if res.rows else 0

    def search_posts(
        self,
        query_text: str,
        query_embedding: list[float] | None,
        chat_id: int | None = None,
        top_k: int = 12,
    ) -> list[tuple[StoredPost, float]]:
        """Hybrid semantic + keyword search across all cached channel posts."""
        if chat_id is None:
            res = self._backend.execute(
                """
                SELECT id, chat_id, message_id, posted_at, text, message_link, embedding
                FROM posts
                ORDER BY id DESC;
                """
            )
        else:
            res = self._backend.execute(
                """
                SELECT id, chat_id, message_id, posted_at, text, message_link, embedding
                FROM posts
                WHERE chat_id = ?
                ORDER BY id DESC;
                """,
                (chat_id,),
            )

        query_tokens = _tokenize(query_text)
        scored: list[tuple[StoredPost, float]] = []

        for row in res.rows:
            post = self._row_to_post(row)
            vec_score = 0.0
            raw_emb = row.get("embedding")
            if query_embedding and raw_emb:
                try:
                    post_vec = decode_embedding(str(raw_emb))
                    vec_score = cosine_similarity(query_embedding, post_vec)
                except Exception:
                    vec_score = 0.0

            kw_score = 0.0
            if query_tokens:
                post_tokens = _tokenize(post.text)
                overlap = len(query_tokens & post_tokens)
                if overlap > 0:
                    kw_score = min(1.0, overlap / max(1, min(len(query_tokens), 5)))

            if query_embedding and raw_emb:
                combined = vec_score + 0.25 * kw_score
                is_relevant = vec_score >= 0.42 or kw_score >= 0.35
            else:
                combined = kw_score
                is_relevant = kw_score > 0.0

            if is_relevant:
                scored.append((post, combined))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def get_last_summary(self) -> dict[str, object] | None:
        """Return metadata about the most recent delivered digest."""
        res = self._backend.execute(
            """
            SELECT id, created_at, post_count, first_message_id, last_message_id, trigger_type
            FROM summaries
            ORDER BY id DESC
            LIMIT 1;
            """
        )
        if not res.rows:
            return None
        row = res.rows[0]
        return {
            "id": row["id"],
            "created_at": row["created_at"],
            "post_count": row["post_count"],
            "first_message_id": row["first_message_id"],
            "last_message_id": row["last_message_id"],
            "trigger_type": row["trigger_type"],
        }

    def record_summary_and_mark_posts(
        self,
        post_ids: list[int],
        content: str,
        trigger_type: str,
        first_message_id: int | None,
        last_message_id: int | None,
    ) -> int:
        """Record a digest and advance the cutoff past all included posts."""
        now_iso = _utc_now_iso()
        res = self._backend.execute(
            """
            INSERT INTO summaries (
                created_at, post_count, first_message_id, last_message_id, content, trigger_type
            )
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (now_iso, len(post_ids), first_message_id, last_message_id, content, trigger_type),
        )
        summary_id = int(res.lastrowid) if res.lastrowid is not None else 0

        chunk_size = 500
        for idx in range(0, len(post_ids), chunk_size):
            batch = post_ids[idx : idx + chunk_size]
            placeholders = ",".join("?" for _ in batch)
            self._backend.execute(
                f"""
                UPDATE posts
                SET summarized_at = ?, summary_id = ?
                WHERE id IN ({placeholders});
                """,
                [now_iso, summary_id, *batch],
            )
        return summary_id

    def mark_all_pending_as_skipped(self, chat_id: int | None = None) -> int:
        """Advance the cutoff past all pending posts without calling Gemini."""
        now_iso = _utc_now_iso()
        if chat_id is None:
            res = self._backend.execute(
                """
                UPDATE posts
                SET summarized_at = ?, summary_id = -1
                WHERE summarized_at IS NULL;
                """,
                (now_iso,),
            )
        else:
            res = self._backend.execute(
                """
                UPDATE posts
                SET summarized_at = ?, summary_id = -1
                WHERE chat_id = ? AND summarized_at IS NULL;
                """,
                (now_iso, chat_id),
            )
        return res.rowcount
