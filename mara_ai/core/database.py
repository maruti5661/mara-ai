import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from mara_ai.core.config import Settings, get_settings


class Database:
    def __init__(self, settings: Settings | None = None) -> None:
        self._database_url = (settings or get_settings()).database_url
        self._database_path = self._path_from_url(self._database_url)
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @staticmethod
    def _path_from_url(database_url: str) -> Path:
        prefix = "sqlite:///"
        if not database_url.startswith(prefix):
            raise ValueError("MARA_DATABASE_URL must use the sqlite:/// scheme.")
        database_path = database_url[len(prefix):]
        if not database_path:
            raise ValueError("MARA_DATABASE_URL must include a database file path.")
        if database_path == ":memory:":
            raise ValueError("MARA_DATABASE_URL must point to a persistent SQLite file.")
        return Path(database_path)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self._database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    system_prompt TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    sources TEXT,
                    mode TEXT,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id) ON DELETE CASCADE
                );
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(messages)")
            }
            if "sources" not in columns:
                connection.execute("ALTER TABLE messages ADD COLUMN sources TEXT")
            if "mode" not in columns:
                connection.execute("ALTER TABLE messages ADD COLUMN mode TEXT")

    def create_conversation(
        self,
        conversation_id: str,
        title: str,
        system_prompt: str,
        timestamp: str,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO conversations (id, title, system_prompt, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conversation_id, title[:40], system_prompt, timestamp, timestamp),
            )
            connection.execute(
                """
                INSERT INTO messages (conversation_id, role, content, timestamp)
                VALUES (?, 'system', ?, ?)
                """,
                (conversation_id, system_prompt, timestamp),
            )

    def get_conversation(self, conversation_id: str) -> dict[str, str] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT id, title, system_prompt, created_at, updated_at
                FROM conversations WHERE id = ?
                """,
                (conversation_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def update_system_prompt(
        self,
        conversation_id: str,
        system_prompt: str,
        timestamp: str,
    ) -> bool:
        with self._connect() as connection:
            result = connection.execute(
                """
                UPDATE conversations
                SET system_prompt = ?, updated_at = ?
                WHERE id = ?
                """,
                (system_prompt, timestamp, conversation_id),
            )
            if result.rowcount == 0:
                return False
            connection.execute(
                """
                UPDATE messages
                SET content = ?, timestamp = ?
                WHERE id = (
                    SELECT id FROM messages
                    WHERE conversation_id = ? AND role = 'system'
                    ORDER BY id LIMIT 1
                )
                """,
                (system_prompt, timestamp, conversation_id),
            )
        return True

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        timestamp: str,
        sources: list[dict[str, object]] | None = None,
        mode: str | None = None,
    ) -> None:
        with self._connect() as connection:
            if role == "user":
                connection.execute(
                    """
                    UPDATE conversations
                    SET title = ?
                    WHERE id = ?
                      AND NOT EXISTS (
                          SELECT 1 FROM messages
                          WHERE conversation_id = ? AND role = 'user'
                      )
                    """,
                    (content.strip()[:40] or content[:40], conversation_id, conversation_id),
                )
            connection.execute(
                """
                INSERT INTO messages
                    (conversation_id, role, content, timestamp, sources, mode)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    role,
                    content,
                    timestamp,
                    json.dumps(sources, ensure_ascii=False) if sources is not None else None,
                    mode,
                ),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (timestamp, conversation_id),
            )

    def get_messages(self, conversation_id: str) -> list[dict[str, str]] | None:
        with self._connect() as connection:
            exists = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if exists is None:
                return None
            rows = connection.execute(
                """
                SELECT role, content, timestamp, sources, mode FROM messages
                WHERE conversation_id = ? ORDER BY id
                """,
                (conversation_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def rename_conversation(
        self, conversation_id: str, title: str, timestamp: str
    ) -> bool:
        with self._connect() as connection:
            result = connection.execute(
                """
                UPDATE conversations SET title = ?, updated_at = ?
                WHERE id = ?
                """,
                (title[:80], timestamp, conversation_id),
            )
        return result.rowcount > 0

    def get_document_contexts(self) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT conversation_id, content FROM messages
                WHERE role = 'system' AND content LIKE '[MARA_DOCUMENT_CONTEXT]%'
                ORDER BY id
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def list_conversations(self, query: str | None = None) -> list[dict[str, str]]:
        search_sql = ""
        parameters: tuple[str, ...] = ()
        if query:
            escaped_query = (
                query.replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            search_sql = "WHERE title LIKE ? ESCAPE '\\' COLLATE NOCASE"
            parameters = (f"%{escaped_query}%",)
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT id, title, created_at, updated_at
                FROM conversations {search_sql}
                ORDER BY updated_at DESC, id DESC
                """,
                parameters,
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._connect() as connection:
            result = connection.execute(
                "DELETE FROM conversations WHERE id = ?", (conversation_id,)
            )
        return result.rowcount > 0
