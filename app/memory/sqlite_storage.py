import json
import sqlite3

from pathlib import Path
from datetime import datetime


class SQLiteMemoryStorage:
    """
    SQLite 对话记忆存储层。

    负责：
    1. 初始化数据库和数据表
    2. 保存会话消息
    3. 查询会话消息
    4. 删除会话及其消息
    """

    def __init__(self, db_path=None):
        if db_path is None:
            # 定位到项目根目录
            project_root = Path(__file__).resolve().parents[2]

            # 数据库文件路径
            db_path = project_root / "data" / "agent_memory.db"

        self.db_path = Path(db_path)

        # 如果 data 目录不存在，则自动创建
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # 初始化数据表
        self._init_db()

    def _connect(self):
        """
        获取数据库连接。
        """
        conn = sqlite3.connect(self.db_path)

        # 开启外键约束
        conn.execute("PRAGMA foreign_keys = ON")

        return conn

    def _init_db(self):
        """
        初始化数据库表结构。
        """
        conn = self._connect()

        try:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS conversation (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversation_message (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT,
                    message_data TEXT NOT NULL,
                    created_at TEXT NOT NULL,

                    FOREIGN KEY (conversation_id)
                    REFERENCES conversation(conversation_id)
                    ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_message_conversation
                ON conversation_message(conversation_id, id);
                    
                CREATE TABLE IF NOT EXISTS conversation_summary (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL UNIQUE,
                    summary TEXT NOT NULL,
                    covered_until_message_id INTEGER,
                    updated_at TEXT NOT NULL,

                FOREIGN KEY (conversation_id)
                REFERENCES conversation(conversation_id)
                ON DELETE CASCADE
                );    
            """)

            conn.commit()

        finally:
            conn.close()

    def get_history(self, conversation_id: str) -> list:
        """
        获取指定会话的历史消息。
        """
        conn = self._connect()

        try:
            cursor = conn.execute("""
                SELECT message_data
                FROM conversation_message
                WHERE conversation_id = ?
                ORDER BY id ASC
            """, (conversation_id,))

            rows = cursor.fetchall()

            return [
                json.loads(row[0])
                for row in rows
            ]

        finally:
            conn.close()

    def save_history(self, conversation_id: str, messages: list):
        """
        保存指定会话的完整历史消息。

        当前采用全量替换策略：
        先删除该会话原有消息，再写入最新消息。
        """
        conn = self._connect()

        try:
            now = datetime.now().isoformat(timespec="seconds")

            # 创建或更新会话信息
            conn.execute("""
                INSERT INTO conversation (
                    conversation_id,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?)
                ON CONFLICT(conversation_id)
                DO UPDATE SET updated_at = excluded.updated_at
            """, (conversation_id, now, now))

            # 删除旧消息
            conn.execute("""
                DELETE FROM conversation_message
                WHERE conversation_id = ?
            """, (conversation_id,))

            # 写入新消息
            for message in messages:
                message_json = json.dumps(
                    message,
                    ensure_ascii=False
                )

                content = message.get("content")

                conn.execute("""
                    INSERT INTO conversation_message (
                        conversation_id,
                        role,
                        content,
                        message_data,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    conversation_id,
                    message.get("role", "unknown"),
                    content if isinstance(content, str) else None,
                    message_json,
                    now
                ))

            conn.commit()

        except Exception:
            conn.rollback()
            raise

        finally:
            conn.close()

    def clear_history(self, conversation_id: str):
        """
        删除指定会话及其全部消息。
        """
        conn = self._connect()

        try:
            conn.execute("""
                DELETE FROM conversation
                WHERE conversation_id = ?
            """, (conversation_id,))

            conn.commit()

        except Exception:
            conn.rollback()
            raise

        finally:
            conn.close()

    def save_summary(
            self,
            conversation_id: str,
            summary: str,
            covered_until_message_id: int | None = None
    ):
        """
        保存或更新指定会话的摘要。
        """

        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("summary 不能为空")

        conn = self._connect()

        try:
            now = datetime.now().isoformat(timespec="seconds")

            # 确保会话存在
            conn.execute("""
                         INSERT INTO conversation (conversation_id,
                                                   created_at,
                                                   updated_at)
                         VALUES (?, ?, ?) ON CONFLICT(conversation_id)
                DO
                         UPDATE SET updated_at = excluded.updated_at
                         """, (conversation_id, now, now))

            # 保存或更新摘要
            conn.execute("""
                         INSERT INTO conversation_summary (conversation_id,
                                                           summary,
                                                           covered_until_message_id,
                                                           updated_at)
                         VALUES (?, ?, ?, ?) ON CONFLICT(conversation_id)
                DO
                         UPDATE SET
                             summary = excluded.summary,
                             covered_until_message_id = excluded.covered_until_message_id,
                             updated_at = excluded.updated_at
                         """, (
                             conversation_id,
                             summary.strip(),
                             covered_until_message_id,
                             now
                         ))

            conn.commit()

        except Exception:
            conn.rollback()
            raise

        finally:
            conn.close()

    def get_summary(self, conversation_id: str) -> dict | None:
        """
        获取指定会话的摘要。
        """

        conn = self._connect()

        try:
            cursor = conn.execute("""
                                  SELECT summary,
                                         covered_until_message_id,
                                         updated_at
                                  FROM conversation_summary
                                  WHERE conversation_id = ?
                                  """, (conversation_id,))

            row = cursor.fetchone()

            if row is None:
                return None

            return {
                "summary": row[0],
                "covered_until_message_id": row[1],
                "updated_at": row[2]
            }

        finally:
            conn.close()

    def clear_summary(self, conversation_id: str):
        """
        删除指定会话的摘要。
        """

        conn = self._connect()

        try:
            conn.execute("""
                         DELETE
                         FROM conversation_summary
                         WHERE conversation_id = ?
                         """, (conversation_id,))

            conn.commit()

        except Exception:
            conn.rollback()
            raise

        finally:
            conn.close()