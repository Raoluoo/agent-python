from copy import deepcopy

from app.memory.sqlite_storage import SQLiteMemoryStorage


class ConversationMemory:
    """
    对话记忆管理器。

    负责：
    1. 获取指定会话的历史消息
    2. 保存指定会话的历史消息
    3. 清空指定会话的历史消息
    """

    def __init__(self, storage=None):
        # 默认使用 SQLite 存储
        self.storage = storage or SQLiteMemoryStorage()

    def get_history(self, conversation_id: str) -> list:
        """
        获取指定会话的历史消息。
        """
        history = self.storage.get_history(conversation_id)
        return deepcopy(history)

    def save_history(self, conversation_id: str, messages: list):
        """
        保存指定会话的历史消息。
        """
        self.storage.save_history(
            conversation_id,
            deepcopy(messages)
        )

    def clear_history(self, conversation_id: str):
        """
        清空指定会话的历史消息。
        """
        self.storage.clear_history(conversation_id)

    def get_summary(self, conversation_id: str) -> dict | None:
        """
        获取指定会话的摘要。
        """
        return self.storage.get_summary(conversation_id)

    def save_summary(
            self,
            conversation_id: str,
            summary: str,
            covered_message_count: int | None = None
    ):
        """
        保存或更新指定会话的摘要。
        """
        self.storage.save_summary(
            conversation_id=conversation_id,
            summary=summary,
            covered_message_count=covered_message_count
        )

    def clear_summary(self, conversation_id: str):
        """
        清除指定会话的摘要。
        """
        self.storage.clear_summary(conversation_id)