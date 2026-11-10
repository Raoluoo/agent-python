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