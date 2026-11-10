from app.memory.conversation_memory import ConversationMemory


def main():
    memory = ConversationMemory()

    tool_history = [
        {
            "role": "user",
            "content": "现在几点了？"
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_001",
                    "type": "function",
                    "function": {
                        "name": "get_current_time",
                        "arguments": "{}"
                    }
                }
            ]
        },
        {
            "role": "tool",
            "tool_call_id": "call_001",
            "content": "2026-11-06 18:00:00"
        },
        {
            "role": "assistant",
            "content": "现在是 18:00。"
        }
    ]

    memory.save_history("conversation_tool_test", tool_history)

    # 重新创建 Memory 对象
    memory = ConversationMemory()

    restored_history = memory.get_history("conversation_tool_test")

    print(restored_history)


if __name__ == "__main__":
    main()