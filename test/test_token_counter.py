
from app.agent.token_counter import TokenCounter


counter = TokenCounter()

# 1. 测试普通文本
text = "你好，我正在学习如何开发自己的 AI Agent。"

text_tokens = counter.count_text(text)

print("普通文本：", text)
print("普通文本 Token 数量：", text_tokens)


# 2. 测试普通消息
message = {
    "role": "user",
    "content": "帮我计算 1 + 2 等于多少？"
}

message_tokens = counter.count_message(message)

print("\n单条消息 Token 数量：", message_tokens)


# 3. 测试工具调用消息
tool_message = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "id": "call_001",
            "type": "function",
            "function": {
                "name": "calculate",
                "arguments": '{"a":1,"b":2,"operator":"+"}'
            }
        }
    ]
}

tool_tokens = counter.count_message(tool_message)

print("\n工具调用消息 Token 数量：", tool_tokens)


# 4. 测试完整消息列表
messages = [
    {
        "role": "system",
        "content": "你是一个专业的AI助手。"
    },
    message,
    {
        "role": "assistant",
        "content": "1 + 2 = 3"
    }
]

total_tokens = counter.count_messages(messages)

print("\n完整消息列表 Token 数量：", total_tokens)


# 5. 基础校验
assert text_tokens > 0
assert message_tokens > 0
assert tool_tokens > 0
assert total_tokens > 0

print("\n所有 Token Counter 测试通过！")
