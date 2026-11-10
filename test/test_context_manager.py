
from copy import deepcopy

from app.agent.context_manager import ContextManager


def create_history(turn_count=5):
    """构造指定轮数的普通对话历史。"""
    history = []

    for i in range(turn_count):
        history.append({
            "role": "user",
            "content": f"第{i + 1}轮用户问题。" * 30
        })

        history.append({
            "role": "assistant",
            "content": f"第{i + 1}轮助手回答。" * 30
        })

    return history


def flatten_turns(turns):
    """将多轮对话展开成消息列表。"""
    messages = []

    for turn in turns:
        messages.extend(turn)

    return messages


def split_test_turns(history):
    """按照 user 消息划分测试轮次。"""
    turns = []
    current_turn = []

    for message in history:
        if message["role"] == "user":
            if current_turn:
                turns.append(current_turn)

            current_turn = [message]
        else:
            current_turn.append(message)

    if current_turn:
        turns.append(current_turn)

    return turns


def test_default_budget():
    """T1：不传入动态预算，使用默认预算。"""
    history = create_history(5)
    turns = split_test_turns(history)

    manager = ContextManager(
        max_turns=10,
        max_tokens=4000
    )

    # 将默认预算设置为最近两轮的实际估算 Token 数
    expected_context = flatten_turns(turns[-2:])

    default_budget = manager.token_counter.count_messages(
        expected_context
    )

    manager.max_tokens = default_budget

    context = manager.build_context(history)

    assert context == expected_context

    print("[通过] T1：默认 Token 预算测试")


def test_large_dynamic_budget():
    """T2：传入较大的动态预算，保留更多历史。"""
    history = create_history(5)
    turns = split_test_turns(history)

    manager = ContextManager(
        max_turns=10,
        max_tokens=500
    )

    # 预算足够容纳全部历史
    large_budget = manager.token_counter.count_messages(history)

    context = manager.build_context(
        history,
        max_tokens=large_budget
    )

    assert context == history

    print("[通过] T2：较大动态预算测试")


def test_small_dynamic_budget():
    """T3：传入较小的动态预算，只保留最近一轮。"""
    history = create_history(5)
    turns = split_test_turns(history)

    manager = ContextManager(
        max_turns=10,
        max_tokens=4000
    )

    latest_turn = turns[-1]

    small_budget = manager.token_counter.count_messages(
        latest_turn
    )

    context = manager.build_context(
        history,
        max_tokens=small_budget
    )

    actual_tokens = manager.token_counter.count_messages(context)

    assert context == latest_turn
    assert actual_tokens <= small_budget

    print("[通过] T3：较小动态预算测试")


def test_latest_turn_exceeds_budget():
    """T4：最新一轮超过预算，应该抛出 ValueError。"""
    history = create_history(5)
    turns = split_test_turns(history)

    manager = ContextManager(
        max_turns=10,
        max_tokens=4000
    )

    latest_turn = turns[-1]

    latest_tokens = manager.token_counter.count_messages(
        latest_turn
    )

    try:
        manager.build_context(
            history,
            max_tokens=latest_tokens - 1
        )

        raise AssertionError("预期抛出 ValueError，但没有抛出")

    except ValueError as e:
        print("[通过] T4：最新一轮超过预算测试")
        print("异常信息：", e)


def test_history_unchanged():
    """T5：检查构建上下文时是否修改了原始历史。"""
    history = create_history(5)

    original_history = deepcopy(history)

    manager = ContextManager(
        max_turns=10,
        max_tokens=1000
    )

    manager.build_context(
        history,
        max_tokens=1000
    )

    assert history == original_history

    print("[通过] T5：原始历史不被修改测试")


def test_tool_call_turn_integrity():
    """T6：检查工具调用及工具结果是否作为完整轮次保留。"""

    history = [
        {
            "role": "user",
            "content": "帮我查询当前时间。"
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
            "content": "2026-11-09 15:00:00"
        },
        {
            "role": "assistant",
            "content": "当前时间是 2026-11-09 15:00:00。"
        }
    ]

    manager = ContextManager(
        max_turns=10,
        max_tokens=4000
    )

    budget = manager.token_counter.count_messages(history)

    context = manager.build_context(
        history,
        max_tokens=budget
    )

    assert context == history

    # 检查 tool_calls 和 tool 结果都存在
    assert any(
        message.get("tool_calls")
        for message in context
    )

    assert any(
        message["role"] == "tool"
        for message in context
    )

    print("[通过] T6：工具调用完整性测试")


if __name__ == "__main__":
    print("\n========== ContextManager 测试开始 ==========\n")

    test_default_budget()
    test_large_dynamic_budget()
    test_small_dynamic_budget()
    test_latest_turn_exceeds_budget()
    test_history_unchanged()
    test_tool_call_turn_integrity()

    print("\n========== 全部测试完成 ==========")
