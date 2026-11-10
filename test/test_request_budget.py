
from app.agent.request_budget_manager import RequestBudgetManager
from app.tools.time_tool import GET_CURRENT_TIME_TOOL
from app.tools.calculator_tool import CALCULATOR_TOOL


def test_request_budget():
    manager = RequestBudgetManager(
        context_window_tokens=16000,
        max_output_tokens=2000,
        safety_margin_tokens=500
    )

    system_prompt = "你是一个专业的AI助手。需要获取实时信息时，请使用提供的工具。"

    user_input = "帮我查询现在的时间，并计算 100 * 200。"

    tools = [
        GET_CURRENT_TIME_TOOL,
        CALCULATOR_TOOL
    ]

    budget = manager.calculate_history_budget(
        system_prompt=system_prompt,
        user_input=user_input,
        tools=tools
    )

    print("\n========== Token 预算统计 ==========")

    for key, value in budget.items():
        print(f"{key}: {value}")

    print("====================================")

    # 验证预算计算
    assert budget["available_history_tokens"] > 0

    expected = (
        budget["context_window_tokens"]
        - budget["fixed_tokens"]
        - budget["tools_tokens"]
        - budget["max_output_tokens"]
        - budget["safety_margin_tokens"]
    )

    assert budget["available_history_tokens"] == expected

    print("\nToken 预算测试通过！")


if __name__ == "__main__":
    test_request_budget()
