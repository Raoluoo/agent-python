from app.agent.agent import Agent
from app.model.client import ModelClient
from app.tools.registry import ToolRegistry
from app.agent.context_manager import ContextManager
from app.agent.request_budget_manager import RequestBudgetManager

from app.tools.time_tool import (
    get_current_time,
    GET_CURRENT_TIME_TOOL
)

from app.tools.calculator_tool import (
    calculate,
    CALCULATOR_TOOL
)

from app.memory.conversation_memory import ConversationMemory


def main():
    # 初始化模型客户端
    model_client = ModelClient()

    # 初始化工具注册中心
    registry = ToolRegistry()

    # 注册时间工具
    registry.register_tool(
        GET_CURRENT_TIME_TOOL,
        get_current_time
    )

    # 注册计算器工具
    registry.register_tool(
        CALCULATOR_TOOL,
        calculate
    )

    # 初始化请求预算管理器
    request_budget_manager = RequestBudgetManager(
        context_window_tokens=64000,
        max_output_tokens=4096,
        safety_margin_tokens=1000
    )
    # 初始化记忆管理器
    memory = ConversationMemory()

    # 创建 Agent
    agent = Agent(
        model_client=model_client,
        tool_registry=registry,
        memory=memory,
        context_manager=ContextManager(max_turns=10),
        request_budget_manager=request_budget_manager
    )

    # 当前会话 ID
    conversation_id = "test_conversation_001"

    print("========== Agent 对话开始 ==========")
    print("输入 exit 退出，输入 clear 清空当前会话。")

    while True:
        user_input = input("\n用户：").strip()

        if user_input.lower() == "exit":
            break

        if user_input.lower() == "clear":
            memory.clear_history(conversation_id)
            print("当前会话记忆已清空。")
            continue

        if not user_input:
            continue

        result = agent.run(
            user_input=user_input,
            conversation_id=conversation_id
        )

        print("\nAgent：", result)


if __name__ == "__main__":
    main()