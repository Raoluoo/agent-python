
import json

from app.agent.context_manager import ContextManager
from app.agent.request_budget_manager import RequestBudgetManager
from app.agent.prompt_manager import PromptManager


class Agent:
    """
    AI Agent 核心执行器。

    负责：
    1. 接收用户问题
    2. 管理对话历史和摘要
    3. 构建模型上下文
    4. 将问题和工具定义发送给模型
    5. 解析模型返回的工具调用请求
    6. 调用 ToolRegistry 执行工具
    7. 将工具结果交给模型
    8. 返回最终回答
    """

    def __init__(
            self,
            model_client,
            tool_registry,
            memory,
            summary_manager,
            context_manager=None,
            request_budget_manager=None,
            max_iterations=10,
            prompt_manager=None
    ):
        self.model_client = model_client
        self.tool_registry = tool_registry
        self.memory = memory

        # 摘要管理器
        if summary_manager is None:
            raise ValueError("必须注入 SummaryManager")

        self.summary_manager = summary_manager

        # Prompt 管理器
        self.prompt_manager = (
                prompt_manager or PromptManager(character_id="ayu")
        )

        # 上下文管理器
        self.context_manager = (
            context_manager or ContextManager(
                max_turns=10,
                max_tokens=4000
            )
        )

        # 完整请求 Token 预算管理器
        if request_budget_manager is None:
            raise ValueError("必须注入 RequestBudgetManager")

        self.request_budget_manager = request_budget_manager

        self.max_iterations = max_iterations

    def _execute_tool_call(self, tool_call):
        """
        执行模型返回的单个工具调用。
        包含参数解析、工具执行和异常处理。
        """
        tool_name = tool_call.function.name
        raw_arguments = tool_call.function.arguments or "{}"

        print(f"\n[Agent] 调用工具：{tool_name}")
        print(f"[Agent] 原始参数：{raw_arguments}")

        try:
            # 1. 解析模型返回的 JSON 参数
            arguments = json.loads(raw_arguments)

            # 2. 校验参数必须是字典
            if not isinstance(arguments, dict):
                raise ValueError("工具参数必须是 JSON 对象")

            print(f"[Agent] 解析参数：{arguments}")

            # 3. 通过注册中心执行工具
            result = self.tool_registry.execute_tool(tool_name, arguments)

            # 4. 将执行结果转换为字符串，供模型读取
            if isinstance(result, str):
                tool_result = result
            else:
                tool_result = json.dumps(
                    result,
                    ensure_ascii=False,
                    default=str
                )

            print(f"[Agent] 工具执行成功：{tool_result}")
            return tool_result

        except Exception as e:
            # 将参数解析或工具执行错误返回给模型，而不是直接中断 Agent
            error_result = {
                "success": False,
                "tool": tool_name,
                "error_type": type(e).__name__,
                "error_message": str(e)
            }

            tool_result = json.dumps(error_result, ensure_ascii=False)
            print(f"[Agent] 工具执行失败：{tool_result}")
            return tool_result

    def run(self, user_input: str, conversation_id: str):

        # 1. 检查当前会话是否需要生成摘要
        summary_generated = self.summary_manager.process_summary(
            conversation_id
        )

        if summary_generated:
            print("[Agent] 当前会话已完成摘要更新")

        # 2. 重新读取完整历史
        history = self.memory.get_history(conversation_id)

        # 3. 获取最新摘要
        summary_data = self.memory.get_summary(conversation_id)

        summary = None
        if summary_data:
            summary = summary_data.get("summary")

        # 4. 构建 System Prompt
        system_prompt = self.prompt_manager.build_system_prompt()

        # 5. 获取工具定义
        tools = self.tool_registry.get_tool_definitions()

        # 6. 计算本次请求的历史 Token 预算
        budget = self.request_budget_manager.calculate_history_budget(
            system_prompt=system_prompt,
            user_input=user_input,
            tools=tools
        )

        history_budget = budget["available_history_tokens"]

        print("\n========== Request Token Budget ==========")
        print(f"[Agent] 模型上下文窗口：{budget['context_window_tokens']}")
        print(f"[Agent] 固定消息 Token：{budget['fixed_tokens']}")
        print(f"[Agent] 工具定义 Token：{budget['tools_tokens']}")
        print(f"[Agent] 输出预留 Token：{budget['max_output_tokens']}")
        print(f"[Agent] 安全缓冲 Token：{budget['safety_margin_tokens']}")
        print(f"[Agent] 历史消息可用预算：{history_budget}")
        print("==========================================")

        # 7. 根据动态预算筛选历史，同时注入摘要
        context_messages = self.context_manager.build_context(
            history,
            max_tokens=history_budget,
            summary=summary
        )

        print(f"[Agent] 完整历史消息数：{len(history)}")
        print(f"[Agent] 本次使用的历史上下文消息数：{len(context_messages)}")
        print(f"[Agent] 当前是否存在摘要：{bool(summary)}")

        # 8. 构建当前请求的 messages
        messages = [
            {
                "role": "system",
                "content": system_prompt
            }
        ]

        messages.extend(context_messages)

        messages.append({
            "role": "user",
            "content": user_input
        })

        # 记录本轮消息的起始位置
        current_turn_start = 1 + len(context_messages)

        # 9. 执行 Agent Loop
        for iteration in range(self.max_iterations):

            print(f"\n[Agent] 第 {iteration + 1} 轮模型思考")

            # 每次调用模型之前检查完整请求预算
            try:
                request_usage = self.request_budget_manager.validate_request(
                    messages=messages,
                    tools=tools
                )

                print(
                    f"[Agent] 当前请求 Token："
                    f"{request_usage['input_tokens']}"
                )

                print(
                    f"[Agent] 剩余输入预算："
                    f"{request_usage['remaining_tokens']}"
                )

            except ValueError as e:

                # 当前请求超过预算，结束本轮
                limit_message = (
                    f"当前对话内容已经达到模型上下文预算限制，"
                    f"暂时无法继续执行。原因：{str(e)}"
                )

                print(f"[Agent] Token 预算不足：{e}")

                messages.append({
                    "role": "assistant",
                    "content": limit_message
                })

                full_history = history + messages[current_turn_start:]

                self.memory.save_history(
                    conversation_id,
                    full_history
                )

                return limit_message

            # 调用模型，并限制模型输出 Token 数量
            response = self.model_client.chat(
                messages=messages,
                tools=tools if tools else None,
                max_output_tokens=(
                    self.request_budget_manager.max_output_tokens
                )
            )

            assistant_message = response.choices[0].message
            tool_calls = assistant_message.tool_calls

            # 10. 模型不再请求工具，生成最终回答
            if not tool_calls:
                final_answer = assistant_message.content or ""

                messages.append({
                    "role": "assistant",
                    "content": final_answer
                })

                full_history = history + messages[current_turn_start:]

                self.memory.save_history(
                    conversation_id,
                    full_history
                )

                return final_answer

            # 11. 保存模型发出的工具调用请求
            messages.append({
                "role": "assistant",
                "content": assistant_message.content,
                "tool_calls": [
                    tool_call.model_dump(exclude_none=True)
                    for tool_call in tool_calls
                ]
            })

            # 12. 执行工具并记录结果
            for tool_call in tool_calls:
                tool_result = self._execute_tool_call(tool_call)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result
                })

        # 13. 超过最大循环次数时保存完整历史
        limit_message = "Agent 执行次数超过限制，请尝试简化问题。"

        messages.append({
            "role": "assistant",
            "content": limit_message
        })

        full_history = history + messages[current_turn_start:]

        self.memory.save_history(
            conversation_id,
            full_history
        )

        return limit_message
