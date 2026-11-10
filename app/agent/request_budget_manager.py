
import json

from app.agent.token_counter import TokenCounter


class RequestBudgetManager:
    """
    完整请求 Token 预算管理器。

    负责：
    1. 统计 System Prompt 和当前用户问题的 Token
    2. 统计工具定义的 Token
    3. 预留模型输出 Token
    4. 预留安全缓冲 Token
    5. 计算历史对话可使用的 Token 预算
    """

    def __init__(
        self,
        context_window_tokens: int,
        max_output_tokens: int = 2000,
        safety_margin_tokens: int = 500,
        token_counter=None
    ):
        if context_window_tokens <= 0:
            raise ValueError("上下文窗口大小必须大于 0")

        if max_output_tokens < 0:
            raise ValueError("输出 Token 预留不能小于 0")

        if safety_margin_tokens < 0:
            raise ValueError("安全缓冲 Token 不能小于 0")

        self.context_window_tokens = context_window_tokens
        self.max_output_tokens = max_output_tokens
        self.safety_margin_tokens = safety_margin_tokens

        self.token_counter = token_counter or TokenCounter()

    def calculate_history_budget(
        self,
        system_prompt: str,
        user_input: str,
        tools: list | None = None
    ) -> dict:
        """
        根据完整请求计算历史对话可使用的 Token 预算。
        """

        # 1. 统计 System Prompt 和当前用户问题
        fixed_messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_input
            }
        ]

        fixed_tokens = self.token_counter.count_messages(
            fixed_messages
        )

        # 2. 统计工具定义 Token
        tools_tokens = self._count_tools_tokens(tools)

        # 3. 计算预留 Token
        reserved_tokens = (
            self.max_output_tokens
            + self.safety_margin_tokens
        )

        # 4. 计算历史对话可用 Token
        available_history_tokens = (
            self.context_window_tokens
            - fixed_tokens
            - tools_tokens
            - reserved_tokens
        )

        # 5. 检查预算是否合理
        if available_history_tokens <= 0:
            raise ValueError(
                "当前请求的固定 Token 和预留 Token "
                "已经超过模型上下文窗口，无法容纳历史对话。"
            )

        return {
            "context_window_tokens": self.context_window_tokens,
            "fixed_tokens": fixed_tokens,
            "tools_tokens": tools_tokens,
            "max_output_tokens": self.max_output_tokens,
            "safety_margin_tokens": self.safety_margin_tokens,
            "available_history_tokens": available_history_tokens
        }

    def _count_tools_tokens(self, tools: list | None = None) -> int:
        """统计工具定义的 Token 数量。"""

        if not tools:
            return 0

        tools_json = json.dumps(
            tools,
            ensure_ascii=False,
            separators=(",", ":")
        )

        return self.token_counter.count_text(tools_json)

    def validate_request(
            self,
            messages: list,
            tools: list | None = None
    ) -> dict:
        """
        检查完整模型请求是否满足 Token 预算。

        messages：当前实际准备发送给模型的消息
        tools：本次请求使用的工具定义
        """

        # 1. 统计当前消息 Token
        messages_tokens = self.token_counter.count_messages(
            messages
        )

        # 2. 统计工具定义 Token
        tools_tokens = self._count_tools_tokens(tools)

        # 3. 计算当前输入 Token
        input_tokens = messages_tokens + tools_tokens

        # 4. 计算允许使用的最大输入 Token
        max_input_tokens = (
                self.context_window_tokens
                - self.max_output_tokens
                - self.safety_margin_tokens
        )

        # 5. 判断当前请求是否超过预算
        if input_tokens > max_input_tokens:
            raise ValueError(
                f"当前模型请求超过 Token 预算，"
                f"输入约 {input_tokens} Token，"
                f"最大允许 {max_input_tokens} Token"
            )

        return {
            "messages_tokens": messages_tokens,
            "tools_tokens": tools_tokens,
            "input_tokens": input_tokens,
            "max_input_tokens": max_input_tokens,
            "remaining_tokens": max_input_tokens - input_tokens
        }
