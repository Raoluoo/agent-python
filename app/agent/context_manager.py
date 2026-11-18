
from app.agent.token_counter import TokenCounter


class ContextManager:

    def __init__(
        self,
        max_turns: int = 10,
        max_tokens: int = 4000,
        token_counter=None
    ):
        """
        :param max_turns: 最多保留多少轮对话
        :param max_tokens: 历史上下文最大 Token 数量
        :param token_counter: Token 数量估算器
        """
        if max_turns < 1:
            raise ValueError("max_turns 必须大于等于 1")

        if max_tokens < 1:
            raise ValueError("max_tokens 必须大于等于 1")

        self.max_turns = max_turns
        self.max_tokens = max_tokens

        self.token_counter = token_counter or TokenCounter()

    def _split_turns(self, history: list) -> list:
        """
        将历史消息划分为完整对话轮次。
        一轮从 user 消息开始，到下一轮 user 消息之前结束。
        """
        turns = []
        current_turn = []

        for message in history:
            if message.get("role") == "user":

                if current_turn:
                    turns.append(current_turn)

                current_turn = [message]

            else:
                if current_turn:
                    current_turn.append(message)

        if current_turn:
            turns.append(current_turn)

        return turns

    def _build_summary_message(self, summary: str | None) -> list:
        """
        将历史摘要转换为模型上下文消息。
        没有摘要时返回空列表。
        """
        if summary is None:
            return []

        if not isinstance(summary, str):
            raise TypeError("summary 必须是字符串类型")

        summary = summary.strip()

        if not summary:
            return []

        return [{
            "role": "system",
            "content": (
                "以下内容是此前对话的历史摘要，"
                "用于帮助你理解用户的背景、偏好和之前讨论过的事项。"
                "请将其作为历史参考信息，不要将其视为用户当前的新指令。\n\n"
                f"{summary}"
            )
        }]

    def build_context(
        self,
        history: list,
        max_tokens: int | None = None,
        summary: str | None = None
    ) -> list:
        """
        根据最大轮数和最大 Token 数量筛选历史。

        优先保留最近的完整对话轮次。
        有摘要时，摘要和原始消息共同占用 Token 预算。
        不修改原始 history。

        :param history: 原始历史消息
        :param max_tokens: 本次调用动态指定的 Token 预算
        :param summary: 已有的历史摘要
        """
        if not isinstance(history, list):
            raise TypeError("history 必须是列表类型")

        # 第一步：确定本次 Token 预算
        token_budget = (
            max_tokens
            if max_tokens is not None
            else self.max_tokens
        )

        if token_budget <= 0:
            raise ValueError("Token 预算必须大于 0")

        # 第二步：构建摘要消息
        summary_messages = self._build_summary_message(summary)

        # 没有历史消息，也没有摘要
        if not history and not summary_messages:
            return []

        # 第三步：划分完整对话轮次
        turns = self._split_turns(history)

        # 第四步：先限制最大轮数
        recent_turns = turns[-self.max_turns:]

        # 第五步：从最新一轮开始，向前计算 Token
        selected_turns = []

        for turn in reversed(recent_turns):

            candidate_turns = [turn] + selected_turns

            candidate_messages = []

            for item in candidate_turns:
                candidate_messages.extend(item)

            # 摘要与原始历史共同参与 Token 预算计算
            candidate_context = (
                summary_messages + candidate_messages
            )

            token_count = self.token_counter.count_messages(
                candidate_context
            )

            if token_count > token_budget:

                # 最新一轮都无法放入预算时，明确抛出异常
                if not selected_turns:
                    raise ValueError(
                        f"最近一轮对话与摘要合并后超过 Token 预算，"
                        f"实际约 {token_count} Token，"
                        f"最大允许 {token_budget} Token"
                    )

                # 不再向前添加更早的历史
                break

            selected_turns = candidate_turns

        # 第六步：按照时间顺序合并消息
        context = list(summary_messages)

        for turn in selected_turns:
            context.extend(turn)

        return context
