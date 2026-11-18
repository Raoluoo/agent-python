from app.agent.token_counter import TokenCounter


class SummaryTrigger:

    def __init__(
            self,
            token_counter=None,
            keep_recent_turns: int = 4,
            trigger_token_threshold: int = 4000
    ):
        """
        :param token_counter: Token 数量估算器
        :param keep_recent_turns: 保留不参与摘要的最近完整轮次数
        :param trigger_token_threshold: 触发摘要的候选消息 Token 阈值
        """
        if (
                not isinstance(keep_recent_turns, int)
                or isinstance(keep_recent_turns, bool)
                or keep_recent_turns < 0
        ):
            raise ValueError("keep_recent_turns 必须是非负整数")

        if (
                not isinstance(trigger_token_threshold, int)
                or isinstance(trigger_token_threshold, bool)
                or trigger_token_threshold <= 0
        ):
            raise ValueError("trigger_token_threshold 必须是正整数")

        self.token_counter = token_counter or TokenCounter()
        self.keep_recent_turns = keep_recent_turns
        self.trigger_token_threshold = trigger_token_threshold

    def _split_turns(self, history: list) -> list[list]:
        """
        将历史消息划分为完整对话轮次。

        规则：
        1. user 消息开启一轮对话。
        2. 下一条 user 消息表示上一轮结束。
        3. assistant 最终回答表示当前轮次完成。
        4. 工具调用和工具返回属于当前轮次。
        5. 未完成的最后一轮不参与摘要。
        """

        if not isinstance(history, list):
            raise TypeError("history 必须是列表类型")

        if not all(isinstance(message, dict) for message in history):
            raise TypeError("history 中的每条消息都必须是字典类型")

        turns = []
        current_turn = []
        turn_completed = False

        for message in history:
            role = message.get("role")

            # 遇到新的 user，说明上一轮已经结束
            if role == "user":

                if current_turn and turn_completed:
                    turns.append(current_turn)

                current_turn = [message]
                turn_completed = False

                continue

            # 当前没有 user 消息，忽略前置消息
            if not current_turn:
                continue

            current_turn.append(message)

            # assistant 消息分为工具调用和最终回答
            if role == "assistant":

                # 存在 tool_calls，说明模型还没有完成当前轮次
                if message.get("tool_calls"):
                    turn_completed = False

                # 没有 tool_calls，视为最终回答
                else:
                    turn_completed = True

        # 只保留已经完成的最后一轮
        if current_turn and turn_completed:
            turns.append(current_turn)

        return turns

    def should_trigger(
            self,
            history: list,
            covered_message_count: int = 0
    ) -> bool:
        """
        判断是否需要触发摘要。

        history:
            完整历史消息。

        covered_message_count:
            已经被摘要覆盖的消息数量。
        """

        if not isinstance(covered_message_count, int) \
                or isinstance(covered_message_count, bool) \
                or covered_message_count < 0:
            raise ValueError("covered_message_count 必须是非负整数")

        if covered_message_count > len(history):
            raise ValueError("covered_message_count 不能超过历史消息数量")

        # 划分完整对话轮次
        turns = self._split_turns(history)

        # 保留最近 N 轮
        if len(turns) <= self.keep_recent_turns:
            return False

        candidate_turns = turns[:-self.keep_recent_turns] \
            if self.keep_recent_turns > 0 else turns

        # 排除已经被摘要覆盖的消息
        candidate_messages = []
        message_index = 0

        for turn in candidate_turns:
            turn_end_index = message_index + len(turn)

            if turn_end_index > covered_message_count:
                candidate_messages.extend(
                    turn[max(0, covered_message_count - message_index):]
                )

            message_index = turn_end_index

        # 计算候选消息 Token 数量
        token_count = self.token_counter.count_messages(candidate_messages)

        return token_count >= self.trigger_token_threshold

    """
    或许需要被摘要的记录信息
    """

    def get_messages_to_summarize(
            self,
            history: list,
            covered_message_count: int = 0
    ) -> list:
        if not isinstance(history, list):
            raise TypeError("history 必须是列表类型")

        if (
                not isinstance(covered_message_count, int)
                or isinstance(covered_message_count, bool)
                or covered_message_count < 0
        ):
            raise ValueError("covered_message_count 必须是非负整数")

        if covered_message_count > len(history):
            raise ValueError("covered_message_count 不能超过历史消息数量")

        # 1. 获取完整对话轮次
        turns = self._split_turns(history)

        # 2. 计算每个完整轮次结束时的消息数量
        boundaries = [0]
        for turn in turns:
            boundaries.append(boundaries[-1] + len(turn))

        # 3. 检查摘要覆盖位置是否处于完整轮次边界
        if covered_message_count not in boundaries:
            raise ValueError("covered_message_count 必须对应完整轮次的结束位置")

        # 4. 排除最近需要保留的轮次
        if self.keep_recent_turns > 0:
            candidate_turns = turns[:-self.keep_recent_turns]
        else:
            candidate_turns = turns

        # 5. 排除已经被旧摘要覆盖的轮次
        result = []
        message_index = 0

        for turn in candidate_turns:
            turn_end_index = message_index + len(turn)

            if turn_end_index > covered_message_count:
                result.extend(turn)

            message_index = turn_end_index

        return result
