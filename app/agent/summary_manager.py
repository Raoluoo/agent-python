
class SummaryManager:
    def __init__(
        self,
        memory,
        summary_trigger,
        summarizer
    ):
        if memory is None:
            raise ValueError("必须注入 ConversationMemory")

        if summary_trigger is None:
            raise ValueError("必须注入 SummaryTrigger")

        if summarizer is None:
            raise ValueError("必须注入 ConversationSummarizer")

        self.memory = memory
        self.summary_trigger = summary_trigger
        self.summarizer = summarizer

    def process_summary(self, conversation_id: str) -> bool:

        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("conversation_id 不能为空")

        # 1. 获取完整对话历史
        history = self.memory.get_history(conversation_id)

        # 2. 获取已有摘要
        summary_data = self.memory.get_summary(conversation_id)

        # 3. 提取旧摘要和已覆盖消息数量
        existing_summary = None
        covered_message_count = 0

        if summary_data:
            existing_summary = summary_data.get("summary")
            covered_message_count = summary_data.get(
                "covered_message_count", 0
            )

        # 4. 判断是否需要触发摘要
        if not self.summary_trigger.should_trigger(
            history=history,
            covered_message_count=covered_message_count
        ):
            return False

        # 5. 获取本次需要摘要的消息
        messages_to_summarize = (
            self.summary_trigger.get_messages_to_summarize(
                history=history,
                covered_message_count=covered_message_count
            )
        )

        if not messages_to_summarize:
            return False

        # 6. 生成新摘要
        new_summary = self.summarizer.summarize(
            messages=messages_to_summarize,
            existing_summary=existing_summary
        )

        # 7. 计算新的摘要覆盖数量
        new_covered_message_count = (
            covered_message_count + len(messages_to_summarize)
        )

        # 8. 保存新摘要
        self.memory.save_summary(
            conversation_id=conversation_id,
            summary=new_summary,
            covered_message_count=new_covered_message_count
        )

        return True
