import json


class ConversationSummarizer:
    """
    对历史对话进行摘要。
    支持首次摘要和增量摘要。
    """

    def __init__(self, model_client):
        self.model_client = model_client

    def _build_messages(
        self,
        messages: list,
        existing_summary: str | None = None
    ) -> list:
        """
        构造摘要请求。

        :param messages: 本次新增的历史消息
        :param existing_summary: 已有摘要
        :return: 模型请求消息
        """

        system_prompt = """
你是一个专业的对话历史摘要助手。

你的任务是生成和维护一份准确、简洁的对话历史摘要。

请遵守以下规则：

1. 优先保留用户明确表达的信息，不要将 AI 助手的猜测当作用户事实。
2. 保留用户的长期偏好、背景、技术能力和重要约束。
3. 保留正在进行的项目、技术架构、已完成的工作和关键决策。
4. 保留尚未解决的问题和后续计划。
5. 删除无意义的寒暄、重复内容和不重要的细节。
6. 不要编造历史对话中不存在的信息。
7. 尽量使用简洁的中文表达。
8. 只输出摘要正文，不要输出解释或其他无关内容。
"""

        history_text = json.dumps(
            messages,
            ensure_ascii=False,
            indent=2,
            default=str
        )

        if existing_summary:
            user_prompt = f"""
下面是一份已经存在的历史摘要，以及本次新增的对话记录。

请结合两部分信息，生成一份更新后的完整摘要。

处理规则：
1. 保留旧摘要中仍然有效的信息。
2. 新对话明确修正旧信息时，以最新的用户明确陈述为准。
3. 将新增的重要信息补充到摘要中。
4. 删除已经过时、被明确否定的信息。
5. 不要因为新对话没有提及某项旧信息，就直接删除它。
6. 不要重复记录相同信息。
7. 不要编造任何信息。

旧摘要：
{existing_summary}

本次新增对话：
{history_text}

请输出更新后的完整摘要。
"""
        else:
            user_prompt = f"""
请根据以下历史对话生成摘要。

历史对话：
{history_text}

请生成一份结构清晰、信息准确的摘要。
"""

        return [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]

    def summarize(
        self,
        messages: list,
        existing_summary: str | None = None
    ) -> str:
        """
        生成首次摘要或更新已有摘要。

        :param messages: 本次需要压缩的对话消息
        :param existing_summary: 已有摘要
        :return: 更新后的摘要
        """

        if not isinstance(messages, list):
            raise TypeError("messages 必须是列表类型")

        if existing_summary is not None:
            if not isinstance(existing_summary, str):
                raise TypeError("existing_summary 必须是字符串类型")

        if not messages:
            if existing_summary:
                return existing_summary
            return ""

        request_messages = self._build_messages(
            messages=messages,
            existing_summary=existing_summary
        )

        response = self.model_client.chat(
            messages=request_messages
        )

        summary = response.choices[0].message.content

        if not summary or not summary.strip():
            raise ValueError("模型未生成有效的对话摘要")

        return summary.strip()
