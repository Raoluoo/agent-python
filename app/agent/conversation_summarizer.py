import json


class ConversationSummarizer:
    """
    对历史对话进行摘要。
    负责将较长的对话历史压缩成简洁的摘要文本。
    """

    def __init__(self, model_client):
        """
        :param model_client: 统一模型客户端 ModelClient
        """
        self.model_client = model_client

    def _build_messages(self, messages: list) -> list:
        """
        构造发送给模型的摘要请求。
        """

        system_prompt = """
你是一个专业的对话历史摘要助手。

你的任务是将用户与 AI 助手之间的历史对话压缩成一份简洁、准确的摘要。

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

    def summarize(self, messages: list) -> str:
        """
        对历史对话生成摘要。

        :param messages: 需要压缩的历史消息
        :return: 摘要文本
        """

        if not isinstance(messages, list):
            raise TypeError("messages 必须是列表类型")

        if not messages:
            return ""

        request_messages = self._build_messages(messages)

        response = self.model_client.chat(
            messages=request_messages
        )

        summary = response.choices[0].message.content

        if not summary or not summary.strip():
            raise ValueError("模型未生成有效的对话摘要")

        return summary.strip()