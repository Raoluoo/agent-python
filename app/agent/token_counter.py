
import json
import tiktoken


class TokenCounter:
    """
    Token 数量估算器。

    使用 tiktoken 对文本进行分词，
    估算消息列表的 Token 数量。
    """

    def __init__(self, encoding_name="cl100k_base"):
        """
        :param encoding_name: Tokenizer 编码名称
        """
        self.encoding = tiktoken.get_encoding(encoding_name)

    def count_text(self, text: str) -> int:
        """
        计算普通文本的 Token 数量。
        """
        if not text:
            return 0

        return len(self.encoding.encode(str(text)))

    def count_message(self, message: dict) -> int:
        """
        估算单条消息的 Token 数量。

        除了 content，还统计其他消息字段，
        例如 tool_calls、tool_call_id 等。
        """
        if not isinstance(message, dict):
            raise TypeError("message 必须是字典类型")

        token_count = 4  # 消息结构的近似额外开销

        for key, value in message.items():
            if value is None:
                continue

            if isinstance(value, str):
                token_count += self.count_text(value)

            elif isinstance(value, (dict, list)):
                json_text = json.dumps(
                    value,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    default=str
                )
                token_count += self.count_text(json_text)

            else:
                token_count += self.count_text(str(value))

        return token_count

    def count_messages(self, messages: list) -> int:
        """
        估算整个消息列表的 Token 数量。
        """
        if not isinstance(messages, list):
            raise TypeError("messages 必须是列表类型")

        token_count = 2  # 整个消息列表的近似额外开销

        for message in messages:
            token_count += self.count_message(message)

        return token_count
