
from openai import OpenAI

from app.model.config import ModelConfig


class ModelClient:
    """
    统一模型客户端。
    负责：
    1. 获取模型配置信息
    2. 初始化模型连接
    3. 发送对话请求
    4. 返回模型响应
    """

    def __init__(self):
        # 获取当前模型配置
        config = ModelConfig.get_config()

        self.model = config["model"]

        # 检查必要配置
        if not config["base_url"]:
            raise ValueError("模型 API 地址不能为空")

        if not config["api_key"]:
            raise ValueError("模型 API Key 不能为空")

        if not self.model:
            raise ValueError("模型名称不能为空")

        # 初始化 OpenAI 兼容客户端
        self.client = OpenAI(
            base_url=config["base_url"],
            api_key=config["api_key"],
            timeout=60.0,
            max_retries=2
        )

    def chat(
            self,
            messages,
            tools=None,
            max_output_tokens=None
    ):
        params = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2
        }

        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"

        # 设置模型最大输出 Token 数量
        if max_output_tokens is not None:
            params["max_tokens"] = max_output_tokens

        response = self.client.chat.completions.create(**params)

        return response

    def chat_stream(
            self,
            messages,
            tools=None,
            max_output_tokens=None
    ):
        """
        流式聊天请求。

        :param messages: 对话上下文
        :param tools: 可选工具列表
        :param max_output_tokens: 最大输出 Token 数量
        :yield: 模型逐步生成的响应片段
        """

        params = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "stream": True
        }

        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"

        # 设置最大输出 Token 数量
        if max_output_tokens is not None:
            params["max_tokens"] = max_output_tokens

        # 发起流式请求
        stream = self.client.chat.completions.create(**params)

        # 逐段获取模型响应
        for chunk in stream:
            if not chunk.choices:
                continue

            content = chunk.choices[0].delta.content

            if content:
                yield content
