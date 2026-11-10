from openai import (
    AuthenticationError,
    PermissionDeniedError,
    NotFoundError,
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    APIStatusError,
    OpenAIError
)

from app.model.client import ModelClient


def main():
    try:
        model_client = ModelClient()

        messages = [
            {
                "role": "system",
                "content": "你是一个专业的AI助手。"
            },
            {
                "role": "user",
                "content": "你好，请介绍一下你自己。"
            }
        ]

        response = model_client.chat(messages)

        print("模型回复：")
        print(response.choices[0].message.content)

    except AuthenticationError:
        print("模型调用失败：API Key 无效，请检查配置。")

    except PermissionDeniedError:
        print("模型调用失败：当前 API Key 没有访问模型的权限。")

    except NotFoundError:
        print("模型调用失败：API 地址或模型名称可能不正确。")

    except RateLimitError:
        print("模型调用失败：请求频率过高或 API 额度不足。")

    except APITimeoutError:
        print("模型调用失败：请求超时，请稍后重试。")

    except APIConnectionError:
        print("模型调用失败：无法连接模型服务，请检查网络。")

    except APIStatusError as e:
        print(f"模型服务返回错误，HTTP 状态码：{e.status_code}")
        print(f"错误详情：{e.response.text}")

    except OpenAIError as e:
        print(f"模型 SDK 发生异常：{e}")

    except ValueError as e:
        print(f"模型配置错误：{e}")

    except Exception as e:
        print(f"发生未预期异常：{type(e).__name__}: {e}")

def test_stream():
    model_client = ModelClient()

    messages = [
        {
            "role": "system",
            "content": "你是一个专业的AI助手。"
        },
        {
            "role": "user",
            "content": "请介绍一下Java后端开发。"
        }
    ]

    print("模型回答：")

    for content in model_client.chat_stream(messages):
        print(content, end="", flush=True)

    print()


if __name__ == "__main__":
    test_stream()