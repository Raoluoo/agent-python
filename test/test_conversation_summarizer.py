from app.agent.conversation_summarizer import ConversationSummarizer
from app.model.client import ModelClient


def main():
    model_client = ModelClient()

    summarizer = ConversationSummarizer(
        model_client=model_client
    )

    messages = [
        {
            "role": "user",
            "content": "我是一名Java后端开发者，有三年多工作经验。"
        },
        {
            "role": "assistant",
            "content": "了解，你有Java后端开发经验。"
        },
        {
            "role": "user",
            "content": "我正在学习Python，想开发自己的AI Agent。"
        },
        {
            "role": "assistant",
            "content": "可以从工具调用、Memory和上下文管理开始。"
        },
        {
            "role": "user",
            "content": "我已经实现了时间工具、计算器工具、SQLite会话记忆和Token预算管理。"
        },
        {
            "role": "assistant",
            "content": "接下来可以考虑实现上下文压缩。"
        }
    ]

    print("========== ConversationSummarizer 测试开始 ==========")

    summary = summarizer.summarize(messages)

    print("\n生成的摘要：")
    print(summary)

    print("\n========== 测试结束 ==========")


if __name__ == "__main__":
    main()