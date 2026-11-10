from app.memory.sqlite_storage import SQLiteMemoryStorage


def main():
    storage = SQLiteMemoryStorage(
        db_path="data/test_summary.db"
    )

    conversation_id = "summary_test_001"

    print("========== SQLite 摘要存储测试开始 ==========")

    # T1：保存摘要
    print("\nT1：首次保存摘要")

    storage.save_summary(
        conversation_id=conversation_id,
        summary="用户是一名Java后端开发者。",
        covered_until_message_id=10
    )

    result = storage.get_summary(conversation_id)
    print(result)

    assert result is not None
    assert result["summary"] == "用户是一名Java后端开发者。"
    assert result["covered_until_message_id"] == 10

    # T2：更新摘要
    print("\nT2：更新已有摘要")

    storage.save_summary(
        conversation_id=conversation_id,
        summary="用户是一名Java后端开发者，正在学习Python。",
        covered_until_message_id=20
    )

    result = storage.get_summary(conversation_id)

    assert result["summary"] == "用户是一名Java后端开发者，正在学习Python。"
    assert result["covered_until_message_id"] == 20

    # T3：不同会话隔离
    print("\nT3：不同会话隔离")

    other_id = "summary_test_002"

    assert storage.get_summary(other_id) is None

    # T4：清除指定摘要
    print("\nT4：清除摘要")

    storage.clear_summary(conversation_id)

    assert storage.get_summary(conversation_id) is None

    print("\nT1-T4 全部测试通过。")


if __name__ == "__main__":
    main()