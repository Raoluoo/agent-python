
from app.agent.prompt_manager import PromptManager


def test_prompt_manager():
    print("========== PromptManager 测试开始 ==========")

    manager = PromptManager(
        character_id="ayu"
    )

    # T1：读取并生成最终 Prompt
    prompt = manager.build_system_prompt()

    assert isinstance(prompt, str)
    assert len(prompt) > 0

    print("[通过] T1：最终 Prompt 生成测试")

    # T2：基本信息替换
    assert "阿玉" in prompt
    assert "20" in prompt
    assert "女性" in prompt

    print("[通过] T2：基本信息替换测试")

    # T3：性格信息替换
    assert "阳光开朗" in prompt
    assert "积极乐观" in prompt

    print("[通过] T3：性格信息替换测试")

    # T4：兴趣和梦想替换
    assert "小动物" in prompt
    assert "豆豆" in prompt
    assert "自由职业者" in prompt

    print("[通过] T4：兴趣和梦想替换测试")

    # T5：表达风格和行为规范
    assert "自然" in prompt
    assert "不要将角色的梦想描述为已经发生的事实" in prompt

    print("[通过] T5：表达风格和行为规范测试")

    # T6：系统模板内容
    assert "工具使用规范" in prompt

    print("[通过] T6：系统模板组合测试")

    # 输出最终 Prompt，方便人工检查
    print("\n========== 最终 System Prompt ==========")
    print(prompt)

    print("\n========== PromptManager 测试结束 ==========")


if __name__ == "__main__":
    test_prompt_manager()
