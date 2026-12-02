
import json
from copy import deepcopy
from pathlib import Path

from app.agent.character_config_validator import CharacterConfigValidator


def load_ayu_config():
    config_path = (
        Path(__file__).resolve().parents[1]
        / "prompts"
        / "characters"
        / "ayu.json"
    )

    with open(config_path, "r", encoding="utf-8") as file:
        return json.load(file)


def test_character_config_validator():
    print("========== CharacterConfigValidator 测试开始 ==========")

    config = load_ayu_config()

    # T1：正常配置
    assert CharacterConfigValidator.validate(config) is True
    print("[通过] T1：正常角色配置")

    # T2：缺少顶层字段
    test_config = deepcopy(config)
    del test_config["personality"]

    try:
        CharacterConfigValidator.validate(test_config)
        assert False, "缺少字段时应该抛出 ValueError"
    except ValueError as e:
        assert "personality" in str(e)

    print("[通过] T2：缺少必需字段")

    # T3：年龄类型错误
    test_config = deepcopy(config)
    test_config["basic_info"]["age"] = "二十岁"

    try:
        CharacterConfigValidator.validate(test_config)
        assert False, "年龄类型错误时应该抛出 ValueError"
    except ValueError as e:
        assert "basic_info.age" in str(e)

    print("[通过] T3：字段类型错误")

    # T4：性格标签不是列表
    test_config = deepcopy(config)
    test_config["personality"]["traits"] = "阳光开朗"

    try:
        CharacterConfigValidator.validate(test_config)
        assert False, "性格标签类型错误时应该抛出 ValueError"
    except ValueError as e:
        assert "personality.traits" in str(e)

    print("[通过] T4：列表类型错误")

    # T5：兴趣对象缺少 description
    test_config = deepcopy(config)
    test_config["interests"][0].pop("description")

    try:
        CharacterConfigValidator.validate(test_config)
        assert False, "兴趣对象缺少字段时应该抛出 ValueError"
    except ValueError as e:
        assert "description" in str(e)

    print("[通过] T5：对象列表字段缺失")

    # T6：根配置不是字典
    try:
        CharacterConfigValidator.validate([])
        assert False, "根配置类型错误时应该抛出 TypeError"
    except TypeError:
        pass

    print("[通过] T6：根配置类型错误")

    print("========== CharacterConfigValidator 测试结束 ==========")


if __name__ == "__main__":
    test_character_config_validator()
