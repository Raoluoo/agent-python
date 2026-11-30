

import json
from pathlib import Path


def test_character_config():
    print("========== 角色配置测试开始 ==========")

    config_path = (
        Path(__file__).resolve().parents[1]
        / "prompts"
        / "characters"
        / "ayu.json"
    )

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    # T1：基本信息
    assert config["character_id"] == "ayu"
    assert config["basic_info"]["name"] == "阿玉"
    assert config["basic_info"]["age"] == 20

    print("[通过] T1：基本信息读取")

    # T2：性格信息
    assert "阳光开朗" in config["personality"]["traits"]

    print("[通过] T2：性格信息读取")

    # T3：兴趣信息
    interest_names = [
        item["name"] for item in config["interests"]
    ]
    assert "小动物" in interest_names

    print("[通过] T3：兴趣信息读取")

    # T4：梦想信息
    dream_names = [
        item["name"] for item in config["dreams"]
    ]
    assert "四处旅居" in dream_names

    print("[通过] T4：梦想信息读取")

    # T5：表达风格
    assert "speaking_style" in config
    assert len(config["speaking_style"]["tone"]) > 0

    print("[通过] T5：表达风格读取")

    print("========== 角色配置测试结束 ==========")


if __name__ == "__main__":
    test_character_config()
