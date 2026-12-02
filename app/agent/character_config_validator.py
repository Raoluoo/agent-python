
class CharacterConfigValidator:

    @staticmethod
    def _check_string(value, field_name: str, errors: list):
        if not isinstance(value, str):
            errors.append(f"{field_name} 必须是字符串类型")
        elif not value.strip():
            errors.append(f"{field_name} 不能为空")

    @staticmethod
    def _check_string_list(value, field_name: str, errors: list):
        if not isinstance(value, list):
            errors.append(f"{field_name} 必须是列表类型")
            return

        if not value:
            errors.append(f"{field_name} 不能为空")

        for index, item in enumerate(value):
            CharacterConfigValidator._check_string(
                item,
                f"{field_name}[{index}]",
                errors
            )

    @staticmethod
    def _check_object_list(value, field_name: str, errors: list):
        if not isinstance(value, list):
            errors.append(f"{field_name} 必须是列表类型")
            return

        if not value:
            errors.append(f"{field_name} 不能为空")

        for index, item in enumerate(value):
            item_name = f"{field_name}[{index}]"

            if not isinstance(item, dict):
                errors.append(f"{item_name} 必须是对象类型")
                continue

            for key in ("name", "description"):
                if key not in item:
                    errors.append(f"{item_name}.{key} 缺少必需字段")
                    continue

                CharacterConfigValidator._check_string(
                    item[key],
                    f"{item_name}.{key}",
                    errors
                )

    @classmethod
    def validate(cls, config: dict) -> bool:
        if not isinstance(config, dict):
            raise TypeError("角色配置必须是字典类型")

        errors = []

        # 1. 顶层基本字段
        required_top_fields = [
            "character_id",
            "basic_info",
            "personality",
            "interests",
            "dreams",
            "background",
            "speaking_style",
            "behavior_rules"
        ]

        for field in required_top_fields:
            if field not in config:
                errors.append(f"缺少必需字段：{field}")

        # 如果顶层结构不完整，先报告缺失字段
        if errors:
            raise ValueError(
                "角色配置校验失败：\n- " + "\n- ".join(errors)
            )

        cls._check_string(
            config["character_id"],
            "character_id",
            errors
        )

        # 2. basic_info
        basic_info = config["basic_info"]

        if not isinstance(basic_info, dict):
            errors.append("basic_info 必须是对象类型")
        else:
            required_fields = [
                "name",
                "age",
                "gender",
                "location",
                "identity",
                "school",
                "major"
            ]

            for field in required_fields:
                if field not in basic_info:
                    errors.append(f"basic_info 缺少必需字段：{field}")

            for field in (
                "name", "gender", "location",
                "identity", "school", "major"
            ):
                if field in basic_info:
                    cls._check_string(
                        basic_info[field],
                        f"basic_info.{field}",
                        errors
                    )

            if "age" in basic_info:
                age = basic_info["age"]

                if (
                    not isinstance(age, int)
                    or isinstance(age, bool)
                    or age <= 0
                ):
                    errors.append(
                        "basic_info.age 必须是正整数"
                    )

        # 3. personality
        personality = config["personality"]

        if not isinstance(personality, dict):
            errors.append("personality 必须是对象类型")
        else:
            for field in ("traits", "description"):
                if field not in personality:
                    errors.append(
                        f"personality 缺少必需字段：{field}"
                    )

            if "traits" in personality:
                cls._check_string_list(
                    personality["traits"],
                    "personality.traits",
                    errors
                )

            if "description" in personality:
                cls._check_string(
                    personality["description"],
                    "personality.description",
                    errors
                )

        # 4. interests 和 dreams
        cls._check_object_list(
            config["interests"],
            "interests",
            errors
        )

        cls._check_object_list(
            config["dreams"],
            "dreams",
            errors
        )

        # 5. background
        cls._check_string(
            config["background"],
            "background",
            errors
        )

        # 6. speaking_style
        speaking_style = config["speaking_style"]

        if not isinstance(speaking_style, dict):
            errors.append("speaking_style 必须是对象类型")
        else:
            for field in ("tone", "features"):
                if field not in speaking_style:
                    errors.append(
                        f"speaking_style 缺少必需字段：{field}"
                    )

            if "tone" in speaking_style:
                cls._check_string_list(
                    speaking_style["tone"],
                    "speaking_style.tone",
                    errors
                )

            if "features" in speaking_style:
                cls._check_string_list(
                    speaking_style["features"],
                    "speaking_style.features",
                    errors
                )

        # 7. behavior_rules
        cls._check_string_list(
            config["behavior_rules"],
            "behavior_rules",
            errors
        )

        if errors:
            raise ValueError(
                "角色配置校验失败：\n- " + "\n- ".join(errors)
            )

        return True
