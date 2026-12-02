
import json
from pathlib import Path
from app.agent.character_config_validator import CharacterConfigValidator


class PromptManager:

    def __init__(
        self,
        character_id: str,
        prompt_dir: str | Path | None = None
    ):
        if not isinstance(character_id, str) or not character_id.strip():
            raise ValueError("character_id 不能为空")

        if prompt_dir is None:
            self.prompt_dir = (
                Path(__file__).resolve().parents[2] / "prompts"
            )
        else:
            self.prompt_dir = Path(prompt_dir)

        self.character_id = character_id.strip()

        self.character_path = (
            self.prompt_dir
            / "characters"
            / f"{self.character_id}.json"
        )

        self.system_template_path = (
            self.prompt_dir
            / "templates"
            / "system_template.md"
        )

        self.character_template_path = (
            self.prompt_dir
            / "templates"
            / "character_template.md"
        )

    def _load_json(self, file_path: Path) -> dict:
        if not file_path.exists():
            raise FileNotFoundError(
                f"JSON 配置文件不存在：{file_path}"
            )

        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise TypeError("角色配置必须是 JSON 对象")

        return data

    def _load_template(self, file_path: Path) -> str:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Prompt 模板不存在：{file_path}"
            )

        content = file_path.read_text(encoding="utf-8").strip()

        if not content:
            raise ValueError(
                f"Prompt 模板内容不能为空：{file_path}"
            )

        return content


    def _build_template_variables(self, config: dict) -> dict:
        basic_info = config["basic_info"]
        personality = config["personality"]
        speaking_style = config["speaking_style"]

        # 基本信息
        variables = {
            "name": basic_info["name"],
            "age": basic_info["age"],
            "gender": basic_info["gender"],
            "location": basic_info["location"],
            "identity": basic_info["identity"],
            "school": basic_info["school"],
            "major": basic_info["major"]
        }

        # 性格特点
        variables["personality_traits"] = self._format_list(
            personality["traits"]
        )

        variables["personality_description"] = (
            personality["description"]
        )

        # 兴趣爱好
        variables["interests"] = self._format_objects(
            config["interests"]
        )

        # 人生梦想
        variables["dreams"] = self._format_objects(
            config["dreams"]
        )

        # 背景
        variables["background"] = config["background"]

        # 表达风格
        variables["speaking_tone"] = self._format_list(
            speaking_style["tone"]
        )

        variables["speaking_features"] = self._format_list(
            speaking_style["features"]
        )

        # 行为约束
        variables["behavior_rules"] = self._format_list(
            config["behavior_rules"]
        )

        return variables

    @staticmethod
    def _format_list(items: list) -> str:
        return "\n".join(f"- {item}" for item in items)

    @staticmethod
    def _format_objects(items: list) -> str:
        return "\n".join(
            f"- {item['name']}：{item['description']}"
            for item in items
        )

    def _render_template(
        self,
        template: str,
        variables: dict
    ) -> str:
        try:
            return template.format_map(variables)
        except KeyError as e:
            raise ValueError(
                f"Prompt 模板缺少对应变量：{e}"
            ) from e

    def build_system_prompt(self) -> str:
        # 1. 读取角色配置
        character_config = self._load_json(self.character_path)

        # 2. 校验角色配置
        CharacterConfigValidator.validate(character_config)

        # 3. 读取系统模板
        system_template = self._load_template(
            self.system_template_path
        )

        # 4. 读取角色模板
        character_template = self._load_template(
            self.character_template_path
        )

        # 5. 转换模板变量
        variables = self._build_template_variables(character_config)

        # 6. 渲染角色模板
        character_prompt = self._render_template(
            character_template,
            variables
        )

        # 7. 组合最终 Prompt
        return f"{system_template}\n\n{character_prompt}"