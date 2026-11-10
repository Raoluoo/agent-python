
from typing import Callable, Any


class ToolRegistry:
    """
    Agent 工具注册中心。

    负责：
    1. 注册工具
    2. 获取所有工具定义
    3. 根据工具名称执行对应函数
    """

    def __init__(self):
        # 保存工具名称、工具定义和实际执行函数
        self.tools = {}

    def register_tool(
            self,
            tool_definition: dict,
            tool_function: Callable
    ):
        """
        注册工具。

        :param tool_definition: 提供给大模型的工具定义
        :param tool_function: 实际执行的 Python 函数
        """

        # 获取工具名称
        function_info = tool_definition.get("function", {})
        tool_name = function_info.get("name")

        if not tool_name:
            raise ValueError("工具名称不能为空")

        if tool_name in self.tools:
            raise ValueError(f"工具已经注册：{tool_name}")

        # 保存工具信息
        self.tools[tool_name] = {
            "definition": tool_definition,
            "function": tool_function
        }

    def get_tool_definitions(self) -> list:
        """
        获取所有工具定义，供大模型调用。

        :return: 工具定义列表
        """
        return [
            tool["definition"]
            for tool in self.tools.values()
        ]

    def execute_tool(
            self,
            tool_name: str,
            arguments: dict | None = None
    ) -> Any:
        """
        根据工具名称执行对应函数。

        :param tool_name: 工具名称
        :param arguments: 工具参数
        :return: 工具执行结果
        """

        if tool_name not in self.tools:
            raise ValueError(f"未注册的工具：{tool_name}")

        if arguments is None:
            arguments = {}

        if not isinstance(arguments, dict):
            raise TypeError("工具参数必须是字典类型")

        # 获取实际执行函数
        tool_function = self.tools[tool_name]["function"]

        # 执行 Python 函数并返回结果
        return tool_function(**arguments)
