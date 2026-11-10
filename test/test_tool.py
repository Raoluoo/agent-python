
from app.tools.time_tool import (
    get_current_time,
    GET_CURRENT_TIME_TOOL
)
from app.tools.registry import ToolRegistry


def main():

    # 1. 创建工具注册中心
    registry = ToolRegistry()

    # 2. 注册时间工具
    registry.register_tool(
        GET_CURRENT_TIME_TOOL,
        get_current_time
    )

    # 3. 获取所有工具定义
    definitions = registry.get_tool_definitions()

    print("当前注册的工具定义：")
    print(definitions)

    # 4. 执行时间工具
    result = registry.execute_tool(
        "get_current_time",
        {}
    )

    print("\n工具执行结果：")
    print(result)


if __name__ == "__main__":
    main()
