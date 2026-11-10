from app.tools.calculator_tool import (
    calculate,
    CALCULATOR_TOOL
)


def main():
    print("========== 计算器工具测试 ==========")

    # 测试加法
    print("10 + 5 =", calculate(10, 5, "+"))

    # 测试减法
    print("10 - 5 =", calculate(10, 5, "-"))

    # 测试乘法
    print("10 * 5 =", calculate(10, 5, "*"))

    # 测试除法
    print("10 / 5 =", calculate(10, 5, "/"))

    # 测试异常
    try:
        calculate(10, 0, "/")
    except ValueError as e:
        print("异常测试：", e)

    # 查看工具定义
    print("\n========== 工具定义 ==========")
    print(CALCULATOR_TOOL)


if __name__ == "__main__":
    main()