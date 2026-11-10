import operator as op


# 运算符与实际计算函数的映射关系
_OPERATIONS = {
    "+": op.add,
    "-": op.sub,
    "*": op.mul,
    "/": op.truediv
}


def calculate(a: float, b: float, operator: str):
    """
    执行两个数字之间的四则运算。

    :param a: 第一个数字
    :param b: 第二个数字
    :param operator: 运算符
    :return: 运算结果
    """

    # 检查运算符是否合法
    if operator not in _OPERATIONS:
        raise ValueError(f"不支持的运算符：{operator}")

    # 检查除数是否为 0
    if operator == "/" and b == 0:
        raise ValueError("除数不能为 0")

    # 执行计算
    result = _OPERATIONS[operator](a, b)

    return result

CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "执行两个数字之间的基本四则运算，支持加法、减法、乘法和除法。",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {
                    "type": "number",
                    "description": "第一个数字"
                },
                "b": {
                    "type": "number",
                    "description": "第二个数字"
                },
                "operator": {
                    "type": "string",
                    "enum": ["+", "-", "*", "/"],
                    "description": "数学运算符"
                }
            },
            "required": ["a", "b", "operator"]
        }
    }
}