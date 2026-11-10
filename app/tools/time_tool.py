
from datetime import datetime


def get_current_time():
    """
    获取当前系统时间。
    """
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S")


# 提供给大模型识别的工具定义
GET_CURRENT_TIME_TOOL = {
    "type": "function",
    "function": {
        "name": "get_current_time",
        "description": "获取当前系统的日期和时间。当用户询问现在几点、今天日期或当前时间时使用。",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    }
}
