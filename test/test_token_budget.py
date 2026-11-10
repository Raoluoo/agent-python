# -*- coding: utf-8 -*-
"""
Token 预算管理测试套件（T1-T6）

通过脚本化的 Fake Model Client 模拟模型行为，无需真实 API Key 即可
完整验证 Agent 的请求预算计算、动态裁剪、工具定义计入、逐次重新计算预算
以及超预算异常捕获能力。

运行方式（在项目根目录）:
    .venv/Scripts/python.exe test/test_token_budget.py

运行后会：
  1. 在控制台打印每个用例的结果；
  2. 生成 HTML 测试报告 test/token_budget_test_report.html。
"""

import os
import sys
import io
import json
import datetime
from copy import deepcopy
from contextlib import redirect_stdout

# 确保项目根目录在 sys.path 中，使 `import app...` 可用
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.agent.agent import Agent
from app.agent.context_manager import ContextManager
from app.agent.request_budget_manager import RequestBudgetManager
from app.agent.token_counter import TokenCounter
from app.tools.registry import ToolRegistry
from app.tools.time_tool import get_current_time, GET_CURRENT_TIME_TOOL
from app.tools.calculator_tool import calculate, CALCULATOR_TOOL


# ---------------------------------------------------------------------------
# Fake Model Client & 响应对象（模拟 OpenAI SDK 的返回结构）
# ---------------------------------------------------------------------------

class FakeToolCall:
    """模拟 openai 返回的 tool_call 对象。"""

    def __init__(self, call_id, name, arguments):
        self.id = call_id
        self.function = type("F", (), {"name": name, "arguments": arguments})()

    def model_dump(self, exclude_none=True):
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.function.name,
                "arguments": self.function.arguments,
            },
        }


class FakeMessage:
    def __init__(self, content, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class FakeChoice:
    def __init__(self, message):
        self.message = message


class FakeResponse:
    def __init__(self, message):
        self.choices = [FakeChoice(message)]


class FakeModelClient:
    """脚本化模型客户端：按队列返回预置响应，并记录每次调用。"""

    def __init__(self, responses):
        self._responses = list(responses)
        self.call_count = 0
        self.calls = []  # 记录每次 chat 调用的 messages / tools

    def chat(self, messages, tools=None, max_output_tokens=None):
        self.call_count += 1
        self.calls.append({
            "messages": deepcopy(messages),
            "tools": deepcopy(tools),
        })
        if not self._responses:
            raise RuntimeError("FakeModelClient 响应队列已耗尽")
        return self._responses.pop(0)


class FakeMemory:
    """内存版记忆管理，避免依赖 SQLite 与磁盘。"""

    def __init__(self, history=None):
        self._history = deepcopy(history) if history else []

    def get_history(self, conversation_id):
        return deepcopy(self._history)

    def save_history(self, conversation_id, messages):
        self._history = deepcopy(messages)

    def clear_history(self, conversation_id):
        self._history = []


class SpyBudgetManager(RequestBudgetManager):
    """在真实预算逻辑之上记录每次计算 / 校验调用的细节。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calculate_calls = []
        self.validate_calls = []

    def calculate_history_budget(self, system_prompt, user_input, tools=None):
        result = super().calculate_history_budget(
            system_prompt=system_prompt,
            user_input=user_input,
            tools=tools,
        )
        self.calculate_calls.append({
            "user_input_len": len(user_input),
            "tools_count": len(tools) if tools else 0,
            "available_history_tokens": result["available_history_tokens"],
            "tools_tokens": result["tools_tokens"],
            "fixed_tokens": result["fixed_tokens"],
        })
        return result

    def validate_request(self, messages, tools=None):
        entry = {"attempt": True}
        self.validate_calls.append(entry)
        try:
            result = super().validate_request(messages=messages, tools=tools)
            entry["passed"] = True
            entry["input_tokens"] = result["input_tokens"]
            entry["max_input_tokens"] = result["max_input_tokens"]
            entry["remaining_tokens"] = result["remaining_tokens"]
            return result
        except ValueError as e:
            entry["passed"] = False
            entry["error"] = str(e)
            raise


# ---------------------------------------------------------------------------
# 测试辅助
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = "你是一个专业的AI助手。需要获取实时信息时，请使用提供的工具。"
NORMAL_USER_INPUT = "请告诉我中国的首都是哪里？"


def build_registry(include_big_tool=False):
    registry = ToolRegistry()
    registry.register_tool(GET_CURRENT_TIME_TOOL, get_current_time)
    registry.register_tool(CALCULATOR_TOOL, calculate)
    if include_big_tool:
        def big_responder():
            return "数据" * 1500  # 约 3000 Token 的超长文本

        BIG_TOOL = {
            "type": "function",
            "function": {
                "name": "big_responder",
                "description": "返回一个很大的文本串，用于测试超长上下文。",
                "parameters": {"type": "object", "properties": {},
                               "required": []},
            },
        }
        registry.register_tool(BIG_TOOL, big_responder)
    return registry


def build_agent(budget_params, model_responses, memory, registry,
                context_max_turns=20):
    budget_manager = SpyBudgetManager(**budget_params)
    agent = Agent(
        model_client=FakeModelClient(model_responses),
        tool_registry=registry,
        memory=memory,
        context_manager=ContextManager(max_turns=context_max_turns),
        request_budget_manager=budget_manager,
    )
    return agent, budget_manager, agent.model_client


def count_seeded_markers(messages):
    """统计模型请求中携带的历史标记数量（用于验证动态裁剪）。"""
    count = 0
    indices = []
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
        if isinstance(content, str) and "HISTORY_MARKER_" in content:
            count += 1
            # 提取标记编号，便于判断保留的是“最近”的历史
            idx = content.split("HISTORY_MARKER_")[1][:1]
            try:
                indices.append(int(idx))
            except ValueError:
                pass
    return count, sorted(indices)


# ---------------------------------------------------------------------------
# 六个测试用例
# ---------------------------------------------------------------------------

def test_T1_normal_question():
    """T1 普通问题：正常计算请求预算并回答。"""
    registry = build_registry()
    agent, bm, mc = build_agent(
        budget_params=dict(context_window_tokens=64000,
                           max_output_tokens=4096,
                           safety_margin_tokens=1000),
        model_responses=[FakeResponse(
            FakeMessage(content="中国的首都是北京。", tool_calls=None))],
        memory=FakeMemory(),
        registry=registry,
    )

    captured = io.StringIO()
    with redirect_stdout(captured):
        answer = agent.run(user_input=NORMAL_USER_INPUT,
                           conversation_id="T1")

    checks = []
    checks.append(("预算已计算（calculate_history_budget 被调用）",
                   f"调用 {len(bm.calculate_calls)} 次", len(bm.calculate_calls) == 1))
    checks.append(("每次请求前都校验预算（validate_request 被调用）",
                   f"调用 {len(bm.validate_calls)} 次", len(bm.validate_calls) == 1))
    checks.append(("实际向模型发起请求",
                   f"{mc.call_count} 次", mc.call_count == 1))
    checks.append(("返回正常文本答案（非工具驱动）",
                   repr(answer), answer == "中国的首都是北京。"))

    budget_block = ""
    for line in captured.getvalue().splitlines():
        if "Request Token Budget" in line or "历史消息可用预算" in line \
                or "工具定义 Token" in line or "固定消息 Token" in line \
                or "输出预留 Token" in line or "安全缓冲 Token" in line \
                or "模型上下文窗口" in line or "====" in line:
            budget_block += line + "\n"

    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": (f"预算计算详情:\n{budget_block}"
                     f"返回答案: {answer}"),
    }


def test_T2_multi_turn_pruning():
    """T2 多轮对话：历史消息是否根据动态预算裁剪。"""
    # 构造 8 轮历史，每轮 user+assistant，内容带可识别标记
    history = []
    for i in range(8):
        history.append({
            "role": "user",
            "content": f"HISTORY_MARKER_{i} 用户第{i}轮的问题：" + ("请教我" * 40),
        })
        history.append({
            "role": "assistant",
            "content": f"HISTORY_MARKER_{i} 助手第{i}轮的回答：" + ("知识讲解" * 60),
        })

    # 每轮含 user+assistant 两条带标记消息，共 8 轮 = 16 条
    total_markers = 16
    results = {}

    # 大窗口：预算充足，应保留全部历史
    reg_big = build_registry()
    mem_big = FakeMemory(history)
    agent_big, bm_big, mc_big = build_agent(
        budget_params=dict(context_window_tokens=64000,
                           max_output_tokens=2000,
                           safety_margin_tokens=500),
        model_responses=[FakeResponse(
            FakeMessage(content="已结合全部历史回答。", tool_calls=None))],
        memory=mem_big,
        registry=reg_big,
    )
    with redirect_stdout(io.StringIO()):
        agent_big.run(user_input="基于以上对话，请总结。",
                      conversation_id="T2_big")
    big_count, big_idx = count_seeded_markers(mc_big.calls[0]["messages"])

    # 小窗口：预算紧张，应裁剪掉较早的历史
    reg_small = build_registry()
    mem_small = FakeMemory(history)
    agent_small, bm_small, mc_small = build_agent(
        budget_params=dict(context_window_tokens=4000,
                           max_output_tokens=2000,
                           safety_margin_tokens=500),
        model_responses=[FakeResponse(
            FakeMessage(content="已基于最近历史回答。", tool_calls=None))],
        memory=mem_small,
        registry=reg_small,
    )
    with redirect_stdout(io.StringIO()):
        agent_small.run(user_input="基于以上对话，请总结。",
                        conversation_id="T2_small")
    small_count, small_idx = count_seeded_markers(mc_small.calls[0]["messages"])

    checks = []
    checks.append(("大窗口下保留全部历史（8 轮标记）",
                   f"保留 {big_count}/{total_markers}", big_count == total_markers))
    checks.append(("小窗口下发生裁剪（保留数 < 总数）",
                   f"保留 {small_count}/{total_markers}",
                   small_count < total_markers))
    checks.append(("裁剪后保留的是最近的历史（最早标记被丢弃）",
                   f"小窗口保留标记索引 {small_idx}",
                   bool(small_idx) and min(small_idx) > 0))

    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": (f"大窗口(context=64000) 保留历史标记数: {big_count}\n"
                     f"小窗口(context=4000) 保留历史标记数: {small_count}\n"
                     f"小窗口保留的标记索引(最早->最近): {small_idx}\n"
                     f"-> 动态预算越小，可纳入的历史越少，且保留最近轮次。"),
    }


def test_T3_long_input_reduces_budget():
    """T3 输入较长的问题：历史预算是否随输入长度增加而减少。"""
    tc = TokenCounter()
    mgr = RequestBudgetManager(context_window_tokens=16000,
                               max_output_tokens=2000,
                               safety_margin_tokens=500)
    tools = [GET_CURRENT_TIME_TOOL, CALCULATOR_TOOL]

    short = "请帮我查一下现在的时间。"
    long = short * 30  # 明显更长

    b_short = mgr.calculate_history_budget(system_prompt=SYSTEM_PROMPT,
                                           user_input=short, tools=tools)
    b_long = mgr.calculate_history_budget(system_prompt=SYSTEM_PROMPT,
                                          user_input=long, tools=tools)

    diff = (b_short["available_history_tokens"]
            - b_long["available_history_tokens"])
    expected_diff = tc.count_text(long) - tc.count_text(short)

    checks = []
    checks.append(("长输入的历史预算 < 短输入的历史预算",
                   f"短={b_short['available_history_tokens']} / "
                   f"长={b_long['available_history_tokens']}",
                   b_long["available_history_tokens"]
                   < b_short["available_history_tokens"]))
    checks.append(("预算减少量精确等于输入长度增加的 Token 数",
                   f"实际减少 {diff} / 理论增加 {expected_diff}",
                   diff == expected_diff))
    checks.append(("历史预算始终为正（仍可容纳部分历史）",
                   f"{b_long['available_history_tokens']}",
                   b_long["available_history_tokens"] > 0))

    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": (f"短输入可用历史预算: {b_short['available_history_tokens']}\n"
                     f"长输入可用历史预算: {b_long['available_history_tokens']}\n"
                     f"减少 Token 数: {diff} （等于输入文本增加量 {expected_diff}）"),
    }


def test_T4_tools_counted_in_budget():
    """T4 多个工具定义：工具定义是否计入请求预算。"""
    mgr = RequestBudgetManager(context_window_tokens=16000,
                               max_output_tokens=2000,
                               safety_margin_tokens=500)

    b0 = mgr.calculate_history_budget(system_prompt=SYSTEM_PROMPT,
                                     user_input=NORMAL_USER_INPUT, tools=[])
    b1 = mgr.calculate_history_budget(system_prompt=SYSTEM_PROMPT,
                                     user_input=NORMAL_USER_INPUT,
                                     tools=[GET_CURRENT_TIME_TOOL])
    b2 = mgr.calculate_history_budget(system_prompt=SYSTEM_PROMPT,
                                     user_input=NORMAL_USER_INPUT,
                                     tools=[GET_CURRENT_TIME_TOOL,
                                            CALCULATOR_TOOL])

    checks = []
    checks.append(("无工具时工具 Token = 0",
                   f"{b0['tools_tokens']}", b0["tools_tokens"] == 0))
    checks.append(("有 1 个工具时工具 Token > 0（工具定义计入预算）",
                   f"{b1['tools_tokens']}", b1["tools_tokens"] > 0))
    checks.append(("工具越多，工具 Token 越大",
                   f"1工具={b1['tools_tokens']} / 2工具={b2['tools_tokens']}",
                   b2["tools_tokens"] > b1["tools_tokens"]))
    checks.append(("工具越多，可用历史预算越小",
                   f"0工具={b0['available_history_tokens']} / "
                   f"1工具={b1['available_history_tokens']} / "
                   f"2工具={b2['available_history_tokens']}",
                   b1["available_history_tokens"] < b0["available_history_tokens"]
                   and b2["available_history_tokens"] < b1["available_history_tokens"]))

    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": (f"0 工具 -> tools_tokens={b0['tools_tokens']}, "
                     f"可用历史={b0['available_history_tokens']}\n"
                     f"1 工具 -> tools_tokens={b1['tools_tokens']}, "
                     f"可用历史={b1['available_history_tokens']}\n"
                     f"2 工具 -> tools_tokens={b2['tools_tokens']}, "
                     f"可用历史={b2['available_history_tokens']}"),
    }


def test_T5_two_tool_calls_recalculate():
    """T5 连续调用两个工具：每次模型请求前是否重新计算预算。"""
    registry = build_registry()
    agent, bm, mc = build_agent(
        budget_params=dict(context_window_tokens=64000,
                           max_output_tokens=4096,
                           safety_margin_tokens=1000),
        model_responses=[
            # 第一次请求：模型要求同时调用两个工具
            FakeResponse(FakeMessage(
                content=None,
                tool_calls=[
                    FakeToolCall("call_1", "calculate",
                                 '{"a": 100, "b": 200, "operator": "+"}'),
                    FakeToolCall("call_2", "get_current_time", "{}"),
                ])),
            # 第二次请求：工具结果回收后给出最终答案
            FakeResponse(FakeMessage(
                content="100 加 200 等于 300，当前时间已获取。",
                tool_calls=None)),
        ],
        memory=FakeMemory(),
        registry=registry,
    )

    with redirect_stdout(io.StringIO()):
        answer = agent.run(user_input="请先算 100+200，再告诉我现在的时间。",
                           conversation_id="T5")

    v0 = bm.validate_calls[0] if len(bm.validate_calls) > 0 else {}
    v1 = bm.validate_calls[1] if len(bm.validate_calls) > 1 else {}

    checks = []
    checks.append(("模型被调用 2 次（1 次返回工具调用 + 1 次返回答案）",
                   f"{mc.call_count} 次", mc.call_count == 2))
    checks.append(("每次请求前都重新校验预算（validate_request 调用 2 次）",
                   f"{len(bm.validate_calls)} 次", len(bm.validate_calls) == 2))
    checks.append(("第二次校验的输入 Token > 第一次（已含工具结果，预算重算）",
                   f"第1次={v0.get('input_tokens')} / 第2次={v1.get('input_tokens')}",
                   v1.get("input_tokens", 0) > v0.get("input_tokens", 0)))
    checks.append(("最终返回正常文本答案",
                   repr(answer), "300" in answer))

    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": (f"validate_request 调用次数: {len(bm.validate_calls)}\n"
                     f"第1次请求输入 Token: {v0.get('input_tokens')}\n"
                     f"第2次请求输入 Token: {v1.get('input_tokens')} "
                     f"(含两个工具的执行结果，预算重新计算)\n"
                     f"模型 chat 调用次数: {mc.call_count}"),
    }


def test_T6_exceed_budget_caught():
    """T6 超出 Token 预算：是否能够捕获异常，避免发送超限请求。"""
    registry = build_registry(include_big_tool=True)
    agent, bm, mc = build_agent(
        budget_params=dict(context_window_tokens=2000,
                           max_output_tokens=500,
                           safety_margin_tokens=200),
        model_responses=[
            # 第一次请求：模型要求调用会返回超大结果的工具
            FakeResponse(FakeMessage(
                content=None,
                tool_calls=[FakeToolCall("call_big", "big_responder", "{}")])),
            # 第二次请求：本应发出，但会因超限被拦截，不会真正调用
            FakeResponse(FakeMessage(
                content="不应到达这里。", tool_calls=None)),
        ],
        memory=FakeMemory(),
        registry=registry,
    )

    with redirect_stdout(io.StringIO()):
        answer = agent.run(user_input="请返回一段超长数据。",
                           conversation_id="T6")

    validate_count = len(bm.validate_calls)
    second_failed = (validate_count >= 2
                     and bm.validate_calls[1].get("passed") is False)

    checks = []
    checks.append(("预算校验共触发 2 次（每次模型请求前各一次）",
                   f"{validate_count} 次", validate_count == 2))
    checks.append(("第二次校验被判定超限并抛出异常",
                   f"passed={bm.validate_calls[1].get('passed') if validate_count >= 2 else 'N/A'}",
                   second_failed))
    checks.append(("超限请求未被发出（模型只被调用 1 次，第 2 次被拦截）",
                   f"{mc.call_count} 次", mc.call_count == 1))
    checks.append(("异常被 Agent 捕获并返回预算提示而非崩溃",
                   repr(answer), "预算" in answer))

    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": (f"validate_request 次数: {validate_count} "
                     f"(第2次 passed={bm.validate_calls[1].get('passed') if validate_count >= 2 else 'N/A'})\n"
                     f"模型 chat 实际调用次数: {mc.call_count} "
                     f"(超限的第 2 次请求未被发送)\n"
                     f"Agent 返回: {answer}"),
    }


# ---------------------------------------------------------------------------
# 执行 & 报告生成
# ---------------------------------------------------------------------------

TESTS = [
    ("T1", "普通问题", "正常计算请求预算并回答", test_T1_normal_question),
    ("T2", "多轮对话", "历史消息是否根据动态预算裁剪", test_T2_multi_turn_pruning),
    ("T3", "输入较长的问题", "历史预算是否随输入长度增加而减少", test_T3_long_input_reduces_budget),
    ("T4", "多个工具定义", "工具定义是否计入请求预算", test_T4_tools_counted_in_budget),
    ("T5", "连续调用两个工具", "每次模型请求前是否重新计算预算", test_T5_two_tool_calls_recalculate),
    ("T6", "超出 Token 预算", "是否能够捕获异常，避免发送超限请求", test_T6_exceed_budget_caught),
]


def run_all():
    results = []
    for tid, title, focus, fn in TESTS:
        try:
            r = fn()
        except Exception as e:
            import traceback
            r = {
                "status": "FAIL",
                "checks": [("执行未捕获异常", repr(e), False)],
                "evidence": traceback.format_exc(),
            }
        r["id"] = tid
        r["title"] = title
        r["focus"] = focus
        results.append(r)
    return results


def render_html(results):
    passed = sum(1 for r in results if r["status"] == "PASS")
    total = len(results)
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    rows = ""
    for r in results:
        color = "#2e7d32" if r["status"] == "PASS" else "#c62828"
        checks_html = ""
        for desc, val, ok in r["checks"]:
            c = "✅" if ok else "❌"
            checks_html += (
                f"<tr><td style='padding:4px 8px'>{c}</td>"
                f"<td style='padding:4px 8px'>{desc}</td>"
                f"<td style='padding:4px 8px;color:#444;font-size:13px'>{val}</td></tr>"
            )
        rows += f"""
        <div style="border:1px solid #e0e0e0;border-radius:8px;margin:14px 0;overflow:hidden">
          <div style="background:#f5f7fa;padding:10px 14px;display:flex;justify-content:space-between;align-items:center">
            <div><b style="font-size:15px">{r['id']} · {r['title']}</b>
                 <span style="color:#666;font-size:13px">（重点检查：{r['focus']}）</span></div>
            <span style="color:{color};font-weight:700">{r['status']}</span>
          </div>
          <div style="padding:6px 14px">
            <table style="border-collapse:collapse;width:100%">{checks_html}</table>
            <div style="margin-top:8px;padding:8px 10px;background:#fafafa;border-left:3px solid #90caf9;
                        font-family:Consolas,monospace;font-size:12px;white-space:pre-wrap;color:#333">{r['evidence']}</div>
          </div>
        </div>"""

    summary_color = "#2e7d32" if passed == total else "#c62828"
    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>Token 预算管理测试报告</title></head>
<body style="font-family:-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;
             background:#f0f2f5;color:#222;max-width:920px;margin:0 auto;padding:24px">
  <h1 style="font-size:22px;margin-bottom:4px">Token 预算管理测试报告</h1>
  <div style="color:#666;font-size:13px">生成时间：{now} ｜ 测试对象：agent-python 请求预算系统</div>
  <div style="margin:16px 0;padding:14px 18px;background:{summary_color};color:#fff;border-radius:8px;
              font-size:16px;font-weight:600">通过 {passed} / {total} 个用例</div>
  {rows}
  <div style="margin-top:18px;color:#888;font-size:12px">
    说明：本套测试使用脚本化 Fake Model Client 模拟模型行为，无需真实 API，
    完整覆盖预算计算、动态裁剪、工具计入、逐次重算与超预算异常捕获。
  </div>
</body></html>"""
    return html


def main():
    results = run_all()
    passed = sum(1 for r in results if r["status"] == "PASS")
    total = len(results)

    print("=" * 60)
    print("Token 预算管理测试套件（T1-T6）")
    print("=" * 60)
    for r in results:
        print(f"[{r['status']}] {r['id']} {r['title']}")
        for desc, val, ok in r["checks"]:
            print(f"    {'OK ' if ok else 'ERR'} {desc}: {val}")
    print("=" * 60)
    print(f"结果：通过 {passed}/{total}")

    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "token_budget_test_report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(render_html(results))
    print(f"HTML 报告已生成：{report_path}")


if __name__ == "__main__":
    main()
