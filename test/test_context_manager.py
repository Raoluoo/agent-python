# -*- coding: utf-8 -*-
"""
ContextManager 测试套件（T1-T15）

测试对象：app/agent/context_manager.py 的 ContextManager.build_context。

覆盖内容：
- T1~T6：原有行为（默认/大/小预算、最新一轮超预算异常、原始历史不修改、工具调用链完整性）。
- T7~T15：新增的“历史摘要（summary）”相关场景
  （不传摘要兼容性、摘要 system 消息、摘要+最近N轮组合、摘要占用预算、
   摘要+最新一轮超预算异常、仅摘要无历史、工具链完整性、原始历史不修改、summary 类型错误）。

运行方式（在项目根目录）:
    .venv/Scripts/python.exe test/test_context_manager.py

运行后会生成 HTML 测试报告 test/context_manager_report.html。
"""

import os
import sys
import datetime
from copy import deepcopy

# 确保项目根目录在 sys.path 中，使 `import app...` 可用
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.agent.context_manager import ContextManager


# ---------------------------------------------------------------------------
# 测试辅助
# ---------------------------------------------------------------------------

def create_history(turn_count=5):
    """构造指定轮数的普通对话历史（每轮：user + assistant）。"""
    history = []
    for i in range(turn_count):
        history.append({
            "role": "user",
            "content": f"第{i + 1}轮用户问题。" * 30
        })
        history.append({
            "role": "assistant",
            "content": f"第{i + 1}轮助手回答。" * 30
        })
    return history


def flatten_turns(turns):
    """将多轮对话展开成消息列表。"""
    messages = []
    for turn in turns:
        messages.extend(turn)
    return messages


def split_test_turns(history):
    """按照 user 消息划分测试轮次。"""
    turns = []
    current_turn = []
    for message in history:
        if message["role"] == "user":
            if current_turn:
                turns.append(current_turn)
            current_turn = [message]
        else:
            current_turn.append(message)
    if current_turn:
        turns.append(current_turn)
    return turns


# ---------------------------------------------------------------------------
# T1~T6：原有行为（无摘要）
# ---------------------------------------------------------------------------

def test_T1_default_budget():
    """T1 默认预算：不传动态预算时，保留最近两轮。"""
    history = create_history(5)
    turns = split_test_turns(history)
    manager = ContextManager(max_turns=10, max_tokens=4000)

    expected_context = flatten_turns(turns[-2:])
    default_budget = manager.token_counter.count_messages(expected_context)
    manager.max_tokens = default_budget

    context = manager.build_context(history)

    checks = []
    checks.append(("未传入动态 max_tokens", "使用 manager.max_tokens 作为预算", True))
    checks.append(("返回结果等于最近两轮",
                   f"len={len(context)}，期望={len(expected_context)}",
                   context == expected_context))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": f"默认预算≈{default_budget} Token；返回 {len(context)} 条消息，等于最近两轮。",
    }


def test_T2_large_dynamic_budget():
    """T2 较大动态预算：保留全部历史。"""
    history = create_history(5)
    manager = ContextManager(max_turns=10, max_tokens=500)
    large_budget = manager.token_counter.count_messages(history)

    context = manager.build_context(history, max_tokens=large_budget)

    checks = []
    checks.append(("传入足够大的动态预算",
                   f"预算={large_budget} Token", True))
    checks.append(("保留全部历史消息",
                   f"len={len(context)}，历史={len(history)}",
                   context == history))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": f"预算={large_budget}，context 与原始 history 完全一致。",
    }


def test_T3_small_dynamic_budget():
    """T3 较小动态预算：只保留最近一轮且不超过预算。"""
    history = create_history(5)
    manager = ContextManager(max_turns=10, max_tokens=4000)
    latest_turn = split_test_turns(history)[-1]
    small_budget = manager.token_counter.count_messages(latest_turn)

    context = manager.build_context(history, max_tokens=small_budget)
    actual_tokens = manager.token_counter.count_messages(context)

    checks = []
    checks.append(("仅保留最近一轮",
                   f"len={len(context)}，最近一轮={len(latest_turn)}",
                   context == latest_turn))
    checks.append(("实际 Token 不超过预算",
                   f"实际≈{actual_tokens}，预算={small_budget}",
                   actual_tokens <= small_budget))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": f"小预算={small_budget}，context 恰为最近一轮，实际 Token={actual_tokens}。",
    }


def test_T4_latest_turn_exceeds_budget():
    """T4 最新一轮超过预算：抛出 ValueError。"""
    history = create_history(5)
    manager = ContextManager(max_turns=10, max_tokens=4000)
    latest_turn = split_test_turns(history)[-1]
    latest_tokens = manager.token_counter.count_messages(latest_turn)

    checks = []
    try:
        manager.build_context(history, max_tokens=latest_tokens - 1)
        checks.append(("应抛出异常但未抛", "未抛出 ValueError", False))
        ok = False
    except ValueError as e:
        checks.append(("最新一轮超过预算抛出 ValueError",
                       f"异常信息：{e}", True))
        ok = True
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": f"预算={latest_tokens - 1} < 最新一轮 {latest_tokens} Token，触发 ValueError。",
    }


def test_T5_history_unchanged():
    """T5 原始历史不被修改（无摘要）。"""
    history = create_history(5)
    original_history = deepcopy(history)
    manager = ContextManager(max_turns=10, max_tokens=1000)
    manager.build_context(history, max_tokens=1000)

    checks = []
    checks.append(("构建上下文后原始 history 不变",
                   "deepcopy 比对一致" if history == original_history else "已改变!",
                   history == original_history))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": "build_context 仅做裁剪引用，未就地修改传入的 history 列表。",
    }


def test_T6_tool_call_turn_integrity():
    """T6 工具调用及结果作为完整轮次保留（无摘要）。"""
    history = [
        {"role": "user", "content": "帮我查询当前时间。"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "call_001", "type": "function",
                         "function": {"name": "get_current_time", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_001", "content": "2026-11-09 15:00:00"},
        {"role": "assistant", "content": "当前时间是 2026-11-09 15:00:00。"},
    ]
    manager = ContextManager(max_turns=10, max_tokens=4000)
    budget = manager.token_counter.count_messages(history)

    context = manager.build_context(history, max_tokens=budget)

    checks = []
    checks.append(("整段历史被完整保留",
                   f"len={len(context)}，历史={len(history)}",
                   context == history))
    checks.append(("assistant 的 tool_calls 存在",
                   "是" if any(m.get("tool_calls") for m in context) else "否",
                   any(m.get("tool_calls") for m in context)))
    checks.append(("tool 结果消息存在",
                   "是" if any(m["role"] == "tool" for m in context) else "否",
                   any(m["role"] == "tool" for m in context)))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": "工具调用链（user→assistant[tool_calls]→tool→assistant）作为整体保留，未被拆分。",
    }


# ---------------------------------------------------------------------------
# T7~T15：新增摘要（summary）相关场景
# ---------------------------------------------------------------------------

SUMMARY_TEXT = "用户偏好使用 Python，正在构建自己的 AI Agent，并已完成时间工具与计算器工具的接入。"


def test_T7_no_summary_backward_compatible():
    """T7 不传摘要：与原版本（不感知 summary）行为完全一致。"""
    history = create_history(4)
    manager = ContextManager(max_turns=10, max_tokens=4000)
    budget = manager.token_counter.count_messages(history)  # 足够容纳全部

    ctx_omit = manager.build_context(history, max_tokens=budget)        # 不传 summary
    ctx_none = manager.build_context(history, max_tokens=budget, summary=None)  # 显式 None

    has_summary_msg = any(
        m.get("role") == "system" and "历史摘要" in (m.get("content") or "")
        for m in ctx_omit
    )

    checks = []
    checks.append(("省略 summary 与显式传 summary=None 结果一致",
                   "一致" if ctx_omit == ctx_none else "不一致",
                   ctx_omit == ctx_none))
    checks.append(("结果中未注入任何 system 摘要消息",
                   "未注入" if not has_summary_msg else "已注入!",
                   not has_summary_msg))
    checks.append(("大预算下保留全部原始历史（与原版一致）",
                   f"len={len(ctx_omit)}，历史={len(history)}",
                   ctx_omit == history))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": "新增 summary 参数为可选且默认 None，不传时行为与不感知摘要的旧版本完全相同。",
    }


def test_T8_summary_first_system_message():
    """T8 传入摘要：返回结果第一条为摘要 system 消息。"""
    history = create_history(3)
    manager = ContextManager(max_turns=10, max_tokens=4000)
    budget = manager.token_counter.count_messages(history) + 500

    context = manager.build_context(history, max_tokens=budget, summary=SUMMARY_TEXT)

    first = context[0] if context else {}
    checks = []
    checks.append(("返回结果非空且第一条存在",
                   f"len={len(context)}", len(context) > 0))
    checks.append(("第一条消息角色为 system",
                   f"role={first.get('role')}", first.get("role") == "system"))
    checks.append(("system 消息包含历史摘要前缀",
                   "历史摘要" in (first.get("content") or ""),
                   "历史摘要" in (first.get("content") or "")))
    checks.append(("system 消息包含原始摘要文本",
                   SUMMARY_TEXT in (first.get("content") or ""),
                   SUMMARY_TEXT in (first.get("content") or "")))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": f"context[0].role=system，其内容以“以下内容是此前对话的历史摘要…”开头并内嵌原摘要。",
    }


def test_T9_summary_plus_recent_turns():
    """T9 摘要 + 最近 N 轮：正确组合为 [摘要消息] + 原始历史。"""
    history = create_history(3)
    manager = ContextManager(max_turns=10, max_tokens=4000)
    budget = manager.token_counter.count_messages(history) + 500

    context = manager.build_context(history, max_tokens=budget, summary=SUMMARY_TEXT)
    expected_summary_msg = manager._build_summary_message(SUMMARY_TEXT)

    checks = []
    checks.append(("第一条为 system 摘要消息",
                   f"role={context[0].get('role')}",
                   context[0].get("role") == "system"
                   and SUMMARY_TEXT in context[0].get("content", "")))
    checks.append(("后续消息顺序与原始 history 完全一致",
                   f"len(context[1:])={len(context[1:])}，历史={len(history)}",
                   context[1:] == history))
    checks.append(("整体组合 == [摘要消息] + 原始历史",
                   "是" if context == expected_summary_msg + history else "否",
                   context == expected_summary_msg + history))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": "摘要 system 消息位于最前，其后按时间顺序拼接全部原始历史，组合顺序正确。",
    }


def test_T10_summary_consumes_budget():
    """T10 摘要占用 Token 预算：带摘要时因预算被占用而保留更少历史。"""
    history = create_history(5)  # 5 轮 = 10 条消息
    manager = ContextManager(max_turns=10, max_tokens=4000)
    budget = manager.token_counter.count_messages(history)  # 恰好容纳全部历史(无摘要)

    ctx_no = manager.build_context(history, max_tokens=budget)
    ctx_with = manager.build_context(history, max_tokens=budget, summary=SUMMARY_TEXT)

    checks = []
    checks.append(("无摘要时预算足够容纳全部历史",
                   f"len(ctx_no)={len(ctx_no)}，历史={len(history)}",
                   ctx_no == history))
    checks.append(("带摘要时首条为 system 摘要消息（摘要被计入）",
                   f"role={ctx_with[0].get('role')}",
                   ctx_with and ctx_with[0].get("role") == "system"))
    checks.append(("带摘要时保留的历史消息少于无摘要时（预算被摘要占用）",
                   f"len(ctx_with)={len(ctx_with)} < len(ctx_no)={len(ctx_no)}",
                   len(ctx_with) < len(ctx_no)))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": (f"同一预算={budget} 下：无摘要保留 {len(ctx_no)} 条；"
                     f"带摘要仅保留 {len(ctx_with)} 条(首条为摘要)，"
                     "证明摘要本身占用了 Token 预算。"),
    }


def test_T11_summary_plus_latest_exceeds_budget():
    """T11 摘要 + 最新一轮超预算：抛出 ValueError。"""
    history = create_history(2)  # 2 轮 = 4 条
    manager = ContextManager(max_turns=10, max_tokens=4000)
    latest_turn = split_test_turns(history)[-1]
    latest_tokens = manager.token_counter.count_messages(latest_turn)
    budget = latest_tokens  # 仅最新一轮(无摘要时)可放下的预算

    checks = []
    try:
        manager.build_context(history, max_tokens=budget, summary=SUMMARY_TEXT)
        checks.append(("应抛出异常但未抛", "未抛出 ValueError", False))
        ok = False
    except ValueError as e:
        checks.append(("摘要+最新一轮超过预算抛出 ValueError",
                       f"异常信息：{e}", True))
        checks.append(("异常信息包含预算关键词",
                       "预算" in str(e), "预算" in str(e)))
        ok = True
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": (f"预算={budget} 仅够最新一轮；加上摘要后 "
                     f"≈{latest_tokens + manager.token_counter.count_text(SUMMARY_TEXT)} Token 超出，触发 ValueError。"),
    }


def test_T12_only_summary_no_history():
    """T12 只有摘要，没有原始历史：返回摘要消息。"""
    manager = ContextManager(max_turns=10, max_tokens=4000)
    context = manager.build_context([], summary=SUMMARY_TEXT)
    empty_ctx = manager.build_context([], summary="   ")  # 空白摘要视为无

    checks = []
    checks.append(("返回恰好 1 条消息",
                   f"len={len(context)}", len(context) == 1))
    checks.append(("该消息角色为 system",
                   f"role={context[0].get('role')}" if context else "空",
                   bool(context) and context[0].get("role") == "system"))
    checks.append(("消息包含原摘要文本",
                   SUMMARY_TEXT in (context[0].get("content") or "") if context else False,
                   bool(context) and SUMMARY_TEXT in context[0].get("content", "")))
    checks.append(("空白摘要+空历史返回空列表（不报错）",
                   f"empty_ctx={empty_ctx}", empty_ctx == []))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": "无原始历史时，build_context 仅返回由摘要生成的一条 system 消息。",
    }


def test_T13_summary_tool_call_integrity():
    """T13 摘要 + 工具调用链完整性：assistant tool_calls 与 tool 结果保持完整。"""
    history = [
        {"role": "user", "content": "帮我查询当前时间。"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "call_001", "type": "function",
                         "function": {"name": "get_current_time", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_001", "content": "2026-11-09 15:00:00"},
        {"role": "assistant", "content": "当前时间是 2026-11-09 15:00:00。"},
    ]
    manager = ContextManager(max_turns=10, max_tokens=4000)
    budget = manager.token_counter.count_messages(history) + 500

    context = manager.build_context(history, max_tokens=budget, summary=SUMMARY_TEXT)

    # 提取工具调用链
    assistant_with_calls = next(
        (m for m in context if m.get("tool_calls")), None)
    tool_result = next(
        (m for m in context if m.get("role") == "tool"), None)

    checks = []
    checks.append(("首条为 system 摘要消息",
                   f"role={context[0].get('role')}",
                   context[0].get("role") == "system"
                   and SUMMARY_TEXT in context[0].get("content", "")))
    checks.append(("assistant 的 tool_calls 完整保留",
                   f"id={assistant_with_calls['tool_calls'][0]['id']}" if assistant_with_calls else "缺失",
                   assistant_with_calls is not None
                   and assistant_with_calls["tool_calls"][0]["id"] == "call_001"))
    checks.append(("tool 结果消息完整保留",
                   f"tool_call_id={tool_result.get('tool_call_id')}" if tool_result else "缺失",
                   tool_result is not None
                   and tool_result.get("tool_call_id") == "call_001"))
    checks.append(("整体长度 = 原历史 + 1(摘要)",
                   f"len={len(context)}，期望={len(history) + 1}",
                   len(context) == len(history) + 1))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": "同时存在摘要消息与完整工具调用链(user→assistant[tool_calls]→tool→assistant)。",
    }


def test_T14_summary_history_unchanged():
    """T14 原始历史不修改（带摘要）。"""
    history = create_history(4)
    original_history = deepcopy(history)
    manager = ContextManager(max_turns=10, max_tokens=1000)

    context = manager.build_context(history, max_tokens=1000, summary=SUMMARY_TEXT)

    checks = []
    checks.append(("构建上下文后原始 history 不变",
                   "deepcopy 比对一致" if history == original_history else "已改变!",
                   history == original_history))
    checks.append(("返回结果确实包含摘要（说明处理了 summary）",
                   f"首条 role={context[0].get('role')}" if context else "空",
                   bool(context) and context[0].get("role") == "system"))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": "即使传入 summary 进行裁剪，原始 history 列表本身仍未被就地修改。",
    }


def test_T15_summary_type_error():
    """T15 summary 类型错误：抛出 TypeError。"""
    history = create_history(2)
    manager = ContextManager(max_turns=10, max_tokens=4000)

    checks = []
    try:
        manager.build_context(history, summary=123)  # 非字符串类型
        checks.append(("应抛出 TypeError 但未抛", "未抛出", False))
        ok = False
    except TypeError as e:
        checks.append(("传入非字符串 summary 抛出 TypeError",
                       f"异常信息：{e}", True))
        ok = True
    except Exception as e:
        checks.append(("抛出了异常但类型不符（期望 TypeError）",
                       f"实际：{type(e).__name__}: {e}", False))
        ok = False
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": "summary 必须为 str 或 None，传入 int(123) 触发 TypeError，且发生在任何裁剪逻辑之前。",
    }


# ---------------------------------------------------------------------------
# 执行 & 报告生成
# ---------------------------------------------------------------------------

TESTS = [
    ("T1", "默认预算", "不传动态预算时使用默认预算，保留最近两轮", test_T1_default_budget),
    ("T2", "较大动态预算", "保留全部历史", test_T2_large_dynamic_budget),
    ("T3", "较小动态预算", "只保留最近一轮且不超过预算", test_T3_small_dynamic_budget),
    ("T4", "最新一轮超预算", "抛出 ValueError", test_T4_latest_turn_exceeds_budget),
    ("T5", "原始历史不被修改", "构建上下文不修改原 history", test_T5_history_unchanged),
    ("T6", "工具调用完整性", "assistant tool_calls 与 tool 结果完整保留", test_T6_tool_call_turn_integrity),
    ("T7", "不传摘要", "与原版本（不感知 summary）行为一致", test_T7_no_summary_backward_compatible),
    ("T8", "传入摘要", "返回结果第一条为摘要 system 消息", test_T8_summary_first_system_message),
    ("T9", "摘要+最近N轮", "正确组合为 [摘要消息]+原始历史", test_T9_summary_plus_recent_turns),
    ("T10", "摘要占用预算", "摘要被计入 Token 预算", test_T10_summary_consumes_budget),
    ("T11", "摘要+最新一轮超预算", "抛出 ValueError", test_T11_summary_plus_latest_exceeds_budget),
    ("T12", "只有摘要无历史", "返回摘要消息", test_T12_only_summary_no_history),
    ("T13", "工具调用链完整性(带摘要)", "assistant tool_calls 与 tool 结果保持完整", test_T13_summary_tool_call_integrity),
    ("T14", "原始历史不修改(带摘要)", "构建上下文不修改原 history", test_T14_summary_history_unchanged),
    ("T15", "summary 类型错误", "抛出 TypeError", test_T15_summary_type_error),
]


def run_all():
    results = []
    for tid, title, expect, fn in TESTS:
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
        r["expect"] = expect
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
                 <span style="color:#666;font-size:13px">（预期：{r['expect']}）</span></div>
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
<title>ContextManager 测试报告</title></head>
<body style="font-family:-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;
             background:#f0f2f5;color:#222;max-width:920px;margin:0 auto;padding:24px">
  <h1 style="font-size:22px;margin-bottom:4px">ContextManager 测试报告</h1>
  <div style="color:#666;font-size:13px">生成时间：{now} ｜ 测试对象：app/agent/context_manager.py</div>
  <div style="margin:16px 0;padding:14px 18px;background:{summary_color};color:#fff;border-radius:8px;
              font-size:16px;font-weight:600">通过 {passed} / {total} 个用例</div>
  {rows}
  <div style="margin-top:18px;color:#888;font-size:12px">
    说明：T1~T6 验证原有预算与裁剪行为；T7~T15 验证新增的历史摘要（summary）特性。
    摘要以 system 消息前置，与原始历史共同占用 Token 预算，且不修改原始 history。
  </div>
</body></html>"""
    return html


def main():
    results = run_all()
    passed = sum(1 for r in results if r["status"] == "PASS")
    total = len(results)

    print("=" * 60)
    print("ContextManager 测试套件（T1-T15）")
    print("=" * 60)
    for r in results:
        print(f"[{r['status']}] {r['id']} {r['title']}")
        for desc, val, ok in r["checks"]:
            print(f"    {'OK ' if ok else 'ERR'} {desc}: {val}")
    print("=" * 60)
    print(f"结果：通过 {passed}/{total}")

    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "context_manager_report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(render_html(results))
    print(f"HTML 报告已生成：{report_path}")


if __name__ == "__main__":
    main()
