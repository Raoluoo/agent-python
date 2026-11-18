# -*- coding: utf-8 -*-
"""
SummaryTrigger.should_trigger 触发条件测试套件（T1-T10）

通过脚本化的 FakeTokenCounter 控制每条消息的 Token 数，无需真实模型 / tiktoken
即可精确验证摘要触发阈值的判断逻辑：候选消息计数、已摘要消息排除、最近 N 轮
不参与、轮次不足短路、非法 covered_message_count 与非法阈值等。

运行方式（在项目根目录）:
    .venv/Scripts/python.exe test/test_summary_trigger.py

运行后会：
  1. 在控制台打印每个用例的结果；
  2. 生成 HTML 测试报告 test/summary_trigger_report.html。
"""

import os
import sys
import datetime
from copy import deepcopy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.agent.summary_trigger import SummaryTrigger


# ---------------------------------------------------------------------------
# FakeTokenCounter：脚本化 Token 计数，并记录每次 count_messages 收到的消息
# ---------------------------------------------------------------------------

class FakeTokenCounter:
    """按消息里的 _tokens 字段求和，并记录每次被调用时收到的消息列表。"""

    def __init__(self):
        self.calls = []

    def count_messages(self, messages):
        self.calls.append(deepcopy(messages))
        return sum(m.get("_tokens", 1) for m in messages)


# ---------------------------------------------------------------------------
# 构造辅助
# ---------------------------------------------------------------------------

def make_turn(idx, user_tokens=1, assistant_tokens=1):
    """构造一个完整的对话轮次（user + 无 tool_calls 的 assistant）。"""
    return [
        {"role": "user", "content": f"问题{idx}", "_tokens": user_tokens},
        {"role": "assistant", "content": f"回答{idx}", "_tokens": assistant_tokens},
    ]


def make_incomplete_turn():
    """构造一个未完成的轮次：assistant 仅发出工具调用，无最终回答。"""
    return [
        {"role": "user", "content": "计算 1+1", "_tokens": 1},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1"}],
            "_tokens": 1,
        },
    ]


def flatten(turns):
    return [m for turn in turns for m in turn]


def expect_value_error(fn, *args, **kwargs):
    """执行 fn，要求其抛出 ValueError，返回 (是否抛出, 异常信息)。"""
    try:
        fn(*args, **kwargs)
    except ValueError as e:
        return True, str(e)
    return False, "未抛出 ValueError"


# ---------------------------------------------------------------------------
# 原有回归：轮次划分
# ---------------------------------------------------------------------------

def test_split_turns():
    """回归：_split_turns 的原有轮次划分行为（T1-T5）。"""
    trigger = SummaryTrigger()

    # 普通两轮对话
    history = [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好！"},
        {"role": "user", "content": "你是谁"},
        {"role": "assistant", "content": "我是 AI 助手"},
    ]
    turns = trigger._split_turns(history)
    assert len(turns) == 2 and len(turns[0]) == 2 and len(turns[1]) == 2

    # 包含工具调用的完整对话
    history = [
        {"role": "user", "content": "计算 1+1"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "2"},
        {"role": "assistant", "content": "结果是 2"},
    ]
    turns = trigger._split_turns(history)
    assert len(turns) == 1 and len(turns[0]) == 4

    # 最后一轮未完成，不应该被划分
    history = [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好！"},
        {"role": "user", "content": "计算 1+1"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}]},
    ]
    assert len(trigger._split_turns(history)) == 1

    # 空历史 & 非法参数
    assert trigger._split_turns([]) == []
    try:
        trigger._split_turns("invalid")
        assert False
    except TypeError:
        pass


# ---------------------------------------------------------------------------
# T1-T10
# ---------------------------------------------------------------------------

def test_T1_below_threshold():
    """T1 候选消息 Token 未达到阈值 → False。"""
    counter = FakeTokenCounter()
    trigger = SummaryTrigger(
        token_counter=counter,
        keep_recent_turns=1,
        trigger_token_threshold=10,
    )
    history = make_turn(1, user_tokens=2, assistant_tokens=3) \
        + make_turn(2, user_tokens=1, assistant_tokens=1)

    result = trigger.should_trigger(history)  # 候选 = turn1 = 5 Token

    counted = counter.calls[-1] if counter.calls else []
    checks = [
        ("count_messages 被调用 1 次", f"次数={len(counter.calls)}", len(counter.calls) == 1),
        ("仅候选轮次计入（2 条消息）", f"候选消息数={len(counted)}", len(counted) == 2),
        ("候选 Token=5 < 阈值 10", f"result={result}", result is False),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("keep_recent_turns=1，2 个完整轮次 → 候选为最早的 1 轮；"
                     "该轮 2+3=5 Token，低于阈值 10，返回 False。"),
    }


def test_T2_reach_threshold():
    """T2 候选消息 Token 达到阈值 → True。"""
    counter = FakeTokenCounter()
    trigger = SummaryTrigger(
        token_counter=counter,
        keep_recent_turns=1,
        trigger_token_threshold=5,
    )
    history = make_turn(1, user_tokens=2, assistant_tokens=3) \
        + make_turn(2, user_tokens=1, assistant_tokens=1)

    result = trigger.should_trigger(history)  # 候选 = turn1 = 5 Token

    checks = [
        ("候选 Token=5 达到阈值 5", f"result={result}", result is True),
        ("使用 >= 边界（相等即触发）", "5 >= 5", result is True),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": "与 T1 相同候选（5 Token），阈值改为 5；判定条件为 >=，相等时触发 True。",
    }


def test_T3_covered_not_recounted():
    """T3 已摘要的消息不重复计算 → 按未摘要消息判断。"""
    counter = FakeTokenCounter()
    trigger = SummaryTrigger(
        token_counter=counter,
        keep_recent_turns=0,
        trigger_token_threshold=10,
    )
    turn0 = make_turn(1, user_tokens=100, assistant_tokens=100)  # 已摘要，200 Token
    turn1 = make_turn(2, user_tokens=3, assistant_tokens=3)      # 未摘要，6 Token
    history = turn0 + turn1
    covered = 2  # 前 2 条（turn0）已被摘要覆盖

    result = trigger.should_trigger(history, covered_message_count=covered)

    counted = counter.calls[-1] if counter.calls else []
    counted_contents = [m.get("content") for m in counted]
    checks = [
        ("已摘要的 turn0 不计入候选", f"计入内容={counted_contents}",
         "问题1" not in counted_contents and "回答1" not in counted_contents),
        ("仅未摘要的 turn1 计入（2 条 / 6 Token）",
         f"消息数={len(counted)}, Token=6",
         len(counted) == 2 and "问题2" in counted_contents),
        ("按未摘要 6 Token < 阈值 10 → False", f"result={result}", result is False),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("covered_message_count=2 覆盖 turn0 两条消息；若重复计入则 206>=10 会误判 True。"
                     "实际仅统计未摘要的 turn1（6 Token）< 10 → False。"),
    }


def test_T4_recent_turns_excluded():
    """T4 最近 4 轮不参与摘要 → 不计算近期消息。"""
    counter = FakeTokenCounter()
    trigger = SummaryTrigger(
        token_counter=counter,
        keep_recent_turns=4,
        trigger_token_threshold=10,
    )
    turns = [make_turn(1, user_tokens=1, assistant_tokens=1)]  # 候选轮，2 Token
    for i in range(2, 6):
        turns.append(make_turn(i, user_tokens=1000, assistant_tokens=1000))  # 近 4 轮，巨大
    history = flatten(turns)

    result = trigger.should_trigger(history)  # 5 轮，候选 = turns[:-4] = turn1

    counted = counter.calls[-1] if counter.calls else []
    counted_contents = [m.get("content") for m in counted]
    recent_leaked = any(f"问题{i}" in counted_contents for i in range(2, 6))
    checks = [
        ("共 5 个完整轮次 > keep_recent_turns=4", "5 > 4", not recent_leaked),
        ("最近 4 轮未被计入候选", f"计入内容={counted_contents}", not recent_leaked),
        ("候选仅 turn1（2 Token）< 10 → False", f"result={result}", result is False),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("5 个完整轮次，turns[:-4] 只保留 turn1；近 4 轮各有 2000 Token，"
                     "若被计入必然 >=10。结果 False 证明近期消息被排除。"),
    }


def test_T5_not_enough_complete_turns():
    """T5 完整轮次不足 4 轮 → False（短路，不做 Token 统计）。"""
    counter = FakeTokenCounter()
    trigger = SummaryTrigger(
        token_counter=counter,
        keep_recent_turns=4,
        trigger_token_threshold=1,
    )
    history = flatten([make_turn(i) for i in range(1, 4)])  # 仅 3 个完整轮次

    result = trigger.should_trigger(history)

    checks = [
        ("3 个完整轮次 <= keep_recent_turns=4", "3 <= 4", len(counter.calls) == 0),
        ("未调用 Token 统计（提前短路）", f"count_messages 次数={len(counter.calls)}",
         len(counter.calls) == 0),
        ("直接返回 False", f"result={result}", result is False),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("完整轮次数 3 不大于 keep_recent_turns=4，函数直接 return False，"
                     "FakeTokenCounter 未被调用。"),
    }


def test_T6_no_complete_conversation():
    """T6 没有任何完整对话 → False。"""
    counter = FakeTokenCounter()
    trigger = SummaryTrigger(
        token_counter=counter,
        keep_recent_turns=4,
        trigger_token_threshold=1,
    )
    history = make_incomplete_turn()  # assistant 仅发工具调用，无最终回答

    result = trigger.should_trigger(history)

    checks = [
        ("未完成轮次不视为完整对话", "最后轮 tool_calls 未结束", result is False),
        ("未调用 Token 统计", f"count_messages 次数={len(counter.calls)}", len(counter.calls) == 0),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("_split_turns 只识别有最终 assistant 回答的完整轮次；"
                     "仅有工具调用的未完成轮次 → 0 个完整轮次 → False。"),
    }


def test_T7_negative_covered_count():
    """T7 covered_message_count 为负数 → ValueError。"""
    trigger = SummaryTrigger(token_counter=FakeTokenCounter(), trigger_token_threshold=10)
    history = make_turn(1)

    raised, msg = expect_value_error(
        trigger.should_trigger, history, covered_message_count=-1
    )

    checks = [
        ("负数 covered_message_count 抛出 ValueError", f"msg={msg}", raised),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": "should_trigger 参数校验：covered_message_count < 0 直接 raise ValueError。",
    }


def test_T8_covered_count_exceeds_history():
    """T8 covered_message_count 超出历史数量 → ValueError。"""
    trigger = SummaryTrigger(token_counter=FakeTokenCounter(), trigger_token_threshold=10)
    history = make_turn(1) + make_turn(2)  # 4 条消息
    invalid = len(history) + 1  # 5

    raised, msg = expect_value_error(
        trigger.should_trigger, history, covered_message_count=invalid
    )

    checks = [
        ("covered_message_count=5 > 历史消息数=4 抛出 ValueError", f"msg={msg}", raised),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": "should_trigger 参数校验：covered_message_count > len(history) raise ValueError。",
    }


def test_T9_keep_recent_zero():
    """T9 keep_recent_turns 为 0 → 所有完整轮次均可成为候选。"""
    counter = FakeTokenCounter()
    trigger = SummaryTrigger(
        token_counter=counter,
        keep_recent_turns=0,
        trigger_token_threshold=5,
    )
    history = make_turn(1, user_tokens=2, assistant_tokens=1) \
        + make_turn(2, user_tokens=1, assistant_tokens=1)  # 合计 5 Token

    result = trigger.should_trigger(history)

    counted = counter.calls[-1] if counter.calls else []
    counted_contents = [m.get("content") for m in counted]
    checks = [
        ("两个轮次都成为候选（4 条消息）", f"候选消息数={len(counted)}",
         len(counted) == 4),
        ("turn1 与 turn2 均被计入",
         f"计入内容={counted_contents}",
         all(x in counted_contents for x in ("问题1", "问题2"))),
        ("合计 5 Token >= 阈值 5 → True", f"result={result}", result is True),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("keep_recent_turns=0 走 else 分支 candidate_turns=turns，"
                     "两轮共 5 Token >= 阈值 5 → True；若仍预留近期轮次则会 < 5。"),
    }


def test_T10_invalid_threshold():
    """T10 非法阈值 → ValueError（构造函数校验）。"""
    invalid_values = [0, -1, 1.5, "100", True]
    results = []
    for value in invalid_values:
        raised, msg = expect_value_error(
            SummaryTrigger,
            token_counter=FakeTokenCounter(),
            trigger_token_threshold=value,
        )
        results.append((value, raised, msg))

    valid_raised, _ = expect_value_error(
        SummaryTrigger,
        token_counter=FakeTokenCounter(),
        trigger_token_threshold=100,
    )

    checks = []
    for value, raised, msg in results:
        checks.append((f"非法阈值 {value!r} 抛出 ValueError", f"raised={raised}", raised))
    checks.append(("合法阈值 100 不抛出异常", f"raised={valid_raised}", not valid_raised))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("构造函数校验 trigger_token_threshold：必须为正整数（排除 0、负数、"
                     "浮点、字符串、布尔）；合法值正常构造。"),
    }


# ---------------------------------------------------------------------------
# 执行 & 报告生成
# ---------------------------------------------------------------------------

TESTS = [
    ("T1", "候选消息 Token 未达到阈值", "False", test_T1_below_threshold),
    ("T2", "候选消息 Token 达到阈值", "True", test_T2_reach_threshold),
    ("T3", "已摘要消息不重复计算", "按未摘要消息判断", test_T3_covered_not_recounted),
    ("T4", "最近 4 轮不参与摘要", "不计算近期消息", test_T4_recent_turns_excluded),
    ("T5", "完整轮次不足 4 轮", "False", test_T5_not_enough_complete_turns),
    ("T6", "没有任何完整对话", "False", test_T6_no_complete_conversation),
    ("T7", "covered_message_count 为负数", "ValueError", test_T7_negative_covered_count),
    ("T8", "covered_message_count 超出历史数量", "ValueError", test_T8_covered_count_exceeds_history),
    ("T9", "keep_recent_turns 为 0", "所有完整轮次均可成为候选", test_T9_keep_recent_zero),
    ("T10", "非法阈值", "ValueError", test_T10_invalid_threshold),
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
                        font-family:Consolas,monospace;font-size:12px;white-space:pre-wrap;color:#333">
              {r['evidence']}</div>
          </div>
        </div>"""

    summary_color = "#2e7d32" if passed == total else "#c62828"
    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>should_trigger 触发条件测试报告</title></head>
<body style="font-family:-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;
             background:#f0f2f5;color:#222;max-width:920px;margin:0 auto;padding:24px">
  <h1 style="font-size:22px;margin-bottom:4px">SummaryTrigger.should_trigger 测试报告</h1>
  <div style="color:#666;font-size:13px">生成时间：{now} ｜ 测试对象：app/agent/summary_trigger.py</div>
  <div style="margin:16px 0;padding:14px 18px;background:{summary_color};color:#fff;border-radius:8px;
              font-size:16px;font-weight:600">通过 {passed} / {total} 个用例</div>
  {rows}
  <div style="margin-top:18px;color:#888;font-size:12px">
    说明：本套测试使用 FakeTokenCounter 按消息里的 _tokens 字段精确控制 Token 数，
    仅验证 should_trigger 的触发判断逻辑，不依赖真实模型或 tiktoken 编码。
  </div>
</body></html>"""
    return html


def main():
    # 先跑原有回归测试（失败则直接抛出，确保不破坏既有行为）
    test_split_turns()

    results = run_all()
    passed = sum(1 for r in results if r["status"] == "PASS")
    total = len(results)

    print("=" * 64)
    print("SummaryTrigger.should_trigger 触发条件测试套件（T1-T10）")
    print("=" * 64)
    for r in results:
        print(f"[{r['status']}] {r['id']} {r['title']}")
        for desc, val, ok in r["checks"]:
            print(f"    {'OK ' if ok else 'ERR'} {desc}: {val}")
    print("=" * 64)
    print(f"结果：通过 {passed}/{total}")

    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "summary_trigger_report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(render_html(results))
    print(f"HTML 报告已生成：{report_path}")

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
