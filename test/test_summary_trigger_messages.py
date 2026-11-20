# -*- coding: utf-8 -*-
"""
SummaryTrigger.get_messages_to_summarize 测试套件（T1-T8）

验证「取出需要被摘要的消息」的完整逻辑：旧摘要覆盖轮次的排除、最近 N 轮保留、
全量已摘要与轮次不足的短路、keep_recent_turns=0、覆盖位置落在轮中间的边界校验、
未完成轮次的排除，以及非法历史 / 覆盖数量的异常行为。

运行方式（在项目根目录）:
    .venv/Scripts/python.exe test/test_summary_trigger_messages.py

运行后会：
  1. 在控制台打印每个用例的结果；
  2. 生成 HTML 测试报告 test/summary_trigger_messages_report.html。
"""

import os
import sys
import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.agent.summary_trigger import SummaryTrigger


# ---------------------------------------------------------------------------
# 构造辅助
# ---------------------------------------------------------------------------

def make_turn(tag):
    """一个完整轮次：user + 无 tool_calls 的 assistant（2 条消息）。"""
    return [
        {"role": "user", "content": f"问题-{tag}"},
        {"role": "assistant", "content": f"回答-{tag}"},
    ]


def make_incomplete_turn(tag):
    """未完成轮次：assistant 仅发出工具调用，无最终回答。"""
    return [
        {"role": "user", "content": f"问题-{tag}"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": f"call-{tag}"}],
        },
    ]


def make_history(tags):
    return [m for tag in tags for m in make_turn(tag)]


def contents_of(messages):
    return [m.get("content") for m in messages]


def expect_exception(fn, *args, **kwargs):
    """返回 (是否抛出, 异常类型, 异常信息)。"""
    try:
        fn(*args, **kwargs)
    except Exception as e:
        return True, type(e), str(e)
    return False, None, "未抛出异常"


# ---------------------------------------------------------------------------
# T1-T8
# ---------------------------------------------------------------------------

def test_T1_middle_turns():
    """T1 旧摘要覆盖 2 轮，保留最近 2 轮 → 返回中间未摘要的轮次。"""
    trigger = SummaryTrigger(keep_recent_turns=2)
    history = make_history(["A", "B", "C", "D", "E"])  # 5 轮 / 10 条

    result = trigger.get_messages_to_summarize(history, covered_message_count=4)
    got = contents_of(result)

    checks = [
        ("返回中间 1 轮（2 条消息）", f"消息数={len(result)}", len(result) == 2),
        ("返回的是未摘要的中间轮 C", f"内容={got}", got == ["问题-C", "回答-C"]),
        ("已摘要轮 A/B 未返回", "A/B 不在结果中", "问题-A" not in got and "问题-B" not in got),
        ("最近保留轮 D/E 未返回", "D/E 不在结果中", "问题-D" not in got and "问题-E" not in got),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("5 个完整轮次，covered_message_count=4 覆盖前 2 轮；"
                     "turns[:-2] 再排除最近 2 轮，仅剩轮 C 进入候选且未被覆盖 → 返回轮 C。"),
    }


def test_T2_no_old_summary():
    """T2 没有旧摘要，保留最近 2 轮 → 返回前面的完整轮次。"""
    trigger = SummaryTrigger(keep_recent_turns=2)
    history = make_history(["A", "B", "C", "D"])  # 4 轮 / 8 条

    result = trigger.get_messages_to_summarize(history, covered_message_count=0)
    got = contents_of(result)

    checks = [
        ("返回前面 2 轮（4 条消息）", f"消息数={len(result)}", len(result) == 4),
        ("返回的是最前面的轮 A/B", f"内容={got}",
         got == ["问题-A", "回答-A", "问题-B", "回答-B"]),
        ("最近保留轮 C/D 未返回", "C/D 不在结果中",
         "问题-C" not in got and "问题-D" not in got),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("covered=0 表示无旧摘要；turns[:-2] 保留最近 2 轮，"
                     "前面的轮 A/B 全部作为待摘要消息返回。"),
    }


def test_T3_all_summarized():
    """T3 所有完整轮次都已经摘要 → 返回空列表。"""
    trigger = SummaryTrigger(keep_recent_turns=0)
    history = make_history(["A", "B", "C"])  # 3 轮 / 6 条

    result = trigger.get_messages_to_summarize(history, covered_message_count=6)

    checks = [
        ("covered=6 覆盖全部 3 轮", "边界 0/2/4/6，covered=6", True),
        ("返回空列表", f"结果={result}", result == []),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("keep_recent_turns=0 时所有轮次都是候选，但每轮结束位置都不大于 "
                     "covered=6，没有任何轮次满足 turn_end_index > covered → 返回空列表。"),
    }


def test_T4_turns_not_exceed_keep():
    """T4 完整轮次数量不超过保留数量 → 返回空列表。"""
    trigger = SummaryTrigger(keep_recent_turns=4)
    history = make_history(["A", "B"])  # 仅 2 轮 / 4 条

    result = trigger.get_messages_to_summarize(history, covered_message_count=0)

    checks = [
        ("完整轮次数 2 <= keep_recent_turns=4", "2 <= 4", True),
        ("候选轮次为空（turns[:-4] = []）", "无候选", result == []),
        ("返回空列表", f"结果={result}", result == []),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": "轮次数不足以预留最近 4 轮，切片 turns[:-4] 得到空列表，故无可摘要消息。",
    }


def test_T5_keep_recent_zero():
    """T5 keep_recent_turns = 0 → 返回所有未摘要的完整轮次。"""
    trigger = SummaryTrigger(keep_recent_turns=0)
    history = make_history(["A", "B", "C"])  # 3 轮 / 6 条

    result = trigger.get_messages_to_summarize(history, covered_message_count=2)
    got = contents_of(result)

    checks = [
        ("covered=2 覆盖轮 A", "前 2 条已摘要", True),
        ("返回剩余 2 轮（4 条消息）", f"消息数={len(result)}", len(result) == 4),
        ("未摘要的轮 B/C 全部返回", f"内容={got}",
         got == ["问题-B", "回答-B", "问题-C", "回答-C"]),
        ("已摘要轮 A 未返回", "A 不在结果中", "问题-A" not in got),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("keep_recent_turns=0 走 else 分支 candidate_turns=turns；"
                     "仅排除 covered 覆盖的轮 A，轮 B/C 全部返回。"),
    }


def test_T6_covered_in_middle_of_turn():
    """T6 覆盖位置落在某一轮中间 → 抛出 ValueError。"""
    trigger = SummaryTrigger(keep_recent_turns=0)
    history = make_history(["A", "B", "C"])  # 6 条，边界 0/2/4/6

    bad_values = [1, 3, 5]
    outcomes = [
        expect_exception(trigger.get_messages_to_summarize, history,
                         covered_message_count=v)
        for v in bad_values
    ]

    checks = []
    for v, (raised, exc, msg) in zip(bad_values, outcomes):
        checks.append((
            f"covered={v}（轮中间）抛出 ValueError",
            f"raised={raised}, exc={getattr(exc, '__name__', None)}, msg={msg}",
            raised and exc is ValueError,
        ))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("boundaries 由完整轮次结束位置构成 [0,2,4,6]；"
                     "covered_message_count 不在边界集合中即 raise ValueError。"),
    }


def test_T7_incomplete_last_turn():
    """T7 最后一轮尚未完成 → 不返回未完成轮次。"""
    trigger = SummaryTrigger(keep_recent_turns=0)
    history = make_history(["A", "B", "C"]) + make_incomplete_turn("D")

    result = trigger.get_messages_to_summarize(history, covered_message_count=0)
    got = contents_of(result)

    checks = [
        ("仅返回 3 个完整轮次（6 条消息）", f"消息数={len(result)}", len(result) == 6),
        ("返回内容为完整轮 A/B/C", f"内容={got}",
         got == ["问题-A", "回答-A", "问题-B", "回答-B", "问题-C", "回答-C"]),
        ("未完成轮 D 的 user 消息未返回", "问题-D 不在结果中", "问题-D" not in got),
        ("未完成轮的工具调用 assistant 未返回",
         f"含 None 内容={'问题-D' in got or None in got}",
         None not in got),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("_split_turns 只识别有最终 assistant 回答的完整轮次；"
                     "仅有 tool_calls 的未完成轮 D 不进入 turns，故不出现在待摘要消息中。"),
    }


def test_T8_invalid_inputs():
    """T8 非法历史记录或覆盖数量 → 抛出对应异常。"""
    trigger = SummaryTrigger(keep_recent_turns=1)
    valid_history = make_history(["A"])  # 2 条

    cases = [
        ("history 非列表 → TypeError", TypeError, "not a list", 0),
        ("history 含非字典元素 → TypeError", TypeError,
         [{"role": "user", "content": "ok"}, "bad"], 0),
        ("covered 为负数 → ValueError", ValueError, valid_history, -1),
        ("covered 为布尔 → ValueError", ValueError, valid_history, True),
        ("covered 为非整数 → ValueError", ValueError, valid_history, 1.5),
        ("covered 超出历史数量 → ValueError", ValueError, valid_history, 3),
    ]

    checks = []
    for desc, expected_exc, hist, covered in cases:
        raised, exc, msg = expect_exception(
            trigger.get_messages_to_summarize, hist, covered_message_count=covered
        )
        checks.append((
            desc,
            f"raised={raised}, exc={getattr(exc, '__name__', None)}, msg={msg}",
            raised and exc is expected_exc,
        ))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("history 类型/元素类型由本方法与 _split_turns 抛出 TypeError；"
                     "covered_message_count 的非负、整数、不超历史三项校验抛出 ValueError。"),
    }


# ---------------------------------------------------------------------------
# 执行 & 报告生成
# ---------------------------------------------------------------------------

TESTS = [
    ("T1", "旧摘要覆盖 2 轮，保留最近 2 轮", "返回中间未摘要的轮次", test_T1_middle_turns),
    ("T2", "没有旧摘要，保留最近 2 轮", "返回前面的完整轮次", test_T2_no_old_summary),
    ("T3", "所有完整轮次都已摘要", "返回空列表", test_T3_all_summarized),
    ("T4", "完整轮次数不超过保留数量", "返回空列表", test_T4_turns_not_exceed_keep),
    ("T5", "keep_recent_turns = 0", "返回所有未摘要的完整轮次", test_T5_keep_recent_zero),
    ("T6", "覆盖位置落在某一轮中间", "抛出 ValueError", test_T6_covered_in_middle_of_turn),
    ("T7", "最后一轮尚未完成", "不返回未完成轮次", test_T7_incomplete_last_turn),
    ("T8", "非法历史记录或覆盖数量", "抛出对应异常", test_T8_invalid_inputs),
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
<title>get_messages_to_summarize 测试报告</title></head>
<body style="font-family:-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;
             background:#f0f2f5;color:#222;max-width:920px;margin:0 auto;padding:24px">
  <h1 style="font-size:22px;margin-bottom:4px">SummaryTrigger.get_messages_to_summarize 测试报告</h1>
  <div style="color:#666;font-size:13px">生成时间：{now} ｜ 测试对象：app/agent/summary_trigger.py</div>
  <div style="margin:16px 0;padding:14px 18px;background:{summary_color};color:#fff;border-radius:8px;
              font-size:16px;font-weight:600">通过 {passed} / {total} 个用例</div>
  {rows}
  <div style="margin-top:18px;color:#888;font-size:12px">
    说明：本套测试只构造消息字典，不依赖模型或 Token 计数；
    轮次以 2 条消息（user + assistant）为单位，覆盖位置按完整轮次边界校验。
  </div>
</body></html>"""
    return html


def main():
    results = run_all()
    passed = sum(1 for r in results if r["status"] == "PASS")
    total = len(results)

    print("=" * 64)
    print("SummaryTrigger.get_messages_to_summarize 测试套件（T1-T8）")
    print("=" * 64)
    for r in results:
        print(f"[{r['status']}] {r['id']} {r['title']}")
        for desc, val, ok in r["checks"]:
            print(f"    {'OK ' if ok else 'ERR'} {desc}: {val}")
    print("=" * 64)
    print(f"结果：通过 {passed}/{total}")

    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "summary_trigger_messages_report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(render_html(results))
    print(f"HTML 报告已生成：{report_path}")

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
