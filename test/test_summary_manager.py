# -*- coding: utf-8 -*-
"""
SummaryManager.process_summary 测试套件（T1-T5）

通过 FakeMemory / RecordingTrigger / FakeSummarizer 隔离外部依赖，
验证 process_summary 的阈值判断委托、旧摘要与覆盖数量的读取，以及空历史处理。

说明：当前 process_summary 只做「取历史 → 取摘要 → 判断是否触发 → 返回布尔」，
尚未真正调用 summarizer 生成/保存摘要，因此本套件聚焦于其已实现的这 4 步行为。

运行方式（在项目根目录）:
    .venv/Scripts/python.exe test/test_summary_manager.py

运行后会：
  1. 在控制台打印每个用例的结果；
  2. 生成 HTML 测试报告 test/summary_manager_report.html。
"""

import os
import sys
import datetime
from copy import deepcopy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.agent.summary_manager import SummaryManager


# ---------------------------------------------------------------------------
# Fake 依赖
# ---------------------------------------------------------------------------

class FakeMemory:
    """内存版记忆：记录 get_history / get_summary 的调用，返回预置数据。"""

    def __init__(self, history=None, summary_data=None, copy_summary=True):
        self._history = deepcopy(history) if history else []
        # copy_summary=False 时按引用保存，便于 SpySummaryData 记录 .get() 调用
        self._summary = (deepcopy(summary_data) if copy_summary else summary_data) \
            if summary_data else None
        self.get_history_calls = []
        self.get_summary_calls = []

    def get_history(self, conversation_id):
        self.get_history_calls.append(conversation_id)
        return deepcopy(self._history)

    def get_summary(self, conversation_id):
        self.get_summary_calls.append(conversation_id)
        return self._summary


class SpySummaryData(dict):
    """记录 process_summary 实际读取了摘要数据里的哪些键。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.get_calls = []

    def get(self, key, default=None):
        self.get_calls.append(key)
        return super().get(key, default)


class RecordingTrigger:
    """记录 should_trigger 收到的参数，返回脚本化结果。"""

    def __init__(self, result=False):
        self.result = result
        self.calls = []

    def should_trigger(self, history, covered_message_count=0):
        self.calls.append({
            "history": deepcopy(history),
            "covered_message_count": covered_message_count,
        })
        return self.result


class FakeSummarizer:
    """占位摘要器：process_summary 当前不会调用，仅用于满足构造注入。"""

    def __init__(self):
        self.summarize_calls = []

    def summarize(self, messages, existing_summary=None):
        self.summarize_calls.append((deepcopy(messages), existing_summary))
        return "fake summary"


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------

def make_turn(tag):
    return [
        {"role": "user", "content": f"问题-{tag}"},
        {"role": "assistant", "content": f"回答-{tag}"},
    ]


def make_history(tags):
    return [m for tag in tags for m in make_turn(tag)]


# ---------------------------------------------------------------------------
# T1-T5
# ---------------------------------------------------------------------------

def test_T1_history_below_threshold():
    """T1 历史消息未达到摘要阈值 → False。"""
    history = make_history(["A", "B"])
    memory = FakeMemory(history=history)
    trigger = RecordingTrigger(result=False)

    manager = SummaryManager(memory, trigger, FakeSummarizer())
    result = manager.process_summary("conv-T1")

    checks = [
        ("调用 memory.get_history(conversation_id)",
         f"calls={memory.get_history_calls}",
         memory.get_history_calls == ["conv-T1"]),
        ("调用 memory.get_summary(conversation_id)",
         f"calls={memory.get_summary_calls}",
         memory.get_summary_calls == ["conv-T1"]),
        ("把完整历史交给 should_trigger",
         f"history 条数={len(trigger.calls[0]['history'])}" if trigger.calls else "未调用",
         len(trigger.calls) == 1 and trigger.calls[0]["history"] == history),
        ("未达阈值时返回 False", f"result={result}", result is False),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("should_trigger 脚本化返回 False 模拟「未达阈值」；"
                     "process_summary 原样返回该判断结果 False。"),
    }


def test_T2_history_reach_threshold():
    """T2 历史消息达到摘要阈值 → True。"""
    history = make_history(["A", "B", "C"])
    memory = FakeMemory(history=history)
    trigger = RecordingTrigger(result=True)

    manager = SummaryManager(memory, trigger, FakeSummarizer())
    result = manager.process_summary("conv-T2")

    checks = [
        ("should_trigger 被调用 1 次", f"次数={len(trigger.calls)}", len(trigger.calls) == 1),
        ("传入历史与 memory 返回一致",
         f"条数={len(trigger.calls[0]['history'])}",
         trigger.calls[0]["history"] == history),
        ("达到阈值时返回 True", f"result={result}", result is True),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": "should_trigger 脚本化返回 True 模拟「达到阈值」；process_summary 返回 True。",
    }


def test_T3_no_old_summary():
    """T3 没有旧摘要 → existing_summary=None，覆盖数量为 0。"""
    history = make_history(["A", "B"])
    memory = FakeMemory(history=history, summary_data=None)
    trigger = RecordingTrigger(result=False)

    manager = SummaryManager(memory, trigger, FakeSummarizer())
    result = manager.process_summary("conv-T3")

    covered = trigger.calls[0]["covered_message_count"] if trigger.calls else None
    checks = [
        ("get_summary 返回 None 时走默认分支", "summary_data=None", memory._summary is None),
        ("covered_message_count 默认为 0",
         f"传给 trigger 的 covered={covered}", covered == 0),
        ("仍然调用 should_trigger", f"次数={len(trigger.calls)}", len(trigger.calls) == 1),
        ("返回 False（未达阈值）", f"result={result}", result is False),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("summary_data 为 None 时 existing_summary 保持 None、covered_message_count 取 0，"
                     "并以 covered=0 调用 should_trigger。当前方法未把 existing_summary 继续向下传递，"
                     "故通过默认覆盖数为 0 及无摘要分支来验证。"),
    }


def test_T4_existing_summary():
    """T4 存在旧摘要 → 正确读取摘要和覆盖数量。"""
    history = make_history(["A", "B", "C", "D"])  # 8 条消息
    summary_data = SpySummaryData(
        summary="此前的历史摘要",
        covered_message_count=6,   # 前 3 轮已覆盖
        updated_at="2026-11-18T10:00:00",
    )
    memory = FakeMemory(history=history, summary_data=summary_data, copy_summary=False)
    trigger = RecordingTrigger(result=False)

    manager = SummaryManager(memory, trigger, FakeSummarizer())
    result = manager.process_summary("conv-T4")

    covered = trigger.calls[0]["covered_message_count"] if trigger.calls else None
    checks = [
        ("实际读取了旧摘要字段 summary",
         f"get 调用={summary_data.get_calls}", "summary" in summary_data.get_calls),
        ("实际读取了覆盖数量字段",
         f"get 调用={summary_data.get_calls}", "covered_message_count" in summary_data.get_calls),
        ("把覆盖数量 6 传给 should_trigger",
         f"传给 trigger 的 covered={covered}", covered == 6),
        ("返回 False（脚本化阈值结果）", f"result={result}", result is False),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("summary_data 存在时，process_summary 提取 summary 与 covered_message_count(6)，"
                     "并以 covered=6 调用 should_trigger，证明旧摘要与覆盖数量被正确读取并用于判断。"),
    }


def test_T5_empty_history():
    """T5 历史记录为空 → False。"""
    memory = FakeMemory(history=[], summary_data=None)
    trigger = RecordingTrigger(result=False)

    manager = SummaryManager(memory, trigger, FakeSummarizer())
    result = manager.process_summary("conv-T5")

    checks = [
        ("get_history 返回空列表", "history=[]",
         len(trigger.calls) == 1 and trigger.calls[0]["history"] == []),
        ("仍走 should_trigger 判定", f"次数={len(trigger.calls)}", len(trigger.calls) == 1),
        ("空历史返回 False", f"result={result}", result is False),
    ]
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("空历史传给 should_trigger（真实 SummaryTrigger 会因无完整轮次返回 False），"
                     "此处脚本化为 False；process_summary 返回 False。"),
    }


# ---------------------------------------------------------------------------
# 执行 & 报告生成
# ---------------------------------------------------------------------------

TESTS = [
    ("T1", "历史消息未达到摘要阈值", "返回 False", test_T1_history_below_threshold),
    ("T2", "历史消息达到摘要阈值", "返回 True", test_T2_history_reach_threshold),
    ("T3", "没有旧摘要", "existing_summary=None，覆盖数量为 0", test_T3_no_old_summary),
    ("T4", "存在旧摘要", "正确读取摘要和覆盖数量", test_T4_existing_summary),
    ("T5", "历史记录为空", "返回 False", test_T5_empty_history),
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
<title>process_summary 测试报告</title></head>
<body style="font-family:-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;
             background:#f0f2f5;color:#222;max-width:920px;margin:0 auto;padding:24px">
  <h1 style="font-size:22px;margin-bottom:4px">SummaryManager.process_summary 测试报告</h1>
  <div style="color:#666;font-size:13px">生成时间：{now} ｜ 测试对象：app/agent/summary_manager.py</div>
  <div style="margin:16px 0;padding:14px 18px;background:{summary_color};color:#fff;border-radius:8px;
              font-size:16px;font-weight:600">通过 {passed} / {total} 个用例</div>
  {rows}
  <div style="margin-top:18px;color:#888;font-size:12px">
    说明：本套测试使用 FakeMemory / RecordingTrigger / FakeSummarizer 隔离依赖，
    should_trigger 的阈值结果由脚本化返回值模拟；聚焦 process_summary 的数据读取与委托调用。
  </div>
</body></html>"""
    return html


def main():
    results = run_all()
    passed = sum(1 for r in results if r["status"] == "PASS")
    total = len(results)

    print("=" * 64)
    print("SummaryManager.process_summary 测试套件（T1-T5）")
    print("=" * 64)
    for r in results:
        print(f"[{r['status']}] {r['id']} {r['title']}")
        for desc, val, ok in r["checks"]:
            print(f"    {'OK ' if ok else 'ERR'} {desc}: {val}")
    print("=" * 64)
    print(f"结果：通过 {passed}/{total}")

    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "summary_manager_report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(render_html(results))
    print(f"HTML 报告已生成：{report_path}")

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
