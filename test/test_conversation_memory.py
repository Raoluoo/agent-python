# -*- coding: utf-8 -*-
"""
对话记忆（摘要）测试套件（T1-T6）

测试对象：app/memory/conversation_memory.py 的 ConversationMemory。

设计要点：
- 本套测试使用 MockStorage 模拟底层存储契约（含外键级联语义），
  仅验证 ConversationMemory 是否正确“委托”到底层存储（调用了正确的方法、
  传入了正确的参数、并呈现出预期的行为），**不重新测试 SQLite 的 SQL 逻辑**。
- MockStorage 中 clear_history 会一并移除该会话的摘要，对应 SQLite 中
  conversation_summary 表对 conversation 的 ON DELETE CASCADE。

运行方式（在项目根目录）:
    .venv/Scripts/python.exe test/test_conversation_memory.py

运行后会生成 HTML 测试报告 test/conversation_memory_report.html。
"""

import os
import sys
import datetime
from copy import deepcopy

# 确保项目根目录在 sys.path 中，使 `import app...` 可用
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.memory.conversation_memory import ConversationMemory


# ---------------------------------------------------------------------------
# MockStorage：模拟底层存储契约（不含任何真实 SQL）
# ---------------------------------------------------------------------------

class MockStorage:
    """记录调用、按会话保存摘要，并模拟外键级联删除。"""

    def __init__(self):
        self.conversations = set()           # 已存在的会话 id
        self.summaries = {}                 # conversation_id -> 摘要 dict
        self.call_log = []                  # 每次调用的记录

    def _log(self, method, conversation_id, **extra):
        entry = {"method": method, "conversation_id": conversation_id}
        entry.update(extra)
        self.call_log.append(entry)

    def save_summary(self, conversation_id, summary,
                     covered_until_message_id=None):
        self._log("save_summary", conversation_id,
                  summary=summary, covered=covered_until_message_id)
        self.conversations.add(conversation_id)
        self.summaries[conversation_id] = {
            "summary": summary,
            "covered_until_message_id": covered_until_message_id,
            "updated_at": "2026-11-10T16:00:00",
        }

    def get_summary(self, conversation_id):
        self._log("get_summary", conversation_id)
        return deepcopy(self.summaries.get(conversation_id))  # 不存在则返回 None

    def clear_summary(self, conversation_id):
        self._log("clear_summary", conversation_id)
        self.summaries.pop(conversation_id, None)

    def clear_history(self, conversation_id):
        self._log("clear_history", conversation_id)
        # 模拟外键级联：删除会话时一并删除其摘要
        self.conversations.discard(conversation_id)
        self.summaries.pop(conversation_id, None)

    # 以下两个方法仅用于满足接口完整性（本套测试不涉及历史消息）
    def save_history(self, conversation_id, messages):
        self._log("save_history", conversation_id)

    def get_history(self, conversation_id):
        self._log("get_history", conversation_id)
        return []

    def call_count(self, method):
        return sum(1 for c in self.call_log if c["method"] == method)

    def called_with(self, method, conversation_id):
        return any(c["method"] == method and c["conversation_id"] == conversation_id
                   for c in self.call_log)


# ---------------------------------------------------------------------------
# 测试用例
# ---------------------------------------------------------------------------

def test_T1_save_summary():
    """T1 保存摘要：摘要成功保存。"""
    storage = MockStorage()
    mem = ConversationMemory(storage=storage)
    conv = "conv_T1"
    text = "用户是 Python 初学者，正在开发自己的 AI Agent。"

    mem.save_summary(conv, text)

    checks = []
    checks.append(("委托调用底层 storage.save_summary",
                   f"save_summary 调用={storage.call_count('save_summary')} 次",
                   storage.called_with("save_summary", conv)))
    checks.append(("摘要内容正确写入存储",
                   f"存储摘要={storage.summaries.get(conv, {}).get('summary')!r}",
                   storage.summaries.get(conv, {}).get("summary") == text))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": f"save_summary('{conv}', 摘要) 后，存储中摘要={storage.summaries.get(conv)}",
    }


def test_T2_get_summary():
    """T2 获取摘要：返回正确的摘要内容。"""
    storage = MockStorage()
    mem = ConversationMemory(storage=storage)
    conv = "conv_T2"
    text = "用户已完成时间工具与计算器工具的接入。"
    mem.save_summary(conv, text)

    result = mem.get_summary(conv)

    checks = []
    checks.append(("委托调用底层 storage.get_summary",
                   f"get_summary 调用={storage.call_count('get_summary')} 次",
                   storage.called_with("get_summary", conv)))
    checks.append(("返回正确的摘要文本",
                   f"result['summary']={result['summary']!r}" if result else f"result={result}",
                   result is not None and result.get("summary") == text))
    # 返回值隔离：修改返回值不应影响存储
    if result is not None:
        result["summary"] = "被篡改"
    re_get = mem.get_summary(conv)
    checks.append(("修改返回对象不影响已存数据（deepcopy 隔离）",
                   f"再次获取 summary={re_get['summary']!r}" if re_get else "None",
                   re_get is not None and re_get.get("summary") == text))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": f"保存: {text}\nget_summary 返回: {result}",
    }


def test_T3_update_summary():
    """T3 更新摘要：新摘要覆盖旧摘要。"""
    storage = MockStorage()
    mem = ConversationMemory(storage=storage)
    conv = "conv_T3"
    old = "旧摘要：用户使用 Java。"
    new = "新摘要：用户改用 Python 开发。"

    mem.save_summary(conv, old)
    mem.save_summary(conv, new)  # 同一会话再次保存，应覆盖
    result = mem.get_summary(conv)

    checks = []
    checks.append(("两次保存都委托了 storage.save_summary",
                   f"save_summary 调用={storage.call_count('save_summary')} 次",
                   storage.call_count("save_summary") == 2))
    checks.append(("最终返回的是新摘要（覆盖旧摘要）",
                   f"summary={result['summary']!r}" if result else "None",
                   result is not None and result.get("summary") == new))
    checks.append(("旧摘要不再存在",
                   f"存储摘要={storage.summaries.get(conv)}",
                   storage.summaries.get(conv, {}).get("summary") == new))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": f"先存'{old}'，再存'{new}'；最终 get_summary={result}",
    }


def test_T4_separate_sessions():
    """T4 不同会话分别保存摘要：会话之间互不影响。"""
    storage = MockStorage()
    mem = ConversationMemory(storage=storage)
    a, b = "conv_A", "conv_B"
    sa = "会话A的摘要"
    sb = "会话B的摘要"

    mem.save_summary(a, sa)
    mem.save_summary(b, sb)

    ga = mem.get_summary(a)
    gb = mem.get_summary(b)

    checks = []
    checks.append(("会话A的保存委托到存储",
                   "是" if storage.called_with("save_summary", a) else "否",
                   storage.called_with("save_summary", a)))
    checks.append(("会话B的保存委托到存储",
                   "是" if storage.called_with("save_summary", b) else "否",
                   storage.called_with("save_summary", b)))
    checks.append(("获取A时返回A的摘要，不受B影响",
                   f"A={ga['summary']!r}" if ga else "None",
                   ga is not None and ga.get("summary") == sa))
    checks.append(("获取B时返回B的摘要，不受A影响",
                   f"B={gb['summary']!r}" if gb else "None",
                   gb is not None and gb.get("summary") == sb))
    # 更新 A 后，B 仍保持独立
    mem.save_summary(a, "A已更新")
    gb2 = mem.get_summary(b)
    checks.append(("更新A后B仍然独立不变",
                   f"B={gb2['summary']!r}" if gb2 else "None",
                   gb2 is not None and gb2.get("summary") == sb))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": f"A摘要={sa}，B摘要={sb}；更新A后B仍为{sb}",
    }


def test_T5_clear_summary():
    """T5 清除摘要：指定会话摘要被清除。"""
    storage = MockStorage()
    mem = ConversationMemory(storage=storage)
    a, b = "conv_A", "conv_B"
    mem.save_summary(a, "A的摘要")
    mem.save_summary(b, "B的摘要")

    mem.clear_summary(a)

    checks = []
    checks.append(("委托调用底层 storage.clear_summary",
                   f"clear_summary 调用={storage.call_count('clear_summary')} 次",
                   storage.called_with("clear_summary", a)))
    checks.append(("指定会话A的摘要被清除",
                   f"get_summary(A)={mem.get_summary(a)}",
                   mem.get_summary(a) is None))
    checks.append(("其他会话B的摘要不受影响",
                   f"get_summary(B)={mem.get_summary(b)}",
                   mem.get_summary(b) is not None
                   and mem.get_summary(b).get("summary") == "B的摘要"))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": "清除 A 摘要后，A.get_summary=None，B 仍保留。",
    }


def test_T6_cascade_clear_history():
    """T6 清除会话历史：对应摘要也被级联清除。"""
    storage = MockStorage()
    mem = ConversationMemory(storage=storage)
    conv = "conv_T6"
    text = "将随会话历史一并级联清除的摘要"

    mem.save_summary(conv, text)
    before = mem.get_summary(conv)  # 清除前应存在
    mem.clear_history(conv)         # 清除会话历史（应级联清除摘要）
    after = mem.get_summary(conv)   # 清除后应为 None

    checks = []
    checks.append(("清除前摘要确实存在",
                   f"before={before}",
                   before is not None and before.get("summary") == text))
    checks.append(("委托调用底层 storage.clear_history",
                   f"clear_history 调用={storage.call_count('clear_history')} 次",
                   storage.called_with("clear_history", conv)))
    checks.append(("会话已从存储中移除（级联的会话侧）",
                   f"会话在集合中={conv in storage.conversations}",
                   conv not in storage.conversations))
    checks.append(("对应摘要被级联清除（get_summary 返回 None）",
                   f"after={after}",
                   after is None))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("save_summary 后摘要存在；clear_history 通过外键级联(ON DELETE CASCADE) "
                     "一并删除 conversation_summary 行，故 get_summary 返回 None。"),
    }


# ---------------------------------------------------------------------------
# 执行 & 报告生成
# ---------------------------------------------------------------------------

TESTS = [
    ("T1", "保存摘要", "摘要成功保存", test_T1_save_summary),
    ("T2", "获取摘要", "返回正确的摘要内容", test_T2_get_summary),
    ("T3", "更新摘要", "新摘要覆盖旧摘要", test_T3_update_summary),
    ("T4", "不同会话分别保存摘要", "会话之间互不影响", test_T4_separate_sessions),
    ("T5", "清除摘要", "指定会话摘要被清除", test_T5_clear_summary),
    ("T6", "清除会话历史", "对应摘要也被级联清除", test_T6_cascade_clear_history),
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
<title>对话记忆（摘要）测试报告</title></head>
<body style="font-family:-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;
             background:#f0f2f5;color:#222;max-width:920px;margin:0 auto;padding:24px">
  <h1 style="font-size:22px;margin-bottom:4px">对话记忆（摘要）测试报告</h1>
  <div style="color:#666;font-size:13px">生成时间：{now} ｜ 测试对象：app/memory/conversation_memory.py</div>
  <div style="margin:16px 0;padding:14px 18px;background:{summary_color};color:#fff;border-radius:8px;
              font-size:16px;font-weight:600">通过 {passed} / {total} 个用例</div>
  {rows}
  <div style="margin-top:18px;color:#888;font-size:12px">
    说明：本套测试使用 MockStorage 模拟底层存储契约（含外键级联语义），
    仅验证 ConversationMemory 是否正确委托底层存储，不重新测试 SQLite 的 SQL 逻辑。
  </div>
</body></html>"""
    return html


def main():
    results = run_all()
    passed = sum(1 for r in results if r["status"] == "PASS")
    total = len(results)

    print("=" * 60)
    print("对话记忆（摘要）测试套件（T1-T6）")
    print("=" * 60)
    for r in results:
        print(f"[{r['status']}] {r['id']} {r['title']}")
        for desc, val, ok in r["checks"]:
            print(f"    {'OK ' if ok else 'ERR'} {desc}: {val}")
    print("=" * 60)
    print(f"结果：通过 {passed}/{total}")

    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "conversation_memory_report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(render_html(results))
    print(f"HTML 报告已生成：{report_path}")


if __name__ == "__main__":
    main()
