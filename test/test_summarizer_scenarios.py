# -*- coding: utf-8 -*-
"""
ConversationSummarizer 三场景测试（S1-S3）

场景：
  S1 首次摘要是否正确
  S2 增量摘要是否正确
  S3 模型调用失败时是否不会修改旧摘要

说明：
  ConversationSummarizer.summarize() 是无状态方法——它只“返回”新摘要字符串，
  本身既不持有也不写回旧摘要。旧摘要由调用方（SummaryManager/存储层）持有，
  只在 summarize 成功返回时才写回。因此 S3 用 FakeSummaryHolder 模拟这一写回逻辑：
  模型调用失败（抛异常 / 返回空内容）时 summarize 不产出新值，写回不发生，
  旧摘要保持不变。

运行方式（在项目根目录）:
    .venv/Scripts/python.exe test/test_summarizer_scenarios.py

运行后会生成 HTML 测试报告 test/summarizer_scenarios_report.html。
"""

import os
import sys
import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.agent.conversation_summarizer import ConversationSummarizer


# ---------------------------------------------------------------------------
# Fake 模型客户端 / 调用方
# ---------------------------------------------------------------------------

class _Msg:
    def __init__(self, content):
        self.content = content


class FakeResponse:
    def __init__(self, content):
        choice = type("C", (), {"message": _Msg(content)})()
        self.choices = [choice]


class FakeModelClient:
    """脚本化模型客户端：可返回预置响应，或抛指定异常以模拟调用失败。"""

    def __init__(self, responses=None, error=None):
        self._responses = list(responses or [])
        self._error = error
        self.call_count = 0
        self.calls = []  # 记录每次 chat 收到的 messages

    def chat(self, messages, **kwargs):
        self.call_count += 1
        self.calls.append(messages)
        if self._error is not None:
            raise self._error
        if not self._responses:
            raise RuntimeError("FakeModelClient 响应队列已耗尽")
        return self._responses.pop(0)


class FakeSummaryHolder:
    """
    模拟真实调用方：持有一份旧摘要，仅当 summarize 成功返回时才写回。
    若 summarize 抛异常，则 `self.summary = new` 不会执行，旧摘要保持不变。
    """

    def __init__(self, summarizer, old_summary):
        self.summarizer = summarizer
        self.summary = old_summary

    def update(self, messages):
        new_summary = self.summarizer.summarize(
            messages=messages,
            existing_summary=self.summary,
        )
        self.summary = new_summary  # 失败(抛异常)时此行不会执行
        return new_summary


# ---------------------------------------------------------------------------
# 场景测试
# ---------------------------------------------------------------------------

def test_S1_first_summary():
    """S1 首次摘要：无已有摘要时正确生成摘要，且请求为首次模式。"""
    SCRIPTED = "用户询问今日天气，助手回复晴、25 度，适合外出。"
    fake = FakeModelClient(responses=[FakeResponse(SCRIPTED)])
    summarizer = ConversationSummarizer(model_client=fake)

    messages = [
        {"role": "user", "content": "今天天气怎么样？"},
        {"role": "assistant", "content": "今天晴，25 度，适合外出。"},
    ]
    result = summarizer.summarize(messages=messages)

    sys_prompt = fake.calls[0][0]["content"] if fake.calls else ""
    user_prompt = fake.calls[0][1]["content"] if fake.calls else ""

    checks = []
    checks.append(("返回模型生成的摘要文本",
                   repr(result), result == SCRIPTED))
    checks.append(("模型被调用 1 次",
                   f"{fake.call_count} 次", fake.call_count == 1))
    checks.append(("请求为首次摘要模式（不含“旧摘要”合并逻辑）",
                   f"含'旧摘要'={'是' if '旧摘要' in user_prompt else '否'}",
                   "旧摘要" not in user_prompt))
    checks.append(("请求携带本次待摘要的历史消息",
                   f"含用户问题={'是' if '今天天气怎么样' in user_prompt else '否'}",
                   "今天天气怎么样" in user_prompt))
    checks.append(("请求包含 system 摘要提示词",
                   f"system 长度={len(sys_prompt)}",
                   "对话历史摘要助手" in sys_prompt))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": (f"无 existing_summary → 首次模式请求；模型返回: {SCRIPTED}\n"
                     f"summarize 返回: {result}"),
    }


def test_S2_incremental_summary():
    """S2 增量摘要：旧摘要与新增消息合并后生成更新摘要。"""
    EXISTING = "用户是 Java 后端开发者，正在学习 Python。"
    NEW = "我最近接手了一个 Go 语言项目。"
    SCRIPTED = "用户是 Java 后端开发者，正在学习 Python，最近接手了一个 Go 项目。"
    fake = FakeModelClient(responses=[FakeResponse(SCRIPTED)])
    summarizer = ConversationSummarizer(model_client=fake)

    result = summarizer.summarize(
        messages=[{"role": "user", "content": NEW}],
        existing_summary=EXISTING,
    )

    user_prompt = fake.calls[0][1]["content"] if fake.calls else ""
    checks = []
    checks.append(("返回合并后的摘要",
                   repr(result), result == SCRIPTED))
    checks.append(("模型被调用 1 次",
                   f"{fake.call_count} 次", fake.call_count == 1))
    checks.append(("请求为增量模式（含“旧摘要”字样）",
                   f"含'旧摘要'={'是' if '旧摘要' in user_prompt else '否'}",
                   "旧摘要" in user_prompt))
    checks.append(("请求携带旧摘要（保留旧信息）",
                   f"含旧摘要={'是' if EXISTING in user_prompt else '否'}",
                   EXISTING in user_prompt))
    checks.append(("请求携带新增消息（补充新信息）",
                   f"含新消息={'是' if NEW in user_prompt else '否'}",
                   NEW in user_prompt))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": (f"旧摘要: {EXISTING}\n新增消息: {NEW}\n"
                     f"旧摘要与新消息一并提交模型；返回(合并后): {result}"),
    }


def test_S3_model_failure_keeps_old_summary():
    """S3 模型调用失败：不产出新摘要，调用方不写回，旧摘要保持原样。"""
    OLD = "用户偏好使用 Python，目前居住在上海。"
    NEW_MESSAGES = [{"role": "user", "content": "补充一下，我正在开发一个 AI Agent。"}]

    # 子场景 a：模型调用直接抛异常（如网络/服务故障）
    err = RuntimeError("模型服务不可用")
    fake_a = FakeModelClient(error=err)
    holder_a = FakeSummaryHolder(ConversationSummarizer(fake_a), OLD)
    caught_a = None
    try:
        holder_a.update(NEW_MESSAGES)
    except Exception as e:
        caught_a = e

    # 子场景 b：模型返回空内容 → summarize 内部抛 ValueError
    fake_b = FakeModelClient(responses=[FakeResponse("   ")])
    holder_b = FakeSummaryHolder(ConversationSummarizer(fake_b), OLD)
    caught_b = None
    try:
        holder_b.update(NEW_MESSAGES)
    except Exception as e:
        caught_b = e

    req_a = fake_a.calls[0][1]["content"] if fake_a.calls else ""

    checks = []
    checks.append(("模型调用抛异常时异常向上传播（调用方可感知失败）",
                   f"{type(caught_a).__name__}: {caught_a}",
                   isinstance(caught_a, RuntimeError)))
    checks.append(("异常场景下模型确实被调用了（失败发生在调用阶段）",
                   f"{fake_a.call_count} 次", fake_a.call_count == 1))
    checks.append(("失败仍走增量路径：请求携带旧摘要",
                   f"含旧摘要={'是' if OLD in req_a else '否'}",
                   OLD in req_a))
    checks.append(("模型调用抛异常后旧摘要未被修改",
                   repr(holder_a.summary), holder_a.summary == OLD))
    checks.append(("模型返回空内容时抛 ValueError",
                   f"{type(caught_b).__name__}: {caught_b}",
                   isinstance(caught_b, ValueError)))
    checks.append(("模型返回空内容后旧摘要未被修改",
                   repr(holder_b.summary), holder_b.summary == OLD))
    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": (
            f"调用方初始旧摘要: {OLD}\n"
            f"a) 模型抛 RuntimeError → 捕获 {type(caught_a).__name__}，写回未发生，holder.summary 仍为旧摘要\n"
            f"b) 模型返回空白 → 抛 ValueError，写回未发生，holder.summary 仍为旧摘要\n"
            "注：ConversationSummarizer 无状态、不自行写回摘要；'不修改旧摘要'由调用方"
            "'仅在 summarize 成功返回时写回'这一模式保证。"
        ),
    }


# ---------------------------------------------------------------------------
# 执行 & 报告生成
# ---------------------------------------------------------------------------

TESTS = [
    ("S1", "首次摘要是否正确", "无已有摘要时正确生成摘要（首次模式）", test_S1_first_summary),
    ("S2", "增量摘要是否正确", "旧摘要与新增消息合并生成更新摘要", test_S2_incremental_summary),
    ("S3", "模型调用失败不修改旧摘要", "失败时不产出新摘要、不写回，旧摘要保持原样", test_S3_model_failure_keeps_old_summary),
]


def run_all():
    results = []
    for sid, title, expect, fn in TESTS:
        try:
            r = fn()
        except Exception as e:
            import traceback
            r = {
                "status": "FAIL",
                "checks": [("执行未捕获异常", repr(e), False)],
                "evidence": traceback.format_exc(),
            }
        r["id"] = sid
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
<title>ConversationSummarizer 三场景测试报告</title></head>
<body style="font-family:-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;
             background:#f0f2f5;color:#222;max-width:920px;margin:0 auto;padding:24px">
  <h1 style="font-size:22px;margin-bottom:4px">ConversationSummarizer 三场景测试报告</h1>
  <div style="color:#666;font-size:13px">生成时间：{now} ｜ 测试对象：app/agent/conversation_summarizer.py</div>
  <div style="margin:16px 0;padding:14px 18px;background:{summary_color};color:#fff;border-radius:8px;
              font-size:16px;font-weight:600">通过 {passed} / {total} 个场景</div>
  {rows}
  <div style="margin-top:18px;color:#888;font-size:12px">
    说明：使用脚本化 Fake Model Client 模拟模型返回与调用失败，无需真实 API。
    S3 中 ConversationSummarizer 为无状态方法，'不修改旧摘要'由调用方
    '仅在 summarize 成功返回时写回' 的模式保证，测试用 FakeSummaryHolder 模拟该模式。
  </div>
</body></html>"""
    return html


def main():
    results = run_all()
    passed = sum(1 for r in results if r["status"] == "PASS")
    total = len(results)

    print("=" * 60)
    print("ConversationSummarizer 三场景测试（S1-S3）")
    print("=" * 60)
    for r in results:
        print(f"[{r['status']}] {r['id']} {r['title']}")
        for desc, val, ok in r["checks"]:
            print(f"    {'OK ' if ok else 'ERR'} {desc}: {val}")
    print("=" * 60)
    print(f"结果：通过 {passed}/{total}")

    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "summarizer_scenarios_report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(render_html(results))
    print(f"HTML 报告已生成：{report_path}")


if __name__ == "__main__":
    main()
