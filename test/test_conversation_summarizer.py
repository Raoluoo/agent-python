# -*- coding: utf-8 -*-
"""
对话摘要器测试套件（T1-T7）

通过脚本化的 Fake Model Client 模拟模型返回，无需真实 API Key 即可
完整验证 ConversationSummarizer 的首摘要、增量摘要、信息修正、空输入跳过、
类型校验与空内容校验等行为。

运行方式（在项目根目录）:
    .venv/Scripts/python.exe test/test_conversation_summarizer.py

运行后会：
  1. 在控制台打印每个用例结果；
  2. 生成 HTML 测试报告 test/conversation_summarizer_report.html。
"""

import os
import sys
import datetime

# 确保项目根目录在 sys.path 中，使 `import app...` 可用
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.agent.conversation_summarizer import ConversationSummarizer


# ---------------------------------------------------------------------------
# Fake Model Client（模拟 OpenAI SDK 返回结构）
# ---------------------------------------------------------------------------

class _Msg:
    def __init__(self, content):
        self.content = content


class FakeResponse:
    def __init__(self, content):
        choice = type("C", (), {"message": _Msg(content)})()
        self.choices = [choice]


class FakeModelClient:
    """脚本化模型客户端：按队列返回预置响应，并记录每次调用。"""

    def __init__(self, responses):
        self._responses = list(responses)
        self.call_count = 0
        self.calls = []  # 记录每次 chat 收到的 messages

    def chat(self, messages, **kwargs):
        self.call_count += 1
        self.calls.append(messages)
        if not self._responses:
            raise RuntimeError("FakeModelClient 响应队列已耗尽")
        return self._responses.pop(0)


# ---------------------------------------------------------------------------
# 测试用例
# ---------------------------------------------------------------------------

def test_T1_first_summary():
    """T1 首次摘要：正常生成摘要。"""
    SCRIPTED = "用户想了解天气，助手提供了今日天气预报。"
    fake = FakeModelClient([FakeResponse(SCRIPTED)])
    s = ConversationSummarizer(model_client=fake)

    messages = [
        {"role": "user", "content": "今天天气怎么样？"},
        {"role": "assistant", "content": "今天晴，25 度，适合外出。"},
    ]
    result = s.summarize(messages=messages)

    checks = []
    checks.append(("返回模型生成的摘要文本",
                   repr(result), result == SCRIPTED))
    checks.append(("向模型发起了 1 次请求",
                   f"{fake.call_count} 次", fake.call_count == 1))
    # 首次摘要模式下请求不应包含“旧摘要”字样
    first_mode = "旧摘要" not in fake.calls[0][1]["content"]
    checks.append(("首次摘要模式（请求不含旧摘要合并逻辑）",
                   f"含'旧摘要'={('旧摘要' in fake.calls[0][1]['content'])}",
                   first_mode))

    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": f"模型返回: {SCRIPTED}\nsummarize 返回: {result}",
    }


def test_T2_incremental_summary():
    """T2 增量摘要：旧摘要与新增消息合并。"""
    EXISTING = "用户是 Java 后端开发者，正在学习 Python。"
    NEW = "用户刚接手了一个 Go 语言项目。"
    SCRIPTED = "用户是 Java 后端开发者，正在学习 Python，并刚接手一个 Go 项目。"
    fake = FakeModelClient([FakeResponse(SCRIPTED)])
    s = ConversationSummarizer(model_client=fake)

    new_messages = [{"role": "user", "content": NEW}]
    result = s.summarize(messages=new_messages, existing_summary=EXISTING)

    req_content = fake.calls[0][1]["content"]
    checks = []
    checks.append(("返回合并后的摘要",
                   repr(result), result == SCRIPTED))
    checks.append(("向模型发起了 1 次请求",
                   f"{fake.call_count} 次", fake.call_count == 1))
    checks.append(("请求中包含旧摘要（合并旧信息）",
                   f"含旧摘要文本={EXISTING[:10]}...: {'是' if EXISTING in req_content else '否'}",
                   EXISTING in req_content))
    checks.append(("请求中包含新增消息（补充新信息）",
                   f"含新增文本: {'是' if NEW in req_content else '否'}",
                   NEW in req_content))

    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": (f"旧摘要: {EXISTING}\n新增消息: {NEW}\n"
                     f"模型返回(合并后): {SCRIPTED}"),
    }


def test_T3_correction_updates_summary():
    """T3 新消息修正旧信息：摘要更新为最新状态。"""
    EXISTING = "用户居住在北京市。"
    NEW = "我搬到了上海市，现在长期在上海工作。"
    SCRIPTED = "用户长期居住在上海市（已从北京市迁出）。"
    fake = FakeModelClient([FakeResponse(SCRIPTED)])
    s = ConversationSummarizer(model_client=fake)

    new_messages = [{"role": "user", "content": NEW}]
    result = s.summarize(messages=new_messages, existing_summary=EXISTING)

    req_content = fake.calls[0][1]["content"]
    checks = []
    checks.append(("返回已修正为最新状态的摘要",
                   repr(result), result == SCRIPTED))
    checks.append(("请求同时携带旧摘要（含被修正的旧信息）",
                   f"含'北京市': {'是' if '北京市' in req_content else '否'}",
                   "北京市" in req_content))
    checks.append(("请求携带新消息（含修正后的最新信息）",
                   f"含'上海市': {'是' if '上海市' in req_content else '否'}",
                   "上海市" in req_content))
    checks.append(("最终摘要反映最新状态（包含最新居住地“上海市”）",
                   f"含'上海市': {'是' if '上海市' in result else '否'}",
                   "上海市" in result))

    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": (f"旧摘要(北京市) + 新消息(上海市) 一并提交模型；\n"
                     f"模型返回(已更新为最新): {SCRIPTED}\n"
                     f"(语义修正依赖模型，此处验证请求正确合并新旧信息且返回最新结果)"),
    }


def test_T4_empty_new_messages():
    """T4 新消息为空：返回旧摘要，不调用模型。"""
    EXISTING = "用户喜欢喝咖啡，使用 Mac 电脑。"
    fake = FakeModelClient([])  # 若被调用将因无响应而报错
    s = ConversationSummarizer(model_client=fake)

    result = s.summarize(messages=[], existing_summary=EXISTING)

    checks = []
    checks.append(("返回旧摘要原文",
                   repr(result), result == EXISTING))
    checks.append(("未向模型发起任何请求（跳过摘要）",
                   f"模型调用 {fake.call_count} 次", fake.call_count == 0))

    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": (f"输入 messages=[]，existing_summary='{EXISTING}'\n"
                     f"summarize 直接返回旧摘要，模型调用次数={fake.call_count}"),
    }


def test_T5_messages_type_error():
    """T5 messages 类型错误：抛出 TypeError。"""
    fake = FakeModelClient([])
    s = ConversationSummarizer(model_client=fake)

    raised = False
    try:
        # 故意传入非列表类型
        s.summarize(messages="这不是列表", existing_summary=None)
    except TypeError:
        raised = True

    checks = []
    checks.append(("抛出 TypeError",
                   f"raised={raised}", raised))
    checks.append(("类型错误时不调用模型",
                   f"模型调用 {fake.call_count} 次", fake.call_count == 0))

    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": "messages='这不是列表'（str）非 list，应在入口处抛出 TypeError。",
    }


def test_T6_existing_summary_type_error():
    """T6 existing_summary 类型错误：抛出 TypeError。"""
    fake = FakeModelClient([])
    s = ConversationSummarizer(model_client=fake)

    messages = [{"role": "user", "content": "你好"}]
    raised = False
    try:
        # existing_summary 为非 None 且非 str（此处用 int）
        s.summarize(messages=messages, existing_summary=123)
    except TypeError:
        raised = True

    checks = []
    checks.append(("抛出 TypeError",
                   f"raised={raised}", raised))
    checks.append(("类型错误时不调用模型",
                   f"模型调用 {fake.call_count} 次", fake.call_count == 0))

    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": "existing_summary=123（int）非 str 且非 None，应抛出 TypeError。",
    }


def test_T7_model_returns_empty():
    """T7 模型返回空内容：抛出 ValueError。"""
    fake = FakeModelClient([FakeResponse("")])  # 空内容
    s = ConversationSummarizer(model_client=fake)

    messages = [{"role": "user", "content": "请总结一下我们的对话。"}]
    raised = False
    err_type = None
    try:
        s.summarize(messages=messages)
    except ValueError as e:
        raised = True
        err_type = "ValueError"
    except Exception as e:
        err_type = type(e).__name__

    checks = []
    checks.append(("抛出 ValueError",
                   f"err_type={err_type}", raised))
    checks.append(("模型被调用一次（空内容在调用后才被发现）",
                   f"模型调用 {fake.call_count} 次", fake.call_count == 1))

    ok = all(c[2] for c in checks)
    return {
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
        "evidence": ("模型返回 content=''（空），summarize 应判定为无效摘要并抛出 "
                     "ValueError('模型未生成有效的对话摘要')。"),
    }


# ---------------------------------------------------------------------------
# 执行 & 报告生成
# ---------------------------------------------------------------------------

TESTS = [
    ("T1", "首次摘要", "正常生成摘要", test_T1_first_summary),
    ("T2", "增量摘要", "旧摘要与新增消息合并", test_T2_incremental_summary),
    ("T3", "新消息修正旧信息", "摘要更新为最新状态", test_T3_correction_updates_summary),
    ("T4", "新消息为空", "返回旧摘要，不调用模型", test_T4_empty_new_messages),
    ("T5", "messages 类型错误", "抛出 TypeError", test_T5_messages_type_error),
    ("T6", "existing_summary 类型错误", "抛出 TypeError", test_T6_existing_summary_type_error),
    ("T7", "模型返回空内容", "抛出 ValueError", test_T7_model_returns_empty),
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
<title>对话摘要器测试报告</title></head>
<body style="font-family:-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;
             background:#f0f2f5;color:#222;max-width:920px;margin:0 auto;padding:24px">
  <h1 style="font-size:22px;margin-bottom:4px">对话摘要器测试报告</h1>
  <div style="color:#666;font-size:13px">生成时间：{now} ｜ 测试对象：app/agent/conversation_summarizer.py</div>
  <div style="margin:16px 0;padding:14px 18px;background:{summary_color};color:#fff;border-radius:8px;
              font-size:16px;font-weight:600">通过 {passed} / {total} 个用例</div>
  {rows}
  <div style="margin-top:18px;color:#888;font-size:12px">
    说明：本套测试使用脚本化 Fake Model Client 模拟模型行为，无需真实 API，
    完整覆盖首次/增量/修正摘要、空输入跳过、类型校验与空内容校验。
  </div>
</body></html>"""
    return html


def main():
    results = run_all()
    passed = sum(1 for r in results if r["status"] == "PASS")
    total = len(results)

    print("=" * 60)
    print("对话摘要器测试套件（T1-T7）")
    print("=" * 60)
    for r in results:
        print(f"[{r['status']}] {r['id']} {r['title']}")
        for desc, val, ok in r["checks"]:
            print(f"    {'OK ' if ok else 'ERR'} {desc}: {val}")
    print("=" * 60)
    print(f"结果：通过 {passed}/{total}")

    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "conversation_summarizer_report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(render_html(results))
    print(f"HTML 报告已生成：{report_path}")


if __name__ == "__main__":
    main()
