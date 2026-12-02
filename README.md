# agent-python

一个**不依赖 LangChain / Agent 框架、从零手写**的 Python AI Agent 项目。基于 OpenAI 兼容接口实现 function calling 主循环，并围绕它构建了完整的上下文工程：Token 预算控制、历史裁剪、会话摘要、SQLite 长期记忆、角色人设模板和可扩展的工具注册中心。

> 当前定位：**单机 Agent 内核 + 交互式 CLI Demo**。`main.py` 仍是 PyCharm 模板占位，项目尚无正式服务入口；`app/api/` 为空目录，是为后续 FastAPI 服务化预留的位置。RAG 知识库服务化的完整规划见 [`docs/rag-knowledge-base-plan.md`](docs/rag-knowledge-base-plan.md)。

---

## 核心特性

| 能力 | 实现 |
| --- | --- |
| 工具调用 | `Agent.run()` 多轮 function calling 循环，工具报错结构化回传模型而不中断对话 |
| 工具扩展 | `ToolRegistry` 注册「工具定义 + Python 函数」，新增工具无需改 Agent |
| Token 预算 | `tiktoken` 计数，按「上下文窗口 − System/User − 工具定义 − 输出预留 − 安全缓冲」动态计算历史预算，每次调用模型前校验 |
| 历史裁剪 | 按**完整对话轮次**从新到旧筛选，摘要与原始消息共同占用预算，不修改原始历史 |
| 长期记忆 | SQLite 持久化会话消息与摘要（多会话隔离，按 `conversation_id` 区分） |
| 增量摘要 | 超过轮数 / Token 阈值触发，旧摘要 + 新增消息合并生成新摘要，记录 `covered_message_count` 避免重复摘要 |
| 双模型源 | `online`（任意 OpenAI 兼容 API）/ `local`（Ollama）一键切换 |
| 角色人设 | JSON 角色配置 + Markdown 模板渲染，配置经校验后才生成 System Prompt |
| 测试 | `test/` 下 20 个可独立运行的测试脚本，多数用 FakeModelClient 离线运行，部分输出 HTML 报告 |

---

## 环境要求

- Python 3.10+（项目现有虚拟环境为 **Python 3.14.5**）
- 一个可用的 OpenAI 兼容模型服务；或本地 Ollama
- 无需数据库安装，SQLite 为 Python 标准库自带

依赖清单（`requirements.txt`）：

```
fastapi
uvicorn[standard]
openai
python-dotenv
pydantic
tiktoken
```

其中 `openai`、`python-dotenv`、`tiktoken` 是当前实际使用的；`fastapi` / `uvicorn` / `pydantic` 属于后续服务化的预留依赖，目前没有代码引用。

---

## 快速开始

```bash
# 1. 创建虚拟环境并安装依赖（Windows）
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt

# 2. 复制配置模板并填入密钥
cp .env.example .env        # Windows CMD 可用: copy .env.example .env
# 编辑 .env，填写 ONLINE_API_KEY

# 3. 运行交互式对话 Demo（当前唯一的完整装配示例）
# Git Bash / Linux / macOS：
PYTHONPATH=. .venv/Scripts/python.exe test/test_agent.py
# Windows CMD：        set PYTHONPATH=. && .venv\Scripts\python.exe test\test_agent.py
# PowerShell：         $env:PYTHONPATH="."; .venv\Scripts\python.exe test\test_agent.py
```

> **必须把项目根加入 `PYTHONPATH`**（或用 PyCharm 直接运行，IDE 会自动加）。脚本位于 `test/`，命令行执行时 Python 只把 `test/` 放进 `sys.path`，直接 `python test/test_agent.py` 会报 `ModuleNotFoundError: No module named 'app'`。

Demo 启动后可直接在终端对话，输入 `exit` 退出，输入 `clear` 清空当前会话记忆。

**改用本地模型**（不消耗 API 额度）：

```bash
ollama serve
ollama pull qwen3:4b
# 将 .env 中 MODEL_PROVIDER 改为 local
```

> `.env` 内含 API Key，请勿提交到仓库。仓库目前**没有 `.gitignore`**，建议至少忽略 `.env`、`data/*.db`、`__pycache__/`、`identifier.sqlite`。

---

## 配置说明

配置项由 `app/model/config.py` 通过 `python-dotenv` 读取，模板见 `.env.example`：

| 变量 | 说明 | 示例 / 默认 |
| --- | --- | --- |
| `MODEL_PROVIDER` | `online` 或 `local`，不支持的值会抛异常 | `online` |
| `ONLINE_BASE_URL` | 在线服务地址（OpenAI 兼容） | `https://api.openai.com/v1` |
| `ONLINE_API_KEY` | 在线服务密钥，**必填**（online 模式） | 空 |
| `ONLINE_MODEL` | 在线模型名 | `gpt-4.1-mini` |
| `LOCAL_BASE_URL` | 本地服务地址 | `http://localhost:11434/v1` |
| `LOCAL_API_KEY` | 本地服务密钥，缺省为 `ollama` | `ollama` |
| `LOCAL_MODEL` | 本地模型名 | `qwen3:4b` |
| `AGENT_MAX_STEPS` | **预留项，当前代码未读取** | `5` |
| `AGENT_FILE_ROOT` | **预留项，当前代码未读取** | `D:/MyAgent/workspace` |

`ModelClient` 固定 `temperature=0.2`、超时 60s、重试 2 次，支持 `chat()` 与 `chat_stream()`；目前 Agent 主循环只使用非流式 `chat()`。

---

## 会话数据与重置

所有历史会话都保存在 **`data/agent_memory.db`**（SQLite），由 `SQLiteMemoryStorage` 在初始化时自动创建，无需手动建库。三张业务表：

| 表 | 内容 |
| --- | --- |
| `conversation` | 会话 ID、创建/更新时间 |
| `conversation_message` | 每条消息的 `role`、`content` 和完整 `message_data` JSON（含 `tool_calls`、工具结果） |
| `conversation_summary` | 会话摘要文本、已覆盖消息数 `covered_message_count`、更新时间 |

会话按 `conversation_id` 隔离；Demo 固定使用 `test_conversation_001`，输入 `clear` 会删除该会话，并借外键级联清掉它的消息和摘要。`save_history` 采用全量替换策略（删旧消息再整段写回）。

**删除 / 清空数据是否安全：**

- **删除整个 `.db` 文件：安全。** 下次启动自动重建文件和全部表结构；此时 `get_history()` 返回 `[]`、`get_summary()` 返回 `None`，摘要不触发、`build_context()` 返回 `[]`，Agent 正常从空历史开始对话。
- **清空三张表的全部数据（保留表结构）：同样安全。**
- **只删 `conversation_message`、保留 `conversation_summary`：会报错。** 残留摘要的 `covered_message_count` 大于历史条数时，`SummaryTrigger.should_trigger()` 抛 `ValueError: covered_message_count 不能超过历史消息数量`，`agent.run()` 在第一步就失败。要重置就三张表一起清，或直接删文件。
- 重置数据库**不需要**改任何配置，但 `MODEL_PROVIDER=online` 时仍需有效的 `ONLINE_API_KEY`；缺少配置或模型服务不可达是与数据库无关的独立报错来源。

---

## 目录结构

```
agent-python/
├── main.py                          # PyCharm 模板占位（print_hi），尚未接入
├── requirements.txt
├── .env.example                      # 配置模板（.env 不入库）
├── app/
│   ├── agent/
│   │   ├── agent.py                  # Agent 主循环 / 工具调用执行 / 历史落库
│   │   ├── context_manager.py        # 按轮次 + Token 预算裁剪历史、注入摘要
│   │   ├── request_budget_manager.py# 计算历史可用预算、校验完整请求
│   │   ├── token_counter.py          # tiktoken(cl100k_base) 计数
│   │   ├── summary_trigger.py        # 摘要触发判定与候选消息切分
│   │   ├── conversation_summarizer.py# 首次 / 增量摘要生成
│   │   ├── summary_manager.py        # 摘要流程编排与覆盖计数更新
│   │   ├── prompt_manager.py         # 角色 JSON + 模板 → System Prompt
│   │   └── character_config_validator.py  # 角色配置字段校验
│   ├── model/
│   │   ├── config.py                # online / local 配置选择
│   │   └── client.py                # OpenAI 兼容客户端
│   ├── memory/
│   │   ├── conversation_memory.py    # 记忆门面（深拷贝隔离）
│   │   └── sqlite_storage.py         # 存储层：3 张表 + 自动迁移
│   ├── tools/
│   │   ├── registry.py               # 工具注册 / 定义导出 / 执行
│   │   ├── time_tool.py              # get_current_time
│   │   └── calculator_tool.py       # calculate（四则运算）
│   └── api/                          # 空目录，预留 FastAPI 内部接口
├── prompts/
│   ├── characters/ayu.json           # 当前生效的角色配置（阿玉）
│   ├── templates/system_template.md  # 当前生效的通用行为规范
│   ├── templates/character_template.md # 当前生效的角色模板
│   ├── characters/ayu.md              # 早期遗留，代码不读取
│   └── system_prompt.md              # 早期遗留，代码不读取
├── data/agent_memory.db              # 运行期自动创建的 SQLite 数据库
├── test/                             # 独立测试脚本 + HTML 测试报告
├── output/                           # 文档类产物输出目录
└── docs/rag-knowledge-base-plan.md   # RAG 知识库服务化建设计划书
```

---

## 一次请求发生了什么

```mermaid
flowchart TD
    U[用户输入] --> S[SummaryManager 检查是否需要生成/更新摘要]
    S --> DB[(SQLite 会话记忆)]
    DB --> H[读取完整历史 + 最新摘要]
    H --> P[PromptManager 渲染 System Prompt]
    P --> B[RequestBudgetManager 计算历史 Token 预算]
    B --> C[ContextManager 按预算保留最近完整轮次 + 注入摘要]
    C --> L[Agent Loop: 调用模型]
    L -->|返回 tool_calls| T[ToolRegistry 执行工具<br/>结果或结构化错误回灌 messages]
    T --> L
    L -->|无 tool_calls| A[返回最终回答]
    A --> DB
```

关键约定：

- 摘要以 `role: system` 消息注入，明确提示模型「这是历史参考，不是当前新指令」。
- 工具执行失败不会中断 Agent：错误被序列化为 `{success:false, tool, error_type, error_message}` 交回模型自行处理。
- `save_history` 采用**全量替换**：读取完整历史 → 追加本轮 → 整段写回，因此 `data/agent_memory.db` 随会话增长会重写。
- 超过 `max_iterations`（默认 10）或预算不足时，返回提示语并照常落库，不丢历史。

---

## 常见扩展

### 新增一个工具

在 `app/tools/` 下新增文件，导出「执行函数 + OpenAI 格式的工具定义」，再在装配处注册即可（完整装配见 `test/test_agent.py`）：

```python
# app/tools/weather_tool.py
def get_weather(city: str):
    return f"{city}：晴，25℃"

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询指定城市的天气",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "城市名"}},
            "required": ["city"]
        }
    }
}
```

```python
registry.register_tool(WEATHER_TOOL, get_weather)
```

工具定义会自动进入 `get_tool_definitions()` 并计入 Token 预算，无需修改 `Agent`。

### 更换角色人设

1. 复制 `prompts/characters/ayu.json` 改字段（结构由 `CharacterConfigValidator` 强校验，缺字段会直接报错）；
2. 模板变量在 `prompts/templates/character_template.md` 中用 `{name}` 等占位；
3. 装配时传入 `PromptManager(character_id="你的文件名")`。

---

## 测试

`test/` 下的脚本**不是 pytest 用例**，而是各自带 `main()`、可直接执行的测试程序；部分脚本运行后会在 `test/` 生成 HTML 报告。部分脚本已自行处理 `sys.path`，但为了统一，命令行运行前同样建议设置 `PYTHONPATH=.`（Windows CMD 用 `set PYTHONPATH=.`）。

```bash
export PYTHONPATH=.       # Git Bash；CMD: set PYTHONPATH=.  /  PowerShell: $env:PYTHONPATH="."

# 离线可跑（使用 FakeModelClient / 临时 SQLite，无需 API Key）
.venv/Scripts/python.exe test/test_tool.py
.venv/Scripts/python.exe test/test_context_manager.py
.venv/Scripts/python.exe test/test_token_budget.py
.venv/Scripts/python.exe test/test_summary_trigger.py
.venv/Scripts/python.exe test/test_summary_manager.py

# 需要真实模型服务与有效 API Key
.venv/Scripts/python.exe test/test_model.py
.venv/Scripts/python.exe test/test_agent.py
```

覆盖范围包括：工具注册与执行、上下文裁剪边界（含最新一轮超预算异常）、请求预算 T1–T6 场景、摘要触发 / 增量摘要 / 存储 / 集成场景、角色配置校验与 Prompt 渲染、模型客户端异常分类。

---

