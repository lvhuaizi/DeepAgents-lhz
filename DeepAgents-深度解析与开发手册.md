# DeepAgents 源码级深度解析与开发手册

> **基线**：`langchain-ai/deepagents` 本地克隆 `deepagents/`，commit `ee65307`，SDK `deepagents 0.7.44`
> **性质**：静态源码分析（未安装依赖、未实跑 agent）；结论以当前 0.7.44 源码为准
> **链接约定**：所有源码引用为相对路径 + 行号锚点，例如 [`graph.py:296`](deepagents/libs/deepagents/deepagents/graph.py#L296)，点击可在 VSCode 定位到对应行
> **受众**：想理解 Deep Agents 机制、并用它做应用开发的工程人员

---

## 目录

- [Part A · 仓库全景与功能边界](#part-a--仓库全景与功能边界)
  - [A1 一句话定位与三层架构](#a1-一句话定位与三层架构)
  - [A2 目录分类：核心代码 / 文档 / demo](#a2-目录分类核心代码--文档--demo)
  - [A3 monorepo 包地图](#a3-monorepo-包地图)
  - [A4 主要应用场景](#a4-主要应用场景)
  - [A5 短板与边界](#a5-短板与边界)
  - [A6 开发范式](#a6-开发范式)
- [Part B · 开发手册（串联源码）](#part-b--开发手册串联源码)
  - [B0 安装与最小 agent](#b0-安装与最小-agent)
  - [B1 构造链：create_deep_agent 如何组装 agent](#b1-构造链create_deep_agent-如何组装-agent)
  - [B2 执行链：一轮对话里发生了什么](#b2-执行链一轮对话里发生了什么)
  - [B3 自定义工具](#b3-自定义工具)
  - [B4 子代理（SubAgent / CompiledSubAgent / AsyncSubAgent）](#b4-子代理subagent--compiledsubagent--asyncsubagent)
  - [B5 技能 Skills](#b5-技能-skills)
  - [B6 记忆 Memory](#b6-记忆-memory)
  - [B7 后端 Backends](#b7-后端-backends)
  - [B8 权限与 Human-in-the-loop](#b8-权限与-human-in-the-loop)
  - [B9 状态、持久化与流式](#b9-状态持久化与流式)
  - [B10 Profiles 与模型适配](#b10-profiles-与模型适配)
  - [B11 测试与评测](#b11-测试与评测)
- [Part C · 关键机制详解](#part-c--关键机制详解)
  - [C1 中间件 Middleware](#c1-中间件-middleware)
  - [C2 Skill 执行机制](#c2-skill-执行机制)
  - [C3 MCP 执行机制](#c3-mcp-执行机制)
  - [C4 沙箱 Sandbox](#c4-沙箱-sandbox)
  - [C5 记忆机制 Memory](#c5-记忆机制-memory)
  - [C6 上下文管理（压缩 / 驱逐 / 卸载）](#c6-上下文管理压缩--驱逐--卸载)
  - [C7 子代理隔离模型](#c7-子代理隔离模型)
- [Part D · 附录](#part-d--附录)
  - [D1 事实来源与版本](#d1-事实来源与版本)
  - [D2 快速索引](#d2-快速索引)
  - [D3 诚实边界](#d3-诚实边界)
  - [D4 EGM 审阅记录](#d4-egm-审阅记录)

---

# Part A · 仓库全景与功能边界

## A1 一句话定位与三层架构

Deep Agents 是一个 **batteries-included（开箱即用）的 agent harness（装配框架：把模型+工具+中间件按默认值组装成可运行 agent）**：它不是一个新运行时，而是在 LangChain `create_agent()` 之上打包了一套「长期、多步工作」所需的默认能力（文件系统、子代理、上下文管理、技能、记忆、HITL 人机协同）。定位见根 [`README.md`](deepagents/README.md) 第 24 行。

三层架构（见 [`libs/ARCHITECTURE.md`](deepagents/libs/ARCHITECTURE.md)「The three layers」一节）：

```text
Deep Agents   opinionated harness：默认值、middleware、backend、profiles
LangChain     agent 抽象：model + tools + middleware → agent 循环
LangGraph     运行时：state、checkpoints、streaming、interrupts
```

- **LangGraph**：跑 agent 的图运行时，负责状态流转、checkpoint、流式、中断/恢复。
- **LangChain `create_agent()`**：把「模型 + 工具 + 中间件」编成 agent 循环。
- **Deep Agents**：`create_deep_agent()` 组装默认中间件栈 + 配置 backend/subagent/skill/memory/profile，最终调用 LangChain 的 `create_agent()` 返回 `CompiledStateGraph`。

> 判断「某个行为归哪层」是读懂这个仓库的第一要诀：**Deep Agents 通过 middleware 改循环行为、通过 backend 决定文件/记忆/shell 落在哪里、通过 profile 针对具体 provider/model 调优**。详见 [`ARCHITECTURE.md`](deepagents/libs/ARCHITECTURE.md) 的「Construction and execution」。

## A2 目录分类：核心代码 / 文档 / demo

仓库根 [`AGENTS.md`](deepagents/AGENTS.md) 的「Repository routing」一节给出了官方分类口径。以下按「核心代码 / 文档 / demo / 工具」标注：

| 路径 | 类型 | 职责与关键文件 |
|---|---|---|
| `libs/deepagents/deepagents/` | **核心代码** | SDK 本体：`graph.py`（组装入口）、`middleware/`、`backends/`、`profiles/` |
| `libs/deepagents/tests/` | 核心代码（测试） | SDK 单元/集成测试，与源码同构 |
| `libs/code/` | **核心代码**（产品） | `dcode` 终端编码代理：TUI、MCP 客户端、hooks、沙箱 |
| `libs/talon/` | **核心代码**（产品） | 长运行宿主：channel、cron、后台任务、Claude/Codex 会话 |
| `libs/acp/` | **核心代码**（集成） | Agent Client Protocol 编辑器集成 |
| `libs/evals/` | **核心代码**（工具） | 评测套件与 Harbor 集成 |
| `libs/partners/{daytona,modal,runloop,vercel,quickjs}/` | **核心代码**（集成） | 远程沙箱 / JS REPL 集成 |
| `openwiki/` | **文档** | 英文维护者 wiki（生成物，非权威、以源码为准） |
| `README.md` / `AGENTS.md` / `ACTION.md` | **文档** | 仓库说明、开发规范、GitHub Action 入口 |
| `libs/ARCHITECTURE.md` / `libs/DEVELOPMENT.md` | **文档** | 架构总览、开发手册（本报告重要事实来源） |
| `.github/` | 工具 | CI、发布、label 工作流 |
| `examples/`（15 个） | **demo** | 见 [A4](#a4-主要应用场景) |
| `.agents/skills/` | **demo/示例** | 一个示例技能 [`textual-screenshot/SKILL.md`](deepagents/.agents/skills/textual-screenshot/SKILL.md) |
| `.mcp.json` | 工具 | 配置两个 LangChain 文档 MCP（Model Context Protocol，模型上下文协议；仅开发工作流，见 [C3](#c3-mcp-执行机制)） |

**核心 SDK 内部再分层**（相对 `libs/deepagents/deepagents/`）：
- [`graph.py`](deepagents/libs/deepagents/deepagents/graph.py) — `create_deep_agent()`、`DeepAgentState`、中间件装配
- [`middleware/`](deepagents/libs/deepagents/deepagents/middleware/) — 往 agent 循环里加行为（filesystem/skills/memory/subagents/summarization/permissions/rubric…）
- [`backends/`](deepagents/libs/deepagents/deepagents/backends/) — 文件/记忆/shell 落在哪里（protocol/state/store/filesystem/local_shell/sandbox/composite…）
- [`profiles/`](deepagents/libs/deepagents/deepagents/profiles/) — provider/harness 两套 profile 注册表

## A3 monorepo 包地图

这是**独立版本化的 Python monorepo**，无根 `pyproject.toml`，每个包自己的 `pyproject.toml` + `Makefile`（见 [`libs/DEVELOPMENT.md`](deepagents/libs/DEVELOPMENT.md)「Repository layout」）。当前版本（各包 `pyproject.toml` 实测）：

| 包 | 发行名 | 版本 | 角色 | 入口 |
|---|---|---|---|---|
| `libs/deepagents/` | `deepagents` | 0.7.44 | 可复用 agent harness | `create_deep_agent()` |
| `libs/code/` | `deepagents-code` | 0.2.16 | 终端编码代理 `dcode` | `deepagents_code:cli_main` |
| `libs/talon/` | `deepagents-talon` | 0.1.2 | 长运行本地宿主 | `deepagents_talon.__main__:main` |
| `libs/acp/` | `deepagents-acp` | 0.1.0 | ACP 编辑器集成 | `deepagents_acp` |
| `libs/evals/` | `deepagents-evals` | 0.0.1 | 评测与 Harbor 集成 | `deepagents_evals.cli:main` |
| `libs/partners/daytona` | `langchain-daytona` | 0.0.9 | 远程沙箱 | 包内 API |
| `libs/partners/modal` | `langchain-modal` | 0.0.8 | 远程沙箱 | 包内 API |
| `libs/partners/runloop` | `langchain-runloop` | 0.0.7 | 远程沙箱 | 包内 API |
| `libs/partners/vercel` | `langchain-vercel-sandbox` | 0.0.2 | 远程沙箱 | 包内 API |
| `libs/partners/quickjs` | `langchain-quickjs` | 0.4.0 | JS REPL 中间件 | 包内 API |

依赖关系（摘自 [`libs/ARCHITECTURE.md`](deepagents/libs/ARCHITECTURE.md) 与各包 `pyproject.toml`）：`deepagents` SDK 是中心；`code`/`talon`/`acp`/`evals` 都依赖 SDK；`partners` 依赖 SDK 的沙箱基类。注意 `code`/`talon`/`evals` 的 `requires-python` 是 `>=3.14,<3.15`（发布契约，非仓库开发解释器要求）。

## A4 主要应用场景

按 [`examples/README.md`](deepagents/examples/README.md) 的官方分类，加上 `libs/` 里的产品形态：

**研究类**
- [`deep_research/`](deepagents/examples/deep_research/) — 多步 Web 研究（Tavily + 并行子代理 + 反思）
- [`deploy-mcp-docs-agent/`](deepagents/examples/deploy-mcp-docs-agent/) — 用 MCP 工具查 LangChain 文档的研究代理

**编码类**
- [`deploy-coding-agent/`](deepagents/examples/deploy-coding-agent/) — LangSmith 沙箱里的自主编码代理
- [`nvidia_deep_agent/`](deepagents/examples/nvidia_deep_agent/) — NVIDIA Nemotron + RAPIDS GPU 加速研究代理
- `libs/code/`（`dcode`）— 终端里的预构建编码代理（类似 Claude Code），带 TUI（终端界面）/远程沙箱/记忆/HITL

**内容类**
- [`content-builder-agent/`](deepagents/examples/content-builder-agent/) — 用记忆(`AGENTS.md`)+技能+子代理写博客/LinkedIn/tweet
- [`text-to-sql-agent/`](deepagents/examples/text-to-sql-agent/) — 自然语言转 SQL（规划 + 技能工作流）
- [`llm-wiki/`](deepagents/examples/llm-wiki/) — 脚本式 LLM wiki（`langsmith hub` 同步）

**可部署服务类**
- [`deploy-content-writer/`](deepagents/examples/deploy-content-writer/) — 带每用户记忆 + Supabase auth 的内容作者
- [`deploy-gtm-agent/`](deepagents/examples/deploy-gtm-agent/) — 同步+异步子代理编排的 GTM 策略代理
- [`async-subagent-server/`](deepagents/examples/async-subagent-server/) — 自托管 Agent Protocol 服务，把研究者暴露为异步子代理

**高级模式**
- [`ralph_mode/`](deepagents/examples/ralph_mode/) — 每轮新上下文的自主体循环，用文件系统做持久化
- [`downloading_agents/`](deepagents/examples/downloading_agents/) — 下载 zip→解压→运行的「代理即文件夹」
- [`better-harness/`](deepagents/examples/better-harness/) — eval 驱动的 harness 外层优化
- [`rubric_middleware/`](deepagents/examples/rubric_middleware/) — grader 模型打分回环，直到所有标准通过

**产品形态**：`dcode`（终端编码代理）、`talon`（长运行宿主，见 [`examples/talon/`](deepagents/examples/talon/)）、`acp`（编辑器集成）、`evals`（评测）。

## A5 短板与边界

以下为从源码与官方文档**可验证**的边界（不是猜测）：

1. **安全模型是「信任 LLM」**：SDK 包 README 与 [`THREAT_MODEL.md`](deepagents/libs/deepagents/THREAT_MODEL.md) 明确「trust the LLM — 边界靠工具/沙箱层面强制，而非指望模型自律」。默认 `StateBackend` 把文件存在内存 state 里、无 shell，**不提供真实隔离**；要真隔离必须接远程沙箱（partners）。
2. **SDK 不内置 MCP**：核心 SDK `libs/deepagents` 没有 MCP 适配代码；MCP 由 `libs/code`（dcode）承载，SDK 侧要自己通过 `tools=` 传入 MCP 工具（见 [C3](#c3-mcp-执行机制)）。
3. **SDK 不内置真实沙箱**：`backends/sandbox.py` 只有抽象基类 `BaseSandbox`，具体实现是 `LangSmithSandbox` 或 partners 的远程沙箱；显式传入的 `LocalShellBackend` 直接跑在**本地机器**上、无隔离（`create_deep_agent` 默认后端是 `StateBackend`、无 shell，见 [`graph.py:687`](deepagents/libs/deepagents/deepagents/graph.py#L687)）。
4. **`model=None` 已弃用**：[`graph.py:161-189`](deepagents/libs/deepagents/deepagents/graph.py#L161) 中 `get_default_model` 自 0.5.3 弃用、1.0.0 移除；默认回退 `claude-sonnet-4-6`，要求显式传模型。
5. **harness profile 匹配有回退层级**：先精确 `provider:model` 键，再回退到裸 provider 名（为该 provider 设默认），最后空 `HarnessProfile()`；专用键拼错会落到 provider 默认、不报错（见 [B10](#b10-profiles-与模型适配)）。
6. **`FilesystemMiddleware` 与 `SubAgentMiddleware` 不可排除**：被列为必需脚手架，`excluded_middleware` 想剔除会抛 `ValueError`（[`graph.py:266-293`](deepagents/libs/deepagents/deepagents/graph.py#L266)）。
7. **语言/生态**：Python SDK 是主仓；官方 JS 版本是独立仓库 `deepagentsjs`（README 第 44 行）。

## A6 开发范式

Deep Agents 的开发范式可以归纳为**三条实现轴 + 一个装配点 + 一个执行环**：

**三条实现轴**（[`ARCHITECTURE.md`](deepagents/libs/ARCHITECTURE.md)）：
- **middleware** — 往 agent 循环加行为（工具、提示注入、状态、请求清理）
- **backends** — 决定文件、记忆、shell 到底存在哪里（可插拔，统一 `BackendProtocol`）
- **profiles** — 针对具体 provider/model 调优前后两端（provider 管模型构造，harness 管工具/提示/中间件）

**构造期 vs 执行期**：`create_deep_agent()` 是唯一组装入口（构造期）；返回的 `CompiledStateGraph` 被 `invoke/ainvoke/stream` 调用（执行期）。构造期做「解析模型/profile → 解析 backend → 组装中间件栈 → 构建子代理 → 组合系统提示 → 调 `create_agent()`」。

**五个贯穿性范式**：
1. **pluggable backend**：所有文件/记忆访问都走 `BackendProtocol`，换后端不改中间件。
2. **skills-as-prompt**：技能是「带 frontmatter（Markdown 顶部 YAML 元数据块）的 Markdown + 按需披露的工具」，不是代码插件。
3. **subagent 隔离**：isolated（独立上下文）/ fork（继承父会话）/ async（远程后台任务）三种。
4. **middleware 分层**：base 脚手架 → 用户中间件 → profile/tail，顺序固定（见 [C1](#c1-中间件-middleware)）。
5. **trust-the-LLM + 边界强制**：模型可见全部工具，但权限在工具调用时拦截（permissions 是「拒绝」，不是「隐藏」）。

---

# Part B · 开发手册（串联源码）

> 本部分每一节的代码都是**按当前 0.7.44 API** 写的最小示例（可运行，个别仅示意）；运行需安装依赖并配置模型 API key。

## B0 安装与最小 agent

```bash
# Python >= 3.11；官方用 uv
uv add "deepagents==0.7.44"
```

```python
from deepagents import create_deep_agent

agent = create_deep_agent(
    model="anthropic:claude-sonnet-4-6",
    system_prompt="You are a precise research assistant.",
)
result = agent.invoke({"messages": [{"role": "user", "content": "用三句话解释 agent harness"}]})
print(result["messages"][-1].content)
```

默认已经拿到这些能力（工具清单见 [`graph.py:319-327`](deepagents/libs/deepagents/deepagents/graph.py#L319)）：
- 文件工具：`ls`、`read_file`、`write_file`、`edit_file`、`glob`、`grep`
- `execute`（shell；工具始终在列，但 backend 不实现 `SandboxBackendProtocol` 时调用会返回错误）
- `task`（调用子代理）
- 默认通用子代理 + 摘要压缩 + 提示缓存 + 拒答处理（这些来自中间件装配，不在 [`graph.py:319-327`](deepagents/libs/deepagents/deepagents/graph.py#L319) 的工具清单里）

`model` 接受 `provider:model` 字符串或已初始化的 `BaseChatModel`（[`graph.py:343-346`](deepagents/libs/deepagents/deepagents/graph.py#L343)）。**不要传 `model=None`**（已弃用，见 [A5](#a5-短板与边界)）。

## B1 构造链：create_deep_agent 如何组装 agent

入口签名见 [`graph.py:296-316`](deepagents/libs/deepagents/deepagents/graph.py#L296)。完整参数：

```python
create_deep_agent(
    model,                    # str | BaseChatModel | None（None 已弃用）
    tools=None,               # 额外工具，additive（从不删内置工具）
    system_prompt=None,       # 用户指令，放 system prompt 最前（USER 段）
    middleware=(),            # 用户中间件，插在 base 与 tail 之间
    subagents=None,           # SubAgent | CompiledSubAgent | AsyncSubAgent
    skills=None,              # list[str]，技能来源路径
    memory=None,              # list[str]，记忆来源
    permissions=None,         # list[FilesystemPermission]
    backend=None,             # BackendProtocol，默认 StateBackend
    interrupt_on=None,        # dict[str, bool|InterruptOnConfig]，HITL
    response_format=None,     # 结构化输出
    state_schema=None,        # 自定义 state（默认 DeepAgentState）
    context_schema=None,
    checkpointer=None,        # LangGraph checkpointer
    store=None,               # LangGraph BaseStore
    debug=False, name=None, cache=None,
)
```

组装步骤（[`ARCHITECTURE.md`](deepagents/libs/ARCHITECTURE.md)「Construction」列了前六步；第 7 步 `.with_config(...)` 打元数据来自 [`graph.py:1040`](deepagents/libs/deepagents/deepagents/graph.py#L1040)）：
1. 解析模型与 profile
2. 解析 backend（文件/技能/记忆/execute 共用）
3. 组装主 agent 中间件栈
4. 构建默认通用子代理 + 用户子代理
5. 组合系统提示（USER → BASE → SUFFIX，[`graph.py:370-390`](deepagents/libs/deepagents/deepagents/graph.py#L370)）
6. 调 `create_agent(...)` 产出图
7. `.with_config(...)` 打 Deep Agents 元数据

**固定中间件栈顺序**（[`graph.py:396-424`](deepagents/libs/deepagents/deepagents/graph.py#L396) docstring，务必背下）：

```text
Base 脚手架:
  FilesystemMiddleware            （文件工具 + 权限）
  SubAgentMiddleware              （task 工具，若有同步子代理）
  _ParentNotifierMiddleware       （私有，向父代理汇报；docstring 省略）
  SummarizationMiddleware         （自动摘要压缩）
  PatchToolCallsMiddleware        （补齐未响应工具调用）
  AsyncSubAgentMiddleware         （若有异步子代理）

  ← 用户 middleware 插在这里

Tail:
  profile extra_middleware
  SkillsMiddleware                （若 skills 提供）
  Anthropic/Bedrock/Fireworks PromptCachingMiddleware（非对应模型 no-op）
  MemoryMiddleware                （若 memory 提供）
  HumanInTheLoopMiddleware        （若 interrupt_on 提供）
  UnsupportedContentMiddleware
  ModelRefusalMiddleware
  _ToolExclusionMiddleware        （若 profile 有 excluded_tools，永远最后）
```

要点：`excluded_middleware` 装配后过滤；匹配不到或想剔除必需脚手架都会抛 `ValueError`（[`graph.py:435-444`](deepagents/libs/deepagents/deepagents/graph.py#L435)）。

## B2 执行链：一轮对话里发生了什么

`create_deep_agent()` 返回的是 LangGraph 编译图，**执行循环由 LangChain/LangGraph 拥有**；Deep Agents 靠 middleware 的 hook 在每轮介入。hook 面（LangChain `AgentMiddleware` 约定）：

| Hook | 时机 | 典型用途 |
|---|---|---|
| `before_agent` / `abefore_agent` | 一轮开始 | `MemoryMiddleware` 加载记忆、`SkillsMiddleware` 加载技能 |
| `before_model` / `abefore_model` | 每次模型调用前 | 注入提醒、钉住技能 |
| `wrap_model_call` / `awrap_model_call` | 包裹模型调用 | 改请求/工具/提示、压缩、过滤 |
| `after_model` / `aafter_model` | 模型返回后 | 修复输出、轮询异步结果 |
| `wrap_tool_call` / `awrap_tool_call` | 包裹工具调用 | 权限、披露、拒绝、结果处理 |
| `after_agent` / `aafter_agent` | 一轮结束 | `RubricMiddleware` 评分、父代理汇报 |

单轮时序（简）：

```text
graph.invoke
 └─ before_agent hooks（加载记忆/技能、补齐 tool calls）
     └─ wrap_model_call 链（仅列实现该 hook 的中间件，由外到内：Filesystem→Summarization→
        Skills→缓存→Memory→UnsupportedContent→ModelRefusal→_ToolExclusion）→ 真正调模型
           └─ 模型返回文本 或 tool_calls
               └─ wrap_tool_call 链 → 工具实现 → backend → ToolMessage 写回 state
                   └─ after_agent hooks（Rubric 评分，needs_revision 则跳回模型）
```

> 同步/异步各有一套 hook（`abefore_agent`、`awrap_model_call`…）；**异步子代理的自动轮询只在异步路径发生**。

## B3 自定义工具

`tools=` 是**叠加**的（[`graph.py:359-369`](deepagents/libs/deepagents/deepagents/graph.py#L359)），不会删内置工具；要删内置得用 `HarnessProfile.excluded_tools` 或自传 `FilesystemMiddleware`。

```python
from langchain_core.tools import tool
from deepagents import create_deep_agent

@tool
def word_count(text: str) -> int:
    """Count words in a piece of text."""
    return len(text.split())

agent = create_deep_agent(model="anthropic:claude-sonnet-4-6", tools=[word_count])
```

接受 `BaseTool | Callable | dict[str, Any]` 三种形式（[`graph.py:298`](deepagents/libs/deepagents/deepagents/graph.py#L298)）。

## B4 子代理（SubAgent / CompiledSubAgent / AsyncSubAgent）

`subagents=` 支持三种形式（[`graph.py:457-487`](deepagents/libs/deepagents/deepagents/graph.py#L457)）：

**1. 声明式 `SubAgent`**（独立上下文，经 `task` 工具调用）：

```python
from deepagents import create_deep_agent, SubAgent

agent = create_deep_agent(
    model="anthropic:claude-sonnet-4-6",
    subagents=[
        SubAgent(
            name="researcher",
            description="Research a topic and return a structured summary.",
            system_prompt="You are a thorough researcher.",
        )
    ],
)
```

**2. `CompiledSubAgent`**（预编译 runnable，任何 `CompiledStateGraph` 都能当子代理）：

```python
from deepagents import CompiledSubAgent
# sub = CompiledSubAgent(name="...", description="...", runnable=some_graph)
```

**3. `AsyncSubAgent`**（远程/后台任务，走 `AsyncSubAgentMiddleware`，暴露 5 个异步工具 `start_async_task`/`check_async_task`/`update_async_task`/`cancel_async_task`/`list_async_tasks`）：

```python
from deepagents import AsyncSubAgent
# AsyncSubAgent(name="...", description="...", graph_id="...", url=..., headers=...)
```

声明式 `SubAgent` 定义见 [`subagents.py:121`](deepagents/libs/deepagents/deepagents/middleware/subagents.py#L121)，`CompiledSubAgent` 见 [`subagents.py:274`](deepagents/libs/deepagents/deepagents/middleware/subagents.py#L274)，`AsyncSubAgent` 见 [`async_subagents.py:66`](deepagents/libs/deepagents/deepagents/middleware/async_subagents.py#L66)。

`SubAgent` 支持 `mode="fork"`（继承父会话，实验性，见 [C7](#c7-子代理隔离模型)）。默认会加一个 `general-purpose` 通用子代理，除非 profile 禁用（[`graph.py:489-494`](deepagents/libs/deepagents/deepagents/graph.py#L489)）。

## B5 技能 Skills

`skills=` 是**技能来源路径列表**，`SkillsMiddleware` 从 backend 加载每个来源下的 `SKILL.md`：

```python
agent = create_deep_agent(
    model="anthropic:claude-sonnet-4-6",
    skills=["./skills"],
)
```

`SKILL.md` 是带 YAML frontmatter 的 Markdown：`name`（≤64 字符）、`description`（≤1024 字符）、可选 `license`、`compatibility`、`allowed-tools`、`metadata`。仓库自带一个示例 [`textual-screenshot/SKILL.md`](deepagents/.agents/skills/textual-screenshot/SKILL.md)。校验规则见 [`skills.py:160-171`](deepagents/libs/deepagents/deepagents/middleware/skills.py#L160)（`MAX_SKILL_FILE_SIZE=10MB`、名称/描述长度上限）。完整机制见 [C2](#c2-skill-执行机制)。

## B6 记忆 Memory

`memory=` 是**记忆来源列表**（通常是 `AGENTS.md` / `CLAUDE.md` 之类的 Markdown），`MemoryMiddleware` 从 backend 下载并注入 system prompt：

```python
agent = create_deep_agent(
    model="anthropic:claude-sonnet-4-6",
    memory=["https://raw.githubusercontent.com/.../AGENTS.md"],
)
```

注入的提示模板是 `MEMORY_SYSTEM_PROMPT`（[`memory.py:105`](deepagents/libs/deepagents/deepagents/middleware/memory.py#L105)）。完整机制见 [C5](#c5-记忆机制-memory)。

## B7 后端 Backends

`backend=` 决定文件/记忆/shell 落在哪里。统一契约是 [`BackendProtocol`](deepagents/libs/deepagents/deepagents/backends/protocol.py#L404)（方法：`ls`/`read`/`grep`/`glob`/`write`/`edit`/`delete`/`upload_files`/`download_files` + 异步版）；有 shell 的后端再实现 [`SandboxBackendProtocol`](deepagents/libs/deepagents/deepagents/backends/protocol.py#L904)（加 `execute`/`aexecute` + `id`）。

| 后端 | 类 | 说明 |
|---|---|---|
| 内存 state | [`StateBackend`](deepagents/libs/deepagents/deepagents/backends/state.py#L38) | 默认，文件存线程级 state |
| LangGraph store | [`StoreBackend`](deepagents/libs/deepagents/deepagents/backends/store.py#L111) | 文件存 `BaseStore`，跨线程可持久 |
| 本地磁盘 | [`FilesystemBackend`](deepagents/libs/deepagents/deepagents/backends/filesystem.py#L92) | 映射到本地目录 |
| 本地 shell | [`LocalShellBackend`](deepagents/libs/deepagents/deepagents/backends/local_shell.py#L256) | 继承 Filesystem + 本地 `execute` |
| 远程沙箱基类 | [`BaseSandbox`](deepagents/libs/deepagents/deepagents/backends/sandbox.py#L1586) | 抽象，用 `execute`+`upload_files` 派生出文件操作 |
| LangSmith 沙箱 | [`LangSmithSandbox`](deepagents/libs/deepagents/deepagents/backends/langsmith.py#L56) | 远程沙箱 |
| Hub 仓库 | [`ContextHubBackend`](deepagents/libs/deepagents/deepagents/backends/context_hub.py#L101) | LangSmith Hub 里的仓库 |
| 路由 | [`CompositeBackend`](deepagents/libs/deepagents/deepagents/backends/composite.py#L228) | 最长前缀路由到多个后端 |

```python
from deepagents.backends import FilesystemBackend
from deepagents import create_deep_agent

agent = create_deep_agent(
    model="anthropic:claude-sonnet-4-6",
    backend=FilesystemBackend(root_dir="./workspace"),
)
```

> 关键区分：`FilesystemBackend` 只提供文件操作、**没有 shell**；`LocalShellBackend` 才有 `execute`。`CompositeBackend.execute` 不按路径路由、始终用 default（见 [`composite.py`](deepagents/libs/deepagents/deepagents/backends/composite.py)）。

## B8 权限与 Human-in-the-loop

**权限**：`permissions=` 传 `FilesystemPermission` 列表，在**内置文件工具调用时**做路径级拦截。`FilesystemPermission`（[`filesystem.py:383`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L383)）是 dataclass，字段为 `operations`（`["read","write"]`）、`paths`（路径模式列表）、`mode`（`allow`/`deny`/`interrupt`，默认 `allow`）。

```python
from deepagents import create_deep_agent, FilesystemPermission

agent = create_deep_agent(
    model="anthropic:claude-sonnet-4-6",
    permissions=[
        FilesystemPermission(operations=["read", "write"], paths=["/*"], mode="allow"),
        FilesystemPermission(operations=["read"], paths=["/secrets/*"], mode="deny"),
    ],
)
```

权限是「拒绝」而非「隐藏」：模型仍能看到工具，调用时被拒/中断（[`ARCHITECTURE.md`](deepagents/libs/ARCHITECTURE.md)「Tool surface」）。

**HITL**：`interrupt_on=` 触发 `HumanInTheLoopMiddleware`，在指定工具调用前中断、等人批准/编辑/拒绝后再 resume。用户 `interrupt_on` 按工具名覆盖自动生成的规则（[`graph.py:192-210`](deepagents/libs/deepagents/deepagents/graph.py#L192) `_merge_fs_interrupt_on`）。

## B9 状态、持久化与流式

**状态**：`DeepAgentState`（[`graph.py:77-80`](deepagents/libs/deepagents/deepagents/graph.py#L77)）继承 LangChain `AgentState`，唯一不同是把 `messages` 换成 `DeltaChannel` reducer（`snapshot_frequency=50`），把长对话 checkpoint 增长从 O(N²) 降到 O(N)。

**持久化**分两件事（[`ARCHITECTURE.md`](deepagents/libs/ARCHITECTURE.md)「State and persistence」）：
- **图状态/checkpoint**：来自 LangGraph，`checkpointer=` 传入，保留对话状态与中断恢复能力。
- **文件/记忆持久化**：来自 Deep Agents backend（默认 `StateBackend` 线程内；`StoreBackend`/`FilesystemBackend` 可跨线程/落盘）。

**流式**：用 LangGraph 的 `stream`/`astream_events`，Deep Agents 只是透传。

```python
for chunk in agent.stream({"messages": [{"role": "user", "content": "..."}]}, stream_mode="updates"):
    print(chunk)
```

## B10 Profiles 与模型适配

两套注册表（懒加载，见 [A6](#a6-开发范式)）：

- **provider profile**（`ProviderProfile`，[`provider_profiles.py:38`](deepagents/libs/deepagents/deepagents/profiles/provider/provider_profiles.py#L38)）：控制**模型构造**（`init_kwargs`、`pre_init`、`init_kwargs_factory`）。
- **harness profile**（`HarnessProfile`，[`harness_profiles.py:483`](deepagents/libs/deepagents/deepagents/profiles/harness/harness_profiles.py#L483)）：控制**工具/提示/中间件**（`base_system_prompt`、`system_prompt_suffix`、`tool_description_overrides`、`excluded_tools`、`excluded_middleware`、`extra_middleware`、`general_purpose_subagent` 等）。匹配有回退层级：先精确 `provider:model` 键，再回退到裸 provider 名（为该 provider 设默认），最后空 `HarnessProfile()`。

```python
from deepagents import register_harness_profile, HarnessProfile

register_harness_profile(
    "myorg:model-x",
    HarnessProfile(excluded_tools=frozenset({"execute"})),
)
```

内置 profile 注册在 [`profiles/harness/`](deepagents/libs/deepagents/deepagents/profiles/harness/) 与 [`profiles/provider/`](deepagents/libs/deepagents/deepagents/profiles/provider/)（`register()` 入口点扫描 + 内置注册，见 [`profiles/__init__.py`](deepagents/libs/deepagents/deepagents/profiles/__init__.py)）。内置覆盖 Anthropic Haiku/Opus/Sonnet、OpenAI Codex 系列、NVIDIA Nemotron 3 Ultra（后者带一整套纠偏中间件）。

## B11 测试与评测

**单元/集成测试**：SDK 测试在 `libs/deepagents/tests/`（`unit_tests/` 无网络、`integration_tests/` 有网络）。命令见 [`libs/DEVELOPMENT.md`](deepagents/libs/DEVELOPMENT.md)「Common commands」：

```bash
cd libs/deepagents
uv sync --all-groups
make test              # 单元测试
make integration_test  # 集成测试
make lint              # ruff + ty
```

**评测**：`libs/evals/` 提供评测套件与 Harbor 集成（入口 `deepagents_evals.cli:main`），示例见 [`examples/better-harness/`](deepagents/examples/better-harness/)（eval 驱动的 harness 优化）。benchmark 用 `make bench`/`bench-memory`（仅 `deepagents`/`code`/`partners/quickjs` 有）。

---

# Part C · 关键机制详解

## C1 中间件 Middleware

**中间件是什么**：中间件是「往 agent 循环里加行为」的钩子集合。它比普通工具强大得多——普通工具只在「模型*选择*调用它之后」才被调用；中间件能在**模型调用前**改写工具列表、系统提示、消息历史，或在工具执行前后拦截、在 agent 结束时做评分。这个区别写在 [`middleware/__init__.py`](deepagents/libs/deepagents/deepagents/middleware/__init__.py) 的模块 docstring 里（对应 [`ARCHITECTURE.md`](deepagents/libs/ARCHITECTURE.md)「Execution」）。

**hook 面**（LangChain `AgentMiddleware` 提供）：`before_agent` / `before_model` / `wrap_model_call` / `after_model` / `wrap_tool_call` / `after_agent`，每个都有 async 版本。

**默认栈顺序**：见 [B1](#b1-构造链create_deep_agent-如何组装-agent)。核心结构是「base 脚手架 → 用户中间件 → tail」，且 `SkillsMiddleware` 特意放在用户/profile 中间件**之后**，好让技能工具披露看到压缩后的对话与最终模型（[`graph.py:426-433`](deepagents/libs/deepagents/deepagents/graph.py#L426)）。

**不可排除项**：`FilesystemMiddleware` 与 `SubAgentMiddleware` 是必需脚手架（[`graph.py:266-269`](deepagents/libs/deepagents/deepagents/graph.py#L266)）；`FilesystemMiddleware` 支撑所有内置文件工具并强制执行 `permissions`，`SubAgentMiddleware` 支撑 `task` 工具。想通过 `excluded_middleware` 剔除会抛 `ValueError`（[`graph.py:278-280`](deepagents/libs/deepagents/deepagents/graph.py#L278)）。

**如何写一个自定义中间件**：实现 `AgentMiddleware` 子类，override 你需要的 hook。下面是骨架（概念示意，非仓库代码）：

```python
from langchain.agents.middleware import AgentMiddleware

class MyMiddleware(AgentMiddleware):
    def wrap_model_call(self, request, handler):
        # 在真正调模型前改 request（工具/提示/消息）
        return handler(request)

    def wrap_tool_call(self, request, handler):
        # 在工具执行前后拦截
        return handler(request)
```

仓库内的真实例子：`RubricMiddleware`（[`rubric.py:491`](deepagents/libs/deepagents/deepagents/middleware/rubric.py#L491)）在 `after_agent` 跑 grader 循环；`MemoryMiddleware`（[`memory.py:198`](deepagents/libs/deepagents/deepagents/middleware/memory.py#L198)）在 `before_agent` 加载记忆、在 `wrap_model_call` 注入提示；NVIDIA Nemotron profile 带的一整套纠偏中间件见 [`profiles/harness/_nvidia_nemotron_3_ultra.py`](deepagents/libs/deepagents/deepagents/profiles/harness/_nvidia_nemotron_3_ultra.py)。

**中间件怎么拿到 backend**：实现了 `BackendConsumer` 协议、或有 `bind_backend` 方法的中间件，会在 agent 构建前收到 `backend`（[`graph.py:216-221`](deepagents/libs/deepagents/deepagents/graph.py#L216) `_bind_backend`）。

## C2 Skill 执行机制

技能 = 带 frontmatter 的 `SKILL.md` + 按需披露的工具。完整生命周期在 [`middleware/skills.py`](deepagents/libs/deepagents/deepagents/middleware/skills.py)：

1. **加载**：`SkillsMiddleware` 在 `before_agent` 从 backend 遍历 `skills=` 来源，找到每个 `SKILL.md`。文件大小上限 `MAX_SKILL_FILE_SIZE = 10MB`（[`skills.py:160`](deepagents/libs/deepagents/deepagents/middleware/skills.py#L160)）。
2. **解析与校验**：`_parse_skill_metadata` 解析 frontmatter（正则 `_FRONTMATTER_PATTERN`，[`skills.py:165`](deepagents/libs/deepagents/deepagents/middleware/skills.py#L165)）；`_validate_metadata` 校验 `name`（≤64 字符）、`description`（≤1024 字符）、`compatibility`（≤500 字符）、`allowed-tools`（[`skills.py:169-171`](deepagents/libs/deepagents/deepagents/middleware/skills.py#L169)）。
3. **工具披露**：技能可以声明 `allowed-tools`（`_parse_allowed_tools`，[`skills.py:440`](deepagents/libs/deepagents/deepagents/middleware/skills.py#L440)）；在 `wrap_model_call` 按需把技能工具 schema 披露给模型（[`_skill_tools.py`](deepagents/libs/deepagents/deepagents/middleware/_skill_tools.py)、[`_tool_disclosure.py`](deepagents/libs/deepagents/deepagents/middleware/_tool_disclosure.py)）。
4. **系统提示注入**：`SkillsMiddleware` 把技能说明写进 system prompt（模板 `SKILLS_SYSTEM_PROMPT`，[`skills.py:868`](deepagents/libs/deepagents/deepagents/middleware/skills.py#L868)），支持 `pin`（钉住）与 `allowed-tools` 约束。
5. **调用**：模型按披露的工具名调用，结果走 `wrap_tool_call`。

一个可参考的真实技能：[`.agents/skills/textual-screenshot/SKILL.md`](deepagents/.agents/skills/textual-screenshot/SKILL.md)。`SkillsMiddleware` 定义见 [`skills.py:911`](deepagents/libs/deepagents/deepagents/middleware/skills.py#L911)。

## C3 MCP 执行机制

**核心结论：核心 SDK `libs/deepagents` 不内置 MCP。** SDK 源码里 `mcp` 字样仅出现在 [`skills.py`](deepagents/libs/deepagents/deepagents/middleware/skills.py) 的 docstring 注释（如「generated MCP tool names」「Linear MCP connection」）和两个测试文件里，**没有任何 MCP 客户端/认证/适配实现**；真正的 MCP 栈在 `libs/code`。

MCP 分两层看：

**1. SDK 侧（deepagents）：把 MCP 工具当普通工具传入。** MCP server 通过 `langchain-mcp-adapters` 转成 LangChain `BaseTool` 后，走 `tools=` 传入即可——`tools=` 本就接受任意 `BaseTool`（[`graph.py:298`](deepagents/libs/deepagents/deepagents/graph.py#L298)）。

**2. dcode 侧（`libs/code`）：这才是仓库里 MCP 的完整实现。** 关键文件：
- [`mcp_config.py`](deepagents/libs/code/deepagents_code/mcp_config.py) — MCP server 配置解析与环境变量插值（`resolve_mcp_server_env` 在 [`mcp_config.py:182`](deepagents/libs/code/deepagents_code/mcp_config.py#L182)）
- [`mcp_middleware.py`](deepagents/libs/code/deepagents_code/mcp_middleware.py) — 把 MCP 工具接进 agent 的中间件（`mcp_tool_middleware` 在 [`mcp_middleware.py:95`](deepagents/libs/code/deepagents_code/mcp_middleware.py#L95)）
- [`mcp_auth.py`](deepagents/libs/code/deepagents_code/mcp_auth.py)（2362 行）— MCP OAuth 认证
- [`mcp_providers/`](deepagents/libs/code/deepagents_code/mcp_providers/) — GitHub/Slack 等官方 provider
- [`client/commands/mcp.py`](deepagents/libs/code/deepagents_code/client/commands/mcp.py) — 终端里管理 MCP server 的命令

**3. 仓库根 `.mcp.json`**（[`.mcp.json`](deepagents/.mcp.json)）只配置了两个 LangChain 文档 MCP（`docs-langchain`、`reference-langchain`），是**给开发工作流用的**（让 agent 查文档），**不是 SDK 运行时的 MCP 机制**。

> 一句话：要用 MCP，就在应用层把 MCP server 适配成工具塞进 `tools=`；要「内置的 MCP 客户端/认证/管理」体验，去看 `dcode` 的 `libs/code/deepagents_code/mcp_*.py`。

## C4 沙箱 Sandbox

**沙箱的抽象**：[`SandboxBackendProtocol`](deepagents/libs/deepagents/deepagents/backends/protocol.py#L904) 在 `BackendProtocol` 之上加了 `execute()`（[`protocol.py:921`](deepagents/libs/deepagents/deepagents/backends/protocol.py#L921)）/`aexecute()`（[`protocol.py:946`](deepagents/libs/deepagents/deepagents/backends/protocol.py#L946)）和一个 `id` 属性。

**基类实现**：[`BaseSandbox`](deepagents/libs/deepagents/deepagents/backends/sandbox.py#L1586) 是抽象类，**用 `execute()` + `upload_files()` 派生出文件操作**（`ls`/`read`/`grep`/`glob`/`write`/`edit`/`delete` 都是 shell 命令或内容传输拼出来的）。具体子类需实现四个抽象成员：`execute()`、`upload_files()`、`download_files()` 和 `id` 属性（见 [`sandbox.py`](deepagents/libs/deepagents/deepagents/backends/sandbox.py) 的 `@abstractmethod`）。

**具体实现**：
- [`LangSmithSandbox`](deepagents/libs/deepagents/deepagents/backends/langsmith.py#L56) — LangSmith 托管沙箱
- partners 远程沙箱：
  - [`DaytonaSandbox`](deepagents/libs/partners/daytona/langchain_daytona/sandbox.py#L103)
  - [`ModalSandbox`](deepagents/libs/partners/modal/langchain_modal/sandbox.py#L14)
  - runloop / vercel（同名 sandbox 模块）

**JS REPL（不完全是沙箱，但常被归入「执行隔离」）**：`libs/partners/quickjs` 提供 [`CodeInterpreterMiddleware`](deepagents/libs/partners/quickjs/langchain_quickjs/middleware.py#L125)，在 QuickJS 里跑 JS 代码、跨轮保持状态。

**关键边界**：默认后端是 `StateBackend`（无 shell，[`graph.py:687`](deepagents/libs/deepagents/deepagents/graph.py#L687)）；显式传入的 `LocalShellBackend`（[`local_shell.py:256`](deepagents/libs/deepagents/deepagents/backends/local_shell.py#L256)）**不是隔离环境**——它直接在你机器上执行命令。要真隔离，必须用远程沙箱（LangSmith 或 partners）。这就是为什么 [A5](#a5-短板与边界) 说「SDK 不内置真实沙箱」。

## C5 记忆机制 Memory

记忆 = 从 backend 加载的外部文本（通常是 `AGENTS.md`/`CLAUDE.md`），注入系统提示。机制在 [`middleware/memory.py`](deepagents/libs/deepagents/deepagents/middleware/memory.py)：

1. `MemoryMiddleware`（[`memory.py:198`](deepagents/libs/deepagents/deepagents/middleware/memory.py#L198)）在 `before_agent` 从 backend 下载 `memory=` 指定的来源，写入 `MemoryState.memory_contents`。
2. 在 `wrap_model_call` 把记忆塞进 system prompt，模板是 `MEMORY_SYSTEM_PROMPT`（[`memory.py:105`](deepagents/libs/deepagents/deepagents/middleware/memory.py#L105)），形如 `<agent_memory>...</agent_memory>`。
3. 支持 HTML 注释剥离（`_strip_html_comments`，[`memory.py:193`](deepagents/libs/deepagents/deepagents/middleware/memory.py#L193)）。

**与「图状态」的区别**（重要，别混）：`memory` 是**静态的、跨会话的提示素材**（来自 backend，经 MemoryMiddleware 注入）；`checkpointer`/`store` 是**运行时的对话状态持久化**（来自 LangGraph）。两者由 [ARCHITECTURE.md「State and persistence」](deepagents/libs/ARCHITECTURE.md) 明确分开。

## C6 上下文管理（压缩 / 驱逐 / 卸载）

长时运行代理的核心难题是上下文膨胀，Deep Agents 用三层应对：

1. **摘要压缩（Summarization）**：`create_summarization_middleware`（[`summarization.py:1922`](deepagents/libs/deepagents/deepagents/middleware/summarization.py#L1922)）在历史过长时自动压缩；另有 `SummarizationToolMiddleware`（[`summarization.py:2104`](deepagents/libs/deepagents/deepagents/middleware/summarization.py#L2104)）暴露 `compact_conversation` 手动压缩工具。
2. **消息驱逐（eviction）**：`_message_eviction.py`、`_overflow_clip.py` 处理超长/溢出。
3. **blob 卸载（offload）**：`_blob_offload.py` 把超大工具输出（尤其是媒体）从对话里卸载到磁盘，只留引用。

默认摘要 prompt `DEEPAGENTS_DEFAULT_SUMMARY_PROMPT` 在 [`summarization.py:122`](deepagents/libs/deepagents/deepagents/middleware/summarization.py#L122)。触发阈值等默认值由 `compute_summarization_defaults`（[`summarization.py:294`](deepagents/libs/deepagents/deepagents/middleware/summarization.py#L294)）按模型 token 计数器计算。

## C7 子代理隔离模型

三种隔离程度（isolated / fork / async）对应四种可传类型——fork 是 `SubAgent` 的一个 `mode`、不是独立类型（[`graph.py:457-494`](deepagents/libs/deepagents/deepagents/graph.py#L457) + [`subagents.py`](deepagents/libs/deepagents/deepagents/middleware/subagents.py)）：

| 类型 | 隔离 | 上下文 | 约束 |
|---|---|---|---|
| `SubAgent`（声明式） | **isolated** | 独立上下文，只有 task 描述 + 自己的 system_prompt | 默认形式 |
| `SubAgent(mode="fork")` | **fork** | 继承父会话 + 重建 system prompt | 实验性；**不得声明 `skills`**、禁止递归、不继承父 `response_format` |
| `CompiledSubAgent` | **isolated** | 预编译 runnable，自带图 | 可传任意 `CompiledStateGraph` |
| `AsyncSubAgent` | **async** | 远程后台任务 | 走 `AsyncSubAgentMiddleware`，5 个异步工具 |

fork 的约束在 [`subagents.py:54-93`](deepagents/libs/deepagents/deepagents/middleware/subagents.py#L54)（`_FORK_EXCLUDED_STATE_KEYS`、`_FORK_RECURSION_REFUSAL`）；`mode="fork"` 的语义在 [`graph.py:469-475`](deepagents/libs/deepagents/deepagents/graph.py#L469)。

**调试要点**（[`ARCHITECTURE.md`](deepagents/libs/ARCHITECTURE.md)「Middleware stack」）：一个行为若只在「委派工作时」出现，先确认是哪种子代理类型处理的，再决定改主 agent 中间件还是子代理栈。

---

# Part D · 附录

## D1 事实来源与版本

| 项 | 版本/来源 |
|---|---|
| 仓库 | `langchain-ai/deepagents` 本地克隆 `deepagents/`，commit `ee65307` |
| SDK | `deepagents 0.7.44`（[`libs/deepagents/deepagents/_version.py`](deepagents/libs/deepagents/deepagents/_version.py)） |
| dcode | `deepagents-code 0.2.16` |
| Talon | `deepagents-talon 0.1.2` |
| ACP | `deepagents-acp 0.1.0` |
| evals | `deepagents-evals 0.0.1` |
| partners | Daytona 0.0.9 / Modal 0.0.8 / Runloop 0.0.7 / Vercel 0.0.2 / QuickJS 0.4.0 |
| 架构/开发文档 | [`libs/ARCHITECTURE.md`](deepagents/libs/ARCHITECTURE.md)、[`libs/DEVELOPMENT.md`](deepagents/libs/DEVELOPMENT.md) |
| 英文维护者 wiki | [`openwiki/`](deepagents/openwiki/index.md)（生成物，非权威） |
| 应用示例 | [`examples/`](deepagents/examples/README.md) |

> 源码是权威；本文档是导读与重述。冲突时以 0.7.44 源码为准。

## D2 快速索引

| 你想… | 看哪一节 |
|---|---|
| 5 分钟建立心智模型 | [A1](#a1-一句话定位与三层架构) → [A6](#a6-开发范式) |
| 知道哪些是核心代码 | [A2](#a2-目录分类核心代码--文档--demo) |
| 知道它适合/不适合做什么 | [A4](#a4-主要应用场景) + [A5](#a5-短板与边界) |
| 动手写第一个 agent | [B0](#b0-安装与最小-agent) → [B3](#b3-自定义工具) |
| 理解组装流程 | [B1](#b1-构造链create_deep_agent-如何组装-agent) |
| 理解一轮对话 | [B2](#b2-执行链一轮对话里发生了什么) |
| 加子代理/技能/记忆 | [B4](#b4-子代理subagent--compiledsubagent--asyncsubagent) / [B5](#b5-技能-skills) / [B6](#b6-记忆-memory) |
| 换文件/沙箱后端 | [B7](#b7-后端-backends) + [C4](#c4-沙箱-sandbox) |
| 加权限/HITL | [B8](#b8-权限与-human-in-the-loop) |
| 理解中间件机制 | [C1](#c1-中间件-middleware) |
| 理解 skill/MCP/沙箱/记忆机制 | [C2](#c2-skill-执行机制) / [C3](#c3-mcp-执行机制) / [C4](#c4-沙箱-sandbox) / [C5](#c5-记忆机制-memory) |
| 查某个类/函数的精确位置 | 文中 `file:line` 链接 + `libs/ARCHITECTURE.md`「Common starting points」 |

## D3 诚实边界

- **静态分析**：本报告未安装依赖、未下载模型、未实跑 agent、未复现任何 benchmark。
- **不虚构数字**：报告不含任何 benchmark/吞吐/准确率数字。
- **远程沙箱内部**：远程沙箱（Daytona/Modal/Runloop/Vercel）与 LangSmith 沙箱的**内部实现**不在本仓库，只能引用其 SDK 侧的接口与基类。
- **MCP 归属**：核心 SDK 不内置 MCP，MCP 客户端/认证/管理在 `dcode`（`libs/code`）——这是本文反复强调、最易被误解的一点。
- **profiles 匹配**：harness profile 按「精确 `provider:model` → provider 名默认 → 空 profile」回退匹配，专用键拼错会落到 provider 默认、不报错，属「易踩坑」而非 bug。
- **版本漂移**：本报告锁定 commit `ee65307`；上游继续演进后，`file:line` 行号可能漂移。

## D4 EGM 审阅记录

5 位 Goldfish 盲审全部 completed（fresh-context、只读、互不知情）：`codebase-details` / `design` / `comprehension` / `implementation-readiness` / `zoom-out`。

- **共识别**：1 个 🔴Blocker、5 个 🟡Major、约 15 个 🟢Nit。
- **Blocker**：默认后端误写为 `LocalShellBackend`（实际是 `StateBackend`，`graph.py:687`）→ 已修正 A5#3 与 C4。
- **Major**：①`FilesystemPermission` 字段应为 `operations`/`paths`/`mode`（非 `path`）；②C3「grep 无命中」证据不实；③harness profile 是三级回退而非「精确键+静默」；④B1 中间件栈缺 `_ParentNotifierMiddleware`；⑤B2 执行链 Memory/缓存顺序反转 → 已全部修正。
- **Nit**：异步工具 `list_async_tasks` 复数、`excluded_tools` 用 `frozenset`、BaseSandbox 抽象成员、七步归属、术语加注（harness/MCP/HITL/frontmatter/TUI）、「37 页」、DocVortex 误词、「三种/四种」表述 → 已修正。
- **处理结果**：P0=0，P1 已修复，无遗留 Blockers。

> 审阅完成后的报告已通过 128 个 `file:line` 链接校验（0 断链、0 越界）。


