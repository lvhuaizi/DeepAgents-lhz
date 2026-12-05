# DeepAgents Harness 总体框架（源码锚定版）

> **基线**：`langchain-ai/deepagents` 本地克隆 `deepagents/`，commit `ee65307`，SDK `deepagents 0.7.44`（依赖 `langchain>=1.5.2`）
> **性质**：源码锚定的「全景框架」导读（静态源码分析，未安装依赖、未实跑 agent）；结论以 0.7.44 源码为准
> **链接约定**：源码引用为**相对路径 + 行号锚点**，例如 [`graph.py:296`](deepagents/libs/deepagents/deepagents/graph.py#L296)，点击可在 VSCode 定位到对应行；demo 引用指向 `examples/` 内文件
> **受众**：想从「总体框架」角度理解 DeepAgents 的架构师与工程人员
> **配套文档**：[《DeepAgents 源码级深度解析与开发手册》](DeepAgents-深度解析与开发手册.md)（逐行审计，深挖处指路）· [《基于 DeepAgents 实现 Claude Code：实现方案与实践》](基于DeepAgents实现Claude-Code-实现方案与实践.md)（工程落地）

---

## 目录

- [一、定位与三层架构](#一定位与三层架构)
  - [1.1 一句话定位](#11-一句话定位)
  - [1.2 三层架构：LangGraph / LangChain / DeepAgents](#12-三层架构langgraph--langchain--deepagents)
- [二、总体架构分层](#二总体架构分层)
  - [2.1 能力地图](#21-能力地图)
  - [2.2 一个核心判断：通用能力 vs 业务决策](#22-一个核心判断通用能力-vs-业务决策)
- [三、构建入口与装配](#三构建入口与装配)
  - [3.1 create_deep_agent 真实签名](#31-create_deep_agent-真实签名)
  - [3.2 装配流程](#32-装配流程)
- [四、执行循环](#四执行循环)
- [五、执行环境](#五执行环境)
  - [5.1 工具系统](#51-工具系统)
  - [5.2 虚拟文件系统与 Backend 抽象](#52-虚拟文件系统与-backend-抽象)
  - [5.3 Sandbox 与代码执行](#53-sandbox-与代码执行)
  - [5.4 文件权限](#54-文件权限)
  - [5.5 解释器 Interpreter](#55-解释器-interpreter)
- [六、上下文管理](#六上下文管理)
  - [6.1 Context Offloading：上下文外置](#61-context-offloading上下文外置)
  - [6.2 Summarization：上下文压缩](#62-summarization上下文压缩)
  - [6.3 Skills：技能系统](#63-skills技能系统)
  - [6.4 Memory：长期记忆](#64-memory长期记忆)
  - [6.5 Retrieval：检索增强](#65-retrieval检索增强)
- [七、规划与委派](#七规划与委派)
  - [7.1 任务规划 write_todos](#71-任务规划-write_todos)
  - [7.2 子代理三种形态](#72-子代理三种形态)
  - [7.3 上下文隔离](#73-上下文隔离)
  - [7.4 异步子代理](#74-异步子代理)
- [八、扩展机制](#八扩展机制)
  - [8.1 Middleware：中间件](#81-middleware中间件)
  - [8.2 Profiles：模型适配](#82-profiles模型适配)
- [九、控制与安全](#九控制与安全)
  - [9.1 Human-in-the-loop](#91-human-in-the-loop)
  - [9.2 Checkpoint 与恢复](#92-checkpoint-与恢复)
- [十、可观测性](#十可观测性)
- [十一、部署](#十一部署)
- [十二、demo 地图](#十二demo-地图)
- [十三、设计思想与自建 Harness](#十三设计思想与自建-harness)
  - [13.1 十二个设计思想](#131-十二个设计思想)
  - [13.2 自建 Harness 模块划分与优先级](#132-自建-harness-模块划分与优先级)
- [附录 A、事实来源与版本](#附录-a事实来源与版本)
- [附录 B、快速索引](#附录-b快速索引)
- [附录 C、诚实边界](#附录-c诚实边界)
- [附录 D、与旧版主要修正点](#附录-d与旧版主要修正点)

---

# 一、定位与三层架构

## 1.1 一句话定位

DeepAgents 是一个 **batteries-included（开箱即用）的 Agent Harness**：它**不是新的运行时**，而是在 LangChain `create_agent()` 之上，把「长期、多步、多代理工作」所需的一组默认能力——文件系统、子代理、上下文管理、技能、记忆、人工审批——按默认值装配成可运行的 agent。定位见根 [`README.md`](deepagents/README.md) 与 [`libs/ARCHITECTURE.md:12-30`](deepagents/libs/ARCHITECTURE.md#L12)。

官方给它的定义就是：

> Agent harness for planning, subagents, and file-system context.

「harness（装配框架）」这个词是关键：它关心的是**怎么把模型 + 工具 + 中间件按默认值组装成可运行 agent**，而不是去重新发明 agent 推理循环本身。

## 1.2 三层架构：LangGraph / LangChain / DeepAgents

三层关系（[`libs/ARCHITECTURE.md:12-30`](deepagents/libs/ARCHITECTURE.md#L12)「The three layers」一节）：

```text
Deep Agents    opinionated harness：默认中间件栈 + backend + subagent/skill/memory/profile
LangChain      agent 抽象：model + tools + middleware → agent 循环
LangGraph      运行时：state、checkpoint、streaming、interrupt
```

- **LangGraph**：跑 agent 的图运行时，负责状态流转、checkpoint 持久化、流式输出、中断/恢复。
- **LangChain `create_agent()`**：把「模型 + 工具 + 中间件」编成 agent 循环。
- **DeepAgents `create_deep_agent()`**：组装默认中间件栈、配置 backend/subagent/skill/memory/profile，最终调用 `langchain.agents.create_agent(...)` 返回 `CompiledStateGraph`。调用点在 [`graph.py:1027`](deepagents/libs/deepagents/deepagents/graph.py#L1027)。

> 判断「某个行为归哪一层」是读懂这个仓库的第一要诀：**DeepAgents 通过 middleware 改循环行为、通过 backend 决定文件/记忆/shell 落在哪里、通过 profile 针对具体 provider/model 调优**。详见 [`ARCHITECTURE.md`](deepagents/libs/ARCHITECTURE.md) 的「Construction and execution」。

# 二、总体架构分层

## 2.1 能力地图

按「能力 → 由哪个 middleware / backend 承载」归纳的逻辑分层（**这是逻辑视图，不是源码目录**；括号内是实际承载组件，全部可点）：

| 层 | 能力 | 实际承载组件（源码） |
|---|---|---|
| **Planning** | 任务拆解、进度跟踪 | `write_todos`（LangChain `TodoListMiddleware`，见 [7.1](#71-任务规划-write_todos)） |
| **Delegation** | 子代理、并行委派、后台任务 | [`SubAgentMiddleware`](deepagents/libs/deepagents/deepagents/middleware/subagents.py#L1036) / [`AsyncSubAgentMiddleware`](deepagents/libs/deepagents/deepagents/middleware/async_subagents.py#L1560) |
| **Context Management** | 外置、压缩、技能、记忆 | [`FilesystemMiddleware`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L1923) / [`SummarizationMiddleware`](deepagents/libs/deepagents/deepagents/middleware/summarization.py#L621) / [`SkillsMiddleware`](deepagents/libs/deepagents/deepagents/middleware/skills.py#L911) / [`MemoryMiddleware`](deepagents/libs/deepagents/deepagents/middleware/memory.py#L198) |
| **Execution Environment** | 工具、文件、沙箱、解释器 | [`FilesystemMiddleware`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L1923) + [`backends/`](deepagents/libs/deepagents/deepagents/backends/) |
| **Steering** | 人工审批、中断、恢复 | `HumanInTheLoopMiddleware`（来自 `langchain.agents.middleware`）+ `interrupt_on` |
| **Middleware** | 横向扩展点 | [`middleware/`](deepagents/libs/deepagents/deepagents/middleware/)，见 [8.1](#81-middleware中间件) |
| **Runtime** | 状态、checkpoint、流式 | LangGraph（`state_schema` / `checkpointer` / `store`） |
| **Infrastructure** | 模型、存储、沙箱、外部 API | LLM / `BaseStore` / `BaseSandbox` / MCP |

**核心 SDK 内部再分层**（相对 [`libs/deepagents/deepagents/`](deepagents/libs/deepagents/deepagents/)）：

- [`graph.py`](deepagents/libs/deepagents/deepagents/graph.py) — `create_deep_agent()`、`DeepAgentState`、中间件装配
- [`middleware/`](deepagents/libs/deepagents/deepagents/middleware/) — 往循环里加行为（filesystem / skills / memory / subagents / summarization / permissions / rubric…）
- [`backends/`](deepagents/libs/deepagents/deepagents/backends/) — 文件/记忆/shell 落在哪里（state / store / filesystem / local_shell / sandbox / composite…）
- [`profiles/`](deepagents/libs/deepagents/deepagents/profiles/) — provider / harness 两套 profile 注册表

## 2.2 一个核心判断：通用能力 vs 业务决策

**Harness 提供「完成任务所需的通用能力」，业务 Agent 负责定义「具体业务目标和规则」。** 这是 DeepAgents 分层设计的出发点，直接体现在 `create_deep_agent` 的装配方式上（[`graph.py:296-316`](deepagents/libs/deepagents/deepagents/graph.py#L296)）：

- Harness 提供文件读写 → 业务 Agent 决定读哪份文件。
- Harness 提供任务委派 → 业务 Agent 决定把哪部分交给哪个 subagent。
- Harness 提供人工审批 → 业务 Agent 决定哪些操作需要确认。

一句话：**通用能力放 Middleware、外部操作放 Tool、业务决策放业务 Agent、专业知识放 Skill**（详见 [8.1](#81-middleware中间件) 末尾的合同审核例子）。

# 三、构建入口与装配

## 3.1 create_deep_agent 真实签名

统一构建入口是 [`create_deep_agent()`](deepagents/libs/deepagents/deepagents/graph.py#L296)，真实签名（[`graph.py:296-316`](deepagents/libs/deepagents/deepagents/graph.py#L296)）：

```python
def create_deep_agent(
    model: str | BaseChatModel | None = None,
    tools: Sequence[BaseTool | Callable | dict[str, Any]] | None = None,
    *,                                        # 以下全部 keyword-only
    system_prompt: str | SystemMessage | None = None,
    middleware: Sequence[AgentMiddleware] = (),
    subagents: Sequence[SubAgent | CompiledSubAgent | AsyncSubAgent] | None = None,
    skills: list[str] | None = None,
    memory: list[str] | None = None,
    permissions: list[FilesystemPermission] | None = None,
    backend: BackendProtocol | None = None,
    interrupt_on: dict[str, bool | InterruptOnConfig] | None = None,
    response_format: ResponseFormat | type | dict | None = None,
    state_schema: type[DeepAgentState] | None = None,
    context_schema: type[ContextT] | None = None,
    checkpointer: Checkpointer | None = None,
    store: BaseStore | None = None,
    debug: bool = False,
    name: str | None = None,
    cache: BaseCache | None = None,
) -> CompiledStateGraph:
```

要点：

- `model` 与 `tools` 之后的参数**全部 keyword-only**（`*` 在 [`graph.py:299`](deepagents/libs/deepagents/deepagents/graph.py#L299)）。
- `model` 接受**预构建的 `BaseChatModel`** 或 **`"provider:model"` 字符串**（经 `init_chat_model` 解析，[`_models.py:35-57`](deepagents/libs/deepagents/deepagents/_models.py#L35)）。
- `model=None` 自 0.5.3 弃用、1.0.0 移除，会静默回退到 `ChatAnthropic(model_name="claude-sonnet-4-6")`（[`graph.py:158`](deepagents/libs/deepagents/deepagents/graph.py#L158)、弃用告警 [`graph.py:646-662`](deepagents/libs/deepagents/deepagents/graph.py#L646)）。
- **没有 `profiles=` 参数**：profile 由模型自动解析（见 [8.2](#82-profiles模型适配)），定制走 `register_harness_profile` / `register_provider_profile`。
- `tools=` 是**叠加**而非替换：内置文件工具始终存在，用户工具追加其上（docstring [`graph.py:359-369`](deepagents/libs/deepagents/deepagents/graph.py#L359)）。

## 3.2 装配流程

`create_deep_agent` 的构建链（对应 [`libs/ARCHITECTURE.md:36-47`](deepagents/libs/ARCHITECTURE.md#L36)）：

1. **解析模型 + profile**：`resolve_model`（[`_models.py:35-57`](deepagents/libs/deepagents/deepagents/_models.py#L35)），并按 `provider:model` 三级回退匹配 harness profile（[`harness_profiles.py:1100-1148`](deepagents/libs/deepagents/deepagents/profiles/harness/harness_profiles.py#L1100)）。
2. **解析 backend**：`backend if backend is not None else StateBackend()`（[`graph.py:687`](deepagents/libs/deepagents/deepagents/graph.py#L687)）——**默认 `StateBackend`**。
3. **装配主中间件栈**：按固定顺序组装（[`graph.py:924-1007`](deepagents/libs/deepagents/deepagents/graph.py#L924)，完整顺序见 [8.1](#81-middleware中间件)）。
4. **构建默认通用子代理 + 调用方子代理**：无显式子代理时自动加 `general-purpose`（[`graph.py:856-921`](deepagents/libs/deepagents/deepagents/graph.py#L856)），三种形态路由见 [`graph.py:722-731`](deepagents/libs/deepagents/deepagents/graph.py#L722)。
5. **合成 system prompt**：base + 技能列表 + 子代理列表 + profile 后缀（`BASE`/`SUFFIX` 槽位，[`harness_profiles.py:544,561`](deepagents/libs/deepagents/deepagents/profiles/harness/harness_profiles.py#L544)）。
6. **调用 `create_agent`**：传入组装好的中间件、状态 schema、checkpointer、store（[`graph.py:1027`](deepagents/libs/deepagents/deepagents/graph.py#L1027)），并覆盖 `recursion_limit=9999`、打上 `ls_integration: "deepagents"` 元数据（[`graph.py:1040-1049`](deepagents/libs/deepagents/deepagents/graph.py#L1040)）。

> 逐行走读这个装配链，见《深度解析与开发手册》B1「构造链」。

# 四、执行循环

DeepAgents **不重写推理循环**，执行交给 LangChain `create_agent()` 的标准 tool-calling loop，再由 LangGraph 驱动（[`ARCHITECTURE.md:49-61`](deepagents/libs/ARCHITECTURE.md#L49)）。逻辑可抽象为：

```text
接收用户任务
    → 组装上下文（system prompt · memory · skills · history）
    → 调用 LLM 推理
    → 判断输出：最终回答 / Tool Call
          ├─ 最终回答 → 结束
          └─ Tool Call → 执行工具或委派子代理 → 结果回填 state → 下一轮推理
```

中间件在循环的关键节点拦截（钩子见 [`AgentMiddleware`](deepagents/libs/deepagents/deepagents/middleware/)，实际钩子名）：

- `before_agent` / `after_agent` — 进入/离开 agent。
- `before_model` / `after_model` — 模型调用前后。
- `wrap_model_call` — 包装模型调用（注入/裁剪上下文、改写工具集）。
- `wrap_tool_call` — 包装工具调用（权限校验、参数检查、审批）。

一个关键约束（[`ARCHITECTURE.md:77-87`](deepagents/libs/ARCHITECTURE.md#L77)）：`tools=` 的 callable 只在**模型选中工具之后**才被调用，它「不能重写工具列表或模型调用前的 prompt」。**改循环行为靠 middleware，不靠 tools**。

> 一轮对话里中间件的实际执行顺序，见《深度解析与开发手册》B2「执行链」。

# 五、执行环境

执行环境分四块：Tools、Virtual Filesystem（+ Backend）、Sandbox、Permissions，另加 Interpreter。

## 5.1 工具系统

### 内置文件工具（deepagents 自带）

由 [`FilesystemMiddleware`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L1923) 提供，工具名集合是 [`filesystem.py:1711`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L1711)：

| 工具 | 作用 | 说明 |
|---|---|---|
| `ls` | 列目录 | schema [`filesystem.py:1467-1470`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L1467) |
| `read_file` | 读文件（文本/多模态，支持 `offset`/`limit` 分页） | [`filesystem.py:1473-1486`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L1473) |
| `write_file` | 创建/覆盖文件 | [`filesystem.py:1507-1512`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L1507) |
| `edit_file` | 精确字符串替换（`old_string`/`new_string`/`replace_all`） | [`filesystem.py:1515-1527`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L1515) |
| `delete` | 删除文件/目录（递归） | **条件门控**，见下 |
| `glob` | 按 glob 模式找文件 | [`filesystem.py:1536-1550`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L1536) |
| `grep` | 字面文本搜索（**非正则**），`output_mode`/`max_count`/`glob` | [`filesystem.py:1553-1575`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L1553) |
| `execute` | 沙箱内执行 shell 命令 | **条件门控**，见下 |

条件门控（按 backend 能力）：

- `execute` 仅在 `supports_execution(backend)` 为真（backend 实现了 [`SandboxBackendProtocol`](deepagents/libs/deepagents/deepagents/backends/protocol.py#L904)）时存在（[`filesystem.py:1809-1828`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L1809)、移除逻辑 [`filesystem.py:3194-3197`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L3194)）。
- `delete` 在 backend 不支持删除时被移除（[`filesystem.py:3198-3199`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L3198)）。

### 委派工具

- `task` — 同步子代理工具，由 [`SubAgentMiddleware`](deepagents/libs/deepagents/deepagents/middleware/subagents.py#L1036) 提供；**仅当存在同步子代理时才出现**（[`graph.py:932-944`](deepagents/libs/deepagents/deepagents/graph.py#L932)）。
- `start_async_task` / `check_async_task` / `update_async_task` / `cancel_async_task` / `list_async_tasks` — 异步子代理工具，由 [`AsyncSubAgentMiddleware`](deepagents/libs/deepagents/deepagents/middleware/async_subagents.py#L1560) 提供，工具清单在 [`async_subagents.py:1495-1517`](deepagents/libs/deepagents/deepagents/middleware/async_subagents.py#L1495)。

### 关于 write_todos（易混淆点）

`write_todos` **不是 deepagents 的文件工具**，也不在 `FsToolName` 里。它来自 **LangChain 的 `TodoListMiddleware`**（`create_agent()` 默认装配，deepagents 依赖 `langchain>=1.5.2`）。deepagents 源码里只在 **Codex harness profile** 显式把 `TodoListMiddleware()` 加进 `extra_middleware`（[`_openai_codex.py:72-77`](deepagents/libs/deepagents/deepagents/profiles/harness/_openai_codex.py#L72)），Nemotron profile 只是把 `"write_todos"` 列入「框架内置非业务工具」分类集（[`_nvidia_nemotron_3_ultra.py:378`](deepagents/libs/deepagents/deepagents/profiles/harness/_nvidia_nemotron_3_ultra.py#L378)）。

### MCP 归属（重要纠正）

核心 SDK **不内置 MCP**。MCP 客户端、认证、管理在 `dcode`（`libs/code`）产品里。`langchain.mcp` / `MCPAdapter` 是 **LangChain** 的能力，不是 deepagents 的。demo 里的 MCP 用法见 [`deploy-mcp-docs-agent`](deepagents/examples/deploy-mcp-docs-agent/)。详见《深度解析与开发手册》C3。

### 工具系统工程要点（设计建议，非源码事实）

Schema 标准化、参数校验、权限控制、超时、重试/幂等、结果结构化、描述优化、数量控制、调用日志、结果验证。工具过多时用领域路由、动态加载、工具分组、subagent 工具隔离来降低模型选择负担。

## 5.2 虚拟文件系统与 Backend 抽象

**本质是 Context Offloading**：把大量中间信息从对话上下文转移到文件系统，需要时再读，而不是全都塞进 message history。详见 [6.1](#61-context-offloading上下文外置)。

Backend 把「文件操作」与「底层存储」解耦，统一基类是 [`BackendProtocol`](deepagents/libs/deepagents/deepagents/backends/protocol.py#L404)（方法 `ls/read/write/edit/delete/grep/glob/upload_files/download_files`，非抽象方法、默认 `raise NotImplementedError`，[`protocol.py:403`](deepagents/libs/deepagents/deepagents/backends/protocol.py#L403)）。沙箱后端额外实现 `execute`，接口是 [`SandboxBackendProtocol`](deepagents/libs/deepagents/deepagents/backends/protocol.py#L904)。

真实后端类（注意：**没有**叫 `SandboxBackend` / `LangSmithBackend` 的类）：

| 类 | 文件 | 作用 | 构造 |
|---|---|---|---|
| `StateBackend` | [`backends/state.py:38`](deepagents/libs/deepagents/deepagents/backends/state.py#L38) | 文件放 Agent State（**默认**） | `StateBackend()` |
| `FilesystemBackend` | [`backends/filesystem.py:92`](deepagents/libs/deepagents/deepagents/backends/filesystem.py#L92) | 本地文件系统 | `FilesystemBackend(root_dir=None, virtual_mode=True, max_file_size_mb=10)` |
| `StoreBackend` | [`backends/store.py:111`](deepagents/libs/deepagents/deepagents/backends/store.py#L111) | LangGraph Store 跨会话 | `StoreBackend(*, namespace=..., store=None)` |
| `CompositeBackend` | [`backends/composite.py:228`](deepagents/libs/deepagents/deepagents/backends/composite.py#L228) | 按路径前缀路由 | `CompositeBackend(default, routes, *, artifacts_root="/")` |
| `LocalShellBackend` | [`backends/local_shell.py:256`](deepagents/libs/deepagents/deepagents/backends/local_shell.py#L256) | 本地文件 + shell 执行 | 继承 `FilesystemBackend` + `SandboxBackendProtocol` |
| `LangSmithSandbox` | [`backends/langsmith.py:56`](deepagents/libs/deepagents/deepagents/backends/langsmith.py#L56) | LangSmith 托管沙箱 | `LangSmithSandbox(sandbox=...)` |
| `ContextHubBackend` | [`backends/context_hub.py:101`](deepagents/libs/deepagents/deepagents/backends/context_hub.py#L101) | LangSmith Hub 仓库 | `ContextHubBackend(identifier, *, client=None)` |
| `BaseSandbox`（抽象基类） | [`backends/sandbox.py:1586`](deepagents/libs/deepagents/deepagents/backends/sandbox.py#L1586) | 远程沙箱基类 | 子类实现 `execute/upload_files/download_files/id` |

默认后端是 **`StateBackend`**（[`graph.py:687`](deepagents/libs/deepagents/deepagents/graph.py#L687)），不是本地文件系统。

### CompositeBackend：路径前缀路由

路由是**字符串前缀匹配（最长前缀优先），不是 glob**（[`composite.py:195-225`](deepagents/libs/deepagents/deepagents/backends/composite.py#L195)）：

```python
CompositeBackend(
    default=StateBackend(),
    routes={"/memories/": StoreBackend(...)},   # 前缀必须以 / 开头、建议以 / 结尾
)
```

- 路由表按**前缀长度降序**排序，最长匹配胜出（[`composite.py:281`](deepagents/libs/deepagents/deepagents/backends/composite.py#L281)）。
- 边界安全：`/memories` 只匹配 `/memories` 与 `/memories/...`，**不会**匹配 `/memories2/...`（[`composite.py:195-225`](deepagents/libs/deepagents/deepagents/backends/composite.py#L195)）。
- 命中后把**剥离前缀后的路径**交给目标后端；`glob`/`grep` 的结果路径返回时再拼回前缀。
- 典型用法：临时文件 → State、长期记忆 → Store、代码执行 → 沙箱、企业文档 → 自定义对象存储。真实 demo 见 [`llm-wiki/helpers.py:633-638`](deepagents/examples/llm-wiki/helpers.py#L633)。

## 5.3 Sandbox 与代码执行

两个概念要分清：**Backend 提供文件抽象，Sandbox 提供隔离的代码执行环境**。部分后端（`LocalShellBackend`、`BaseSandbox` 子类）两者都实现。

- `BaseSandbox` 抽象基类：子类必须实现 `execute()`、`upload_files()`、`download_files()`、`id`（[`sandbox.py:1604`](deepagents/libs/deepagents/deepagents/backends/sandbox.py#L1604)）；其余文件操作都通过 `execute()` 跑服务端 shell 脚本实现。
- `LocalShellBackend`：本机 `subprocess.Popen(..., shell=True, ...)`，POSIX 用 `selectors`、Windows 用 `PeekNamedPipe` 收集输出，超时/截断/退出码处理在 [`local_shell.py:529-686`](deepagents/libs/deepagents/deepagents/backends/local_shell.py#L529)。
- 远程沙箱（Daytona / Modal / Runloop / Vercel）在 `libs/partners/`，其内部实现不在本仓库，只有 SDK 侧接口（见附录 C）。
- Sandbox 不自动等于企业级安全：网络、资源限制、凭证注入、生命周期、租户隔离仍需自行设计。

## 5.4 文件权限

`FilesystemPermission` 是声明式文件权限（[`filesystem.py:382-434`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L382)）：

```python
@dataclass
class FilesystemPermission:
    operations: list[Literal["read", "write"]]
    paths: list[str]                       # 必须以 / 开头，禁 .. 与 ~
    mode: Literal["allow", "deny", "interrupt"] = "allow"
```

三个关键机制（旧文档未写清）：

1. **声明顺序首条命中**：按声明顺序遍历，首个匹配规则生效，否则默认 `allow`（[`filesystem.py:437-447`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L437)）。
2. **wcglob 匹配**：支持 `**` 递归、大括号展开、dotfile 匹配（`_FS_WCMATCH_FLAGS`，[`filesystem.py:165`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L165)），所以 `/**` 也能覆盖 `/.env`。
3. **符号链接解析**：对请求路径和解析后的真实路径都做 deny 判定，「任一侧命中 deny 即拒绝」（[`filesystem.py:386-388`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L386)）。

`interrupt` 模式不是 `FilesystemMiddleware` 自己执行的，而是由 graph 层合成为 `HumanInTheLoopMiddleware.interrupt_on`（[`_fs_interrupt.py:174-203`](deepagents/libs/deepagents/deepagents/middleware/_fs_interrupt.py#L174)），见 [9.1](#91-human-in-the-loop)。

**约束**：`FilesystemPermission` 规则**不能与 sandbox 后端同用**，会抛 `NotImplementedError`（[`filesystem.py:2160-2167`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L2160)）。

> 权限与 HITL 的深入拆解，见《深度解析与开发手册》B8。

## 5.5 解释器 Interpreter

普通 tool calling 里，一轮生成的 `Tool A → Tool B → Tool C` 是**预生成**的，若 `B` 的结果决定是否调用 `C`，就得再来一轮推理。Interpreter 提供另一条路：**让模型在受控解释器里用代码组合工具调用、条件判断、结果聚合**。

DeepAgents 的 JS 解释器是 **QuickJS REPL 中间件**，在 `libs/partners/quickjs`（独立包 `langchain-quickjs`，pyproject 的 `quickjs` extra，[`pyproject.toml:35`](deepagents/libs/deepagents/pyproject.toml#L35)）。它与 shell 沙箱是两条不同执行路径。示意（旧文档保留，可点包验证）：

```js
const results = await Promise.all([search("A"), search("B"), search("C")]);
const merged = results.map(r => r.content);
const report = await summarize(merged);
```

# 六、上下文管理

这是 Harness 与普通 agent 最大的差异之一：不只是「怎么调工具」，而是「哪些信息该进上下文、哪些外置、哪些长期记、哪些按需加载、何时压缩、如何隔离」。

## 6.1 Context Offloading：上下文外置

`FilesystemMiddleware` 会把**过大的内容自动外置到后端路径**，而不是留在 message history：

| 外置对象 | 目标路径 | 触发 |
|---|---|---|
| 超大工具结果 | `large_tool_results/` | `tool_token_limit_before_evict`（默认 20000 token） |
| 对话历史 | `conversation_history/` | `human_message_token_limit_before_evict`（默认 50000 token） |
| 二进制内容 | `blobs/`（sha256 内容寻址） | `offload_binary_content` |

相关构造参数见 [`filesystem.py:1995`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L1995)，外置路径约定见 [`_blob_offload.py`](deepagents/libs/deepagents/deepagents/middleware/_blob_offload.py) 与 [`_message_eviction.py`](deepagents/libs/deepagents/deepagents/middleware/_message_eviction.py)。

```
LLM Context ──内容太长──▶ Filesystem（只保留路径 + 必要摘要）──需要时──▶ 再读指定文件
```

## 6.2 Summarization：上下文压缩

`SummarizationMiddleware`（真实类 `_DeepAgentsSummarizationMiddleware`，公开名 `SummarizationMiddleware`，[`summarization.py:621`](deepagents/libs/deepagents/deepagents/middleware/summarization.py#L621)）在历史增长到阈值时压缩：

- **触发条件** `trigger`：`ContextSize`（单阈值）/ `TriggerClause`（`tokens`/`messages`/`fraction` 键，AND 组合）/ 列表（OR 组合）（[`summarization.py:187-197`](deepagents/libs/deepagents/deepagents/middleware/summarization.py#L187)、语义 docstring [`summarization.py:664-666`](deepagents/libs/deepagents/deepagents/middleware/summarization.py#L664)）。
- **保留**：默认 `keep=("messages", 20)`（保留最近 20 条消息，[`summarization.py:651`](deepagents/libs/deepagents/deepagents/middleware/summarization.py#L651)）。
- **外置**：被压缩的历史写入 `/conversation_history/{session_id}.md`（[`summarization.py:863`](deepagents/libs/deepagents/deepagents/middleware/summarization.py#L863)）；内联 base64 媒体单独写到 `conversation_history/media/`。
- 摘要应尽量保留任务目标、已完成工作、关键发现、未完成事项与必要引用——**压缩不等于清空历史**。

## 6.3 Skills：技能系统

Skill ≠ Tool：**Tool 是可执行能力，Skill 是专业知识与工作方法**（文件 + 指令，按需发现/加载）。

真实契约（[`skills.py:21-44`](deepagents/libs/deepagents/deepagents/middleware/skills.py#L21)）：

```
skills/
  contract-review/
    SKILL.md          # 必填：YAML frontmatter 含 name + description
    references/  scripts/  assets/   # 可选辅助文件
```

- **frontmatter 必填** `name` + `description`；可选 `metadata.include_tools`（该技能要按需披露的工具）、`license`、`compatibility`（解析 [`skills.py:459`](deepagents/libs/deepagents/deepagents/middleware/skills.py#L459)）。
- **名称规则**：1–64 字符、Unicode 小写字母数字 + 单个连字符、须等于父目录名（[`skills.py:399-437`](deepagents/libs/deepagents/deepagents/middleware/skills.py#L399)）。
- **渐进式披露**：系统提示只注入**名称 + 描述列表**；完整 `SKILL.md` 正文仅在「被 pin」或模型主动 `read_file` 该技能路径时才注入（[`skills.py:1255`](deepagents/libs/deepagents/deepagents/middleware/skills.py#L1255) 附近）。
- **同名后者覆盖**、**10MB 上限**、`include_tools` 在读完 `SKILL.md` 后才披露（`wrap_tool_call` 只放行已披露的 schema）。

> 技能发现/披露的逐行机制，见《深度解析与开发手册》C2。

## 6.4 Memory：长期记忆

`MemoryMiddleware`（[`memory.py:198`](deepagents/libs/deepagents/deepagents/middleware/memory.py#L198)，构造 [`memory.py:211`](deepagents/libs/deepagents/deepagents/middleware/memory.py#L211)）把 `AGENTS.md` 记忆文件注入 system prompt 的 `{agent_memory}` 槽。两类数据要分清：

| 类型 | 生命周期 | 承载 |
|---|---|---|
| Thread State | 跟随 Thread | LangGraph checkpoint |
| Store Memory | 跨 Thread / 跨会话 | LangGraph `BaseStore`（`StoreBackend`） |

多租户隔离靠 `StoreBackend(namespace=...)`：namespace 必须来自**可信认证上下文**（如 `rt.server_info.user.identity`），**不能由模型指定**（[`store.py:111`](deepagents/libs/deepagents/deepagents/backends/store.py#L111) 附近）。记忆文件典型结构 `AGENTS.md / preferences.md / project_context.md`，用 `CompositeBackend` 把 `/memories/` 路由到 `StoreBackend`。

## 6.5 Retrieval：检索增强

四者不要混：

- **Memory**：与用户/agent 有关的长期信息。
- **Skills**：可复用的专业工作方法。
- **Retrieval**：按当前任务查找的**外部知识**（LangChain 的检索能力，非 deepagents 自带组件）。
- **Filesystem**：本次执行产生的文件。

合同审核的例子（映射关系，可直接作为企业 Context Architecture 的划分）：

```text
Memory:     用户所属企业、审核偏好
Skills:     合同审核规范、审核步骤
Retrieval:  法律法规、历史案例、企业制度
Filesystem: 本次合同、分析结果、审核报告
```

# 七、规划与委派

## 7.1 任务规划 write_todos

`write_todos` 把复杂任务拆成可跟踪的子任务（`pending / in_progress / completed`）。**它由 LangChain 的 `TodoListMiddleware` 提供，不是 deepagents 的组件**（见 [5.1](#51-工具系统)）。demo 用法见 [`deep_research/prompts.py:3-13`](deepagents/examples/deep_research/research_agent/prompts.py#L3)（明确用 `write_todos` 拆研究计划）。

注意：`write_todos` 是**任务清单管理机制，不是工作流引擎**，不替代业务层的 DAG 调度、事务、依赖控制。

## 7.2 子代理三种形态

`subagents=` 接受三种 spec，由 [`graph.py:722-731`](deepagents/libs/deepagents/deepagents/graph.py#L722) 按键路由：

| 形态 | 定义 | 关键字段 | 用途 |
|---|---|---|---|
| `SubAgent`（声明式） | [`subagents.py:121-271`](deepagents/libs/deepagents/deepagents/middleware/subagents.py#L121) | `name`/`description`（必填）；`tools`/`model`/`middleware`/`interrupt_on`/`skills`/`permissions`/`response_format`/`system_prompt`/`mode` | 同步子代理 |
| `CompiledSubAgent` | [`subagents.py:274-359`](deepagents/libs/deepagents/deepagents/middleware/subagents.py#L274) | `name`/`description`/`runnable`/`mode` | 预编译 runnable |
| `AsyncSubAgent`（远程/后台） | [`async_subagents.py:66-171`](deepagents/libs/deepagents/deepagents/middleware/async_subagents.py#L66) | `name`/`description`/`graph_id`（必填）；`url`/`headers`/`webhook`/`update_strategy`/`notify_parent`/`mode` | 后台长任务 |

- `mode ∈ {"isolated", "fork"}`，默认 `isolated`；`fork` 是实验性。
- 不显式传子代理时，自动加一个 `general-purpose` 子代理（[`subagents.py:571-576`](deepagents/libs/deepagents/deepagents/middleware/subagents.py#L571)，可被 profile 禁用）。
- `interrupt_on` 继承语义：声明式 `SubAgent` 继承主 agent 的 `interrupt_on`（除非覆盖）；`CompiledSubAgent`/`AsyncSubAgent` **不继承**（需在其图/远程侧自行配置）。

## 7.3 上下文隔离

Subagent 的核心价值是**上下文隔离**，不只是并行：主 agent 不把全部内部推理丢给子代理，子代理接收被委派任务 + 必要上下文，独立完成后只回传结果。

但要点明：**上下文隔离 ≠ 数据隔离 / 权限隔离**。子代理仍可能共享父级传入的 `context_schema`、Store 或外部资源，访问边界需单独设计。`context_schema` 会把父 Agent 的 runtime context 传给子代理（[`graph.py:307`](deepagents/libs/deepagents/deepagents/graph.py#L307)）。

## 7.4 异步子代理

异步子代理通过五个工具驱动后台任务：`start_async_task` / `check_async_task` / `update_async_task` / `cancel_async_task` / `list_async_tasks`（清单 [`async_subagents.py:1495-1517`](deepagents/libs/deepagents/deepagents/middleware/async_subagents.py#L1495)）。`update_strategy ∈ {"interrupt","enqueue"}`（默认 `interrupt`）。

区分：同步子代理「调用后等待结果」；异步子代理「后台执行、稍后取结果」；并行「可以是同步并行或异步执行」。**异步 ≠ 并行，后台任务 ≠ 自动可恢复**。完整示例见 [`async-subagent-server`](deepagents/examples/async-subagent-server/)。

# 八、扩展机制

## 8.1 Middleware：中间件

**Tool 给 Agent 增加外部操作能力；Middleware 在 Agent 执行过程中插入横向控制逻辑**（权限、日志、上下文注入、摘要、审批、重试…）。

真实中间件（都是 LangChain `AgentMiddleware` 子类，覆写 `before_agent/before_model/wrap_model_call/wrap_tool_call/after_agent` 等钩子）：

| 中间件 | 文件 | 作用 |
|---|---|---|
| `FilesystemMiddleware` | [`filesystem.py:1923`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L1923) | 文件工具 + 权限 + 外置 |
| `SubAgentMiddleware` | [`subagents.py:1036`](deepagents/libs/deepagents/deepagents/middleware/subagents.py#L1036) | `task` 工具 |
| `AsyncSubAgentMiddleware` | [`async_subagents.py:1560`](deepagents/libs/deepagents/deepagents/middleware/async_subagents.py#L1560) | 五个异步工具 |
| `SkillsMiddleware` | [`skills.py:911`](deepagents/libs/deepagents/deepagents/middleware/skills.py#L911) | 技能发现/披露 |
| `MemoryMiddleware` | [`memory.py:198`](deepagents/libs/deepagents/deepagents/middleware/memory.py#L198) | `AGENTS.md` 注入 |
| `SummarizationMiddleware` | [`summarization.py:621`](deepagents/libs/deepagents/deepagents/middleware/summarization.py#L621) | 上下文压缩 |
| `RubricMiddleware` | [`rubric.py:491`](deepagents/libs/deepagents/deepagents/middleware/rubric.py#L491) | 评分循环 |
| `PatchToolCallsMiddleware` | [`patch_tool_calls.py:11`](deepagents/libs/deepagents/deepagents/middleware/patch_tool_calls.py#L11) | 修复悬空 tool call |
| `UnsupportedContentMiddleware` | [`unsupported_content.py:117`](deepagents/libs/deepagents/deepagents/middleware/unsupported_content.py#L117) | 多模态占位替换 |
| `_ParentNotifierMiddleware` | [`_parent_notifier.py:30`](deepagents/libs/deepagents/deepagents/middleware/_parent_notifier.py#L30) | 唤醒父 agent |
| `_ToolExclusionMiddleware` | [`_tool_exclusion.py:34`](deepagents/libs/deepagents/deepagents/middleware/_tool_exclusion.py#L34) | profile 工具排除 |
| `HumanInTheLoopMiddleware` | 来自 `langchain.agents.middleware` | 人工审批 |

### 装配顺序（顺序即语义）

主中间件栈按 [`graph.py:924-1007`](deepagents/libs/deepagents/deepagents/graph.py#L924) 装配：

```text
Filesystem → SubAgent(task) → _ParentNotifier → Summarization → PatchToolCalls
  → [用户 middleware 插入点]
  → profile extra_middleware → Skills → PromptCaching → Memory
  → HumanInTheLoop → UnsupportedContent → ModelRefusal → _ToolExclusion
```

要点：

- **用户 `middleware=` 插在** `PatchToolCalls` 之后、profile/tail 中间件之前（[`graph.py:997`](deepagents/libs/deepagents/deepagents/graph.py#L997)）。
- `Skills`/`Memory`/`HITL`/`_ToolExclusion` 是**条件装配**（只在传了 `skills`/`memory`/`interrupt_on`/profile `excluded_tools` 时才加）。
- `FilesystemMiddleware` 与 `SubAgentMiddleware` 是**必需中间件，不可被 profile 排除**（[`graph.py:266-293`](deepagents/libs/deepagents/deepagents/graph.py#L266)）。

**架构原则：通用能力放 Middleware、业务决策放业务 Agent、外部操作放 Tool。** 合同审核映射：

- Middleware：检查当前用户是否有合同审核权限。
- Tool：调用合同系统查询合同。
- Skill：指导合同审核方法。
- Subagent：分析合同风险。
- Main Agent：组织审核流程。

> 中间件的钩子委托机制，见《深度解析与开发手册》C1。

## 8.2 Profiles：模型适配

有**两套** profile（不要混）：

| | 作用 | 文件 |
|---|---|---|
| `ProviderProfile` | 调整**模型构造参数**（`init_kwargs` / `pre_init` / `init_kwargs_factory`） | [`provider_profiles.py:37-130`](deepagents/libs/deepagents/deepagents/profiles/provider/provider_profiles.py#L37) |
| `HarnessProfile` | 调整 **harness 行为**（prompt / 工具 / 中间件） | [`harness_profiles.py:482-725`](deepagents/libs/deepagents/deepagents/profiles/harness/harness_profiles.py#L482) |

`HarnessProfile` 字段：`base_system_prompt` / `system_prompt_suffix` / `tool_description_overrides` / `excluded_tools` / `excluded_middleware` / `extra_middleware` / `general_purpose_subagent`。

匹配是**三级回退**（[`harness_profiles.py:1100-1148`](deepagents/libs/deepagents/deepagents/profiles/harness/harness_profiles.py#L1100)）：精确 `provider:model` → provider 前缀 → 无。多个 profile 按字段合并（标量覆盖、集合取并、`tool_description_overrides` 按键合并）。

内置 profile（[`_builtin_profiles.py:149-156`](deepagents/libs/deepagents/deepagents/profiles/_builtin_profiles.py#L149)）：Anthropic 三款、OpenAI Codex（含 `TodoListMiddleware`）、Nemotron、以及 provider 侧 `openai`/`nvidia`/`openrouter`。第三方通过 entry-point 组 `deepagents.harness_profiles` / `deepagents.provider_profiles` 分发（[`_builtin_profiles.py:57-62`](deepagents/libs/deepagents/deepagents/profiles/_builtin_profiles.py#L57)）。

> profiles 的合并与回退细节，见《深度解析与开发手册》B10。

# 九、控制与安全

## 9.1 Human-in-the-loop

高风险操作（删数据、改生产、发邮件、资金操作）应允许人工介入。接线方式：

```python
create_deep_agent(
    model=...,
    tools=[delete_order, update_order],
    interrupt_on={"delete_order": True, "update_order": True},  # 需审批的工具
    checkpointer=...,        # 必须有 checkpointer 才能中断/恢复
)
```

- `interrupt_on` 语义见 docstring [`graph.py:541-562`](deepagents/libs/deepagents/deepagents/graph.py#L541)。
- 装配时，用户 `interrupt_on` 与权限合成的中断**合并**（用户条目按工具名优先，[`graph.py:192-208`](deepagents/libs/deepagents/deepagents/graph.py#L192)），非空时才挂 `HumanInTheLoopMiddleware`（[`graph.py:986-987`](deepagents/libs/deepagents/deepagents/graph.py#L986)）。
- **文件权限 `interrupt` 模式也走 HITL**：`FilesystemPermission(mode="interrupt")` 被合成为按工具的 `InterruptOnConfig`（`when` 谓词 + `allowed_decisions=["approve","edit","reject","respond"]`，[`_fs_interrupt.py:174-203`](deepagents/libs/deepagents/deepagents/middleware/_fs_interrupt.py#L174)）。这样安全控制能下探到文件操作层，而不只是对某几个工具做审批。

审批流程：`Agent 请求敏感操作 → 命中 interrupt → 暂停并保存 checkpoint → 返回审批请求 → 人工 Approve/Reject/Edit → Command(resume=...) 恢复`。

## 9.2 Checkpoint 与恢复

| 机制 | 作用 |
|---|---|
| `checkpointer` | 保存 Thread 执行状态 |
| `thread_id` | 标识一条执行线程 |
| `Interrupt` | 暂停执行 |
| `Command(resume=...)` | 恢复并回传审批结果 |

**Checkpoint（执行状态）≠ Store（长期记忆）**：前者保存「跑到哪了」，后者保存「跨会话的长期信息」。持久化与续跑的完整实现，见《基于 DeepAgents 实现 Claude Code》文档 A4#6。

# 十、可观测性

复杂 agent 不能只看最终回答，还要看：当前在做什么、调了什么工具、是否成功、子代理是否完成、是否触发审批/压缩/错误。

- **Streaming**：依托 LangGraph 提供消息流、工具调用事件、state 更新、subagent 事件（[`ARCHITECTURE.md:89-100`](deepagents/libs/ARCHITECTURE.md#L89)）。生产系统应按前端需求设计事件类型，而不是只透传 token 流。
- **Tracing**：官方用 LangSmith 追踪 agent run → model call / tool call / subagent run 的整条链路（`deploy-*` 例子即托管在 LangSmith）。

**建议的企业评估指标（设计建议，非 deepagents 内置）**：任务成功率、工具成功率、工具调用次数、任务完成耗时、token 消耗、子代理成功率、人工审批比例、上下文压缩次数、重试次数、最终回答正确性。

# 十一、部署

两种运行方式：

| | SDK 自部署 | Managed（LangSmith 部署） |
|---|---|---|
| Runtime | 自己管理 | 平台管理 |
| Backend/Checkpointer | 自定义空间大 | 受平台约束 |
| 运维 | 自己负责 | 平台承担较多 |

- **SDK 自部署**：直接 `create_deep_agent()`，自定义 backend / checkpointer / store / sandbox，集成进现有企业系统（[`create_deep_agent`](deepagents/libs/deepagents/deepagents/graph.py#L296)）。
- **Managed**：`deploy-*` 例子（如 [`deploy-coding-agent/agent.json`](deepagents/examples/deploy-coding-agent/agent.json)、[`deploy-gtm-agent/agent.json`](deepagents/examples/deploy-gtm-agent/agent.json)）就是 LangSmith 部署清单：`agent.json` 描述 agent 名 + `runtime.model.model_id`，由平台托管 harness/sandbox/调度。

**生产级还需自行补齐**（`create_deep_agent()` 不会替你解决）：并发限流、超时（模型/工具/subagent 分设）、故障恢复、幂等、多租户、安全、资源限制、任务追踪、版本管理、评估。工程落地细节见《基于 DeepAgents 实现 Claude Code》文档 Part B。

# 十二、demo 地图

15 个 `examples/` 各对应一块能力（**研究 / 编码 / 内容 / 部署 / 进阶**五类）：

**研究类**

| demo | 演示点 | 关键代码 |
|---|---|---|
| [`deep_research/`](deepagents/examples/deep_research/) | 多步研究：Tavily + 并行子代理 + `write_todos` + 文件系统 | [`agent.py:54-59`](deepagents/examples/deep_research/agent.py#L54)（`create_deep_agent` + `subagents`）、[`prompts.py:3-13`](deepagents/examples/deep_research/research_agent/prompts.py#L3)（workflow）、[`tools.py:38-116`](deepagents/examples/deep_research/research_agent/tools.py#L38)（`InjectedToolArg` 注入参数 + 反思工具） |
| [`deploy-mcp-docs-agent/`](deepagents/examples/deploy-mcp-docs-agent/) | 用 MCP 工具查 LangChain 文档 | [`agent.json`](deepagents/examples/deploy-mcp-docs-agent/agent.json) |

**编码类**

| demo | 演示点 | 关键代码 |
|---|---|---|
| [`deploy-coding-agent/`](deepagents/examples/deploy-coding-agent/) | 沙箱编码：`grep`/`glob`/`execute`/`task` 四阶段 | [`agent.json`](deepagents/examples/deploy-coding-agent/agent.json) + `AGENTS.md` |
| [`nvidia_deep_agent/`](deepagents/examples/nvidia_deep_agent/) | 多模型 + Modal 沙箱 + 多子代理 + `memory`/`context_schema` | [`src/agent.py:90-99`](deepagents/examples/nvidia_deep_agent/src/agent.py#L90)（⚠ 见附录 C：`backend=create_backend` 与当前 API 不符） |

**内容类**

| demo | 演示点 | 关键代码 |
|---|---|---|
| [`content-builder-agent/`](deepagents/examples/content-builder-agent/) | 从文件配置 agent：`AGENTS.md` 记忆 + `skills/` + `subagents.yaml` 子代理 | [`content_writer.py:166-174`](deepagents/examples/content-builder-agent/content_writer.py#L166)（`memory`/`skills`/`subagents`/`FilesystemBackend`）、[`subagents.yaml:4-29`](deepagents/examples/content-builder-agent/subagents.yaml#L4) |
| [`text-to-sql-agent/`](deepagents/examples/text-to-sql-agent/) | NL→SQL（`SQLDatabaseToolkit` + skills + 只读约束） | [`agent.py:38-47`](deepagents/examples/text-to-sql-agent/agent.py#L38) |

**部署类（LangSmith 托管）**

| demo | 演示点 | 关键代码 |
|---|---|---|
| [`deploy-content-writer/`](deepagents/examples/deploy-content-writer/) | 每用户记忆（`/memories/user/...`）+ Supabase 认证 | [`agent.json`](deepagents/examples/deploy-content-writer/agent.json) |
| [`deploy-gtm-agent/`](deepagents/examples/deploy-gtm-agent/) | 同步 `market-researcher` + 异步 `content-writer` 子代理 | [`agent.json`](deepagents/examples/deploy-gtm-agent/agent.json)、[`subagents/market-researcher/agent.json`](deepagents/examples/deploy-gtm-agent/subagents/market-researcher/agent.json) |

**进阶模式**

| demo | 演示点 | 关键代码 |
|---|---|---|
| [`llm-wiki/`](deepagents/examples/llm-wiki/) | **CompositeBackend 路由 + permissions**（最佳后端路由 demo） | [`helpers.py:18`](deepagents/examples/llm-wiki/helpers.py#L18)（导入）、[`helpers.py:633-638`](deepagents/examples/llm-wiki/helpers.py#L633)（`CompositeBackend(default=LangSmithSandbox, routes={"/raw/","/wiki/","/log.md","/AGENTS.md": FilesystemBackend})`） |
| [`async-subagent-server/`](deepagents/examples/async-subagent-server/) | 自托管 Agent Protocol server 作为 `AsyncSubAgent` | [`supervisor.py:44-88`](deepagents/examples/async-subagent-server/supervisor.py#L44)（`AsyncSubAgent` 声明）、[`server.py:155-164`](deepagents/examples/async-subagent-server/server.py#L155)（服务端 agent） |
| [`rubric_middleware/`](deepagents/examples/rubric_middleware/) | `RubricMiddleware` 评分循环 | [`rubric_agent.py:148-165`](deepagents/examples/rubric_middleware/rubric_agent.py#L148)（`RubricMiddleware(model=grader, max_iterations=...)`） |
| [`better-harness/`](deepagents/examples/better-harness/) | 评测驱动的 harness 自我优化 | [`agent.py:202-210`](deepagents/examples/better-harness/better_harness/agent.py#L202) |
| [`ralph_mode/`](deepagents/examples/ralph_mode/) | 自主循环（每轮新 context，文件系统 + git 作记忆） | [`ralph_mode.py`](deepagents/examples/ralph_mode/ralph_mode.py) |
| [`downloading_agents/`](deepagents/examples/downloading_agents/) | 「agent 即文件夹」分发模式 | [`README.md`](deepagents/examples/downloading_agents/README.md) |

# 十三、设计思想与自建 Harness

> 本章是**从源码抽象出的设计启发，非源码事实**；对应机制可跳转前文 / 手册。

## 13.1 十二个设计思想

| # | 设计思想 | DeepAgents 对应 | 解决的核心问题 |
|---|---|---|---|
| 1 | Agent 与 Runtime 解耦 | LangChain + LangGraph | 业务逻辑与执行基础设施解耦 |
| 2 | 执行环境抽象 | Tools / Backend / Sandbox | Agent 能真正执行任务 |
| 3 | 上下文外置 | Virtual Filesystem（[6.1](#61-context-offloading上下文外置)） | 避免上下文无限增长 |
| 4 | 渐进式上下文加载 | Skills（[6.3](#63-skills技能系统)） | 避免一次注入全部知识 |
| 5 | 短期/长期记忆分离 | State / Store（[6.4](#64-memory长期记忆)） | 不同生命周期的数据 |
| 6 | 任务状态显式化 | `write_todos`（[7.1](#71-任务规划-write_todos)） | 复杂任务可追踪 |
| 7 | 多 Agent 上下文隔离 | Subagents（[7.3](#73-上下文隔离)） | 降低主 agent 上下文负担 |
| 8 | 运行时动态扩展 | Dynamic Subagents / Middleware | 增强灵活性 |
| 9 | 工具与行为分离 | Tools / Middleware（[8.1](#81-middleware中间件)） | 降低业务耦合 |
| 10 | 权限与审批结合 | Permissions / HITL（[9.1](#91-human-in-the-loop)） | 降低自主执行风险 |
| 11 | 模型能力适配 | Profiles（[8.2](#82-profiles模型适配)） | 适配模型差异 |
| 12 | 可恢复执行 | Checkpointer / Interrupt（[9.2](#92-checkpoint-与恢复)） | 长任务暂停/恢复 |

最有价值的五项（个人判断）：

1. **文件系统作为上下文管理基础设施** —— 中间信息不堆在对话历史，文件系统是长任务工作空间。
2. **Skill 作为渐进式知识加载机制** —— 业务规范不放 system prompt，靠元信息发现 + 核心指令加载 + 辅助资源按需读。
3. **Subagent 的核心价值是上下文隔离而非并行** —— 把任务分给独立上下文空间。
4. **Backend 抽象解耦存储与执行环境** —— Agent 只关心文件接口，不绑定本地磁盘/DB/沙箱。
5. **Middleware 是通用能力的扩展边界** —— 权限/日志/注入/摘要/审批不散落在每个业务 agent。

## 13.2 自建 Harness 模块划分与优先级

> 这是建议的二次开发目录划分，**不是 DeepAgents 官方源码目录**。

```text
agent-harness/
├── runtime/        agent_loop / state_manager / checkpoint / execution_manager
├── planning/       todo_manager / task_decomposer / task_scheduler
├── context/        context_builder / context_compressor / context_offloader / prompt_manager
├── memory/         short_term / long_term / memory_retriever / memory_manager
├── skills/         skill_registry / skill_discovery / skill_loader / skill_executor
├── tools/          tool_registry / tool_router / tool_executor / tool_validator / mcp_adapter
├── subagents/      subagent_registry / subagent_factory / delegation_manager / context_isolator / async_executor
├── filesystem/     backend / state_backend / store_backend / local_backend / composite_backend
├── sandbox/        sandbox_manager / shell_executor / interpreter
├── middleware/     middleware_base / auth / logging / retry / summarization
├── security/       permission_manager / approval_manager / tenant_isolation
└── observability/  tracing / metrics / event_stream / evaluation
```

实现优先级（不建议一次做完）：

| 阶段 | 模块 | 目标 |
|---|---|---|
| P0 | Runtime、Tool、State | 基础 Agent |
| P1 | Middleware、Checkpoint | 执行控制与恢复 |
| P2 | Planning、Subagent | 复杂任务 |
| P3 | Filesystem、Backend | 上下文外置 |
| P4 | Skills、Memory、Retrieval | 知识与经验复用 |
| P5 | Sandbox、Interpreter | 安全代码执行 |
| P6 | HITL、Permissions | 企业安全控制 |
| P7 | Observability、Evaluation | 生产监控与持续优化 |

> 实践建议先做 P0–P3，等复杂任务与上下文管理真正成为瓶颈后再逐步加 P4 之后的能力。

---

# 附录 A、事实来源与版本

| 项 | 版本/来源 |
|---|---|
| 仓库 | `langchain-ai/deepagents` 本地克隆 `deepagents/`，commit `ee65307` |
| SDK | `deepagents 0.7.44`（[`_version.py`](deepagents/libs/deepagents/deepagents/_version.py)） |
| LangChain | `langchain>=1.5.2,<2.0.0`（[`pyproject.toml:23`](deepagents/libs/deepagents/pyproject.toml#L23)） |
| 架构/开发文档 | [`libs/ARCHITECTURE.md`](deepagents/libs/ARCHITECTURE.md)、[`libs/DEVELOPMENT.md`](deepagents/libs/DEVELOPMENT.md) |
| 英文维护者 wiki | [`openwiki/`](deepagents/openwiki/index.md)（生成物，非权威） |
| 应用示例 | [`examples/README.md`](deepagents/examples/README.md) |

> 源码是权威；本文是导读与重述。冲突时以 0.7.44 源码为准。

# 附录 B、快速索引

| 你想… | 看哪一节 |
|---|---|
| 5 分钟建立心智模型 | [一](#一定位与三层架构) → [二](#二总体架构分层) |
| 看懂构建入口 | [三](#三构建入口与装配) |
| 一轮对话怎么跑 | [四](#四执行循环) |
| 有哪些内置工具 / 后端 | [5.1](#51-工具系统) / [5.2](#52-虚拟文件系统与-backend-抽象) |
| 上下文怎么省 | [六](#六上下文管理) |
| 子代理 / 异步 | [七](#七规划与委派) |
| 中间件 / profile | [八](#八扩展机制) |
| 权限 / 人工审批 | [5.4](#54-文件权限) / [九](#九控制与安全) |
| 找 demo | [十二](#十二demo-地图) |
| 逐行源码机制 | [《深度解析与开发手册》](DeepAgents-深度解析与开发手册.md) |
| 工程落地 | [《基于 DeepAgents 实现 Claude Code》](基于DeepAgents实现Claude-Code-实现方案与实践.md) |

# 附录 C、诚实边界

- **静态分析**：本文未安装依赖、未下载模型、未实跑 agent、未复现 benchmark，不虚构吞吐/准确率数字。
- **MCP 归属**：核心 SDK 不内置 MCP，MCP 客户端/认证在 `dcode`（`libs/code`）。
- **write_todos 归属**：由 LangChain `TodoListMiddleware` 提供（`create_agent` 默认装配，`langchain>=1.5.2`）；deepagents 仅在 Codex profile 显式引入。其默认可用性以所装 langchain 版本 `create_agent` 实现为准。
- **远程沙箱内部**：Daytona/Modal/Runloop/Vercel 与 LangSmith 沙箱的内部实现不在本仓库，只能引用 SDK 侧接口与基类。
- **profiles 回退**：harness profile 按「精确 `provider:model` → provider 前缀 → 无」三级回退，专用键拼错会落到 provider 默认、不报错，属「易踩坑」而非 bug。
- **demo 陈旧**：`nvidia_deep_agent` 的 `backend=create_backend`（函数）与当前 API（需 `Backend` 实例）不符（[`src/agent.py:96`](deepagents/examples/nvidia_deep_agent/src/agent.py#L96) vs [`graph.py:306`](deepagents/libs/deepagents/deepagents/graph.py#L306)）。
- **版本漂移**：本文锁定 commit `ee65307`；上游演进后 `file:line` 行号可能漂移。

# 附录 D、与旧版主要修正点

| # | 旧版说法 | 修正后（源码事实） |
|---|---|---|
| 1 | `write_todos` 是 deepagents 内置工具 | 由 LangChain `TodoListMiddleware` 提供；deepagents 文件工具只有 8 个 `FsToolName`（[`filesystem.py:1711`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L1711)） |
| 2 | Backend 含「Sandbox Backend / Custom Backend」 | 实为 `StateBackend/FilesystemBackend/StoreBackend/CompositeBackend/LocalShellBackend/LangSmithSandbox/ContextHubBackend` + 抽象基类 `BaseSandbox` |
| 3 | 默认后端 `FilesystemBackend` | 默认 `StateBackend`（[`graph.py:687`](deepagents/libs/deepagents/deepagents/graph.py#L687)） |
| 4 | `create_deep_agent` 参数集不完整 | 真实签名含 18 个参数、`*` 后 keyword-only、**无 `profiles=` 参数**（[`graph.py:296-316`](deepagents/libs/deepagents/deepagents/graph.py#L296)） |
| 5 | MCP 是 DeepAgents 内置能力 | 核心 SDK 不内置 MCP，MCP 在 `dcode` |
| 6 | Profiles 只有一张表 | `ProviderProfile` + `HarnessProfile` 两套；harness 三级回退匹配 |
| 7 | Subagent 配置缺 `permissions/response_format/mode` | 三形态 `SubAgent/CompiledSubAgent/AsyncSubAgent`；`interrupt_on` 继承语义区分 |
| 8 | 权限机制未写清 | `operations/paths/mode` 三字段、首条命中、wcglob、符号链接、与 sandbox 互斥 |
| 9 | Summarization 描述泛化 | `ContextSize/TriggerClause/list` 触发、外置 `/conversation_history/{id}.md`、默认 keep 20 条 |
| 10 | Skills 渐进式加载模糊 | frontmatter 必填 `name+description`、名称规则、10MB 上限、`include_tools` 按需披露 |
| 11 | Middleware 只有抽象分类 | 真实类名 + 装配顺序（[8.1](#81-middleware中间件)） |
| 12 | 多模态「取决于 Backend」模糊 | `read_file` 处理图/PDF、`_video.py`（PyAV）抽帧、`UnsupportedContentMiddleware` 占位替换 |
