# 基于 DeepAgents 实现「类 Claude Code」编码代理：实现方案与开发实践

> **一句话**：本文回答「在真实开发里，如何基于 deepagents 这个 harness（装配框架）做出一款 AI 应用」，靶子是一个「类 Claude Code」的终端编码代理。
>
> **与前一份手册的区别**：手册是「源码导读」，只描述机制、不落地。本文是「方案 + 实践」：每一层给出**设计决策与理由**，每一步给出**可运行的内联代码**与**验证方法**，并在关键处给出**源码锚点**（指向本地 `deepagents/` 克隆的 `file:line`）供深入。
>
> **结论可核查**：全部结论对照本地 `deepagents` 0.7.44 源码核实；「中间件栈顺序」来自本机一次冒烟运行的真实 traceback（见附录）。

**路径约定**：源码引用为相对仓库根目录的路径 + 行号，例如 [`deepagents/libs/deepagents/deepagents/graph.py:296`](deepagents/libs/deepagents/deepagents/graph.py#L296)。上游演进后行号会漂移，以「符号名」为准。

---

## 目录

- [Part A · 实现方案](#part-a--实现方案)
  - [A1 心智模型：harness 是什么](#a1-心智模型harness-是什么)
  - [A2 总体架构](#a2-总体架构)
  - [A3 逐层设计决策](#a3-逐层设计决策)
  - [A4 明确边界（不做生产层）](#a4-明确边界不做生产层)
- [Part B · 开发实践过程（迭代 0→6）](#part-b--开发实践过程迭代-06)
- [Part C · 源码锚点索引](#part-c--源码锚点索引)
- [Part D · 踩坑清单](#part-d--踩坑清单)
- [附录 · 实测记录与诚实边界](#附录--实测记录与诚实边界)

---

# Part A · 实现方案

## A1 心智模型：harness 是什么

deepagents 是 **harness（装配框架）**，不是新运行时。它压在两件事之上，自己只做「意见化的默认装配」：

```text
Deep Agents   意见化 harness：默认中间件栈 + backend + profile + 子代理/技能/记忆
LangChain      create_agent()：model + tools + middleware → agent 循环
LangGraph      运行时：state / checkpoints / streaming / interrupts
```

「基于 harness 开发」的**第一要诀**：你**不手写 agent 循环**（取模型输出→解析 tool call→执行工具→拼 ToolMessage→再调模型），那套是 LangChain/LangGraph 的活。你要做的，是在**唯一装配点** [`create_deep_agent()`](deepagents/libs/deepagents/deepagents/graph.py#L296) 上，把几个「决定」讲清楚：

| 决定 | 对应参数 | 谁负责 |
|---|---|---|
| 模型用谁 | `model` | 你（或默认） |
| 文件/shell 落哪 | `backend` | 你 |
| 加哪些循环行为 | `middleware` | 你（叠加在默认栈上） |
| 要不要人工审批 | `interrupt_on` / `permissions` | 你 |
| 子代理/技能/记忆 | `subagents` / `skills` / `memory` | 你 |
| 状态持久化 | `checkpointer` / `store` | 你 |

判断「某个行为归哪层」：**middleware 改循环行为、backend 决定文件/shell 落哪、profile 针对 provider/model 调优**（见 [`ARCHITECTURE.md`](deepagents/libs/ARCHITECTURE.md)）。这是读懂/用好这个框架的钥匙。

## A2 总体架构

一个精简的「类 Claude Code」只有三块，全部围绕装配点展开：

```text
┌─ 输入层 ────────────────────────────────────────────────┐
│  CLI 参数 + REPL 循环（读用户输入 → 调运行层 → 打印）     │
└──────────────────────┬──────────────────────────────────┘
                       ▼
┌─ 装配层（唯一业务代码）─────────────────────────────────┐
│  create_deep_agent(                                     │
│      model       = ChatOpenAI(deepseek-chat),           │
│      system_prompt = <编码代理提示词>,                   │
│      backend     = LocalShellBackend(...),              │
│      memory / skills / subagents / interrupt_on / ...   │
│      checkpointer = AsyncSqliteSaver(...),              │
│  )                                                      │
└──────────────────────┬──────────────────────────────────┘
                       ▼  返回 CompiledStateGraph
┌─ 运行层 ────────────────────────────────────────────────┐
│  agent.astream(input, stream_mode=["messages","updates","custom"])│
│       ├─ 逐 token 渲染                                  │
│       ├─ 检测 {"__interrupt__": [...]}                  │
│       └─ Command(resume={"decisions": [...]}) 恢复      │
└──────────────────────────────────────────────────────────┘
```

- **输入层**：argparse + 一个 `while input()` 循环，没有任何框架魔法。
- **装配层**：**整个项目的业务代码就在这里**——一个 `build_agent()` 函数。其余全是「驱动」。
- **运行层**：驱动 `CompiledStateGraph`，处理流式与中断。

> 生产级参照：仓库里的 `dcode`（`deepagents/libs/code/`）就是这个架构的完整版——同样的 `create_deep_agent` 装配，只是把输入层换成 Textual TUI、把运行层换成客户端/服务端双进程 + SSE。本文做「精简版」，生产层见 [A4](#a4-明确边界不做生产层)。

## A3 逐层设计决策

### 1. 模型层：传 `BaseChatModel` 实例，不传字符串

deepagents 的 [`resolve_model`](deepagents/libs/deepagents/deepagents/_models.py#L35) 对 `BaseChatModel` **原样透传**（[`_models.py:54`](deepagents/libs/deepagents/deepagents/_models.py#L54)）；只有字符串才会走 `init_chat_model` + profile 匹配。

DeepSeek 在 SDK 里**没有内置 profile**（`grep -ri deepseek` 无命中），且它走 OpenAI 兼容 API。所以最稳的接法是自己构造实例：

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="deepseek-chat",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",   # DeepSeek 的 OpenAI 兼容端点
    temperature=0,
)
```

**为什么这是「方案」而非「用法」**：模型是 harness 的**插拔点**。换 provider = 换这个函数返回的 `BaseChatModel`，装配代码一行不改。这就是「模型无侵入」。

### 2. 后端层：`LocalShellBackend` —— 「跑在本机上的 Claude Code」

```python
from deepagents.backends import LocalShellBackend, FilesystemBackend

# 有 shell（本地编码代理）
backend = LocalShellBackend(root_dir=project_dir, virtual_mode=False, inherit_env=True)
# 只有文件、无 shell
backend = FilesystemBackend(root_dir=project_dir, virtual_mode=False)
```

关键事实（对照源码，非猜测）：

- `execute`（shell）工具**只有当 backend 实现 `SandboxBackendProtocol` 时才注册**（见 [`filesystem.py`](deepagents/libs/deepagents/deepagents/backends/filesystem.py) 的 `supports_execution`）。`FilesystemBackend` 只有 `ls/read_file/write_file/edit_file/delete/glob/grep`；`LocalShellBackend`（[`local_shell.py:337`](deepagents/libs/deepagents/deepagents/backends/local_shell.py#L337)）额外有 `execute`。
- **`virtual_mode` 是安全分水岭**（[`filesystem.py:156`](deepagents/libs/deepagents/deepagents/backends/filesystem.py#L156)）：`False` 时绝对路径直接放行（Claude Code 行为，无围栏）；`True` 才把路径锚定在 `root_dir` 内并挡 `..`/`~`。**且 shell 不受 `virtual_mode` 约束**——`LocalShellBackend.execute` 就是 `subprocess`，隔离只能靠远程沙箱（见 §7）。
- 默认 backend 是**内存 `StateBackend`**（[`graph.py:687`](deepagents/libs/deepagents/deepagents/graph.py#L687)），文件只存在线程 state、无 shell。想落真实磁盘，必须显式传 backend。

### 3. 工具层：默认工具是「装配出来的」，`tools=` 是叠加

`create_deep_agent` 默认注入 `ls / read_file / write_file / edit_file / delete / glob / grep / execute / task`，由 `FilesystemMiddleware` / `SubAgentMiddleware` 提供。`tools=` 是**叠加**（不是替换）；要删内置工具得用 `HarnessProfile.excluded_tools` 或自传 `FilesystemMiddleware`。

### 4. 审批层（HITL）：`interrupt_on` + `checkpointer` + `Command(resume)`

这是「Claude Code 体验」的核心，也是**最难**的一环。

```python
agent = create_deep_agent(
    ...,
    interrupt_on={"execute": True, "write_file": True, "edit_file": True, "delete": True},
    checkpointer=checkpointer,   # ★ 必须：interrupt() 挂起进 checkpoint
)
```

- `interrupt_on` 的值有三种（见 [`test_hitl.py:43`](deepagents/libs/deepagents/tests/integration_tests/test_hitl.py#L43)）：`True`（approve/edit/reject/respond 全开）、`False`（自动放行）、`{"allowed_decisions": [...]}`（限定决策类型）。
- 中断发生时，`updates` 流里出现 `{"__interrupt__": [...]}`；结构化载荷从 `agent.get_state(config).interrupts` 读，形如：

```python
interrupt.value == {
    "action_requests": [{"name": "execute", "args": {...}, "description": ...}, ...],
    "review_configs": [{"action_name": "execute", "allowed_decisions": [...]}, ...],
}
```

- 恢复载荷（[`test_hitl.py:98`](deepagents/libs/deepagents/tests/integration_tests/test_hitl.py#L98)）：

```python
from langgraph.types import Command
agent.invoke(Command(resume={"decisions": [{"type": "approve"}, {"type": "reject", "message": "..."}]}), config)
# 默认 batched 模式：一次中断打包本轮所有待审批动作，decisions 与 action_requests 顺序一一对应
```

### 5. 记忆 / 技能 / 子代理

```python
create_deep_agent(
    ...,
    memory=["CLAUDE.md", "AGENTS.md"],      # 静态提示素材，启动时注入 system prompt
    skills=["skills"],                       # SKILL.md 目录，按需披露
    subagents=[{                             # 经 task 工具调用的声明式子代理
        "name": "researcher",
        "description": "Research and return a sourced summary.",
        "system_prompt": "You are a thorough researcher.",
    }],
)
```

- **`memory` 是「静态跨会话提示素材」，`checkpointer` 是「运行时对话状态」**——两者千万别混（[`ARCHITECTURE.md`](deepagents/libs/ARCHITECTURE.md) 的 "State and persistence"）。memory 走 backend 读文件、注入提示（[`memory.py:198`](deepagents/libs/deepagents/deepagents/middleware/memory.py#L198)）；checkpointer 存 LangGraph 图状态。
- **`memory`/`skills` 传 backend 相对路径**。`virtual_mode=False` 下传 `"CLAUDE.md"` 解析到 `root_dir/CLAUDE.md`；传带前导 `/` 的 `"/CLAUDE.md"` 会被当宿主绝对路径。
- 技能 = 带 YAML frontmatter 的 `SKILL.md`（`name`/`description`/可选 `allowed-tools`），校验规则在 [`skills.py:285`](deepagents/libs/deepagents/deepagents/middleware/skills.py#L285)。
- `SubAgent` 是 **TypedDict**，声明式传 dict；harness 还会自动补一个 `general-purpose` 子代理（三种形态见 [`subagents.py:121`](deepagents/libs/deepagents/deepagents/middleware/subagents.py#L121)）。

### 6. 持久化与续跑

```python
from langgraph.checkpoint.sqlite import AsyncSqliteSaver
from langgraph.store.memory import InMemoryStore

checkpointer = AsyncSqliteSaver.from_conn_string(str(Path.home() / ".ccode" / "checkpoints.sqlite"))
config = {"configurable": {"thread_id": thread_id}}   # 同一 thread_id 即续跑
```

### 7. MCP 与远程沙箱（接法 + 指路）

- **MCP**：核心 SDK **不内置 MCP**（这是最易被误解的一点，见手册 C3）。把 MCP server 经 `langchain-mcp-adapters` 转成 `BaseTool` 塞进 `tools=` 即可——`tools=` 本就接受任意 `BaseTool`。生产级 MCP 客户端/认证/管理在 dcode：[`mcp_tools.py`](deepagents/libs/code/deepagents_code/mcp_tools.py)、[`mcp_config.py`](deepagents/libs/code/deepagents_code/mcp_config.py)、[`mcp_auth.py`](deepagents/libs/code/deepagents_code/mcp_auth.py)。
- **远程沙箱**：`LocalShellBackend` 的 shell 无隔离。要真隔离，把 `backend=` 换成 `LangSmithSandbox` 或 partners（Daytona/Modal/Runloop/Vercel），它们继承抽象基类 `BaseSandbox`（[`sandbox.py:1586`](deepagents/libs/deepagents/deepagents/backends/sandbox.py#L1586)）。换 backend 不改装配代码——又是 harness 的「backend 插拔」。

## A4 明确边界（不做生产层）

从「精简参照」到「生产成品」，剩下这些是 dcode 已解决、本文只指路的部分（各有 file:line 可跳）：

| 能力 | dcode 源码 |
|---|---|
| TUI（Textual REPL） | `libs/code/deepagents_code/app.py` |
| 客户端/服务端双进程 + SSE | `client/remote_client.py`、`client/launch/server.py` |
| hooks | `hooks/manager.py`、`hooks/server_middleware.py` |
| 成本统计 / 模型重试 / rubric 评分 | `cost_tracking.py`、`code_model_retry*`、`reliable_rubric.py` |
| MCP OAuth / 管理 | `mcp_auth.py`、`mcp_config.py` |
| 上下文压缩 / blob 卸载 | `summarization.py`、`_blob_offload.py` |

---

# Part B · 开发实践过程（迭代 0→6）

> 每节固定四块：**目标 → 代码 → 验证 → 踩坑/为什么**。代码是内联片段，装好依赖即可跑。

## 迭代 0 · 心智模型 → 一条 `invoke` 打通模型与后端

**目标**：证明「模型 + 后端 + 系统提示」能装配成一个会回话的 agent，先不做 REPL。

```python
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_openai import ChatOpenAI

agent = create_deep_agent(
    model=ChatOpenAI(model="deepseek-chat", api_key=..., base_url="https://api.deepseek.com"),
    system_prompt="You are a coding agent.",
    backend=FilesystemBackend(root_dir="./workspace", virtual_mode=False),
)
result = agent.invoke({"messages": [{"role": "user", "content": "列出当前目录"}]})
print(result["messages"][-1].content)
```

**验证**：能回话，且需要时会调用 `ls` / `read_file` / `glob` / `grep`。

**踩坑**：① 模型传实例不传字符串（DeepSeek 无内置 profile）；② 默认 backend 是内存 `StateBackend`，必须显式传 `FilesystemBackend` 才落真实磁盘；③ 默认工具是装配出来的、`tools=` 是叠加。

## 迭代 1 · 有 shell 才叫「编码代理」

**目标**：让 agent 能 `execute` 命令、把文件写到磁盘。

```python
from deepagents.backends import LocalShellBackend
backend = LocalShellBackend(root_dir="./workspace", virtual_mode=False, inherit_env=True)
```

**验证**：让 agent「写 hello.py 并运行」，确认 `write_file` 落盘、`execute` 能跑 `python hello.py` 且结果回填。

**踩坑**：`execute` 只在 `SandboxBackendProtocol` 上注册；`virtual_mode=False` 无路径围栏、shell 更不受其约束。

## 迭代 2 · 交互 REPL + 流式

**目标**：把一次性 `invoke` 换成逐 token 输出的交互循环。

```python
async for chunk in agent.astream(
    {"messages": [{"role": "user", "content": user_input}]},
    stream_mode=["messages", "updates", "custom"],
    config={"configurable": {"thread_id": thread_id}},
):
    _namespace, mode, data = chunk        # 多 stream_mode 时是三元组
    if mode == "messages":
        render(data)                      # data == (message, metadata)
    elif mode == "updates":
        ...                               # 中断时出现 {"__interrupt__": [...]}
    elif mode == "custom":
        ...                               # 摘要/重试/评分事件
```

**验证**：逐 token 打印；工具调用时看到「⚡ execute(...)」与「⤷ execute: ...」。

**踩坑**：单模式才是二元组、多模式是三元组；`messages` 模式下 `message` 可能是 `AIMessageChunk`（流式 token）/ `AIMessage`（带 `tool_calls`）/ `ToolMessage`（工具结果）三种，都要处理。

## 迭代 3 · HITL 人工审批（难点）

**目标**：`execute`/`write_file`/`edit_file`/`delete` 执行前暂停等人 approve/reject。

```python
agent = create_deep_agent(
    ...,
    interrupt_on={"execute": True, "write_file": True, "edit_file": True, "delete": True},
    checkpointer=checkpointer,   # ★ 必须
)

# 流式里检测到 __interrupt__ 后：
state = await agent.aget_state(config)
for interrupt in state.interrupts:
    actions = interrupt.value["action_requests"]      # 待审批动作列表
# 用户逐个选择 approve / reject / edit，按顺序回填：
stream_input = Command(resume={"decisions": [{"type": "approve"}, ...]})
```

**验证（端到端）**：发「删除 xx.py」→ 见 `⚡ delete(...)` + `── approval required ──` → 选 reject 后 agent 收到拒绝并继续；选 approve 后文件真被删。

**踩坑**：① HITL 依赖 checkpointer（`interrupt()` 挂起进 checkpoint）；② `decisions` 顺序 = `action_requests` 顺序；③ 想「只对某些路径写操作拦截」用 `permissions=[FilesystemPermission(operations=["write"], paths=["/secrets/**"], mode="interrupt")]`（[`filesystem.py:382`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L382)）。

## 迭代 4 · 记忆 / 技能 / 子代理

**目标**：接上 CLAUDE.md 记忆、SKILL.md 技能、声明式子代理。

```python
create_deep_agent(
    ...,
    memory=["CLAUDE.md", "AGENTS.md"],
    skills=["skills"],
    subagents=[{"name": "researcher", "description": "...", "system_prompt": "..."}],
)
```

**验证**：放一个 `CLAUDE.md`（「本项目用 pytest，禁止提交 secrets」）问 agent 约定能复述；放一个 `skills/planning/SKILL.md` 模型在合适时用上；让模型 `task` 委派给 `researcher` 能拿到子代理结果。

**踩坑**：`memory` 是静态提示素材 vs `checkpointer` 是运行时状态；`memory`/`skills` 用相对路径（`virtual_mode=False` 下带前导 `/` 会被当宿主绝对路径）。

## 迭代 5 · 持久化续跑 + MCP / 沙箱指路

**目标**：跨进程续跑；给出 MCP、远程沙箱的接法。

```python
from langgraph.checkpoint.sqlite import AsyncSqliteSaver
checkpointer = AsyncSqliteSaver.from_conn_string(str(Path.home() / ".ccode" / "checkpoints.sqlite"))
config = {"configurable": {"thread_id": thread_id}}   # 同一 thread_id 即续跑
```

**验证**：跑一轮 → 退出 → 用同一 `thread_id` 重启 → 问「刚才做了什么」能接上。

**MCP**（接法）：`tools = await load_mcp_tools({"docs": {"command": "npx", "args": [...]}})` → 塞进 `tools=`。生产级见 dcode `mcp_*.py`。
**沙箱**（接法）：`backend=` 换成 `LangSmithSandbox` / partners，装配代码不动。

**踩坑**：`langgraph-checkpoint-sqlite` <2.x 需显式 `await saver.setup()` 建表，>=2.x 自动建。

---

# Part C · 源码锚点索引

| 你想深入… | 锚点 |
|---|---|
| 装配点签名与默认 | [`graph.py:296`](deepagents/libs/deepagents/deepagents/graph.py#L296)、[`graph.py:687`](deepagents/libs/deepagents/deepagents/graph.py#L687) |
| 模型解析（实例透传） | [`_models.py:35`](deepagents/libs/deepagents/deepagents/_models.py#L35) |
| 本地 shell / 文件后端 | [`local_shell.py:337`](deepagents/libs/deepagents/deepagents/backends/local_shell.py#L337)、[`filesystem.py:140`](deepagents/libs/deepagents/deepagents/backends/filesystem.py#L140) |
| 路径围栏 `_resolve_path` | [`filesystem.py:183`](deepagents/libs/deepagents/deepagents/backends/filesystem.py#L183) |
| 权限 `FilesystemPermission` | [`middleware/filesystem.py:382`](deepagents/libs/deepagents/deepagents/middleware/filesystem.py#L382) |
| 记忆注入 | [`middleware/memory.py:198`](deepagents/libs/deepagents/deepagents/middleware/memory.py#L198) |
| 技能元数据/校验 | [`middleware/skills.py:285`](deepagents/libs/deepagents/deepagents/middleware/skills.py#L285) |
| 子代理三种形态 | [`middleware/subagents.py:121`](deepagents/libs/deepagents/deepagents/middleware/subagents.py#L121) |
| HITL 载荷/恢复形状 | [`tests/integration_tests/test_hitl.py`](deepagents/libs/deepagents/tests/integration_tests/test_hitl.py) |
| dcode 生产装配 | [`libs/code/deepagents_code/agent.py:2535`](deepagents/libs/code/deepagents_code/agent.py#L2535)、[`agent.py:3756`](deepagents/libs/code/deepagents_code/agent.py#L3756) |
| dcode 逐工具审批 | [`libs/code/deepagents_code/agent.py:2289`](deepagents/libs/code/deepagents_code/agent.py#L2289) |
| dcode 流式/审批循环 | [`libs/code/deepagents_code/client/non_interactive.py:1915`](deepagents/libs/code/deepagents_code/client/non_interactive.py#L1915)、[`:2107`](deepagents/libs/code/deepagents_code/client/non_interactive.py#L2107) |
| dcode system prompt 素材 | [`libs/code/deepagents_code/system_prompt.md`](deepagents/libs/code/deepagents_code/system_prompt.md) |

---

# Part D · 踩坑清单

| # | 坑 | 一句话解 |
|---|---|---|
| 1 | DeepSeek 无内置 profile | 传 `BaseChatModel` 实例（`ChatOpenAI` 指向 `api.deepseek.com`），别传字符串 |
| 2 | Anthropic 专属缓存中间件对 DeepSeek no-op | 无害；prompt-caching 按 provider 门控，非 Anthropic 自动跳过 |
| 3 | `execute` 只有 `SandboxBackendProtocol` 才有 | 用 `LocalShellBackend`；`FilesystemBackend` 无 shell |
| 4 | `virtual_mode=False` 无路径围栏 | 本地真机是 Claude Code 行为；要围栏用 `True`，要真隔离用远程沙箱 |
| 5 | HITL 必须 checkpointer | `interrupt()` 挂起进 checkpoint |
| 6 | `decisions` 顺序 = `action_requests` 顺序 | 默认 batched 一次中断 N 条动作，回填 N 条 decision |
| 7 | `memory` vs `checkpointer` | 静态提示素材 vs 运行时状态 |
| 8 | `memory`/`skills` 用相对路径 | `virtual_mode=False` 下带前导 `/` 会被当宿主绝对路径 |
| 9 | `tools=` 是叠加不是替换 | 删内置工具用 `HarnessProfile.excluded_tools` |
| 10 | `model=None` 已弃用 | 显式传模型 |

---

# 附录 · 实测记录与诚实边界

**本机实测**（deepagents 0.7.44 本地克隆 + langchain 1.5.2 + langgraph 1.2.25 + langchain-openai 1.8.5，Python 3.12，`uv` 安装）：

1. `create_deep_agent(model=ChatOpenAI(deepseek-chat), backend=LocalShellBackend(...), interrupt_on={...}, checkpointer=MemorySaver(), subagents=[...])` **构造成功**，返回 `CompiledStateGraph`。
2. 用 `FakeListChatModel`（不支持 `bind_tools`）跑 `ainvoke` 时在 `bind_tools` 抛 `NotImplementedError` —— 这是**假模型的局限**、不是装配代码的问题。该 traceback 恰好**实证了默认中间件栈顺序**：`FilesystemMiddleware → SubAgentMiddleware → _ParentNotifierMiddleware → SummarizationMiddleware → PromptCachingMiddleware → UnsupportedContentMiddleware → ModelRefusalMiddleware`，与 [`graph.py:396`](deepagents/libs/deepagents/deepagents/graph.py#L396) 附近文档一致。
3. **未用真实 DeepSeek key 跑通端到端**（无 key）。真跑需 `DEEPSEEK_API_KEY`，预期链路：REPL → `astream` 三模式 → 工具调用触发 `__interrupt__` → `Command(resume=...)` → 完成。

**诚实边界**：本文是「方案 + 实践过程 + 源码参照」，不包含一个完整独立工程（按用户要求）；文中代码是**内联可运行片段**，拼装成本地 CLI 需自行组织成文件（组织方式即 A2 的三层结构）。所有 `file:line` 锚点经本机核对，但上游演进后会漂移。
