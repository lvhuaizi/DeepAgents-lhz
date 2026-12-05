# LangGraph Harness 架构（源码锚定版）

> **基线**：`langchain-ai/langgraph` 本地克隆 `langgraph/`，commit `1947e3b5`（`langgraph 1.2.25` / `langgraph-prebuilt 1.1.3` / `checkpoint 4.3.2`）；`langchain-ai/langchain` 本地克隆 `langchain/`，commit `92755211`（`langchain 1.1.0` / `langchain-core 1.9.1`）
> **性质**：源码锚定的「全景架构」导读（静态源码分析，未安装依赖、未实跑 agent）；结论以 1.2.25 源码为准
> **链接约定**：源码引用为**相对路径 + 行号锚点**，例如 [`state.py:135`](langgraph/libs/langgraph/langgraph/graph/state.py#L135)，点击可在 VSCode 定位到对应行；行范围用 `#L123-L145`；demo 引用指向 `langgraph/examples/` 内文件
> **demo 现状提示**：`langgraph/examples/` 已归档（[`README.md`](langgraph/examples/README.md)），示例主体已迁移至 docs.langchain.com；本地**仅有 `rag/`（9 个）与 `code_assistant/`（1 个）为完整内容**，其余多为指向 docs 的存根 notebook——本文不虚构「本地有可跑 demo」，存根一律注明其迁移目标
> **受众**：想从「Runtime / 执行引擎」角度理解 LangGraph 的架构师与工程人员
> **配套文档**：[《DeepAgents Harness 总体框架》](DeepAgents总体框架-v2.md) · [《DeepAgents 源码级深度解析与开发手册》](DeepAgents-深度解析与开发手册.md) · [《基于 DeepAgents 实现 Claude Code》](基于DeepAgents实现Claude-Code-实现方案与实践.md)

---

## 目录

- [一、定位与总体架构](#一定位与总体架构)
- [二、Graph Runtime](#二graph-runtime)
- [三、Agent Execution](#三agent-execution)
- [四、State Management](#四state-management)
- [五、Multi-Agent](#五multi-agent)
- [六、Context Engineering](#六context-engineering)
- [七、Human-in-the-loop](#七human-in-the-loop)
- [八、Reliability](#八reliability)
- [九、Streaming 与 Observability](#九streaming-与-observability)
- [十、Deployment](#十deployment)
- [十一、与 DeepAgents 能力对照](#十一与-deepagents-能力对照)
- [十二、构建自定义 Harness](#十二构建自定义-harness)
- [十三、15 个设计思想](#十三15-个设计思想)
- [十四、实现优先级](#十四实现优先级)
- [十五、官方文档清单](#十五官方文档清单)
- [十六、总结](#十六总结)

---

# 一、定位与总体架构

## 1.1 一句话定位

LangGraph 是一个**面向有状态、多步骤、长周期执行任务**的 Agent 编排框架。它不直接替你「调用大模型回答问题」，而是提供一套**图执行模型（graph execution model）**，把 Agent 的推理、工具调用、业务流程组织成一张可控制、可持久化、可恢复的状态图。

核心抽象全部落地在源码里，最顶层入口是 [`StateGraph`](langgraph/libs/langgraph/langgraph/graph/state.py#L135)（`class StateGraph(Generic[StateT, ContextT, InputT, OutputT])`）：

- **Node**：执行具体逻辑的最小单元（见 [2.2](#22-node节点设计)）。
- **Edge / Conditional Edge**：定义节点间的执行流转与动态路由（见 [2.3](#23-edge边与执行流转)）。
- **State**：节点间共享、传递、合并的数据（见 [2.4](#24-state共享状态管理)）。
- **Reducer**：定义并发写入同一字段时如何合并（见 [2.5](#25-reducer状态更新与合并策略)）。
- **Command / Send**：在节点内部同时更新状态并控制路由 / 动态分发任务。
- **Checkpointer / Store**：持久化执行状态 / 跨线程长期数据（见 [四](#四state-management)）。

> **一句话**：`StateGraph` 是你建模的图，[`CompiledStateGraph`](langgraph/libs/langgraph/langgraph/graph/state.py#L1408) 是编译后的可执行对象，而真正驱动执行的引擎是 [`Pregel`](langgraph/libs/langgraph/langgraph/pregel/main.py#L457)。

## 1.2 LangGraph / LangChain / DeepAgents 的关系

三者不是并列的三个「Agent 框架」，而是**分层**关系：

| 框架 | 核心定位 | 源码证据 |
| --- | --- | --- |
| LangChain | LLM 应用的高层抽象（Model / Tool / Message / `create_agent` / Middleware） | [`create_agent`](langchain/libs/langchain_v1/langchain/agents/factory.py#L895)、[`AgentMiddleware`](langchain/libs/langchain_v1/langchain/agents/middleware/types.py#L387) |
| LangGraph | Agent Runtime / 工作流引擎（StateGraph / Pregel / Checkpoint / Store） | [`StateGraph`](langgraph/libs/langgraph/langgraph/graph/state.py#L135)、[`Pregel`](langgraph/libs/langgraph/langgraph/pregel/main.py#L457) |
| DeepAgents | Agent Harness（Planning / Skills / Filesystem / Subagents 等开箱即用） | 见 [`deepagents/libs/deepagents/deepagents/graph.py`](deepagents/libs/deepagents/deepagents/graph.py) |

**关键纠偏**：在这套本地克隆里，LangChain 的 `create_agent` 已经**构建在 LangGraph 之上**——它最终返回一个 `CompiledStateGraph`，标准 tool-calling 循环由 LangGraph 驱动。因此「LangChain 是上层、LangGraph 是下层 Runtime、DeepAgents 是再上层的 Harness」这个分层成立，但要写准归属：

- `create_agent` / `AgentMiddleware` 在 **`langchain/libs/langchain_v1/langchain/`**（注意：`langchain/libs/langchain/langchain/` 是**已弃用的 `langchain_classic`**，不是新代码所在地）。
- 消息、工具、`BaseChatModel` 等基础原语在 **`langchain/libs/core/langchain_core/`**。
- `add_messages` 不是 LangChain 符号，而是 **LangGraph** 符号（[`graph/message.py:69`](langgraph/libs/langgraph/langgraph/graph/message.py#L69)）。

```
             业务应用
                |
                v
         DeepAgents / 自定义 Harness      (langchain-ai/deepagents)
                |
                v
             LangGraph Runtime           (StateGraph / Pregel / Checkpoint / Store)
                |
       +--------+--------+
       |                 |
       v                 v
   LangChain            Tool / MCP / DB / API
 (create_agent, middleware, messages, tools)
```

## 1.3 总体架构分层（Harness 视角）

从 Harness 视角，LangGraph 可拆成六层（逻辑归纳，非官方模块图）：

- **Application Layer** — 业务 Agent · RAG · 客服 · 企业工作流
- **Agent Orchestration Layer** — Workflow（`StateGraph`/`Node`/`Edge`）· Agent Loop（Model/Tool/Router）· Multi-Agent（Supervisor/Subgraph/`Send`）· Control Flow（`Command`/`interrupt`/`RetryPolicy`）
- **State & Context Layer** — State · Runtime Context（[`runtime.py:125`](langgraph/libs/langgraph/langgraph/runtime.py#L125)）· Checkpoint · Store
- **Execution Engine Layer** — Pregel（Superstep / 并发调度 / 重试）
- **Execution & Integration Layer** — LLM · Tools · MCP · Retriever · Database · External API
- **Production Infrastructure** — Agent Server（`libs/cli`/`libs/sdk-py`）· PostgreSQL · Redis · LangSmith

## 1.4 核心设计要点总表（源码锚定）

| 设计领域 | 核心组件 | 源码锚点 |
| --- | --- | --- |
| 图执行模型 | `StateGraph` / `CompiledStateGraph` | [`graph/state.py:135`](langgraph/libs/langgraph/langgraph/graph/state.py#L135) / [`#L1408`](langgraph/libs/langgraph/langgraph/graph/state.py#L1408) |
| 节点系统 | `_Node`（Protocol）/ `StateNodeSpec` | [`graph/_node.py:22`](langgraph/libs/langgraph/langgraph/graph/_node.py#L22) / [`#L91`](langgraph/libs/langgraph/langgraph/graph/_node.py#L91) |
| 流程控制 | `add_edge` / `add_conditional_edges` / `Command` | [`state.py:932`](langgraph/libs/langgraph/langgraph/graph/state.py#L932) / [`#L986`](langgraph/libs/langgraph/langgraph/graph/state.py#L986) / [`types.py:906`](langgraph/libs/langgraph/langgraph/types.py#L906) |
| 状态管理 | `State` / Reducer（channels） | [`graph/state.py`](langgraph/libs/langgraph/langgraph/graph/state.py) / [`channels/`](langgraph/libs/langgraph/langgraph/channels/) |
| 动态调度 | `Send` | [`types.py:811`](langgraph/libs/langgraph/langgraph/types.py#L811) |
| Agent Loop | `ToolNode` / `tools_condition` | [`prebuilt/tool_node.py:644`](langgraph/libs/prebuilt/langgraph/prebuilt/tool_node.py#L644) / [`#L1634`](langgraph/libs/prebuilt/langgraph/prebuilt/tool_node.py#L1634) |
| 短期记忆 | `BaseCheckpointSaver` / `InMemorySaver` / `SqliteSaver` / `PostgresSaver` | [`checkpoint/base/__init__.py:200`](langgraph/libs/checkpoint/langgraph/checkpoint/base/__init__.py#L200) |
| 长期记忆 | `BaseStore` / `InMemoryStore` | [`store/base/__init__.py:708`](langgraph/libs/checkpoint/langgraph/store/base/__init__.py#L708) |
| 人工干预 | `interrupt` / `Command(resume=...)` | [`types.py:976`](langgraph/libs/langgraph/langgraph/types.py#L976) / [`types.py:930`](langgraph/libs/langgraph/langgraph/types.py#L930) |
| 可靠性 | `RetryPolicy` / Pregel 重试 | [`types.py:497`](langgraph/libs/langgraph/langgraph/types.py#L497) / [`pregel/_retry.py:582`](langgraph/libs/langgraph/langgraph/pregel/_retry.py#L582) |
| 流式输出 | `StreamMode` / transformers | [`types.py:133`](langgraph/libs/langgraph/langgraph/types.py#L133) / [`stream/transformers.py`](langgraph/libs/langgraph/langgraph/stream/transformers.py) |
| 可观测性 | LangSmith Trace | 见 [9.3](#93-langsmithtrace-与调试) |

---

# 二、Graph Runtime

这是理解 LangGraph 的第一优先级：**它提供一套通用的、有状态的图执行引擎**，而不是某种固定 Agent 架构。

## 2.1 StateGraph：状态图

[`StateGraph`](langgraph/libs/langgraph/langgraph/graph/state.py#L135) 由以下部分构成：State Schema（`TypedDict`）、Node（函数/可运行对象）、Edge（普通边 + 条件边）、Reducer（channel 语义）、`START` / `END` 出入口。

一个简单的 RAG 流程，用真实代码表示：

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class AgentState(TypedDict):
    question: str
    query: str
    documents: list
    answer: str


def analyze(state: AgentState) -> dict:
    return {"query": state["question"]}


def retrieve(state: AgentState) -> dict:
    docs = retriever.invoke(state["query"])   # 业务侧 retriever
    return {"documents": docs}


def generate(state: AgentState) -> dict:
    answer = llm.invoke(f"根据资料回答：{state['documents']}")
    return {"answer": answer.content}


builder = StateGraph(AgentState)
builder.add_node("analyze", analyze)
builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)
builder.add_edge(START, "analyze")
builder.add_edge("analyze", "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)
graph = builder.compile()          # 返回 CompiledStateGraph
```

- `add_node` 的最终实现见 [`state.py:671`](langgraph/libs/langgraph/langgraph/graph/state.py#L671)；`add_edge` 见 [`state.py:932`](langgraph/libs/langgraph/langgraph/graph/state.py#L932)；`compile` 见 [`state.py:1181`](langgraph/libs/langgraph/langgraph/graph/state.py#L1181)。
- `START` / `END` 定义在 [`constants.py:30`](langgraph/libs/langgraph/langgraph/constants.py#L30) / [`#L28`](langgraph/libs/langgraph/langgraph/constants.py#L28)，从 `langgraph.graph` 导出。

**核心设计思想**：不是把业务塞进一个大 Agent，而是拆成多个职责单一的 Node。节点职责分类见下表；拆分的边界是「独立的业务职责、失败边界、观测需求」，而不是越细越好。

| Node 类型 | 主要任务 | 示例 |
| --- | --- | --- |
| LLM Node | 理解、推理、生成 | 意图分类、答案生成 |
| Tool Node | 调用外部工具 | 查询订单、搜索网页 |
| Data Node | 处理数据 | SQL、RAG、数据转换 |
| Human Node | 人工输入与审批 | 合同审核、付款确认 |

## 2.2 Node：节点设计

节点是 Graph 的基本执行单元，通常接收 `state` 并返回一个 **State 的部分更新 dict**。

一个容易误解的点：`_Node` 在源码里**只是类型 Protocol**（[`graph/_node.py:22`](langgraph/libs/langgraph/langgraph/graph/_node.py#L22)），真实承载节点配置的是 [`StateNodeSpec`](langgraph/libs/langgraph/langgraph/graph/_node.py#L91)（保存 runnable、`retry_policy`、`cache_policy`、`timeout` 等），而运行时真正执行节点的是 [`PregelNode`](langgraph/libs/langgraph/langgraph/pregel/_read.py#L97)。所以「Node = 一个 Python 函数」是 API 视角，「Node = `PregelNode` 调度一个 `StateNodeSpec`」是引擎视角。

**设计原则**：一个节点尽量只负责一个清晰业务步骤，不建议把「意图识别 + 检索 + 调订单 API + 生成回答 + 发邮件」写进一个大节点。原因：错误定位更清楚、不同操作可配不同超时/重试、外部 API 不与模型推理耦合、可在关键步骤插人工审批。

## 2.3 Edge：边与执行流转

三类连接方式：

| 类型 | API | 源码锚点 |
| --- | --- | --- |
| 普通边 | `add_edge()` | [`state.py:932`](langgraph/libs/langgraph/langgraph/graph/state.py#L932) |
| 条件边 | `add_conditional_edges()` | [`state.py:986`](langgraph/libs/langgraph/langgraph/graph/state.py#L986) |
| 动态跳转 | `Command(goto=...)` | [`types.py:906`](langgraph/libs/langgraph/langgraph/types.py#L906) |

普通边：

```python
builder.add_edge("analyze", "retrieve")
```

条件边（`path` 函数返回目标节点名，`path_map` 做白名单映射）：

```python
def route(state: AgentState) -> str:
    if state["intent"] == "order":
        return "order_agent"
    if state["intent"] == "refund":
        return "refund_agent"
    return "general_agent"


builder.add_conditional_edges(
    "router",
    route,
    {"order_agent": "order_agent", "refund_agent": "refund_agent", "general_agent": "general_agent"},
)
```

条件边的内部结构是 [`BranchSpec`](langgraph/libs/langgraph/langgraph/graph/_branch.py#L83)（一个 `NamedTuple`，含 `path`/`ends`/`then`），不是旧文档所说的 `_Branch`。

`Command` 在一个节点里同时更新状态并控制路由：

```python
from langgraph.types import Command


def router_node(state: AgentState) -> Command:
    if state["intent"] == "order":
        return Command(update={"route": "order"}, goto="order_agent")
    return Command(update={"route": "general"}, goto="general_agent")
```

**注意**：若节点同时挂了静态 Edge 又返回 `Command(goto=...)`，可能两条路径都被触发——[`Command`](langgraph/libs/langgraph/langgraph/types.py#L906) 与静态边不应无意图地混用。

## 2.4 State：共享状态管理

State 是 Graph 运行过程中共享的工作空间，本质是 `TypedDict` 定义的一组字段。设计原则：**State 保存节点间需要共享、持久化或追踪的数据，而不是所有临时变量**。

| State 分组 | 示例 | 作用 |
| --- | --- | --- |
| Input State | `user_query`、`user_id` | 原始输入 |
| Business State | `intent`、`order_id` | 业务数据 |
| Context State | `documents`、`history` | 上下文 |
| Execution State | `retry_count`、`status` | 执行控制 |
| Result State | `answer`、`report` | 最终输出 |

一个容易被忽略的原则：**State 里保存原始结构化数据，而不是提前拼好的 Prompt 字符串**。例如保存 `documents` 列表（每项含 `content`/`source`），让每个节点按自己的任务动态组织上下文——这正是官方 Thinking in LangGraph 强调的 State 设计原则。

## 2.5 Reducer：状态更新与合并策略

Reducer 决定多个节点并发更新同一字段时如何合并。它由 channel 实现：`StateGraph` 里每个 State 字段映射到一个 channel，channel 的 `update()` 就是「合并语义」。

核心 channel 都在 [`channels/`](langgraph/libs/langgraph/langgraph/channels/)：

| Channel（Reducer） | 语义 | 源码锚点 |
| --- | --- | --- |
| `LastValue` | 覆盖（默认） | [`channels/last_value.py:18`](langgraph/libs/langgraph/langgraph/channels/last_value.py#L18) |
| `BinaryOperatorAggregate` | 二元归并（如 `operator.add` 列表追加/数值相加） | [`channels/binop.py:65`](langgraph/libs/langgraph/langgraph/channels/binop.py#L65) |
| `AnyValue` | 任一并发写入即触发下游 | [`channels/any_value.py:13`](langgraph/libs/langgraph/langgraph/channels/any_value.py#L13) |
| `Topic` | 累积多个写入（Fan-out/Fan-in 汇总） | [`channels/topic.py:21`](langgraph/libs/langgraph/langgraph/channels/topic.py#L21) |
| `EphemeralValue` | 每轮清空、不持久化 | [`channels/ephemeral_value.py:13`](langgraph/libs/langgraph/langgraph/channels/ephemeral_value.py#L13) |
| `NamedBarrierValue` | 等待多个命名写入到齐 | [`channels/named_barrier_value.py:11`](langgraph/libs/langgraph/langgraph/channels/named_barrier_value.py#L11) |

字段 → channel 的解析逻辑在 [`graph/state.py:1858`](langgraph/libs/langgraph/langgraph/graph/state.py#L1858) 的 `_get_channel`：先查 managed value → 再查显式 channel → 再查 `Annotated[T, reducer]`（binop）→ **最终回退到 `LastValue`**（[`#L1879`](langgraph/libs/langgraph/langgraph/graph/state.py#L1879)）。

典型写法（追加型）：

```python
from typing import Annotated
import operator


class AgentState(TypedDict):
    messages: Annotated[list, operator.add]   # 追加，而非覆盖
```

**为什么重要**：因为 LangGraph 支持并行执行，多个节点可能同时向同一字段写结果（Fan-out / Fan-in）。Reducer 必须匹配并行更新语义——不能对所有字段一律列表追加，否则会产生重复数据或顺序不确定。

## 2.6 Superstep：图执行周期

LangGraph 采用 **Pregel 风格**执行模型，一轮「节点调度 + 状态合并」称为一个 Superstep。

```
Superstep 1:  Node A  → 更新 State
Superstep 2:  Node B + Node C（并行）→ 更新 State（Reducer 合并）
Superstep 3:  Node D  → 更新 State
Superstep 4:  END
```

要点：同一 Superstep 内被调度的节点可并行执行；下一轮节点读取上一轮完成后的状态；并行写入经 Reducer 合并；图运行到无节点可调度或达到 `recursion_limit` 为止。

引擎实现锚点：Superstep 的「写回 → 计算下一批任务」在 [`pregel/_algo.py`](langgraph/libs/langgraph/langgraph/pregel/_algo.py) —— [`apply_writes:233`](langgraph/libs/langgraph/langgraph/pregel/_algo.py#L233)、[`prepare_next_tasks:391`](langgraph/libs/langgraph/langgraph/pregel/_algo.py#L391)、[`local_read:189`](langgraph/libs/langgraph/langgraph/pregel/_algo.py#L189)；循环主体是 [`PregelLoop`](langgraph/libs/langgraph/langgraph/pregel/_loop.py#L173)（`tick` 在 [`#L671`](langgraph/libs/langgraph/langgraph/pregel/_loop.py#L671)）。

**架构启发**：不要把 LangGraph 当普通顺序工作流——它是一套带状态合并、动态路由和并发调度的图执行引擎。

# 三、Agent Execution

## 3.1 Agent Loop：模型与工具调用循环

最经典的执行循环是 ReAct：模型决定「调用哪个工具」，工具结果回写消息，再交给模型，直到模型不再产生 `tool_calls`。

手动实现（真实导入）：

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


def call_model(state: AgentState) -> dict:
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def route_after_model(state: AgentState):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END


builder = StateGraph(AgentState)
builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route_after_model, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")
graph = builder.compile()
```

- `add_messages` 从 `langgraph.graph` 导出，定义在 [`graph/message.py:69`](langgraph/libs/langgraph/langgraph/graph/message.py#L69)——它不只是追加，还按消息 ID 合并、支持更新既有消息。
- 消息类型来自 `langchain_core`：[`HumanMessage`](langchain/libs/core/langchain_core/messages/human.py#L9)、[`AIMessage`](langchain/libs/core/langchain_core/messages/ai.py#L160)、[`ToolMessage`](langchain/libs/core/langchain_core/messages/tool.py#L26)、[`SystemMessage`](langchain/libs/core/langchain_core/messages/system.py#L9)。

**关于 `create_react_agent` / `create_agent`**（本克隆 1.2.25 现状）：

- `langgraph.prebuilt.create_react_agent` 已**弃用**，定义在 [`prebuilt/chat_agent_executor.py:279`](langgraph/libs/prebuilt/langgraph/prebuilt/chat_agent_executor.py#L279)，docstring 明确指向 `langchain.agents.create_agent`。
- 新标准入口是 LangChain 的 [`create_agent`](langchain/libs/langchain_v1/langchain/agents/factory.py#L895)（返回 `CompiledStateGraph`），配合 [`AgentMiddleware`](langchain/libs/langchain_v1/langchain/agents/middleware/types.py#L387) 改循环行为。

所以本节的「手动 ReAct 循环」是理解原理的方式；工程上应优先用 `create_agent`。

## 3.2 ToolNode：统一工具执行节点

[`ToolNode`](langgraph/libs/prebuilt/langgraph/prebuilt/tool_node.py#L644) 是 LangGraph 预置的工具执行组件，职责：

1. 根据模型生成的 `tool_calls` 找到对应工具；
2. 执行工具；
3. 把结果转成 `ToolMessage` 回写 State。

关键机制锚点：

| 机制 | 源码锚点 |
| --- | --- |
| `ToolNode` 类 / `__init__` | [`tool_node.py:644`](langgraph/libs/prebuilt/langgraph/prebuilt/tool_node.py#L644) / [`#L765`](langgraph/libs/prebuilt/langgraph/prebuilt/tool_node.py#L765) |
| `tools_condition`（模型是否要调工具） | [`tool_node.py:1634`](langgraph/libs/prebuilt/langgraph/prebuilt/tool_node.py#L1634) |
| `InjectedState` / `InjectedStore`（注入 State/Store 到工具参数） | [`tool_node.py:1805`](langgraph/libs/prebuilt/langgraph/prebuilt/tool_node.py#L1805) / [`#L1881`](langgraph/libs/prebuilt/langgraph/prebuilt/tool_node.py#L1881) |
| `ToolRuntime` | [`tool_node.py:1715`](langgraph/libs/prebuilt/langgraph/prebuilt/tool_node.py#L1715) |
| 工具级 HITL / interrupt 处理 | [`tool_node.py:983-L1260`](langgraph/libs/prebuilt/langgraph/prebuilt/tool_node.py#L983) |

注意：`ToolNode` 是「工具执行组件」，不是「工具治理平台」——工具注册、权限、版本、限流、审计仍需应用层设计（见 [12](#十二构建自定义-harness)）。

## 3.3 Tool Calling 与业务工作流分离

值得学习的核心设计：**不要把所有业务逻辑都交给模型自主决定**。以订单退款为例，流程拆成：

```
用户申请退款 → 意图识别(LLM) → 查询订单(Tool) → 检查退款条件(确定性代码)
  → 是否符合？ ──符合──> 人工审批(interrupt) → 执行退款(独立节点)
              └─不符合──> 解释原因(确定性代码)
```

**核心原则**：让 LLM 负责理解与决策，让**确定性代码**负责关键业务约束与执行。这比完全依赖模型自主决定整个流程更容易控制、更可审计。

---

# 四、State Management

先区分四个概念（它们不是同一个东西）：**State / Runtime Context / Checkpoint / Store**。

## 4.1 State：当前 Graph 的共享状态

State 保存当前执行过程需要传递的数据（详见 [2.4](#24-state共享状态管理)）。它的生命周期由 Graph 执行及持久化配置决定，**不天然等于长期记忆**。

## 4.2 Runtime Context：运行时依赖注入

[`Runtime`](langgraph/libs/langgraph/langgraph/runtime.py#L125) 用于向 Graph/Node 提供**运行时信息与依赖**（用户身份、Tenant、模型配置、DB 连接、外部客户端、权限）。`context` 字段在 [`runtime.py:198`](langgraph/libs/langgraph/langgraph/runtime.py#L198)；运行时取用靠 [`get_runtime`](langgraph/libs/langgraph/langgraph/runtime.py#L296)。

```python
from dataclasses import dataclass
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime


@dataclass
class Context:
    user_id: str
    tenant_id: str
    model_name: str


def call_model(state: AgentState, runtime: Runtime[Context]) -> dict:
    user_id = runtime.context.user_id
    tenant_id = runtime.context.tenant_id
    return {"result": f"处理用户 {user_id} 的请求"}


builder = StateGraph(AgentState, context_schema=Context)   # context_schema 见 state.py:223
graph = builder.compile()

graph.invoke(
    {"messages": []},
    context=Context(user_id="user_001", tenant_id="tenant_001", model_name="qwen"),
)
```

- `context_schema` 参数见 [`graph/state.py:223`](langgraph/libs/langgraph/langgraph/graph/state.py#L223)；`invoke` 传入的 `context` 在 [`pregel/main.py`](langgraph/libs/langgraph/langgraph/pregel/main.py) 被 `_coerce_context` 校验/转换（[`#L2988`](langgraph/libs/langgraph/langgraph/pregel/main.py#L2988)）。

**为什么要有 Runtime Context**：连接对象/DB 客户端不适合放进持久化 State；权限信息需要可信来源；配置与业务状态应分离。一句话：**State 存任务数据，Runtime Context 提供运行时依赖与可信配置**。

## 4.3 Checkpoint：短期执行状态持久化

Checkpoint 保存 Graph 执行过程中的状态快照。核心类型在 [`checkpoint/base/__init__.py`](langgraph/libs/checkpoint/langgraph/checkpoint/base/__init__.py)：

| 符号 | 说明 | 源码锚点 |
| --- | --- | --- |
| `Checkpoint` | 快照数据（`v`/`id`/`ts`/`channel_values`/`channel_versions`/`versions_seen`/`updated_channels`） | [`base/__init__.py:94`](langgraph/libs/checkpoint/langgraph/checkpoint/base/__init__.py#L94) |
| `CheckpointTuple` | 快照 + config + metadata + parent_config + pending_writes | [`base/__init__.py:141`](langgraph/libs/checkpoint/langgraph/checkpoint/base/__init__.py#L141) |
| `BaseCheckpointSaver` | 抽象基类（`get`/`put`/`put_writes`/`list`/`delete_thread`…） | [`base/__init__.py:200`](langgraph/libs/checkpoint/langgraph/checkpoint/base/__init__.py#L200) |

**Thread ID** 是关联同一执行线程的关键标识（`config = {"configurable": {"thread_id": ...}}`）；`BaseCheckpointSaver` 的 docstring 明确解释了「同一 thread 多轮对话 vs 单次运行」的语义（[`base/__init__.py:206-223`](langgraph/libs/checkpoint/langgraph/checkpoint/base/__init__.py#L206)）。

常用 Checkpointer 与真实归属（**注意：都不在核心 `langgraph` 包，而在独立的 `checkpoint` 库**）：

| 类型 | 源码锚点 |
| --- | --- |
| `InMemorySaver`（`MemorySaver` 是其别名） | [`checkpoint/memory/__init__.py:34`](langgraph/libs/checkpoint/langgraph/checkpoint/memory/__init__.py#L34)（别名 [`#L634`](langgraph/libs/checkpoint/langgraph/checkpoint/memory/__init__.py#L634)） |
| `SqliteSaver` | [`checkpoint-sqlite/.../sqlite/__init__.py:49`](langgraph/libs/checkpoint-sqlite/langgraph/checkpoint/sqlite/__init__.py#L49) |
| `PostgresSaver` | [`checkpoint-postgres/.../postgres/__init__.py:45`](langgraph/libs/checkpoint-postgres/langgraph/checkpoint/postgres/__init__.py#L45) |

**Durability 模式**（决定何时落盘）：[`Durability = Literal["sync", "async", "exit"]`](langgraph/libs/langgraph/langgraph/types.py#L100)，默认 `"async"`（[`pregel/main.py:2716`](langgraph/libs/langgraph/langgraph/pregel/main.py#L2716)）。选择时权衡持久化可靠性与执行延迟。

## 4.4 Store：长期记忆

Checkpoint 与 Store 必须分清：

| 对比 | Checkpoint | Store |
| --- | --- | --- |
| 核心用途 | 保存执行状态 | 保存长期数据 |
| 作用范围 | 单个 Thread | 跨 Thread |
| 保存内容 | State 快照 | 用户偏好、事实、知识 |
| 生命周期 | 随执行线程 | 可长期存在 |

Store 核心类型在 [`store/base/__init__.py`](langgraph/libs/checkpoint/langgraph/store/base/__init__.py)：

| 符号 | 说明 | 源码锚点 |
| --- | --- | --- |
| `Item` | 一条记录（`value`/`key`/`namespace`/`created_at`/`updated_at`） | [`base/__init__.py:51`](langgraph/libs/checkpoint/langgraph/store/base/__init__.py#L51) |
| `BaseStore` | 抽象基类（`get`/`search`/`put`/`delete`/`list_namespaces`） | [`base/__init__.py:708`](langgraph/libs/checkpoint/langgraph/store/base/__init__.py#L708) |
| `InMemoryStore` | 内存实现（`__init__` 可传 `index` 做语义检索） | [`store/memory/__init__.py:136`](langgraph/libs/checkpoint/langgraph/store/memory/__init__.py#L136) |

方法签名（`get` [`#L756`](langgraph/libs/checkpoint/langgraph/store/base/__init__.py#L756) / `search` [`#L784`](langgraph/libs/checkpoint/langgraph/store/base/__init__.py#L784) / `put` [`#L866`](langgraph/libs/checkpoint/langgraph/store/base/__init__.py#L866)）：

```python
store.put(("users", "user_001"), "preferences", {"language": "zh-CN", "answer_style": "concise"})
```

Store 提供 `namespace` + `key` + `value` 的 KV 抽象；结合向量检索（`InMemoryStore(index=...)`）可实现语义记忆搜索。

## 4.5 Memory：短期与长期记忆

LangGraph 的 Memory **不是独立黑盒**，而是建立在 State + Checkpointer + Store 之上：

- **当前对话 Memory**（Messages / 当前任务 / 中间结果）→ State + Checkpointer。
- **长期 Memory**（用户偏好 / 历史事实 / 可复用经验）→ Store。

长期记忆还需要：提取、去重、更新、检索、遗忘、用户隔离、准确性评估——这些是**基于 LangGraph 的应用层设计**，不是配置一个 Store 就自动完成。

---

# 五、Multi-Agent

LangGraph 不强制只使用 Supervisor，官方归纳的模式包括：Router、Subagents、Supervisor、Handoffs、Skills、Custom Multi-Agent。

> **demo 提示**：本地 `examples/multi_agent/` 只有存根 notebook（`multi-agent-collaboration.ipynb`、`hierarchical_agent_teams.ipynb`），内容已迁移到 docs.langchain.com 的 `docs/docs/tutorials/multi_agent/`。因此本节以**源码锚点为主**，demo 只作迁移目标提示。

## 5.1 Router：路由模式

Router 根据任务把请求分给不同业务 Agent。底层就是 [条件边 `add_conditional_edges`](langgraph/libs/langgraph/langgraph/graph/state.py#L986)（内部结构 [`BranchSpec`](langgraph/libs/langgraph/langgraph/graph/_branch.py#L83)）。

两种实现：
- **规则路由**：`if intent == "order": return "order_agent"` —— 确定性强、快、易测，但复杂意图难覆盖。
- **LLM Router**：让模型输出结构化路由结果（如 `{"target": "order_agent", "reason": "..."}`）——适合复杂语义，但需注意分类准确率、路由错误与额外模型成本。

推荐**规则 + LLM 结合**：明确意图走规则，模糊意图交给 LLM。

## 5.2 Supervisor：监督者模式

Supervisor 由中心 Agent 统一管理任务（拆解 → 选择专业 Agent → 委派 → 检查结果 → 决定是否继续 → 汇总）。**它不是 LangGraph 的固定节点类型，而是用 Graph + Agent + Tool 组合出来的模式**。

实现方式：把各专业 Agent 封装成 Tool，Supervisor 通过工具调用决定执行哪个：

```python
from langchain_core.tools import tool


@tool
def research_agent(query: str) -> str:
    """负责信息搜索和调研。"""
    return research_graph.invoke({"query": query})
```

也可用 `Command`（[`types.py:906`](langgraph/libs/langgraph/langgraph/types.py#L906)）/ `Send`（[`types.py:811`](langgraph/libs/langgraph/langgraph/types.py#L811)）做中心调度。

关键工程问题（原文列出，此处保留）：任务拆解、Agent 选择、Agent 通信（结构化输入输出）、循环控制（最大调度次数）、失败处理（Retry/Fallback）、完成判定、避免重复委派（任务 ID + 执行记录）、避免死循环（最大迭代 + 预算 + 终止条件）。

## 5.3 Subgraph：子图

Subgraph 把一段完整业务流程封装成可复用 Graph，再作为父 Graph 的一个 Node 使用——[`compile`](langgraph/libs/langgraph/langgraph/graph/state.py#L1181) 返回的 `CompiledStateGraph` 本身就能被 `add_node` 接纳。

价值：业务模块化、独立开发/测试、团队协作、复用、独立模型配置、独立状态边界。

State 共享两种方式：
- **共享 State Schema**：父子 Graph 用兼容字段，适合简单拆分 / 大量数据共享。
- **独立 Schema + 输入输出映射**：父图传必要数据、子图返回结果，适合强模块边界 / 独立团队。

持久化上，子图可**继承父图 Checkpointer**，也可按编译配置拥有独立持久化空间；不能想当然认为所有子图天然拥有独立持久化空间。本地 demo 为存根 [`examples/subgraph.ipynb`](langgraph/examples/subgraph.ipynb)（→ `docs/docs/how-tos/subgraph.md`）。

## 5.4 Send：动态并行任务分发

[`Send`](langgraph/libs/langgraph/langgraph/types.py#L811) 在运行期动态创建任务、向目标节点传递独立输入，是实现 Map-Reduce / Fan-out 的核心：

```python
from langgraph.types import Send


def dispatch(state):
    return [Send("research_worker", {"company": c}) for c in state["companies"]]
```

- 引擎侧分发在 [`pregel/_algo.py:938`](langgraph/libs/langgraph/langgraph/pregel/_algo.py#L938)（`prepare_push_task_send`）。
- `Send` 不等于 `ThreadPoolExecutor`：它参与 Graph State 更新、纳入 Checkpoint 持久化、集成执行链路，并发度由 LangGraph Runtime 管理。

## 5.5 Map-Reduce：并行执行与结果聚合

Map：拆任务 → `Send` 分发；Reduce：用 Reducer（[`Topic`](langgraph/libs/langgraph/langgraph/channels/topic.py#L21) 等）汇总结果。

需考虑：并发数量限制、任务超时、失败重试、结果去重、部分成功处理、汇总一致性、总体 Token 预算。

**架构启发**：不要为实现并行而无条件创建大量 Subagent——按任务规模、模型/外部 API 限流、结果聚合成本确定并发度。

## 5.6 Handoffs：控制权交接

与 Supervisor 不同，Handoffs 让当前 Agent 把**控制权**交给另一个 Agent（如客服 → 退款 → 转回客服）。底层是 [`Command(goto=...)`](langgraph/libs/langgraph/langgraph/types.py#L906) 驱动的控制权转移。

与 Router 的区别：Router 负责「选目标」，Handoff 强调「执行控制权从一个 Agent 转移到另一个」。

# 六、Context Engineering

LangGraph 提供构建上下文管理机制的基础能力，但**不会替你自动完成全部 Context Engineering**。

## 6.1 Context 的组成

```
Context = SystemPrompt + Messages + Memory + Retrieval + Tools + Runtime
```

| 组成部分 | 作用 |
| --- | --- |
| System Prompt | 定义 Agent 角色、约束、规则 |
| Messages | 当前会话历史 |
| Memory | 长期用户信息（Store） |
| Retrieval | 外部知识检索 |
| Tools | 当前可用的工具 |
| Runtime Context | 运行时依赖与身份 |

## 6.2 Messages：对话上下文

用 `add_messages` 管理消息字段（[`graph/message.py:69`](langgraph/libs/langgraph/langgraph/graph/message.py#L69)）：

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import add_messages


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
```

`add_messages` 不只是追加，还**按消息 ID 合并、支持更新既有消息**。长对话还需考虑：历史裁剪、去重、`ToolMessage` 管理、多模态、Token 预算。

## 6.3 Context Window 管理

超过模型窗口时，常见方案：

| 方法 | 主要作用 |
| --- | --- |
| Message Trimming | 裁剪旧消息 |
| Summarization | 摘要历史对话 |
| Message Deletion | 删除不再需要的消息 |
| Retrieval | 需要时重新检索历史信息 |
| Context Offloading | 将中间内容外置 |
| Tool Result Filtering | 过滤过长的工具结果 |

**一个非常重要的原则**：不要把所有数据都塞进 Messages——原始 PDF 放文件存储、检索文档只保留引用与必要片段、大工具结果外置、长期偏好放 Store、当前任务状态放 State。模型上下文只保留当前推理真正需要的信息。

## 6.4 Dynamic Context：动态上下文注入

不同任务用不同上下文，可经 Runtime Context、Node 内 Prompt 组装、动态 Tool Filtering、Retrieval、Subgraph、Store 实现。

## 6.5 Skills：技能系统如何在 LangGraph 中实现？

与 DeepAgents 的重要区别：**LangGraph 不内置 DeepAgents 那样的 Skills 管理体系**，只提供构建 Skill 系统的基础能力。可自行实现 `skills/<name>/SKILL.md + references/ + scripts/`，再建立 `Skill Registry → Discovery → Matcher → Loader → Context Builder → Agent` 的装配链（详见 [12](#十二构建自定义-harness)）。可进一步加：版本管理、权限、执行记录、质量评估、动态卸载、与 MCP 工具 / Subgraph 关联。

---

# 七、Human-in-the-loop

LangGraph 的 HITL 是 **Runtime 层面的执行控制能力**，不只是审批工具。

## 7.1 interrupt：中断执行

[`interrupt`](langgraph/libs/langgraph/langgraph/types.py#L976) 暂停 Graph 执行（`Interrupt` 类在 [`types.py:663`](langgraph/libs/langgraph/langgraph/types.py#L663)）：

```python
from langgraph.types import interrupt


def approval_node(state: AgentState) -> dict:
    decision = interrupt(
        {"message": "是否批准退款？", "order_id": state["order_id"], "amount": state["refund_amount"]}
    )
    return {"approved": decision["approved"]}
```

执行到 `interrupt()` 时：暂停 → 经 Checkpointer 保存状态 → 返回中断信息 → 等待人工结果。

**注意**：`interrupt()` 恢复时会**从包含该 interrupt 的节点重新执行**，所以 interrupt 之前不应放置不可重复的副作用操作。

## 7.2 Resume：恢复执行

用 [`Command(resume=...)`](langgraph/libs/langgraph/langgraph/types.py#L930)（`resume` 字段定义见 [`types.py:930`](langgraph/libs/langgraph/langgraph/types.py#L930)）：

```python
from langgraph.types import Command

result = graph.invoke(
    Command(resume={"approved": True}),
    config={"configurable": {"thread_id": "refund_001"}},
)
```

必须使用与原执行对应的 `thread_id` 与可用持久化状态。

## 7.3 Approve / Reject / Edit

企业审批不只一个布尔值，建议结构化：

```python
{"decision": "approve", "operator": "user_001", "comment": "审核通过", "edited_data": None}
```

| 决策 | 行为 |
| --- | --- |
| Approve | 批准并继续 |
| Reject | 拒绝并结束或进入补偿流程 |
| Edit | 修改内容后继续 |
| Request Info | 要求补充信息 |
| Escalate | 升级给更高权限人员 |

## 7.4 Tool-level HITL

敏感工具可把审批与工具调用绑定：Agent 生成 Tool Call → 检查是否需要审批 → `interrupt` → 人工确认 → 拒绝/批准 → 执行。`ToolNode` 内置 interrupt/resume 处理逻辑（[`tool_node.py:983-L1260`](langgraph/libs/prebuilt/langgraph/prebuilt/tool_node.py#L983)）。

**注意**：审批通过 ≠ 操作必然安全。执行时仍应重新校验用户权限、业务状态、金额与幂等键，不能只依赖之前模型生成的 Tool Call。

## 7.5 Checkpoint + Interrupt + Resume

三者共同构成长周期 Agent 的基础：执行节点 → 触发 interrupt → 保存 Checkpoint → 暂停等待 → 人工审批 → `Command(resume=...)` → 从中断位置恢复 → 继续执行。

适合：合同审核、订单退款、资金操作、生产配置变更、自动化运维、对外信息发送。本地 demo 为存根 [`examples/human_in_the_loop/wait-user-input.ipynb`](langgraph/examples/human_in_the_loop/wait-user-input.ipynb)（→ `docs/docs/how-tos/human_in_the_loop/`）。

---

# 八、Reliability

从 Demo 走向企业级的关键。LangGraph 提供图执行与持久化基础设施，但**业务级可靠性仍需开发者主动设计**。

## 8.1 Retry：节点重试

[`RetryPolicy`](langgraph/libs/langgraph/langgraph/types.py#L497) 真实字段（`NamedTuple`）：

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `initial_interval` | `0.5` | 首次重试间隔（秒） |
| `backoff_factor` | `2.0` | 指数退避倍数 |
| `max_interval` | `128.0` | 间隔上限 |
| `max_attempts` | `3` | 最大尝试次数 |
| `jitter` | `True` | 是否加抖动 |
| `retry_on` | — | 命中即重试的异常类型 |

```python
from langgraph.types import RetryPolicy

builder.add_node(
    "retrieve",
    retrieve_node,
    retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.5, backoff_factor=2.0, jitter=True),
)
```

引擎侧重试由 [`pregel/_retry.py:582`](langgraph/libs/langgraph/langgraph/pregel/_retry.py#L582) 的 `run_with_retry` 与 [`_should_retry_on`](langgraph/libs/langgraph/langgraph/pregel/_retry.py#L848) 实现。

重试策略设计（原文保留）：

| 错误类型 | 是否重试 | 建议处理 |
| --- | --- | --- |
| 网络瞬时错误 | 是 | 指数退避 |
| HTTP 429 | 通常是 | 遵守 `Retry-After` |
| HTTP 500 | 视情况 | 有限重试 |
| 参数错误 | 否 | 修复参数 |
| 权限错误 | 否 | 检查权限 |
| 业务校验失败 | 通常否 | 进入业务异常分支 |
| 模型输出格式错误 | 可有限重试 | 重新生成或结构化解析 |

## 8.2 Timeout：超时控制

不同任务应有不同超时策略：LLM Call / Tool Call / Subgraph / External API / Entire Workflow（工作流 Deadline）分层。节点级 Timeout 不等于完整分布式任务截止时间；企业级应同时考虑单次调用超时、整个任务期限、异步任务最大运行时间、审批等待期限、资源占用限制。

## 8.3 Error Handling：异常分类

| 异常类型 | 处理方式 |
| --- | --- |
| 系统瞬时异常 | Retry |
| 模型可修复异常 | 将错误写入 State，让 Agent 修正 |
| 业务规则异常 | 进入业务处理分支 |
| 需要用户处理 | interrupt |
| 未知异常 | 记录日志并向上抛出 |

注意区分哪些异常交给 Retry Policy 自动处理、哪些由节点内部捕获——不要混在一起。

## 8.4 Checkpoint：故障恢复

Checkpoint 的价值不只是保存聊天记录，还用于恢复执行。但有一个重要工程问题：**Checkpoint 不等于外部副作用自动回滚**。若「调退款 API 已成功 → 服务在写后续状态前崩溃 → 恢复后再次执行退款 API」就会重复退款。因此必须在业务 Tool 层实现：幂等键、操作流水号、业务状态查询、去重、补偿逻辑。

## 8.5 Saga：补偿事务

跨多个外部系统的长流程可引入 Saga 思想：正向流程（创建订单 → 扣库存 → 扣余额 → 建物流）失败时，按逆序补偿（退余额 → 恢复库存 → 取消订单）。LangGraph 可用状态 + 条件路由组织正向/补偿流程，但 Saga 的事务语义、补偿规则、一致性保障由应用层实现。

## 8.6 Recursion Limit：循环次数控制

Agent 可能出现 LLM ↔ Tool 无限循环。可设置：

```python
graph.invoke(input, config={"recursion_limit": 30})
```

但**不要只依赖 `recursion_limit`**——它是图执行层限制，不等于所有业务操作都设了资源预算。还应配合：State 中的 `retry_count`、最大工具调用次数、最大任务预算、最大执行时长、任务完成条件。

## 8.7 Fault Tolerance：可靠性架构

建议形成完整体系：Node 执行 → 异常分类 → 瞬时异常(Retry/Backoff) / 模型异常(反馈并修正) / 业务异常(Fallback/补偿) / 人工异常(interrupt/Resume)，底层由 Checkpoint + Trace + 任务状态恢复兜底。

---

# 九、Streaming 与 Observability

## 9.1 Streaming：流式事件

[`StreamMode`](langgraph/libs/langgraph/langgraph/types.py#L133) 的**合法值**（`Literal`，原文漏列若干）：

```python
StreamMode = Literal["values", "updates", "checkpoints", "tasks", "debug", "messages", "custom", "tools"]
```

| Mode | 主要作用 | 转换器源码锚点 |
| --- | --- | --- |
| `values` | 输出完整 State | [`stream/transformers.py:28`](langgraph/libs/langgraph/langgraph/stream/transformers.py#L28) |
| `updates` | 输出各节点 State 更新 | [`stream/transformers.py:120`](langgraph/libs/langgraph/langgraph/stream/transformers.py#L120) |
| `messages` | 模型消息及 Token 流 | [`stream/transformers.py:155`](langgraph/libs/langgraph/langgraph/stream/transformers.py#L155) |
| `custom` | 自定义事件 | [`stream/transformers.py:85`](langgraph/libs/langgraph/langgraph/stream/transformers.py#L85) |
| `checkpoints` / `tasks` / `debug` / `tools` | 快照 / 任务 / 调试 / 工具事件 | [`stream/transformers.py:927/1002/966`](langgraph/libs/langgraph/langgraph/stream/transformers.py#L927) |

```python
for chunk in graph.stream({"messages": [("user", "帮我查询订单")]}, stream_mode="updates"):
    print(chunk)
```

模式分派在 [`pregel/main.py:405`](langgraph/libs/langgraph/langgraph/pregel/main.py#L405)（`_collect_stream_modes`），`stream` 方法本体在 [`pregel/main.py:2768`](langgraph/libs/langgraph/langgraph/pregel/main.py#L2768)。

## 9.2 Streaming 与前端交互

不同事件应转成前端可理解的业务事件（`node_started`/`node_completed`/`tool_completed`/`approval_required`/`task_failed`…）。**不要把内部 State 和模型推理内容直接展示给用户**。

## 9.3 LangSmith：Trace 与调试

LangSmith 是 LangChain 生态的可观测平台（不在本仓库内）。可追踪 Graph/Node/LLM/Tool/Subgraph 执行、Token 用量、耗时、错误。用于定位：路由错误、重复工具调用、最慢节点、最高成本调用、失败 Subgraph 等。

## 9.4 Evaluation：Agent 评估

不能只评估最终回答，还要评估执行过程，建议五层：

| 评估层 | 指标 | 内容 |
| --- | --- | --- |
| 模型层 | Accuracy、Structured Output Validity | 推理与结构化输出 |
| 路由层 | Routing Accuracy | 是否选对业务 Agent |
| 工具层 | Tool Selection、Tool Success | 工具选择与执行正确性 |
| 工作流层 | Task Success Rate | 是否完成整个业务任务 |
| 系统层 | Latency、Cost、Reliability | 性能、成本、稳定性 |

分为 **Offline**（上线前固定数据集：任务完成率、路由/工具正确性）与 **Online**（生产持续观察：满意度、失败率、异常调用、延迟、成本、人工纠正）。

# 十、Deployment

区分两个层次：**LangGraph Library**（构建/运行 Graph）与 **LangGraph Agent Server**（把 Graph 作为生产服务运行）。

## 10.1 Library：本地运行

```python
graph = builder.compile()
result = graph.invoke({"messages": []})
```

适合本地开发、功能验证、单元测试、脚本执行，但**不等于完整生产服务**。

## 10.2 LangGraph CLI：项目管理与部署

通过 LangGraph CLI（[`libs/cli/`](langgraph/libs/cli/)）管理项目与本地开发服务。项目通常含 `langgraph.json` + `src/`（`agent.py`/`state.py`/`nodes.py`/`tools.py`/`graph.py`）+ `tests/`，配置文件声明 Graph 入口、依赖、环境变量。

## 10.3 Agent Server：服务化运行

Agent Server 把 Graph 包装成可通过 API 调用的服务，能力包括 Thread/Run 管理、Assistant 配置、Streaming、Checkpoint/Store、Background Runs、Cron 等（SDK 在 [`libs/sdk-py/`](langgraph/libs/sdk-py/)）。典型部署拓扑：

```
Client / Frontend → API Gateway → Agent Server → Graph Runtime
                                    ├── Thread / Run / Assistant
                                    ├── Checkpoint / Store / Streaming
                                    └── PostgreSQL（持久化） + Redis（Worker 通信/流事件）
```

## 10.4 Assistant：Graph 与配置分离

一个 Graph 对应多个 Assistant（同图 + 不同 Model/Prompt/Tools），避免为每个配置复制 Graph 代码；还可通过 Assistant Version 管理配置版本与回滚。

## 10.5 企业生产部署建议

| 领域 | 推荐设计 |
| --- | --- |
| API 网关 | FastAPI / API Gateway |
| Agent Runtime | LangGraph |
| Graph 持久化 | PostgreSQL Checkpointer（[`PostgresSaver`](langgraph/libs/checkpoint-postgres/langgraph/checkpoint/postgres/__init__.py#L45)） |
| 长期记忆 | LangGraph Store |
| 缓存 | Redis |
| 任务队列 | 独立异步任务系统或 Agent Server |
| 模型服务 | vLLM / 云模型 API |
| 工具接入 | Tool / MCP |
| 代码执行 | 独立 Sandbox |
| 可观测性 | LangSmith / OpenTelemetry |

注意：这些是**企业架构建议**，不代表 LangGraph 安装包自动提供所有组件。

---

# 十一、与 DeepAgents 能力对照

| 设计领域 | LangGraph | DeepAgents |
| --- | --- | --- |
| 核心定位 | Runtime / Graph Orchestration（[`StateGraph`](langgraph/libs/langgraph/langgraph/graph/state.py#L135)） | Agent Harness（[`create_deep_agent`](deepagents/libs/deepagents/deepagents/graph.py)） |
| Agent Loop | 手动或 `create_agent`（[`factory.py:895`](langchain/libs/langchain_v1/langchain/agents/factory.py#L895)） | 已封装通用 Agent Loop |
| 任务规划 | 自行实现 Todo/Planner | 内置 Todo 工具 |
| 多 Agent | Graph / Subgraph / `Send` / `Command` | 内置 Subagent 能力 |
| 并行任务 | `Send` / Fan-out / Fan-in（[`types.py:811`](langgraph/libs/langgraph/langgraph/types.py#L811)） | Subagent 等封装能力 |
| 上下文管理 | State / Messages / Middleware | 进一步封装上下文能力 |
| 文件系统 | 需自行集成 | 内置虚拟文件系统 |
| Backend | Checkpointer / Store 抽象 | 额外提供文件 Backend |
| Skills | 需自行实现（见 [6.5](#65-skills技能系统如何在-langgraph-中实现)） | 内置 Skills 支持 |
| Memory | Checkpointer + Store | 结合 LangGraph 持久化提供记忆接口 |
| Sandbox / Interpreter | 需自行集成 | 提供集成能力 |
| HITL | 原生 `interrupt`（[`types.py:976`](langgraph/libs/langgraph/langgraph/types.py#L976)） | 封装并组合相关能力 |
| 模型适配 | 通过 LangChain Model 配置 | 额外提供 Harness Profiles |
| 可观测性 | LangSmith | LangSmith |

**最重要的区别**：LangGraph 让你**设计自己的 Harness**；DeepAgents **已替你实现一部分通用 Harness 能力**。

选型建议：高度自由的业务工作流 → 重点研究 LangGraph；快速构建通用长任务 Agent → 重点研究 DeepAgents；自研 Agent Runtime/Harness → 以 LangGraph 为底层引擎，自行封装 Skills、Memory、Tool Governance、Filesystem、Sandbox。

---

# 十二、构建自定义 Harness

建议**不要把 LangGraph 直接当成最终企业 Agent 平台**，而是：**LangGraph 作底层 Runtime，自行构建一层 Harness，统一管理 Agent、工具、上下文、任务与安全**。

## 12.1 推荐总体架构

```
Application Layer       客服 Agent · 经营 Agent · 合同 Agent · 运维 Agent
Custom Agent Harness    Agent Registry · Orchestrator · Context Manager ·
                        Tool Governance · Execution Manager · Security Manager
LangGraph Runtime       StateGraph · Node · Edge · Send · Command · Checkpointer
Infrastructure Layer    LLM · PostgreSQL · Redis · Vector DB · MCP · Sandbox · Object Storage
```

（自定义 Harness 的**建议架构**，非官方。）

## 12.2 推荐代码目录结构（保留原文骨架）

```
agent-platform/
├── application/            # 具体业务 Agent
├── harness/
│   ├── runtime/            # graph_factory / execution_manager / state_manager / checkpoint_manager
│   ├── orchestration/      # supervisor / router / planner / task_scheduler / delegation
│   ├── agents/             # agent_registry / agent_factory / agent_config / subagent_manager
│   ├── context/            # context_builder / context_compressor / context_offloader / prompt_manager
│   ├── memory/             # short_term / long_term / memory_extractor / memory_retriever
│   ├── skills/             # skill_registry / skill_discovery / skill_loader / skill_executor
│   ├── tools/              # tool_registry / tool_router / tool_executor / tool_validator / mcp_manager
│   ├── persistence/        # checkpointer / store / session_manager
│   ├── security/           # permission_manager / approval_manager / tenant_manager
│   ├── middleware/         # auth / logging / retry / summarization
│   └── observability/      # tracing / metrics / evaluation
├── infrastructure/         # llm / database / vectorstore / sandbox / object_storage
├── api/                    # agent_api / stream_api
└── tests/                  # unit / integration / graph / evaluation
```

---

# 十三、15 个设计思想

| 序号 | 设计思想 | 对应机制 | 源码锚点 |
| --- | --- | --- | --- |
| 1 | Graph 化执行 | `StateGraph` | [`state.py:135`](langgraph/libs/langgraph/langgraph/graph/state.py#L135) |
| 2 | 节点职责分离 | `add_node` | [`state.py:671`](langgraph/libs/langgraph/langgraph/graph/state.py#L671) |
| 3 | 动态流程控制 | `add_conditional_edges` / `Command` | [`state.py:986`](langgraph/libs/langgraph/langgraph/graph/state.py#L986) / [`types.py:906`](langgraph/libs/langgraph/langgraph/types.py#L906) |
| 4 | 状态集中管理 | State（`TypedDict`） | [`graph/state.py`](langgraph/libs/langgraph/langgraph/graph/state.py) |
| 5 | 状态合并机制 | Reducer / channels | [`channels/`](langgraph/libs/langgraph/langgraph/channels/) / [`state.py:1858`](langgraph/libs/langgraph/langgraph/graph/state.py#L1858) |
| 6 | 动态任务调度 | `Send` | [`types.py:811`](langgraph/libs/langgraph/langgraph/types.py#L811) |
| 7 | Agent 循环执行 | `ToolNode` / `tools_condition` | [`tool_node.py:644`](langgraph/libs/prebuilt/langgraph/prebuilt/tool_node.py#L644) |
| 8 | 多 Agent 模块化 | Subgraph（`compile` 作 Node） | [`state.py:1181`](langgraph/libs/langgraph/langgraph/graph/state.py#L1181) |
| 9 | 任务协作 | Supervisor / Handoff（`Command`/`Send`） | [`types.py:906/811`](langgraph/libs/langgraph/langgraph/types.py#L906) |
| 10 | 短期状态持久化 | `BaseCheckpointSaver` | [`checkpoint/base/__init__.py:200`](langgraph/libs/checkpoint/langgraph/checkpoint/base/__init__.py#L200) |
| 11 | 长期记忆 | `BaseStore` | [`store/base/__init__.py:708`](langgraph/libs/checkpoint/langgraph/store/base/__init__.py#L708) |
| 12 | 运行时依赖注入 | `Runtime` / `context_schema` | [`runtime.py:125`](langgraph/libs/langgraph/langgraph/runtime.py#L125) |
| 13 | 人工干预 | `interrupt` / `Command(resume=...)` | [`types.py:976`](langgraph/libs/langgraph/langgraph/types.py#L976) |
| 14 | 故障恢复 | `RetryPolicy` / Checkpoint | [`types.py:497`](langgraph/libs/langgraph/langgraph/types.py#L497) |
| 15 | 执行可观测 | `StreamMode` / LangSmith | [`types.py:133`](langgraph/libs/langgraph/langgraph/types.py#L133) |

最值得深入研究的六项：**StateGraph（执行显式化）、State + Reducer（多节点共享与并行合并）、Subgraph（业务模块化）、Send（动态并行）、Checkpoint + interrupt（长周期可恢复）、Runtime Context（状态与外部依赖解耦）**。

# 十四、实现优先级

不建议一开始开发所有模块，分七个阶段：

| 阶段 | 实现模块 | 目标 |
| --- | --- | --- |
| P0 | StateGraph、Node、Edge、State | 构建基础 Runtime |
| P1 | ToolNode、Router、Agent Loop | 工具调用与自主执行 |
| P2 | Checkpoint、Store、interrupt | 持久化与人工干预 |
| P3 | Subgraph、Supervisor、Send | 多 Agent 与并行任务 |
| P4 | Context Manager、Skills、Memory | 上下文工程 |
| P5 | Middleware、Security、Retry | 企业级控制能力 |
| P6 | Streaming、Tracing、Evaluation | 生产观测与评估 |

**推荐 MVP 顺序**：
1. **基础 Agent Runtime**：StateGraph + State + Node + Edge + ToolNode → 可执行的 ReAct Agent。
2. **业务流程编排**：Router + Conditional Edge + Command → 一个订单查询/智能客服业务。
3. **持久化与人工审批**：PostgreSQL Checkpointer + Store + `interrupt`/`resume`。
4. **多 Agent**：Supervisor + Subgraph + Send。
5. **Harness 扩展**：Skills、Context Manager、Tool Registry、权限管理。
6. **生产可靠性**：Retry、Timeout、幂等、补偿、限流、多租户隔离。
7. **评估与优化**：LangSmith Trace、Evaluation、成本与质量监控。

---

# 十五、官方文档清单

> 说明：官方文档会持续调整目录与 API，实际开发以**当前安装版本 Python API 为准**。本清单第一优先给本地源码（随文跳转），其次给官方 docs。

**第一优先级：核心 Runtime（对应本文第二、四节）**

- 本地源码：[`graph/state.py`](langgraph/libs/langgraph/langgraph/graph/state.py)（StateGraph/Node/Edge）、[`graph/_node.py`](langgraph/libs/langgraph/langgraph/graph/_node.py)、[`graph/_branch.py`](langgraph/libs/langgraph/langgraph/graph/_branch.py)、[`channels/`](langgraph/libs/langgraph/langgraph/channels/)、[`types.py`](langgraph/libs/langgraph/langgraph/types.py)
- 官方：[LangGraph Overview](https://docs.langchain.com/oss/python/langgraph/overview)、[Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)、[Pregel](https://docs.langchain.com/oss/python/langgraph/pregel)、[Thinking in LangGraph](https://docs.langchain.com/oss/python/langgraph/thinking-in-langgraph)

**第二优先级：Agent 与多 Agent（对应第三、五节）**

- 本地源码：[`prebuilt/tool_node.py`](langgraph/libs/prebuilt/langgraph/prebuilt/tool_node.py)、[`prebuilt/chat_agent_executor.py`](langgraph/libs/prebuilt/langgraph/prebuilt/chat_agent_executor.py)、[`pregel/_algo.py`](langgraph/libs/langgraph/langgraph/pregel/_algo.py)、[`func/`](langgraph/libs/langgraph/langgraph/func/)
- 官方：[Subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs)、[Multi-agent systems](https://docs.langchain.com/oss/python/langchain/multi-agent)、[Tools](https://docs.langchain.com/oss/python/langchain/tools)

**第三优先级：上下文与可靠性（对应第六、八节）**

- 本地源码：[`checkpoint/base/__init__.py`](langgraph/libs/checkpoint/langgraph/checkpoint/base/__init__.py)、[`store/base/__init__.py`](langgraph/libs/checkpoint/langgraph/store/base/__init__.py)、[`pregel/_retry.py`](langgraph/libs/langgraph/langgraph/pregel/_retry.py)、[`runtime.py`](langgraph/libs/langgraph/langgraph/runtime.py)
- 官方：[Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)、[Memory](https://docs.langchain.com/oss/python/langgraph/add-memory)、[Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)、[Fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)

**第四优先级：生产部署与评估（对应第九、十节）**

- 本地源码：[`stream/transformers.py`](langgraph/libs/langgraph/langgraph/stream/transformers.py)、[`libs/cli/`](langgraph/libs/cli/)、[`libs/sdk-py/`](langgraph/libs/sdk-py/)
- 官方：[Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)、[LangSmith Observability](https://docs.langchain.com/langsmith/observability)、[LangSmith Evaluation](https://docs.langchain.com/langsmith/evaluation)、[Deployment](https://docs.langchain.com/langsmith/deployment)

---

# 十六、总结

## LangGraph 的 Harness 设计到底解决了什么问题？

一句话：**LangGraph 通过有状态的图执行模型，将 Agent 的推理、工具调用、任务调度、状态持久化、人工干预与故障恢复统一到一个可编排的 Runtime 中。**

六大能力：
1. **执行编排**：`StateGraph` · `Node` · `Edge` · `Command` · Reducer
2. **多 Agent 协作**：Supervisor · Router · `Subgraph` · `Send`
3. **上下文与记忆**：State · Messages · Checkpoint · Store
4. **安全与人工控制**：`interrupt` · `Command(resume=...)` · Tool Approval
5. **可靠性**：`RetryPolicy` · Timeout · Checkpoint · Recovery
6. **可观测与生产运行**：Streaming · LangSmith · Agent Server

## 与 DeepAgents 的架构差异认知

| 研究维度 | DeepAgents | LangGraph |
| --- | --- | --- |
| 研究重点 | Harness 能力如何封装 | Runtime 如何实现 |
| 关注核心 | Skills、Filesystem、Subagents、Middleware | StateGraph、Reducer、Send、Checkpoint |
| 设计视角 | Agent 如何完成复杂任务 | Agent 如何被组织、执行、控制 |
| 扩展方式 | 扩展 Harness 组件 | 组合 Graph 原语 |
| 二次开发 | 定制通用 Agent 能力 | 构建自定义执行框架 |

**学习路线**：LangGraph → 理解 Graph Runtime → State/Reducer/Checkpoint → Supervisor/Subgraph/Send → Context Engineering → 研究 DeepAgents 封装方式 → 研究 Claude Code/Codex 执行机制 → 设计自己的 Agent Harness。

**最后强调**：**不要把 Harness 等同于 LangGraph，也不要把 LangGraph 等同于 Harness。** LangGraph 是构建 Harness 的重要基础设施之一；真正完整的企业级 Harness，还需自行解决 Skill 管理、工具治理、上下文外置、权限、安全沙箱、任务预算、评估与版本管理等问题。这也是从「会使用 LangGraph 开发 Agent」进阶到「能设计 Agent Runtime 与 Harness 架构」的关键一步。
