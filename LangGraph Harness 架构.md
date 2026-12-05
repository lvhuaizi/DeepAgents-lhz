# **LangGraph Harness 架构全景分析：从 Runtime、StateGraph 到企业级 Agent 执行框架**

这次我们沿用 DeepAgents 的分析方式，但研究对象换成 **LangGraph 本身**。

首先明确一个重要区别：

**DeepAgents 是基于 LangGraph 构建的 Agent Harness，而 LangGraph 更偏向于 Agent Runtime 和工作流编排基础设施。**

如果说 DeepAgents 已经将 Planning、Skills、Filesystem、Subagents 等能力封装成一套开箱即用的 Harness，那么 LangGraph 提供的是更底层、更灵活的构建基础。

LangGraph 不会强制你采用某种固定的 Agent 架构。你可以用它构建：

- 单 Agent Tool Calling。
- Supervisor 多 Agent 系统。
- Router + 多业务 Subgraph。
- 多 Agent 并行执行与 Map-Reduce。
- Human-in-the-loop 审批工作流。
- 长周期、可恢复的 Agent。
- RAG、GraphRAG、Agentic Search。
- 复杂企业业务流程 Agent。

我建议把 LangGraph 的研究重点放在以下八个方面：

1. **Graph Runtime：** StateGraph、Node、Edge、Reducer、Command。
2. **Agent Execution：** Agent Loop、ToolNode、条件路由、动态调度。
3. **State Management：** State、Runtime Context、Checkpoint、Store。
4. **Multi-Agent：** Supervisor、Router、Subgraph、Send、Map-Reduce。
5. **Context Engineering：** Messages、Memory、Summarization、动态上下文。
6. **Human-in-the-loop：** Interrupt、Approve、Modify、Resume。
7. **Reliability：** Retry、Timeout、Fault Tolerance、Persistence。
8. **Observability：** Streaming、LangSmith、Tracing、Evaluation。

下面从整体架构开始，逐层拆解。

# **一、LangGraph 的定位与总体架构**

## **1.1 LangGraph 到底是什么？**

LangGraph 是一个面向有状态、多步骤、长周期执行任务的 Agent 编排框架。

它的核心不是简单地调用 LLM，而是提供一套图执行模型：

- Node：执行具体逻辑。
- Edge：定义节点之间的执行关系。
- State：在节点之间传递和更新数据。
- Reducer：定义 State 如何合并更新。
- Conditional Edge：根据运行结果动态选择下一步。
- Command：在节点内部同时更新状态和控制路由。
- Send：动态创建任务，实现并行分发。
- Checkpointer：持久化执行状态。
- Store：跨 Thread 保存长期数据。
- Runtime Context：向节点传递运行时依赖。

这些抽象使开发者可以把 Agent 的推理过程、业务流程和工具执行组织成可控制的状态图。

## **1.2 LangGraph、LangChain、DeepAgents 的关系**

| 框架         | 核心定位                            | 主要解决的问题                                      |
| ---------- | ------------------------------- | -------------------------------------------- |
| LangChain  | LLM 应用基础抽象                      | Model、Tool、Retriever、Agent                   |
| LangGraph  | Agent Runtime / Workflow Engine | 状态管理、流程编排、持久化、恢复                             |
| DeepAgents | Agent Harness                   | Planning、Skills、Filesystem、Subagents 等开箱即用能力 |

可以这样理解：

```
             业务应用
                |
                v
         DeepAgents / 自定义 Harness
                |
                v
             LangGraph
                |
       +--------+--------+
       |        |        |
       v        v        v
    State    Runtime   Checkpoint
       |        |        |
       v        v        v
     Nodes    Tools     Store
       |
       v
    LLM / APIs / MCP / Database
```

需要特别注意：

LangGraph 本身也能构建 Agent、Memory、HITL 和多 Agent 系统，并不是只能作为 DeepAgents 的底层执行器。

区别在于：LangGraph 提供构建这些能力的基础原语，而 DeepAgents 将其中一部分能力进一步封装。

## **1.3 LangGraph 的总体架构**

从 Harness 视角，可以将 LangGraph 拆成六层。

**Application Layer**

业务 Agent · RAG · 客服 · 企业工作流

**Agent Orchestration Layer**

**Workflow**

StateGraph · Node · Edge

**Agent Loop**

Model · Tool · Router

**Multi-Agent**

Supervisor · Subgraph · Send

**Control Flow**

Command · Interrupt · Retry

**State & Context Layer**

**State**

共享执行状态

**Runtime Context**

运行时依赖与配置

**Checkpoint**

执行状态持久化

**Store**

跨 Thread 长期数据

**Execution & Integration Layer**

LLM · Tools · MCP · Retriever · Database · External API

**Production Infrastructure**

Agent Server · PostgreSQL · Redis · LangSmith · Monitoring

逻辑架构归纳，非 LangGraph 官方内部模块图。

## **1.4 LangGraph 核心设计要点总表**

| 设计领域       | 核心组件                            | 解决的问题                  |
| ---------- | ------------------------------- | ---------------------- |
| 图执行模型      | StateGraph                      | 将复杂任务组织为可执行图           |
| 节点系统       | Node                            | 封装模型、工具和业务逻辑           |
| 流程控制       | Edge / Conditional Edge         | 控制执行顺序和动态路由            |
| 状态管理       | State / Reducer                 | 节点间共享和合并数据             |
| 动态调度       | Send                            | 运行时动态分发任务              |
| 控制命令       | Command                         | 同时更新 State 和控制流程       |
| Agent Loop | Model / ToolNode                | 实现模型与工具的循环调用           |
| 多 Agent    | Supervisor / Router / Subgraph  | 实现任务分工和协作              |
| 上下文管理      | Messages / Context              | 控制模型输入信息               |
| 短期记忆       | Checkpointer                    | 保存 Thread 执行状态         |
| 长期记忆       | Store                           | 跨 Thread 保存数据          |
| 人工干预       | Interrupt                       | 暂停执行并等待人类输入            |
| 可靠性        | Retry / Timeout / Error Handler | 处理执行异常                 |
| 并行执行       | Fan-out / Fan-in                | 提高独立任务处理效率             |
| 流式输出       | Stream                          | 实时返回执行过程               |
| 可观测性       | LangSmith                       | Trace、Debug、Evaluation |
| 部署运行       | LangGraph CLI / Agent Server    | 将 Graph 部署成服务          |

# **二、Graph Runtime：LangGraph 最核心的执行机制**

这是理解 LangGraph 的第一优先级。

DeepAgents 主要关注如何将 Agent 能力封装起来，而 LangGraph 的核心价值是：**提供一套通用的、有状态的图执行引擎。**

## **2.1 StateGraph：状态图**

LangGraph 最核心的抽象就是 StateGraph。

一个 StateGraph 主要由以下部分构成：

- State Schema：定义共享状态结构。
- Node：定义执行逻辑。
- Edge：定义节点之间的连接。
- Reducer：定义状态更新规则。
- START：图的入口。
- END：图的结束。

例如，一个简单的 RAG Agent：

```
START
  |
  v
用户问题分析
  |
  v
问题改写
  |
  v
知识检索
  |
  v
检索结果评估
  |
  +------ 不相关 ------> 重新检索
  |
  v
生成答案
  |
  v
END
```

用代码表示：

```
from typing import TypedDictfrom langgraph.graph import StateGraph, START, ENDclass AgentState(TypedDict):    question: str    query: str    documents: list    answer: strdef analyze(state: AgentState):    return {        "query": state["question"]    }def retrieve(state: AgentState):    docs = retriever.invoke(state["query"])    return {        "documents": docs    }def generate(state: AgentState):    answer = llm.invoke(        f"根据资料回答：{state['documents']}"    )    return {        "answer": answer.content    }builder = StateGraph(AgentState)builder.add_node("analyze", analyze)builder.add_node("retrieve", retrieve)builder.add_node("generate", generate)builder.add_edge(START, "analyze")builder.add_edge("analyze", "retrieve")
```

### **核心设计思想**

不是把所有业务逻辑都塞进一个 Agent，而是将任务拆解成多个有明确职责的 Node。

例如：

| Node         | 职责     |
| ------------ | ------ |
| Analyze      | 分析用户意图 |
| Rewrite      | 改写检索问题 |
| Retrieve     | 查询知识库  |
| Rerank       | 对结果排序  |
| Generate     | 生成答案   |
| Evaluate     | 评估答案   |
| Human Review | 人工审核   |

这样做的优势：

1. 每个节点可以独立开发。
2. 每个节点可以独立测试。
3. 每个节点可以配置不同模型。
4. 可以在节点之间增加条件路由。
5. 可以查看每个节点执行前后的 State。
6. 可以对失败节点进行针对性重试。

## **2.2 Node：节点设计**

Node 是 Graph 中的基本执行单元。

一个 Node 通常接收：

```
def node(state: AgentState):    ...    return {        "field": "new_value"    }
```

节点的职责可以分为四类：

| 节点类型       | 主要任务     | 示例           |
| ---------- | -------- | ------------ |
| LLM Node   | 理解、推理、生成 | 意图分类、答案生成    |
| Tool Node  | 调用外部工具   | 查询订单、搜索网页    |
| Data Node  | 处理数据     | SQL、RAG、数据转换 |
| Human Node | 人工输入和审批  | 合同审核、付款确认    |

### **Node 的设计原则**

**一个节点尽量只负责一个清晰的业务步骤。**

例如，不建议将下面所有操作都写进一个大节点：

```
用户意图识别
    +
知识库检索
    +
调用订单 API
    +
生成回答
    +
发送邮件
```

更建议拆成多个 Node。

原因：

- 错误定位更清楚。
- 不同操作可以设置不同超时。
- 不同节点可以设置不同 Retry Policy。
- 外部 API 不会与模型推理耦合。
- 方便在关键步骤插入人工审批。

但也不意味着 Node 越多越好。过度拆分会增加 State 传递、调度和维护成本。应该以独立的业务职责、失败边界和观测需求为拆分依据。

## **2.3 Edge：边与执行流转**

Edge 决定节点之间如何连接。

LangGraph 主要提供三类连接方式。

| 类型   | API                       | 作用         |
| ---- | ------------------------- | ---------- |
| 普通边  | `add_edge()`              | 固定执行下一个节点  |
| 条件边  | `add_conditional_edges()` | 根据条件选择执行路径 |
| 动态跳转 | `Command(goto=...)`       | 在节点内部决定下一步 |

### **普通边**

```
builder.add_edge("analyze", "retrieve")
```

表示 Analyze 完成后执行 Retrieve。

### **条件边**

```
def route(state):    if state["intent"] == "order":        return "order_agent"    elif state["intent"] == "refund":        return "refund_agent"    return "general_agent"builder.add_conditional_edges(    "router",    route,    {        "order_agent": "order_agent",        "refund_agent": "refund_agent",        "general_agent": "general_agent",    },)
```

适合：

- 意图路由。
- RAG / SQL 路由。
- 多业务 Agent 路由。
- 质量评估后的重试。
- 业务条件判断。

### **Command：状态更新和路由结合**

```
from langgraph.types import Commanddef router_node(state):    if state["intent"] == "order":        return Command(            update={"route": "order"},            goto="order_agent",        )    return Command(        update={"route": "general"},        goto="general_agent",    )
```

Command 的优势是：在一个节点中同时返回状态更新和下一步执行指令。

但要注意：如果节点同时配置了静态 Edge 和 `Command(goto=...)`，可能出现两条执行路径都被触发的情况。不要在没有明确意图的情况下混用两种路由。

## **2.4 State：共享状态管理**

State 是 LangGraph 的核心。

可以理解为整个 Graph 运行过程中共享的工作空间。

例如电商客服 Agent：

```
class AgentState(TypedDict):    # 用户信息    user_id: str    session_id: str    # 用户请求    user_query: str    intent: str    # 检索信息    search_query: str    documents: list    # 工具调用    tool_results: list    # 生成结果    answer: str    # 执行控制    retry_count: int    status: str
```

### **State 的核心设计原则**

**State 应该保存节点之间需要共享、持久化或追踪的数据，而不是所有临时变量。**

建议分成几个逻辑区域：

| State 分组        | 示例                 | 作用   |
| --------------- | ------------------ | ---- |
| Input State     | user_query、user_id | 原始输入 |
| Business State  | intent、order_id    | 业务数据 |
| Context State   | documents、history  | 上下文  |
| Execution State | retry_count、status | 执行控制 |
| Result State    | answer、report      | 最终输出 |

一个容易忽略的原则：

尽量在 State 中保存原始结构化数据，而不是提前拼接好的 Prompt 字符串。

例如：

```
# 推荐state["documents"] = [    {"content": "...", "source": "..."}]# 不推荐state["documents"] = """请根据以下资料回答：..."""
```

这样每个节点可以根据自己的任务动态组织上下文。

这也是官方 Thinking in LangGraph 强调的 State 设计原则。

[image](https://www.google.com/s2/favicons?domain=https://docs.langchain.com\&sz=32)

Docs by LangChain



## **2.5 Reducer：State 更新与合并策略**

Reducer 决定多个节点更新同一个 State 字段时如何处理。

这是 LangGraph 一个非常重要的设计。

例如：

```
from typing import Annotated, TypedDictimport operatorclass AgentState(TypedDict):    messages: Annotated[list, operator.add]
```

这里 `operator.add` 表示新消息会追加到原来的消息列表，而不是覆盖。

对比：

**默认覆盖更新**

原始值 + 新值 → 新值

`[A, B]`

`[C]`

`[C]`

**追加型 Reducer**

原始值 + 新值 → 合并值

`[A, B]`

`[C]`

`[A, B, C]`

常见 Reducer：

| Reducer        | 作用                   |
| -------------- | -------------------- |
| 默认 Reducer     | 新值覆盖旧值               |
| `operator.add` | 列表追加、数值相加            |
| `add_messages` | 按消息 ID 合并消息，支持更新已有消息 |
| 自定义 Reducer    | 自定义复杂合并规则            |

### **为什么 Reducer 很重要？**

因为 LangGraph 支持并行执行。

例如：

```
               Supervisor
                    |
          +---------+---------+
          |         |         |
          v         v         v
       Agent A   Agent B   Agent C
          |         |         |
          v         v         v
       Result A  Result B  Result C
          |         |         |
          +---------+---------+
                    |
                    v
                Shared State
```

多个节点可能同时向 State 写入结果。

因此需要定义：

- 哪些字段覆盖。
- 哪些字段追加。
- 哪些字段需要去重。
- 哪些字段需要按 ID 合并。
- 哪些字段需要自定义冲突解决。

这里有一个重要的并行设计注意事项：Reducer 必须适合对应的并行更新语义，不能简单地对所有字段使用列表追加，否则可能产生重复数据或顺序不确定。

## **2.6 Supersteps：图执行周期**

LangGraph 使用 Pregel 风格的执行模型。

理解它的关键是 Superstep。

一个 Superstep 可以理解为一轮节点调度与执行：

```
Superstep 1
    Node A
       |
       v
    更新 State

Superstep 2
    Node B + Node C
       |       |
       v       v
    更新 State

Superstep 3
       Node D
          |
          v
       更新 State

Superstep 4
          END
```

需要注意：

- 同一 Superstep 中被调度的节点可以并行执行。
- 下一轮节点可以读取上一轮完成后的状态。
- 并行节点的状态更新通过 Reducer 合并。
- 图会一直运行，直到没有可执行节点或达到执行限制。

这也是 LangGraph 可以实现 Fan-out / Fan-in 的底层基础。

**架构启发：** 不要把 LangGraph 当作普通的顺序工作流。它实际上是一套具有状态合并、动态路由和并发调度能力的图执行引擎。

官方 Graph API：[Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api?utm_source=chatgpt.com)。

# **三、Agent Execution：Agent 执行循环**

## **3.1 Agent Loop：模型与工具调用循环**

LangGraph 可以直接使用 LangChain Agent，也可以通过 Graph API 自己实现 Agent Loop。

最经典的是 ReAct Agent。

执行过程：

```
             用户输入
                |
                v
             LLM Node
                |
                v
          是否需要工具调用？
                |
          +-----+-----+
          |           |
          v           v
       不需要        需要
          |           |
          v           v
       最终回答      Tool Node
                      |
                      v
                  工具执行
                      |
                      v
                  结果写入 State
                      |
                      v
                    LLM Node
```

典型实现：

```
from langgraph.graph import StateGraph, START, ENDfrom langgraph.prebuilt import ToolNodefrom langchain.messages import HumanMessagedef call_model(state):    response = model_with_tools.invoke(        state["messages"]    )    return {"messages": [response]}def route_after_model(state):    last_message = state["messages"][-1]    if last_message.tool_calls:        return "tools"    return ENDbuilder = StateGraph(AgentState)builder.add_node("agent", call_model)builder.add_node("tools", ToolNode(tools))builder.add_edge(START, "agent")builder.add_conditional_edges(    "agent",    route_after_model,    {        "tools": "tools",        END: END,    },)builder.add_edge("tools", "agent")
```

这里的核心思想是：

- Model Node 决定下一步。
- ToolNode 负责执行工具。
- 工具结果回写 Messages。
- 再次调用模型。
- 模型认为任务完成时退出。

## **3.2 ToolNode：统一工具执行节点**

ToolNode 是 LangGraph 预置的工具执行组件。

它主要负责：

- 根据模型生成的 Tool Calls 找到对应工具。
- 执行工具。
- 将工具结果转换成 ToolMessage。
- 将执行结果返回给 Graph。

与自己手动编写工具调用逻辑相比，ToolNode 可以减少很多重复工作。

同时也可以结合：

- 工具错误处理。
- 工具执行状态。
- 工具调用审批。
- Tool Runtime Context。
- 工具执行并发。

需要注意，ToolNode 是工具执行组件，不是完整的工具治理平台。工具注册、权限管理、版本管理、限流和审计等仍然需要应用层设计。

## **3.3 Tool Calling 与业务工作流分离**

这里有一个很值得学习的设计。

不要将所有业务逻辑都交给模型决定。

例如订单退款：

```
用户申请退款
      |
      v
意图识别
      |
      v
查询订单
      |
      v
检查退款条件
      |
      v
是否符合退款规则？
      |
   +--+--+
   |     |
   v     v
符合    不符合
   |     |
   v     v
人工审批 解释原因
   |
   v
执行退款
   |
   v
返回结果
```

这里：

- 意图识别可以使用 LLM。
- 订单查询使用 Tool。
- 退款规则使用确定性业务代码。
- 人工审批使用 Interrupt。
- 退款执行使用独立节点。

**核心原则：让 LLM 负责理解和决策，让确定性代码负责关键业务约束和执行。**

这比完全依赖模型自主决定整个业务流程更容易控制。

# **四、State Management：状态、上下文与持久化**

这是 LangGraph 最重要的基础设施设计之一。

需要先区分四个概念：

1. State
2. Runtime Context
3. Checkpoint
4. Store

它们不是同一个东西。

## **4.1 State：当前 Graph 的共享状态**

State 负责保存当前执行过程中需要传递的数据。

例如：

```
class AgentState(TypedDict):    messages: list    user_query: str    documents: list    result: str
```

State 的生命周期由 Graph 执行及持久化配置决定。

它不天然等于长期记忆。

## **4.2 Runtime Context：运行时依赖注入**

Runtime Context 用于向 Graph 和 Node 提供运行时信息。

例如：

- 用户身份。
- Tenant ID。
- 当前模型配置。
- 数据库连接。
- 外部服务客户端。
- 业务权限。
- 运行环境配置。

示例：

```
from dataclasses import dataclassfrom langgraph.graph import StateGraphfrom langgraph.runtime import Runtime@dataclassclass Context:    user_id: str    tenant_id: str    model_name: strdef call_model(state, runtime: Runtime[Context]):    user_id = runtime.context.user_id    tenant_id = runtime.context.tenant_id    # 根据可信运行时身份查询数据    return {        "result": f"处理用户 {user_id} 的请求"    }
```

构建 Graph：

```
builder = StateGraph(    AgentState,    context_schema=Context,)
```

运行时传入：

```
graph.invoke(    {"messages": []},    context=Context(        user_id="user_001",        tenant_id="tenant_001",        model_name="qwen",    ),)
```

### **为什么要有 Runtime Context？**

如果把所有信息都放进 State，会有几个问题：

- 连接对象不适合放进持久化状态。
- 数据库客户端不应该随着 Checkpoint 保存。
- 用户权限信息需要可信来源。
- 不同运行环境可能需要不同依赖。
- 配置和业务状态应该分离。

因此：

**State 保存任务数据，Runtime Context 提供运行时依赖和可信配置。**

官方参考：[Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api?utm_source=chatgpt.com)。

## **4.3 Checkpoint：短期执行状态持久化**

Checkpoint 是 LangGraph 持久化能力的核心。

它负责保存 Graph 执行过程中产生的状态快照。

主要作用：

- 多轮对话状态保留。
- 中断之后恢复执行。
- 长周期任务持久化。
- 执行过程调试。
- 故障后恢复到之前的执行状态。

### **Thread ID**

Thread ID 是关联同一条执行线程的关键标识。

例如：

```
config = {    "configurable": {        "thread_id": "customer_001"    }}
```

同一个 Thread ID 可以关联同一线程的多个执行轮次和 Checkpoint。

```
Thread: customer_001
    |
    +-- Run 1
    |     |
    |     +-- Checkpoint 1
    |     +-- Checkpoint 2
    |
    +-- Run 2
    |     |
    |     +-- Checkpoint 3
    |     +-- Checkpoint 4
    |
    +-- Run 3
          |
          +-- Checkpoint 5
```

常用 Checkpointer：

| 类型                    | 适用场景   |
| --------------------- | ------ |
| InMemorySaver         | 开发测试   |
| SQLite Checkpointer   | 轻量持久化  |
| Postgres Checkpointer | 生产持久化  |
| 自定义 Checkpointer      | 特殊存储需求 |

生产环境一般需要选择具备可靠持久化能力的 Checkpointer。

### **Checkpoint 的重要概念**

- `thread_id`：标识执行线程。
- `checkpoint_id`：标识具体快照。
- `checkpoint_ns`：用于区分图和子图的检查点命名空间。
- `checkpoint`：保存的状态数据。
- `metadata`：与快照关联的元数据。

另外，LangGraph 提供不同的 Durability 模式：

| 模式      | 主要含义           |
| ------- | -------------- |
| `async` | 异步持久化          |
| `sync`  | 当前步骤执行继续前同步持久化 |
| `exit`  | 在执行退出时持久化      |

选择时要权衡持久化可靠性和执行延迟。

## **4.4 Store：长期记忆**

Checkpoint 和 Store 必须分清楚。

| 对比   | Checkpoint | Store      |
| ---- | ---------- | ---------- |
| 核心用途 | 保存执行状态     | 保存长期数据     |
| 作用范围 | Thread     | 跨 Thread   |
| 保存内容 | State 快照   | 用户偏好、事实、知识 |
| 主要场景 | 恢复执行       | 长期记忆       |
| 生命周期 | 随执行线程      | 可长期存在      |

例如：

```
用户第一次对话
    |
    v
提取用户偏好
    |
    v
写入 Store
    |
    v
结束 Thread A

用户第二次对话
    |
    v
Thread B
    |
    v
从 Store 读取用户偏好
    |
    v
组装上下文
```

Store 可以提供：

- Namespace。
- Key。
- Value。
- Put。
- Get。
- Search。

例如：

```
store.put(    ("users", "user_001"),    "preferences",    {        "language": "zh-CN",        "answer_style": "concise"    },)
```

在实际应用中，Store 可以结合向量检索能力实现语义记忆搜索。

官方文档：[Persistence](https://docs.langchain.com/oss/python/langgraph/persistence?utm_source=chatgpt.com)。

## **4.5 Memory：短期记忆与长期记忆**

LangGraph 的 Memory 设计不是一个独立的记忆管理黑盒，而是建立在 State、Checkpointer 和 Store 之上。

可以这样划分：

**当前对话 Memory**

Messages · 当前任务 · 中间结果

State + Checkpointer

**长期 Memory**

用户偏好 · 历史事实 · 可复用经验

Store

长期记忆还需要进一步考虑：

- 记忆提取。
- 记忆去重。
- 记忆更新。
- 记忆检索。
- 记忆遗忘。
- 用户隔离。
- 记忆准确性评估。

这些通常属于基于 LangGraph 的应用层设计，而不是仅仅配置一个 Store 就全部实现了。

# **五、Multi-Agent：多 Agent 架构设计**

这是 LangGraph 最值得深入研究的部分之一。

它没有规定只能使用 Supervisor，而是支持多种 Agent 协作模式。

官方常见的多 Agent 架构可以归纳为：

1. Router：路由模式。
2. Subagents：主 Agent 委派子 Agent。
3. Supervisor：监督者模式。
4. Handoffs：Agent 之间交接控制权。
5. Skills：按需加载专业能力。
6. Custom Multi-Agent：通过 Graph、Subgraph 自定义组合。

官方多 Agent 文档：[Multi-agent systems](https://docs.langchain.com/oss/python/langchain/multi-agent?utm_source=chatgpt.com)。

## **5.1 Router：路由模式**

Router 的主要职责是根据用户任务，将请求分配给不同的业务 Agent。

例如企业智能客服：

```
              用户请求
                  |
                  v
                Router
                  |
       +----------+----------+
       |          |          |
       v          v          v
    订单 Agent  售后 Agent  商品 Agent
       |          |          |
       v          v          v
    查询订单    退款处理    商品咨询
       |          |          |
       +----------+----------+
                  |
                  v
                汇总
```

适用场景：

- 意图分类。
- 业务域路由。
- 不同知识库路由。
- 不同模型路由。
- 不同工具组路由。

### **Router 的两种实现思路**

**方式一：规则路由**

```
def route(state):    intent = state["intent"]    if intent == "order":        return "order_agent"    if intent == "refund":        return "refund_agent"    return "general_agent"
```

优点：

- 确定性强。
- 速度快。
- 易于测试。
- 成本低。

缺点：

- 复杂意图难以完全通过规则覆盖。
- 业务变化时需要维护规则。

**方式二：LLM Router**

让模型根据用户意图输出结构化路由结果：

```
{    "target": "order_agent",    "reason": "用户询问订单物流状态"}
```

优点是适合复杂语义路由，但需要注意分类准确率、路由错误和额外模型调用成本。

**推荐：规则路由与 LLM 路由结合。**

例如先使用规则处理明确意图，模糊意图再交给 LLM。

## **5.2 Supervisor：监督者模式**

Supervisor 是多 Agent 系统中非常经典的模式。

它不是简单地把任务分配出去，而是由一个中心 Agent 统一管理整个任务。

主要职责：

- 理解用户任务。
- 拆解子任务。
- 选择专业 Agent。
- 分配执行任务。
- 检查子 Agent 结果。
- 决定是否继续委派。
- 汇总最终结果。

架构：

**Supervisor Agent**

规划 · 路由 · 委派 · 结果评估 · 汇总

**Research Agent**

检索调研

**Analysis Agent**

数据分析

**Writing Agent**

报告生成

**Supervisor 检查结果并继续调度**

### **Supervisor 的实现方式**

一种常见做法是将各专业 Agent 封装成 Tool。

```
from langchain.tools import tool@tooldef research_agent(query: str):    """负责信息搜索和调研"""    return research_graph.invoke({        "query": query    })@tooldef analysis_agent(data: str):    """负责数据分析"""    return analysis_graph.invoke({        "data": data    })
```

Supervisor 通过工具调用决定执行哪个 Agent。

也可以直接使用 Graph 节点和 Command 实现中心调度。

### **Supervisor 的关键设计问题**

这里有几个需要重点研究的工程问题：

| 问题          | 设计思路                      |
| ----------- | ------------------------- |
| 任务如何拆解？     | LLM 规划 + 结构化任务描述          |
| 如何选择 Agent？ | 描述匹配、规则路由、LLM Router      |
| Agent 如何通信？ | 结构化输入输出、State、Tool Result |
| 如何控制循环？     | 最大调度次数、退出条件               |
| 如何处理失败？     | Retry、Fallback、错误返回       |
| 如何判断完成？     | 结果校验、任务完成判定               |
| 如何避免重复委派？   | 任务 ID、执行记录、状态检查           |
| 如何避免死循环？    | 最大迭代数、预算和终止条件             |

特别注意：

**Supervisor 不是 LangGraph 的一个固定底层节点类型，而是一种可以通过 Graph、Agent 和 Tool 组合实现的架构模式。**

## **5.3 Subgraph：子图**

这是 LangGraph 最有价值的架构抽象之一。

Subgraph 可以将一个完整的业务流程封装成一个可复用的 Graph，再作为父 Graph 中的一个 Node 使用。

例如：

```
Main Graph
    |
    v
Intent Router
    |
    +----------------------+
    |                      |
    v                      v
Order Subgraph        Refund Subgraph
    |                      |
    v                      v
查询订单               校验退款条件
    |                      |
    v                      v
订单分析               人工审批
    |                      |
    v                      v
返回订单结果             执行退款
    |                      |
    +----------+-----------+
               |
               v
           Main Graph
```

### **Subgraph 的价值**

1. 业务模块化。
2. 子流程可以独立开发。
3. 子流程可以独立测试。
4. 支持不同业务团队协作。
5. 可以复用相同的子图。
6. 可以为不同子图配置不同模型。
7. 可以建立独立的状态管理边界。

### **Subgraph 的 State 共享方式**

常见有两种：

**方式一：共享 State Schema**

父子 Graph 使用兼容的 State 字段。

适合：

- 简单业务拆分。
- 父子流程共享大量数据。
- 统一业务状态。

**方式二：独立 State Schema + 输入输出映射**

父 Graph 将必要数据传递给子 Graph，子 Graph 返回结果。

适合：

- 不同业务领域。
- 强模块边界。
- 独立团队维护。
- 希望隐藏子流程内部状态。

### **Subgraph 的持久化模式**

还需要理解两种模式：

| 模式             | 作用             |
| -------------- | -------------- |
| Per-invocation | 每次调用子图使用独立执行状态 |
| Per-thread     | 子图可以跨调用保留自己的状态 |

这两种模式适用于不同的生命周期需求。

例如：

- 一个只负责本次订单查询的子图，可以使用 Per-invocation。
- 一个需要在多个交互轮次中保留内部状态的子图，可以考虑 Per-thread。

另外，子图可以有自己的 Checkpointer，也可以根据编译配置继承父图的持久化行为。不能简单认为所有子图天然拥有独立的持久化空间。

官方文档：[Subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs?utm_source=chatgpt.com)。

## **5.4 Send：动态并行任务分发**

这是 LangGraph 中实现 Map-Reduce 的重要能力。

例如用户要求：

> 同时调研 20 家竞争对手，并对比它们的产品和价格。

如果使用普通顺序执行：

```
Agent
  |
  v
调研企业 1
  |
  v
调研企业 2
  |
  v
调研企业 3
  |
  ...
  |
  v
调研企业 20
```

效率会比较低。

通过 Send 可以动态创建多个任务：

```
               Main Agent
                    |
                    v
                任务拆分
                    |
          +---------+---------+
          |         |         |
          v         v         v
       Task 1    Task 2    Task N
          |         |         |
          v         v         v
       Worker 1  Worker 2  Worker N
          |         |         |
          +---------+---------+
                    |
                    v
                 Reducer
                    |
                    v
                 汇总分析
```

### **Send 的核心作用**

Send 可以在运行过程中动态创建任务，并向目标节点传递独立输入。

例如：

```
from langgraph.types import Sendfrom langgraph.graph import StateGraphdef dispatch(state):    return [        Send(            "research_worker",            {"company": company}        )        for company in state["companies"]    ]
```

Worker：

```
def research_worker(state):    company = state["company"]    result = research(company)    return {        "research_results": [result]    }
```

然后通过 Reducer 汇总结果。

### **Send 与线程池的区别**

| 对比         | LangGraph Send    | ThreadPoolExecutor |
| ---------- | ----------------- | ------------------ |
| 主要用途       | Graph 内动态任务分发     | 通用线程任务调度           |
| 执行单位       | Graph Node        | Python 函数          |
| 状态更新       | 参与 Graph State 更新 | 需要自行管理             |
| 执行追踪       | 集成 Graph 运行链路     | 需要自行实现             |
| Checkpoint | 可纳入 Graph 持久化模型   | 线程任务本身不自动持久化       |
| 动态分发       | 原生支持              | 需要自行编排             |

这里不要误解：Send 并不意味着底层一定使用 Python ThreadPoolExecutor。实际调度和并发由 LangGraph Runtime 管理。

### **Send 的典型场景**

- 批量数据处理。
- 多网站并行搜索。
- 多文档独立分析。
- 多个业务对象分别处理。
- 多 Agent 并行调研。
- Map-Reduce。

## **5.5 Map-Reduce：并行执行和结果聚合**

Map-Reduce 可以分为两个阶段：

**Map：** 将一个任务拆分为多个独立子任务。

**Reduce：** 将多个任务的结果汇总。

例如：

```
用户：分析 100 份合同
          |
          v
        Map
          |
    +-----+-----+
    |     |     |
    v     v     v
 合同1   合同2  合同N
    |     |     |
    v     v     v
 风险分析 风险分析 风险分析
    |     |     |
    +-----+-----+
          |
          v
        Reduce
          |
          v
       风险汇总报告
```

需要考虑：

- 并发数量限制。
- 任务超时。
- 失败任务重试。
- 结果去重。
- 部分成功处理。
- 汇总数据一致性。
- 总体 Token 预算。

**架构启发：**

不要为了实现并行而无条件创建大量 Subagent。应根据任务规模、模型限流、外部 API 限流和结果聚合成本确定并发度。

## **5.6 Handoffs：控制权交接**

Handoffs 是另一种多 Agent 模式。

与 Supervisor 不同，它允许当前 Agent 将控制权交给另一个 Agent。

例如：

```
客服 Agent
    |
    v
识别需要退款
    |
    v
转交退款 Agent
    |
    v
退款 Agent 处理
    |
    v
返回客服 Agent
```

适合：

- 多轮业务交互。
- 不同专业 Agent 之间切换。
- 用户需要与不同业务角色持续对话。
- 当前 Agent 不再适合继续处理任务。

它与 Router 的区别：

- Router 主要负责选择任务处理目标。
- Handoff 主要强调执行控制权从一个 Agent 转移到另一个 Agent。

# **六、Context Engineering：上下文工程**

这是 Agent 系统中非常重要的一个领域。

LangGraph 提供了构建上下文管理机制的基础能力，但不会替你自动完成全部 Context Engineering。

## **6.1 Context 的组成**

可以抽象为：

\\[ Context = SystemPrompt + Messages + Memory + Retrieval + Tools + Runtime \\]

其中：

| 组成部分            | 作用                |
| --------------- | ----------------- |
| System Prompt   | 定义 Agent 角色、约束和规则 |
| Messages        | 当前会话历史            |
| Memory          | 长期用户信息            |
| Retrieval       | 外部知识检索            |
| Tools           | 当前可使用的工具          |
| Runtime Context | 当前运行时依赖和身份        |

## **6.2 Messages：对话上下文**

LangGraph 可以通过 State 中的 Messages 字段管理对话消息。

常见方式：

```
from typing import Annotatedfrom typing_extensions import TypedDictfrom langgraph.graph.message import add_messagesclass AgentState(TypedDict):    messages: Annotated[        list,        add_messages    ]
```

`add_messages` 不只是简单追加。

它支持基于消息 ID 合并和更新消息，并处理不同消息类型。

对于长对话系统，Messages 管理还需要考虑：

- 历史消息裁剪。
- 消息去重。
- ToolMessage 管理。
- 多模态消息。
- 上下文 Token 预算。

## **6.3 Context Window 管理**

随着对话和工具调用增加，模型上下文可能超过窗口限制。

常见解决方案：

| 方法                    | 主要作用        |
| --------------------- | ----------- |
| Message Trimming      | 裁剪旧消息       |
| Summarization         | 摘要历史对话      |
| Message Deletion      | 删除不再需要的消息   |
| Retrieval             | 需要时重新检索历史信息 |
| Context Offloading    | 将中间内容外置     |
| Tool Result Filtering | 过滤过长的工具结果   |

例如：

```
完整历史消息
      |
      v
Token 预算检查
      |
      v
是否超过阈值？
      |
   +--+--+
   |     |
   v     v
 否      是
   |     |
   |     v
   |   摘要或裁剪
   |     |
   +-----+
      |
      v
  调用 LLM
```

### **一个非常重要的原则**

不要把所有数据都放在 Messages 里。

例如：

- 原始 PDF 可以放文件存储。
- 检索文档可以保留引用和必要片段。
- 大型工具返回结果可以保存到外部存储。
- 长期用户偏好放 Store。
- 当前任务状态放 State。

模型上下文应该只保留当前推理真正需要的信息。

## **6.4 Dynamic Context：动态上下文注入**

不同任务应该使用不同的上下文。

例如：

```
用户问订单
    |
    v
加载订单相关上下文
    |
    v
订单 Agent

用户问合同
    |
    v
加载合同相关上下文
    |
    v
合同 Agent
```

可通过：

- Runtime Context。
- Node 内部 Prompt 组装。
- 动态 Tool Filtering。
- Retrieval。
- Subgraph。
- Store。

实现动态上下文注入。

## **6.5 Skills：技能系统如何在 LangGraph 中实现？**

这里和 DeepAgents 有一个重要区别。

LangGraph 提供构建 Skill 系统的基础能力，但不是说只要安装 LangGraph 就自动拥有 DeepAgents 那样的内置 Skills 管理体系。

可以自行实现：

```
skills/
    contract-review/
        SKILL.md
        references/
        scripts/

    sql-analysis/
        SKILL.md
        references/
        scripts/
```

然后建立：

```
Skill Registry
     |
     v
Skill Discovery
     |
     v
Skill Matcher
     |
     v
Skill Loader
     |
     v
Context Builder
     |
     v
Agent
```

实现步骤：

1. 启动时扫描 Skill 目录。
2. 解析 Skill 名称、描述和路径。
3. 将元信息注册到 Skill Registry。
4. 根据用户任务匹配 Skill。
5. 读取对应的 SKILL.md。
6. 按需读取 references。
7. 将必要内容注入当前 Agent 上下文。
8. 根据 Skill 指令执行 Tool 或 Subgraph。

例如：

```
def load_skill(skill_name):    path = f"skills/{skill_name}/SKILL.md"    with open(path, "r", encoding="utf-8") as f:        return f.read()
```

进一步可以增加：

- Skill 版本管理。
- Skill 权限控制。
- Skill 执行记录。
- Skill 质量评估。
- Skill 动态卸载。
- Skill 与 MCP 工具关联。
- Skill 与 Subgraph 关联。

这也是构建自定义 Harness 时非常值得投入的部分。

# **七、Human-in-the-loop：人工干预机制**

LangGraph 的 HITL 是其核心能力之一。

它不只是一个审批工具，而是 Runtime 层面的执行控制能力。

## **7.1 Interrupt：中断执行**

LangGraph 使用 `interrupt()` 暂停 Graph 执行。

例如：

```
from langgraph.types import interruptdef approval_node(state):    decision = interrupt({        "message": "是否批准退款？",        "order_id": state["order_id"],        "amount": state["refund_amount"],    })    return {        "approved": decision["approved"]    }
```

当执行到 `interrupt()` 时：

1. 暂停当前 Graph。
2. 通过 Checkpointer 保存执行状态。
3. 将中断信息返回调用方。
4. 等待人工提供结果。

注意：`interrupt()` 恢复时会从包含该 Interrupt 的节点重新执行。因此，Interrupt 之前不应该放置不可重复的副作用操作。

## **7.2 Resume：恢复执行**

恢复时使用：

```
from langgraph.types import Commandresult = graph.invoke(    Command(        resume={            "approved": True        }    ),    config={        "configurable": {            "thread_id": "refund_001"        }    },)
```

必须使用与原执行对应的 Thread ID 和可用的持久化状态。

## **7.3 Approve / Reject / Edit**

企业审批通常不只有一个布尔值。

建议将审批结果结构化：

```
{    "decision": "approve",    "operator": "user_001",    "comment": "审核通过",    "edited_data": None}
```

可能的决策：

| 决策           | 行为           |
| ------------ | ------------ |
| Approve      | 批准并继续        |
| Reject       | 拒绝并结束或进入补偿流程 |
| Edit         | 修改内容后继续      |
| Request Info | 要求补充信息       |
| Escalate     | 升级给更高权限人员    |

## **7.4 Tool-level HITL**

对于敏感工具，可以将人工审批与工具调用绑定。

例如：

```
Agent
  |
  v
生成退款 Tool Call
  |
  v
检查是否需要审批
  |
  v
Interrupt
  |
  v
人工确认
  |
  +---- 拒绝
  |
  +---- 批准
          |
          v
       执行退款
```

LangChain 还提供 Human-in-the-loop Middleware，可以与 Agent 工具调用结合使用。

需要特别注意：审批通过并不意味着操作必然安全。执行时仍然应该重新校验用户权限、业务状态、金额和幂等键，不能只依赖之前模型生成的 Tool Call。

## **7.5 Checkpoint + Interrupt + Resume**

这三个能力共同构成了长周期 Agent 的重要基础：

```
             Agent 执行
                 |
                 v
             执行某个节点
                 |
                 v
            触发 Interrupt
                 |
                 v
          保存 Checkpoint
                 |
                 v
             暂停等待
                 |
                 v
             人工审批
                 |
                 v
             Command Resume
                 |
                 v
           从中断位置恢复
                 |
                 v
              继续执行
```

适合：

- 合同审核。
- 订单退款。
- 资金操作。
- 生产环境配置变更。
- 自动化运维。
- 对外信息发送。

官方文档：[Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts?utm_source=chatgpt.com)。

# **八、Reliability：可靠性与故障处理**

这是从 Demo Agent 走向企业级 Agent 的关键。

LangGraph 提供了图执行和持久化基础设施，但业务级可靠性还需要开发者主动设计。

## **8.1 Retry：节点重试**

某个节点调用外部 API 时，可能发生：

- 网络超时。
- 限流。
- 服务暂时不可用。
- 数据库连接失败。

可以通过 Retry Policy 处理可恢复错误。

例如：

```
from langgraph.types import RetryPolicybuilder.add_node(    "retrieve",    retrieve_node,    retry_policy=RetryPolicy(        max_attempts=3,        initial_interval=1.0,        backoff_factor=2.0,        max_interval=10.0,        jitter=True,    ),)
```

实际参数和支持的策略应以当前安装版本的 API 为准。

### **重试策略设计**

| 错误类型     | 是否重试  | 建议处理方式         |
| -------- | ----- | -------------- |
| 网络瞬时错误   | 是     | 指数退避           |
| HTTP 429 | 通常是   | 遵守 Retry-After |
| HTTP 500 | 视情况   | 有限重试           |
| 参数错误     | 否     | 修复参数           |
| 权限错误     | 否     | 检查权限           |
| 业务校验失败   | 通常否   | 进入业务异常分支       |
| 模型输出格式错误 | 可有限重试 | 重新生成或结构化解析     |

## **8.2 Timeout：超时控制**

不同类型的任务应该有不同的超时策略：

```
LLM Call
    -> Model Timeout

Tool Call
    -> Tool Timeout

Subgraph
    -> Subgraph Timeout

External API
    -> HTTP Timeout

Entire Workflow
    -> Workflow Deadline
```

特别注意：

节点级 Timeout 不等于完整的分布式任务截止时间。

企业级 Agent 应当同时考虑：

- 单次调用超时。
- 整个任务执行期限。
- 异步任务最大运行时间。
- 用户审批等待期限。
- 资源占用限制。

## **8.3 Error Handling：异常分类**

建议将异常分成五类：

| 异常类型    | 处理方式                   |
| ------- | ---------------------- |
| 系统瞬时异常  | Retry                  |
| 模型可修复异常 | 将错误写入 State，让 Agent 修正 |
| 业务规则异常  | 进入业务处理分支               |
| 需要用户处理  | Interrupt              |
| 未知异常    | 记录日志并向上抛出              |

例如：

```
def tool_node(state):    try:        result = execute_tool(state["tool_call"])        return {            "tool_result": result,            "error": None        }    except TemporaryError as e:        raise e    except BusinessError as e:        return {            "error": str(e),            "status": "business_failed"        }
```

注意这里的异常处理只是示例。具体应该区分哪些异常由 Retry Policy 自动处理，哪些异常需要节点内部捕获。

## **8.4 Checkpoint：故障恢复**

Checkpoint 的价值不只是保存聊天记录。

它还可以用于恢复执行。

例如：

```
任务执行
   |
   v
Node A
   |
   v
Checkpoint A
   |
   v
Node B
   |
   v
Checkpoint B
   |
   v
Node C
   |
   X
进程异常
   |
   v
恢复运行
   |
   v
从可恢复的执行位置继续
```

但有一个非常重要的工程问题：

**Checkpoint 不等于外部副作用自动回滚。**

例如：

1. Agent 调用了退款 API。
2. 退款已经成功。
3. 服务在写入后续状态之前崩溃。
4. 恢复后可能再次执行退款 API。

因此，必须在业务 Tool 层实现：

- 幂等键。
- 操作流水号。
- 业务状态查询。
- 去重机制。
- 补偿逻辑。

## **8.5 Saga：补偿事务**

对于跨多个外部系统的长流程，可以引入 Saga 思想。

例如：

```
创建订单
   |
   v
扣减库存
   |
   v
扣减账户余额
   |
   v
创建物流任务
```

如果创建物流任务失败：

```
物流创建失败
     |
     v
退还账户余额
     |
     v
恢复库存
     |
     v
取消订单
```

LangGraph 可以通过状态和条件路由组织正向流程和补偿流程，但 Saga 的事务语义、补偿规则和一致性保障需要由应用层实现。

## **8.6 Recursion Limit：循环次数控制**

Agent 可能出现：

```
LLM
 |
 v
Tool
 |
 v
LLM
 |
 v
Tool
 |
 v
LLM
 |
 v
...
```

如果没有合理的终止条件，就可能无限循环。

可以通过：

- Graph Recursion Limit。
- State 中的 retry_count。
- 最大工具调用次数。
- 最大任务预算。
- 最大执行时长。
- 任务完成条件。

例如：

```
config = {    "recursion_limit": 30}
```

但不要只依赖 recursion_limit。

因为它是图执行层的限制，不等于所有业务操作都已经设置了资源预算。

## **8.7 Fault Tolerance：可靠性架构**

建议形成完整的故障处理体系：

**Node 执行**

**异常分类**

**瞬时异常**

Retry / Backoff

**模型异常**

反馈错误并修正

**业务异常**

Fallback / 补偿

**人工异常**

Interrupt / Resume

**Checkpoint + Trace + 任务状态恢复**

官方文档：[Fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance?utm_source=chatgpt.com)。

# **九、Streaming & Observability：流式输出与可观测性**

LangGraph 的运行过程是由多个 Node、Edge 和工具调用组成的。

因此，生产环境不能只看最终回答。

## **9.1 Streaming：流式事件**

LangGraph 提供多种 Streaming Mode。

常见模式：

| Mode       | 主要作用            |
| ---------- | --------------- |
| `values`   | 输出完整 State      |
| `updates`  | 输出各节点 State 更新  |
| `messages` | 输出模型消息及 Token 流 |
| `custom`   | 输出自定义事件         |
| `debug`    | 输出更详细的调试信息      |

例如：

```
for chunk in graph.stream(    {"messages": [("user", "帮我查询订单")]},    stream_mode="updates",):    print(chunk)
```

### **为什么要关注 Streaming？**

因为企业应用需要向用户展示执行进度：

```
正在识别用户意图...
       |
       v
正在查询订单...
       |
       v
正在检查物流信息...
       |
       v
正在生成回答...
       |
       v
任务完成
```

不同事件应该被转换成前端可以理解的业务事件。

不要把内部 State 和所有模型推理内容直接展示给用户。

## **9.2 Streaming 与前端交互**

可以设计统一的事件协议：

```
{
  "event": "node_completed",
  "run_id": "run_001",
  "node": "retrieve_order",
  "status": "success",
  "data": {
    "order_id": "order_001"
  }
}
```

常见事件：

- `task_started`
- `node_started`
- `node_completed`
- `tool_started`
- `tool_completed`
- `subagent_started`
- `subagent_completed`
- `approval_required`
- `task_completed`
- `task_failed`

这些是推荐的应用层事件协议，不是 LangGraph 原生事件名称。

## **9.3 LangSmith：Trace 与调试**

LangSmith 是 LangChain 生态中非常重要的可观测平台。

可以追踪：

- Graph 执行过程。
- Node 执行。
- LLM 调用。
- Tool 调用。
- Subgraph 执行。
- Token 使用。
- 输入输出。
- 执行耗时。
- 错误信息。

例如：

```
Agent Run
    |
    +-- Intent Router
    |
    +-- Order Subgraph
    |      |
    |      +-- Query Order
    |      |
    |      +-- Query Logistics
    |
    +-- Generate Response
    |
    +-- Final Output
```

通过 Trace 可以定位：

- 为什么路由错误？
- 为什么重复调用工具？
- 哪个节点耗时最长？
- 哪个模型调用消耗最高？
- 哪个 Subgraph 失败？
- 哪个步骤出现了异常？

官方文档：[LangSmith Observability](https://docs.langchain.com/langsmith/observability?utm_source=chatgpt.com)。

## **9.4 Evaluation：Agent 评估**

Agent 不能只评估最终回答是否正确。

还需要评估整个执行过程。

建议从五个层面设计：

| 评估层  | 指标                                  | 评估内容           |
| ---- | ----------------------------------- | -------------- |
| 模型层  | Accuracy、Structured Output Validity | 模型推理与结构化输出     |
| 路由层  | Routing Accuracy                    | 是否选择正确业务 Agent |
| 工具层  | Tool Selection、Tool Success         | 工具选择和执行正确性     |
| 工作流层 | Task Success Rate                   | 是否完成整个业务任务     |
| 系统层  | Latency、Cost、Reliability            | 性能、成本、稳定性      |

还可以增加：

- 多轮任务完成率。
- HITL 触发准确率。
- Subagent 委派准确率。
- 任务重复执行率。
- 无效工具调用比例。
- 检索证据充分性。
- 最终答案事实正确率。

### **Offline Evaluation**

上线前使用固定数据集测试：

- 任务是否完成。
- 路由是否正确。
- 工具是否正确调用。
- 最终答案是否符合预期。

### **Online Evaluation**

生产环境中持续观察：

- 用户满意度。
- 任务失败率。
- 异常调用。
- 响应延迟。
- 成本变化。
- 用户人工纠正情况。

LangSmith 的 Evaluation 支持离线 Benchmark、Unit Test、Regression Test，以及线上监控和异常检测。

[image](https://www.google.com/s2/favicons?domain=https://docs.langchain.com\&sz=32)

Docs by LangChain



# **十、Deployment：部署和生产运行架构**

LangGraph 的部署需要区分两个层次：

- LangGraph Library：负责构建和运行 Graph。
- LangGraph Agent Server：负责将 Graph 作为生产服务运行。

## **10.1 Library：本地运行**

最简单的方式：

```
graph = builder.compile()result = graph.invoke(    {"messages": []})
```

适合：

- 本地开发。
- 功能验证。
- 单元测试。
- 简单脚本执行。

但它不等于完整的生产服务。

## **10.2 LangGraph CLI：项目管理与部署**

可以通过 LangGraph CLI 管理项目和本地开发服务。

项目通常包含：

```
my-agent/
│
├── langgraph.json
├── requirements.txt
│
├── src/
│   ├── agent.py
│   ├── state.py
│   ├── nodes.py
│   ├── tools.py
│   └── graph.py
│
└── tests/
    ├── test_graph.py
    └── test_nodes.py
```

配置文件负责声明 Graph 入口、依赖和环境变量等。

## **10.3 Agent Server：服务化运行**

Agent Server 将 Graph 包装为可通过 API 调用的服务。

典型能力：

- Thread 管理。
- Run 管理。
- Assistant 配置。
- Streaming。
- Checkpoint 管理。
- Store。
- Background Runs。
- Cron。
- 用户和权限相关管理能力（依部署方案而定）。

可以理解为：

```
            Client / Frontend
                    |
                    v
               API Gateway
                    |
                    v
               Agent Server
                    |
         +----------+----------+
         |          |          |
         v          v          v
      Thread       Run      Assistant
         |          |          |
         +----------+----------+
                    |
                    v
               Graph Runtime
                    |
         +----------+----------+
         |          |          |
         v          v          v
      Checkpoint   Store     Streaming
         |
         v
     PostgreSQL
```

在托管或自托管 Agent Server 的数据平面中，还可能使用 Redis 做 Worker 通信、取消请求和流式事件传递；PostgreSQL 用于存储 Thread、Run、Assistant、长期记忆和默认 Checkpoint 数据。具体取决于部署模式。

[image](https://www.google.com/s2/favicons?domain=https://docs.langchain.com\&sz=32)

Docs by LangChain+1



## **10.4 Assistant：Graph 与配置分离**

这是 LangGraph 部署体系中很值得学习的一项设计。

一个 Graph 可以对应多个 Assistant。

例如：

```
同一个客服 Graph
      |
      +-- Assistant A
      |      +-- GPT 模型
      |      +-- 售后 Prompt
      |
      +-- Assistant B
      |      +-- Qwen 模型
      |      +-- 订单 Prompt
      |
      +-- Assistant C
             +-- Claude 模型
             +-- 企业专属 Prompt
```

Assistant 可以保存运行时配置，例如：

- Model。
- Prompt。
- Tools。
- 其他 Context 参数。

因此，不需要为每个模型或业务配置都复制一套 Graph 代码。

还可以通过 Assistant Version 管理配置版本和回滚。

官方文档：[Manage Assistants](https://docs.langchain.com/langsmith/configuration-cloud?utm_source=chatgpt.com)。

[image](https://www.google.com/s2/favicons?domain=https://docs.langchain.com\&sz=32)

Docs by LangChain



## **10.5 企业生产部署建议**

| 领域            | 推荐设计                         |
| ------------- | ---------------------------- |
| API 网关        | FastAPI / API Gateway        |
| Agent Runtime | LangGraph                    |
| Graph 持久化     | PostgreSQL Checkpointer      |
| 长期记忆          | LangGraph Store              |
| 缓存            | Redis                        |
| 任务队列          | 独立异步任务系统或 Agent Server       |
| 模型服务          | vLLM / 云模型 API               |
| 工具接入          | Tool / MCP                   |
| 代码执行          | 独立 Sandbox                   |
| 可观测性          | LangSmith / OpenTelemetry    |
| 日志            | ELK / Loki                   |
| 监控            | Prometheus / Grafana         |
| 评估            | LangSmith Evaluation + 自建评测集 |

注意：这些是企业架构建议，不代表 LangGraph 安装包会自动提供所有组件。

# **十一、LangGraph 与 DeepAgents：Harness 能力对照**

前面已经分别分析了两者，现在做一个横向比较。

这是研究不同 Harness 时非常有价值的一张表。

| 设计领域        | LangGraph                     | DeepAgents               |
| ----------- | ----------------------------- | ------------------------ |
| 核心定位        | Runtime / Graph Orchestration | Agent Harness            |
| Agent Loop  | 自定义或使用预置 Agent                | 已封装通用 Agent Loop         |
| 任务规划        | 自行实现 Todo / Planner           | 内置 Todo 工具               |
| 多 Agent     | Graph / Subgraph / Supervisor | 内置 Subagent 能力           |
| 并行任务        | Send / Fan-out / Fan-in       | Subagent 等封装能力           |
| 上下文管理       | State / Messages / Middleware | 进一步封装上下文能力               |
| 文件系统        | 需要自行集成                        | 内置虚拟文件系统                 |
| Backend     | Checkpointer / Store 等抽象      | 额外提供文件 Backend           |
| Skills      | 可以自行实现                        | 内置 Skills 支持             |
| Memory      | Checkpointer + Store          | 结合 LangGraph 持久化能力提供记忆接口 |
| Sandbox     | 需要自行集成                        | 提供 Sandbox 集成能力          |
| Interpreter | 需要自行集成或扩展                     | 提供 Interpreter 集成方案      |
| HITL        | 原生 Interrupt                  | 封装并组合相关能力                |
| Middleware  | Agent / Graph 扩展机制            | 进一步提供 Harness Middleware |
| 模型适配        | 通过 LangChain Model 等配置        | 额外提供 Harness Profiles    |
| 可观测性        | LangSmith                     | LangSmith                |
| 部署          | Agent Server / 自行部署           | SDK 或托管方案                |

**最重要的区别：**

LangGraph 让你能够设计自己的 Harness；DeepAgents 则已经替你实现了一部分通用 Harness 能力。

因此，如果你要做企业级自定义 Agent 平台：

- 需要高度自由的业务工作流，重点研究 LangGraph。
- 需要快速构建通用长任务 Agent，重点研究 DeepAgents。
- 需要开发自己的 Agent Runtime / Harness，可以将 LangGraph 作为底层执行引擎，再自行封装 Skills、Memory、Tool Governance、Filesystem 和 Sandbox。

# **十二、基于 LangGraph 构建自己的 Harness：推荐架构**

结合前面的设计，我建议不要直接把 LangGraph 当成最终的企业 Agent 平台。

更合理的方式是：

**LangGraph 作为底层 Runtime，自行构建一层 Harness，统一管理 Agent、工具、上下文、任务和安全。**

## **12.1 推荐总体架构**

**Application Layer**

客服 Agent · 经营 Agent · 合同 Agent · 运维 Agent

**Custom Agent Harness**

**Agent Registry**

Agent 注册、发现、配置

**Orchestrator**

Supervisor、Router、Planner

**Context Manager**

Memory、Skill、RAG、Summary

**Tool Governance**

MCP、权限、工具路由

**Execution Manager**

任务调度、重试、超时

**Security Manager**

HITL、租户隔离、审批

**LangGraph Runtime**

StateGraph · Node · Edge · Send · Command · Checkpointer

**Infrastructure Layer**

LLM · PostgreSQL · Redis · Vector DB · MCP · Sandbox · Object Storage

自定义 Harness 的建议架构，不是 LangGraph 官方架构。

## **12.2 推荐代码目录结构**

```
agent-platform/
│
├── application/
│   ├── customer_service/
│   ├── contract_review/
│   └── business_analysis/
│
├── harness/
│   │
│   ├── runtime/
│   │   ├── graph_factory.py
│   │   ├── execution_manager.py
│   │   ├── state_manager.py
│   │   └── checkpoint_manager.py
│   │
│   ├── orchestration/
│   │   ├── supervisor.py
│   │   ├── router.py
│   │   ├── planner.py
│   │   ├── task_scheduler.py
│   │   └── delegation.py
│   │
│   ├── agents/
│   │   ├── agent_registry.py
│   │   ├── agent_factory.py
│   │   ├── agent_config.py
│   │   └── subagent_manager.py
│   │
│   ├── context/
│   │   ├── context_builder.py
│   │   ├── context_compressor.py
│   │   ├── context_offloader.py
│   │   └── prompt_manager.py
│   │
│   ├── memory/
│   │   ├── short_term.py
│   │   ├── long_term.py
│   │   ├── memory_extractor.py
│   │   └── memory_retriever.py
│   │
│   ├── skills/
│   │   ├── skill_registry.py
│   │   ├── skill_discovery.py
│   │   ├── skill_loader.py
│   │   └── skill_executor.py
│   │
│   ├── tools/
│   │   ├── tool_registry.py
│   │   ├── tool_router.py
│   │   ├── tool_executor.py
│   │   ├── tool_validator.py
│   │   └── mcp_manager.py
│   │
│   ├── persistence/
│   │   ├── checkpointer.py
│   │   ├── store.py
│   │   └── session_manager.py
│   │
│   ├── security/
│   │   ├── permission_manager.py
│   │   ├── approval_manager.py
│   │   └── tenant_manager.py
│   │
│   ├── middleware/
│   │   ├── auth.py
│   │   ├── logging.py
│   │   ├── retry.py
│   │   └── summarization.py
│   │
│   └── observability/
│       ├── tracing.py
│       ├── metrics.py
│       └── evaluation.py
│
├── infrastructure/
│   ├── llm/
│   ├── database/
│   ├── vectorstore/
│   ├── sandbox/
│   └── object_storage/
│
├── api/
│   ├── agent_api.py
│   └── stream_api.py
│
└── tests/
    ├── unit/
    ├── integration/
    ├── graph/
    └── evaluation/
```

# **十三、从架构师角度总结：LangGraph 最值得学习的 15 个设计思想**

前面介绍的是具体组件，这里进一步抽象成可以迁移到自己 Agent Harness 中的设计思想。

| 序号 | 设计思想        | 对应机制                         | 解决的问题         |
| -- | ----------- | ---------------------------- | ------------- |
| 1  | Graph 化执行   | StateGraph                   | 将复杂任务拆解成可执行流程 |
| 2  | 节点职责分离      | Node                         | 降低业务逻辑耦合      |
| 3  | 动态流程控制      | Conditional Edge / Command   | 根据运行结果动态路由    |
| 4  | 状态集中管理      | State                        | 统一管理执行过程数据    |
| 5  | 状态合并机制      | Reducer                      | 解决并行节点数据更新    |
| 6  | 动态任务调度      | Send                         | 实现运行时任务分发     |
| 7  | Agent 循环执行  | Model / ToolNode             | 实现自主工具调用      |
| 8  | 多 Agent 模块化 | Subgraph                     | 实现业务隔离和复用     |
| 9  | 任务协作        | Supervisor / Handoff         | 实现 Agent 分工   |
| 10 | 短期状态持久化     | Checkpointer                 | 支持执行恢复        |
| 11 | 长期记忆        | Store                        | 支持跨会话数据复用     |
| 12 | 运行时依赖注入     | Runtime Context              | 分离任务状态与运行配置   |
| 13 | 人工干预        | Interrupt / Resume           | 控制高风险操作       |
| 14 | 故障恢复        | Retry / Timeout / Checkpoint | 提升系统可靠性       |
| 15 | 执行可观测       | Streaming / LangSmith        | 支持调试、追踪和评估    |

我认为其中最值得深入研究的是六项：

**第一，StateGraph：将 Agent 执行过程显式化。**

不再依赖模型完全自主地控制所有流程，而是把关键业务步骤、状态变化和执行路径显式组织起来。

**第二，State + Reducer：解决多节点共享状态和并行结果合并。**

这也是 LangGraph 与简单 Chain 编排的一个重要区别。

**第三，Subgraph：实现业务流程模块化。**

把复杂业务拆成独立的子图，既可以复用，也方便独立测试和维护。

**第四，Send：实现动态并行任务分发。**

对于批量检索、批量分析、多文档处理和多 Agent 并行任务尤其重要。

**第五，Checkpoint + Interrupt：实现长周期可恢复执行。**

Agent 可以暂停等待人工审批，在后续继续执行，而不需要从头开始。

**第六，Runtime Context：实现运行状态与外部依赖解耦。**

用户身份、数据库客户端、模型配置和业务权限不应该全部塞进 State。

# **十四、基于 LangGraph 构建 Harness 的实现优先级**

不建议一开始就开发所有模块。可以分成七个阶段。

| 阶段 | 实现模块                          | 目标              |
| -- | ----------------------------- | --------------- |
| P0 | StateGraph、Node、Edge、State    | 构建基础 Runtime    |
| P1 | ToolNode、Router、Agent Loop    | 实现工具调用和自主执行     |
| P2 | Checkpoint、Store、Interrupt    | 实现持久化和人工干预      |
| P3 | Subgraph、Supervisor、Send      | 实现多 Agent 和并行任务 |
| P4 | Context Manager、Skills、Memory | 实现上下文工程         |
| P5 | Middleware、Security、Retry     | 实现企业级控制能力       |
| P6 | Streaming、Tracing、Evaluation  | 实现生产观测和评估       |

## **推荐的 MVP 实现顺序**

1. **第一阶段：基础 Agent Runtime**

   实现 StateGraph、State、Node、Edge、ToolNode，完成一个可执行的 ReAct Agent。
2. **第二阶段：业务流程编排**

   实现 Router、Conditional Edge、Command，完成一个订单查询或智能客服业务。
3. **第三阶段：持久化和人工审批**

   接入 PostgreSQL Checkpointer、Store，实现多轮对话和 Interrupt / Resume。
4. **第四阶段：多 Agent**

   实现 Supervisor、Subgraph、Send，完成多个专业 Agent 的协作。
5. **第五阶段：Harness 扩展**

   自行实现 Skills、Context Manager、Tool Registry、权限管理。
6. **第六阶段：生产可靠性**

   增加 Retry、Timeout、幂等、补偿机制、限流和多租户隔离。
7. **第七阶段：评估与优化**

   接入 LangSmith，建设 Trace、Evaluation、成本和质量监控。

# **十五、建议重点深入阅读的官方文档**

按照你研究 Agent Harness 的目的，我把官方文档分成四个优先级。

**第一优先级：LangGraph 核心 Runtime**

必读

1. [LangGraph Overview](https://docs.langchain.com/oss/python/langgraph/overview?utm_source=chatgpt.com)：整体定位、核心能力。
2. [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api?utm_source=chatgpt.com)：StateGraph、Node、Edge、Reducer、Command。
3. [Pregel](https://docs.langchain.com/oss/python/langgraph/pregel?utm_source=chatgpt.com)：底层执行模型和 Superstep。
4. [Functional API](https://docs.langchain.com/oss/python/langgraph/functional-api?utm_source=chatgpt.com)：函数式工作流编排。
5. [Thinking in LangGraph](https://docs.langchain.com/oss/python/langgraph/thinking-in-langgraph?utm_source=chatgpt.com)：如何设计 State、Node 和业务流程。

**第二优先级：Agent 与多 Agent**

必读

1. [Subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs?utm_source=chatgpt.com)：子图、状态隔离、复用。
2. [Multi-agent Systems](https://docs.langchain.com/oss/python/langchain/multi-agent?utm_source=chatgpt.com)：Router、Supervisor、Handoff、Subagents。
3. [Graph API / Send](https://docs.langchain.com/oss/python/langgraph/graph-api?utm_source=chatgpt.com)：动态分发、并行执行、Map-Reduce。
4. [Tools](https://docs.langchain.com/oss/python/langchain/tools?utm_source=chatgpt.com)：工具定义、模型工具调用。

**第三优先级：上下文与可靠性**

1. [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence?utm_source=chatgpt.com)：Checkpoint、Store、Thread。
2. [Memory](https://docs.langchain.com/oss/python/langgraph/add-memory?utm_source=chatgpt.com)：短期和长期记忆。
3. [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts?utm_source=chatgpt.com)：人工审批和恢复。
4. [Fault Tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance?utm_source=chatgpt.com)：Retry、Timeout、错误恢复。
5. [Context Engineering](https://docs.langchain.com/oss/python/langchain/context-engineering?utm_source=chatgpt.com)：上下文工程设计。

**第四优先级：生产部署与评估**

1. [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming?utm_source=chatgpt.com)：事件流、Token 流和 State 更新。
2. [LangSmith Observability](https://docs.langchain.com/langsmith/observability?utm_source=chatgpt.com)：Trace 和调试。
3. [LangSmith Evaluation](https://docs.langchain.com/langsmith/evaluation?utm_source=chatgpt.com)：评估体系。
4. [Deployment](https://docs.langchain.com/langsmith/deployment?utm_source=chatgpt.com)：生产部署。
5. [LangGraph CLI](https://docs.langchain.com/langsmith/cli?utm_source=chatgpt.com)：项目运行和部署工具。

注：官方文档会持续调整目录和 API，实际开发时应以当前安装版本的 Python API 为准。

# **十六、最终总结：LangGraph 的 Harness 设计到底解决了什么问题？**

我认为可以用一句话概括：

**LangGraph 通过有状态的图执行模型，将 Agent 的推理、工具调用、任务调度、状态持久化、人工干预和故障恢复统一到一个可编排的 Runtime 中。**

从架构角度看，可以归纳为六大能力：

**1. 执行编排能力**

StateGraph · Node · Edge · Command · Reducer

解决复杂 Agent 的流程控制和状态流转。

**2. 多 Agent 协作能力**

Supervisor · Router · Subgraph · Send

解决专业分工、任务委派、并行处理和结果汇总。

**3. 上下文与记忆能力**

State · Messages · Checkpoint · Store

解决当前任务状态、跨轮对话和长期信息管理。

**4. 安全与人工控制能力**

Interrupt · Resume · Tool Approval

解决高风险操作的审批和执行控制。

**5. 可靠性能力**

Retry · Timeout · Checkpoint · Recovery

解决长任务执行过程中的失败、重试和恢复。

**6. 可观测与生产运行能力**

Streaming · LangSmith · Agent Server

解决运行过程追踪、线上监控、评估和部署。

## **对比 DeepAgents，最应该理解的架构差异**

我建议最终形成这样的认知：

| 研究维度 | DeepAgents                             | LangGraph                          |
| ---- | -------------------------------------- | ---------------------------------- |
| 研究重点 | Harness 能力如何封装                         | Runtime 如何实现                       |
| 关注核心 | Skills、Filesystem、Subagents、Middleware | StateGraph、Reducer、Send、Checkpoint |
| 设计视角 | Agent 如何完成复杂任务                         | Agent 如何被组织、执行和控制                  |
| 扩展方式 | 扩展 Harness 组件                          | 组合 Graph 原语                        |
| 二次开发 | 定制通用 Agent 能力                          | 构建自定义执行框架                          |

**如果你的目标是研究并最终构建自己的 Agent Harness，我建议采用这样的学习路线：**

```
LangGraph
   |
   v
理解 Graph Runtime
   |
   v
理解 State / Reducer / Checkpoint
   |
   v
理解 Supervisor / Subgraph / Send
   |
   v
理解 Context Engineering
   |
   v
研究 DeepAgents 的封装方式
   |
   v
研究 Claude Code / Codex 的执行机制
   |
   v
设计自己的 Agent Harness
```

最后强调一个关键点：**不要把 Harness 等同于 LangGraph，也不要把 LangGraph 等同于 Harness。**

LangGraph 是构建 Harness 的重要基础设施之一。真正完整的企业级 Harness，还需要自行解决 Skill 管理、工具治理、上下文外置、权限、安全沙箱、任务预算、评估和版本管理等问题。

这也是从“会使用 LangGraph 开发 Agent”进阶到“能够设计 Agent Runtime 和 Harness 架构”的关键一步。