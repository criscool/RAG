# RAG 系统开发文档

> 版本：v2.1（FastAPI 后端明确落地）  
> 日期：2026-07-02  
> 目标：基于市面成熟方案，构建一个可落地、可迭代、可评估的 **AutoGen 多 Agent 编排 + FastAPI 后端**的 RAG 系统

## 变更说明
- **v2.1**：明确后端框架为 **FastAPI 0.115+**；新增 4.9 节完整展开后端服务设计（路由分层、SSE 流式对接 AutoGen、依赖注入、异步任务、中间件、部署）；细化 `src/api/` 目录结构
- **v2.0**：编排层由 LlamaIndex 独立编排 → AutoGen v0.4+ 多 Agent 编排 + LlamaIndex 作为检索能力单元；引入四个核心 Agent；新增 4.7 多 Agent 协作设计

---

## 一、项目概述

### 1.1 什么是 RAG
RAG（Retrieval-Augmented Generation，检索增强生成）通过在 LLM 生成回答前，先从外部知识库中检索相关内容作为上下文，从而解决 LLM 的三大痛点：

- **幻觉**：LLM 编造事实
- **知识时效性**：训练数据存在截止时间
- **私域知识缺失**：LLM 不了解企业内部/个人专有资料

### 1.2 系统目标
- 支持多格式文档（PDF、Word、Markdown、HTML、图片、代码等）的接入
- 提供高召回、高精度的检索能力（Hybrid Search + Rerank）
- 输出结构化、可溯源（带引用）的回答
- 具备评估、监控、迭代闭环
- 可从「单机原型」平滑升级到「多租户生产系统」

### 1.3 典型应用场景
- 企业知识库问答
- 客服/售后智能助手
- 代码库/API 文档助手
- 个人第二大脑
- 法律/医疗/金融等领域垂直问答

---

## 二、系统架构

### 2.1 整体架构（分层视图）

```
┌─────────────────────────────────────────────────────────────┐
│  接入层    Web UI / API / SDK / IM 机器人                     │
├─────────────────────────────────────────────────────────────┤
│  应用层    对话管理 · 会话记忆 · 权限控制 · 引用渲染             │
├─────────────────────────────────────────────────────────────┤
│  编排层    AutoGen Team (v0.4+)                              │
│           Coordinator · Retriever · Critic · Writer          │
├─────────────────────────────────────────────────────────────┤
│  能力层    Embedding · LLM · Rerank · OCR · Parser            │
│           （以 Tool / FunctionCall 形式暴露给 Agent）           │
├─────────────────────────────────────────────────────────────┤
│  存储层    Vector DB · BM25 Index · Doc Store · Cache · Meta  │
├─────────────────────────────────────────────────────────────┤
│  数据层    Loader → Cleaner → Chunker → Enricher → Indexer    │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 两条核心流水线

**① 离线索引流水线（Indexing Pipeline）**
```
文档源 → 加载 → 解析 → 清洗 → 分块 → 元数据抽取 →
Embedding → 向量库 + BM25 索引 + 文档库
```

**② 在线查询流水线（Query Pipeline，AutoGen 编排）**
```
用户 Query
   ↓
CoordinatorAgent（GroupChatManager）
   ├─→ RetrieverAgent  ─── tools ──> hybrid_search / rerank
   ├─→ CriticAgent     ─── 评估上下文质量，决定是否 re-retrieve
   └─→ WriterAgent     ─── tools ──> llm_generate / cite
   ↓
带引用回答（流式）
```

---

## 三、技术选型（成熟方案对比）

### 3.1 编排框架

本项目**编排层强制选定 AutoGen v0.4+**，其余框架仅作为对比参考。

| 框架 | 定位 | 在本项目中的角色 |
|------|------|------------------|
| **AutoGen v0.4+** | 多 Agent 事件驱动编排（Microsoft） | ⭐ **顶层编排** |
| LlamaIndex | RAG 能力库（loader/chunker/retriever/reranker） | 作为**检索能力单元**，通过 Tool 暴露给 Agent |
| LangGraph | 状态图编排（可选替代） | 不采用（本项目决策使用 AutoGen） |
| LangChain | 通用 LLM 应用框架 | 仅在需要个别集成时借用 |
| Haystack | 企业级 pipeline | 不采用 |

#### 为什么用 AutoGen（在本项目语境下）

- **多角色分工清晰**：Retriever / Critic / Writer 天然对应 AutoGen 的 Agent 模型
- **v0.4+ 架构升级**：异步、事件驱动、消息总线，比 v0.2 更适合生产
- **协作模式内置**：`RoundRobinGroupChat` / `SelectorGroupChat` / `Swarm` 覆盖大部分 RAG 编排场景
- **可视化调试**：AutoGen Studio 直观查看多 Agent 消息流
- **可扩展**：Agent 可以横向增加（如 SQLAgent、WebSearchAgent）而不改动主线

#### AutoGen 用于 RAG 的最佳实践（重要）

> ⚠️ 不要把整个 RAG 全塞进 Agent 对话。以下是分层原则：

1. **能力层（Tool）**：稳定、确定性的调用（`hybrid_search`、`rerank`、`llm_call`）用普通函数实现，注册为 Agent 的工具
2. **编排层（Agent）**：只在需要「判断/协作/反思」时用 Agent；简单线性流程直接走 Tool 链
3. **Agent 数量克制**：MVP 阶段 2 个 Agent（Retriever + Writer）够用；复杂场景再加 Critic、Coordinator
4. **强制终止条件**：为每个 GroupChat 设置 `max_turns` 和 `termination_condition`，防止 Agent 无限对话
5. **确定性优先**：能用规则/代码解决的，不交给 Agent 决策（成本 + 稳定性双输）

### 3.2 向量数据库

| 数据库 | 类型 | 优势 | 场景 |
|--------|------|------|------|
| **Qdrant** | 开源 (Rust) | 性能强、Payload 过滤好、云原生 | ⭐ 中小规模生产首选 |
| **Milvus** | 开源 (Go/C++) | 亿级向量、分布式 | 超大规模 |
| **pgvector** | Postgres 扩展 | 无需新组件、事务能力 | 已有 PG，规模 < 千万 |
| Weaviate | 开源 | Hybrid Search 内置好 | 需要内置混合检索 |
| Chroma | 开源，本地 | 极简，适合原型 | 本地开发/Demo |
| Pinecone | SaaS | 免运维 | 云上，预算充足 |

**推荐**：本地开发用 `Chroma`；生产用 `Qdrant`（自建）或 `pgvector`（已有 PG）。

### 3.3 Embedding 模型

| 模型 | 维度 | 特点 | 备注 |
|------|------|------|------|
| **bge-m3**（智源开源） | 1024 | 多语言、多粒度、支持稀疏+密集+多向量 | ⭐ 中文首选 |
| **bge-large-zh-v1.5** | 1024 | 中文效果好 | 中文场景稳妥 |
| OpenAI text-embedding-3-large | 3072（可截断） | 通用效果强 | 有 API 预算 |
| Voyage-3 / Voyage-large-2 | 1024/1536 | 英文/代码强 | 英文/代码库 |
| jina-embeddings-v3 | 1024 | 支持 late chunking | 长文档 |
| Cohere embed-v3 | 1024 | 多语言强 | 需 Cohere 生态 |

**推荐**：中文优先 `bge-m3`（同时给 dense + sparse），英文优先 `text-embedding-3-large` 或 `voyage-3`。

### 3.4 Rerank 模型

| 模型 | 特点 |
|------|------|
| **bge-reranker-v2-m3** | 开源、中文强、可本地部署 ⭐ |
| Cohere Rerank v3 | SaaS，效果稳，多语言 |
| jina-reranker-v2 | 开源，速度快 |

**推荐**：本地部署选 `bge-reranker-v2-m3`；有预算/低延迟需求选 Cohere。

### 3.5 LLM（生成模型）

| 模型 | 定位 |
|------|------|
| **Claude Opus 4.8 / Sonnet 5** | 复杂推理、长上下文（200K+）、引用能力强 ⭐ |
| GPT-4o / o-series | 通用能力均衡 |
| Gemini 2.x Pro | 超长上下文（1M+）、多模态 |
| Qwen2.5-72B / DeepSeek-V3 | 开源自部署，中文优秀 |

**推荐**：外部 API 用 Claude Sonnet 5（性价比高）；私有化用 Qwen2.5-72B-Instruct 或 DeepSeek-V3。

### 3.6 文档解析

| 工具 | 场景 |
|------|------|
| **MinerU** | 复杂 PDF（含公式、表格），中文文档 ⭐ |
| **Docling**（IBM） | 通用文档解析，结构保留好 |
| Unstructured | 通用多格式，社区大 |
| LlamaParse | 复杂 PDF，SaaS |
| PyMuPDF / pdfplumber | 简单 PDF |
| Marker | PDF→Markdown，速度快 |

**推荐**：中文复杂 PDF 用 `MinerU`；混合格式用 `Docling` 或 `Unstructured`。

### 3.7 推荐技术栈总览（本项目默认）

| 层次 | 选型 |
|------|------|
| 语言 | Python 3.11+ |
| **编排（顶层）** | **AutoGen v0.4+（`autogen-agentchat` + `autogen-core` + `autogen-ext`）** |
| 编排（可视化） | AutoGen Studio（开发调试用） |
| RAG 能力库 | LlamaIndex（loader / chunker / retriever / reranker 作为 Tool） |
| API 网关 | **FastAPI 0.115+ + Uvicorn (uvloop/httptools)** |
| SSE 流式 | `sse-starlette` |
| 异步任务 | Arq（Redis 队列） |
| 请求校验 | Pydantic v2 |
| 认证/限流 | `fastapi-users` + `slowapi` / `fastapi-limiter` |
| 向量库 | Qdrant（生产）/ Chroma（开发） |
| 关键词检索 | Elasticsearch 或 内置 BM25 |
| Embedding | bge-m3 |
| Rerank | bge-reranker-v2-m3 |
| LLM（Agent 后端） | Claude Sonnet 5（默认）/ 本地 Qwen2.5-72B（通过 OpenAI 兼容接口接入 AutoGen） |
| LLM 客户端 | `autogen-ext[openai]` / `autogen-ext[anthropic]` |
| 解析 | MinerU + Docling |
| 关系库 | PostgreSQL |
| 缓存 | Redis |
| 消息/持久化 | AutoGen 内置 `MessageContext` + 自定义 Postgres store |
| 评估 | RAGAS + Langfuse（Agent 消息全链路追踪） |
| 前端 | Next.js + Vercel AI SDK |
| 部署 | Docker Compose（起步）→ K8s（规模化） |

---

## 四、核心模块设计

### 4.1 文档接入（Ingestion）

**支持来源**
- 本地上传：PDF / Word / Markdown / TXT / HTML / 图片 / 代码
- 在线拉取：URL、Notion、飞书、Confluence、GitHub
- 增量同步：Webhook / 定时轮询 / 文件系统监听

**流程**
```
Upload → 计算 Hash 去重 → 存原始文件 → 提交解析任务（异步队列）
     → 解析产出结构化 Markdown → 分块 → 向量化 → 入库
```

**关键点**
- 幂等：以文件 Hash 作为主键，避免重复索引
- 版本：文档更新时保留历史版本，支持"某时间点"检索
- 异步：用 Celery / Arq / Dramatiq 处理长任务，避免阻塞 API

### 4.2 分块策略（Chunking）

分块直接决定召回上限，市面成熟策略如下：

| 策略 | 说明 | 适用 |
|------|------|------|
| **递归字符分割** | 按段落→句子→字符递归 | 通用默认 |
| **语义分块** | 相邻句子 Embedding 相似度断句 | 长文档、章节不清晰 |
| **父子分块 (small-to-big)** | 小块检索、大块喂 LLM | ⭐ 强烈推荐 |
| **Contextual Retrieval** | 每个 chunk 前加"这段属于XX，上下文是YY"的摘要（Anthropic 2024） | ⭐ 显著提升召回 |
| **Late Chunking** | 先整篇 embedding 再切片池化 | 长文档，jina-v3 支持 |
| **结构化分块** | 按标题层级切、按表格/代码块切 | Markdown、代码 |

**推荐配置**
- 默认：递归分割，chunk_size=512 tokens，overlap=64
- 长文档：语义分块 + 父子分块（父 2000，子 400）
- 生产：加 Contextual Retrieval（对每个 chunk 用小模型生成 50~100 token 的上下文前缀）

### 4.3 元数据与索引

每个 chunk 至少携带：
```json
{
  "chunk_id": "uuid",
  "doc_id": "uuid",
  "doc_title": "...",
  "source": "notion://...",
  "section_path": ["Chapter1", "1.2"],
  "page": 12,
  "created_at": "...",
  "author": "...",
  "tags": ["财务", "2025Q4"],
  "acl": ["group:finance"]     // 权限控制
}
```

用于：
- 检索时按标签/时间/权限过滤（`payload filter`）
- 生成回答时展示引用来源
- 增量更新时快速定位

### 4.4 检索策略（Retrieval）

**混合检索（Hybrid Search）**：稠密向量 + 稀疏（BM25 / SPLADE）并联，用 RRF（Reciprocal Rank Fusion）融合。

```
Query → [Dense Retrieval Top-K1]
      → [BM25 Retrieval Top-K2]   ── RRF ──> Top-N
      → [可选：知识图谱 / SQL / 其他]
```

**Query 增强技巧**（按需选用）

| 技巧 | 作用 | 代价 |
|------|------|------|
| **HyDE** | LLM 先生成假想答案，再用它检索 | +1 次 LLM 调用 |
| **Multi-Query** | 让 LLM 改写出多个变体 Query | +1 次 LLM 调用 |
| **Query 分类路由** | 判断是聊天/RAG/SQL/工具调用 | +1 次小模型调用 |
| **Query 分解** | 复杂问题拆子问题分别检索 | 适合多跳 |
| **Step-Back Prompting** | 抽象一个更泛的问题一起检索 | 适合概念性问题 |

### 4.5 Rerank（重排）

一阶段召回 Top-50~100，用 cross-encoder rerank 精排到 Top-5~10 喂给 LLM。

**收益**：一般能带来 20~40% 的 EM/命中率提升，是性价比最高的一步。

### 4.6 上下文组装与生成（Writer Agent）

**Prompt 模板（示例，注入到 `WriterAgent` 的 system_message）**
```
你是一名严谨的助手。请仅根据下面提供的资料回答用户问题。
- 若资料中没有答案，请明确说"资料中未提及"，不要编造。
- 引用时用 [数字] 标注，对应下方来源列表。
- 回答需简洁、结构化。

【资料】
[1] {chunk_1}
[2] {chunk_2}
...

【用户问题】
{query}

【回答】
```

**关键工程点**
- 上下文长度控制：按 token 预算裁剪，长文档摘要压缩
- 引用回填：LLM 输出 `[1][3]` 后，前端渲染时替换成可跳转的锚点
- 流式返回：AutoGen v0.4 的 `on_messages_stream()` → `SSE`，首 token 越快越好
- Tool Use：`WriterAgent` 可携带 `cite_source()`、`format_answer()` 等工具

### 4.7 多 Agent 协作设计（AutoGen）

#### 4.7.1 Agent 角色定义

| Agent | 类型 | 职责 | 携带工具（Tools） |
|-------|------|------|-------------------|
| **CoordinatorAgent** | `SelectorGroupChatManager` 或自定义 | 决定下一步该哪个 Agent 说话；处理终止条件 | 无（纯路由） |
| **RetrieverAgent** | `AssistantAgent` | Query 理解 / 改写 / 触发检索 / 决定是否多轮检索 | `hybrid_search(query, top_k)`、`rewrite_query(q)`、`multi_query_expand(q)` |
| **CriticAgent** | `AssistantAgent` | 评估检索到的上下文是否足够回答；给出改进建议或触发再检索 | `score_context(query, ctxs) -> float`、`suggest_refinement()` |
| **WriterAgent** | `AssistantAgent` | 基于已批准的上下文生成带引用的最终答案 | `generate_answer(query, ctxs)`、`format_citations()` |
| **（可选）SQLAgent** | `AssistantAgent` | 处理结构化数据查询 | `run_sql(sql)` |
| **（可选）WebSearchAgent** | `AssistantAgent` | 上下文不足时的兜底外部搜索 | `web_search(q)` |

#### 4.7.2 协作模式：分阶段选用

| 阶段 | 模式 | AutoGen 类 | 说明 |
|------|------|-----------|------|
| **MVP** | 双 Agent 顺序 | `RoundRobinGroupChat`(Retriever, Writer) | 最简，跑通端到端 |
| **进阶** | 三 Agent + 选择器 | `SelectorGroupChat`(Retriever, Critic, Writer) | Critic 判断是否 re-retrieve |
| **完整** | 四 Agent + Coordinator | `SelectorGroupChat` + 自定义 selector | Coordinator 精细控制流转 |
| **多源** | Swarm / 层次化 | `Swarm` 或嵌套 Team | 加入 SQL / Web 兜底 |

#### 4.7.3 典型消息流（进阶模式）

```
User: "2025 Q4 我们财务口径下的坏账率是多少？"
  │
  ▼
[Coordinator] → 选 Retriever
[Retriever]  → 调用 rewrite_query → "2025 Q4 坏账率 财务口径"
             → 调用 hybrid_search → 返回 Top-10 chunks
             → 发送: "已检索到 10 个上下文，请评审"
  │
  ▼
[Coordinator] → 选 Critic
[Critic]     → 调用 score_context → 0.62（低于阈值 0.75）
             → 发送: "上下文相关性不足，建议补充'2025 Q4 拨备'关键词"
  │
  ▼
[Coordinator] → 再次选 Retriever
[Retriever]  → 二次检索
             → 发送: "已更新上下文（Top-8）"
  │
  ▼
[Coordinator] → 选 Critic
[Critic]     → score = 0.86 ✅
             → 发送: "上下文可用，交给 Writer"
  │
  ▼
[Coordinator] → 选 Writer
[Writer]     → 调用 generate_answer → 生成带 [1][2] 引用的答案
             → 发送 TERMINATE 信号
```

#### 4.7.4 关键实现约束

- **`max_turns`**：默认设 8，防止死循环；生产可根据 badcase 调整
- **`termination_condition`**：`TextMentionTermination("TERMINATE") | MaxMessageTermination(8)`
- **共享状态**：通过 `MessageContext` 或外部 store（Redis）传递「当前上下文」，不要让 Agent 反复复述长文本
- **成本控制**：Critic 用小模型（如 Claude Haiku 4.5），Writer 用大模型（Claude Sonnet 5）；`model_client` 按 Agent 分别配置
- **可观测**：所有 Agent 消息接入 Langfuse，绘制消息 DAG

#### 4.7.5 何时不用 Agent（简单场景直接走 Tool 链）

| 场景 | 建议 |
|------|------|
| FAQ 问答（问题结构简单） | 直接 Tool 链（retrieve → rerank → generate），跳过 Critic |
| 高 QPS 场景 | 用 Tool 链 + 缓存，Agent 对话延迟不可接受 |
| 明确的多跳/反思场景 | 才启用完整 Agent Team |

### 4.8 高级 RAG 模式（Agent 化实现）

在 AutoGen 编排下，市面主流的高级 RAG 模式**天然对应到不同的 Agent 组合**：

| 模式 | 在 AutoGen 中的实现 |
|------|--------------------|
| **Self-RAG** | `RetrieverAgent` 增加自评标签；`CriticAgent` 判定"是否需要检索"、"是否有用" |
| **Corrective RAG (CRAG)** | `CriticAgent` 打分 → 低于阈值时切到 `WebSearchAgent` 兜底 |
| **Agentic RAG** | 直接就是本项目默认形态 |
| **GraphRAG** | 增加 `GraphQueryAgent`，能力层挂 Neo4j |
| **HyDE / Multi-Query** | 作为 `RetrieverAgent` 的内部 Tool，不需要新 Agent |

### 4.9 后端服务设计（FastAPI）

后端框架强制选定 **FastAPI 0.115+**（Python 3.11+ 原生 async、Pydantic v2、OpenAPI 自动生成），承担四件事：

1. **对外暴露 REST + SSE 接口**（Query 流式、文档上传、索引管理、会话记忆）
2. **驱动 AutoGen Agent Team**（把 HTTP 请求转换成 Agent 消息流，把 Agent 消息流转换成 SSE 事件）
3. **管理长生命周期资源**（VectorStore、Embedding、Reranker、Agent 模板等 Singleton）
4. **承接异步任务**（文档解析/索引走队列，不阻塞 HTTP）

#### 4.9.1 分层与目录

```
src/api/
├── main.py                     # FastAPI() 实例、生命周期、中间件挂载
├── routers/                    # 按资源拆路由
│   ├── documents.py            # 文档上传/列表/删除
│   ├── indices.py              # 索引状态/重建
│   ├── query.py                # 查询（SSE 流式 + 同步）
│   ├── sessions.py             # 会话管理
│   ├── feedback.py             # 用户点赞/点踩
│   └── health.py               # 健康检查 /healthz /readyz
├── schemas/                    # Pydantic v2 请求/响应模型
├── dependencies/               # 依赖注入（get_vector_store 等）
├── middleware/                 # trace_id / 日志 / 限流 / 认证
├── errors.py                   # 统一异常与响应
└── streaming.py                # AutoGen → SSE 适配器
```

#### 4.9.2 核心接口清单

| Method | Path | 说明 | 响应 |
|--------|------|------|------|
| POST | `/v1/documents` | 上传文档（multipart） | 202 + job_id |
| GET | `/v1/documents` | 列表（分页 + 过滤） | JSON |
| DELETE | `/v1/documents/{id}` | 删除并从索引移除 | 204 |
| GET | `/v1/indices/status` | 索引统计（doc/chunk 数、上次更新） | JSON |
| POST | `/v1/query` | ⭐ 主查询接口，**SSE 流式** | `text/event-stream` |
| POST | `/v1/query/simple` | 同步查询（内部/评估用） | JSON |
| POST | `/v1/sessions` | 新建会话 | JSON |
| GET | `/v1/sessions/{id}` | 拉历史消息 | JSON |
| POST | `/v1/feedback` | 提交反馈 | 204 |
| GET | `/healthz` `/readyz` | K8s 探针 | 200 |

#### 4.9.3 SSE 事件设计（AutoGen 消息流 → 前端）

前端一个连接，能收到多种事件，方便渲染 Agent 消息流：

```
event: retriever.query
data: {"query": "改写后的查询", "rewritten_from": "原查询"}

event: retriever.results
data: {"chunks": [{"id": "...", "score": 0.82, "doc": "...", "page": 12}], "count": 8}

event: critic.score
data: {"score": 0.62, "passed": false, "reason": "上下文缺少财务口径关键词"}

event: writer.token
data: {"delta": "根据"}
event: writer.token
data: {"delta": "资料 [1]"}
...

event: citations
data: {"citations": [{"idx": 1, "doc_id": "...", "page": 12, "snippet": "..."}]}

event: done
data: {"trace_id": "...", "tokens": 348, "latency_ms": 2140}
```

前端只关心 `writer.token` 和 `citations` 就能渲染答案；调试模式下展示所有事件形成"Agent 思考过程"面板。

#### 4.9.4 AutoGen 与 FastAPI 集成的关键实现

**核心难点**：AutoGen v0.4 的 `Team.run_stream()` 是 `AsyncIterator[BaseAgentEvent | BaseChatMessage | TaskResult]`，需要适配成 SSE 事件。

```python
# src/api/streaming.py
from typing import AsyncIterator
from autogen_agentchat.messages import (
    ModelClientStreamingChunkEvent,
    ToolCallExecutionEvent,
    TextMessage,
)
from autogen_agentchat.base import TaskResult

async def team_to_sse(stream) -> AsyncIterator[dict]:
    async for msg in stream:
        if isinstance(msg, ModelClientStreamingChunkEvent) and msg.source == "writer":
            yield {"event": "writer.token", "data": {"delta": msg.content}}
        elif isinstance(msg, ToolCallExecutionEvent):
            yield {"event": f"{msg.source}.tool", "data": {"name": msg.name, "result": ...}}
        elif isinstance(msg, TextMessage) and msg.source == "critic":
            yield {"event": "critic.score", "data": _parse_critic(msg.content)}
        elif isinstance(msg, TaskResult):
            yield {"event": "done", "data": {"stop_reason": msg.stop_reason}}
```

```python
# src/api/routers/query.py
from fastapi import APIRouter, Depends
from sse_starlette.sse import EventSourceResponse

router = APIRouter()

@router.post("/query")
async def query(
    req: QueryRequest,
    team = Depends(get_query_team),      # 每请求一个 Team 实例
    trace = Depends(get_trace_context),
):
    stream = team.run_stream(task=req.query)
    return EventSourceResponse(team_to_sse(stream), ping=15)
```

**要点**
- 用 `sse-starlette` 而不是手写 `StreamingResponse`，它处理好了心跳、断连、编码
- **Agent Team 每请求一实例**：AutoGen Agent 内部有状态（消息历史），跨请求复用会串数据；但 `model_client`、`tools`、`vector_store` 可以共享
- **超时**：SSE 长连接必须设 `ping` 保活；后端为 Agent 编排设 `max_turns` + `wall_clock_timeout`
- **断连处理**：客户端断开时用 `request.is_disconnected()` 检查，及时取消 Agent Team 避免继续烧 token

#### 4.9.5 依赖注入（Singleton vs Per-Request）

| 资源 | 生命周期 | 说明 |
|------|----------|------|
| VectorStore 客户端 | **Singleton**（`lifespan`） | Qdrant 连接池 |
| Embedding 模型 | **Singleton** | bge-m3 常驻内存 / 走远程服务 |
| Reranker 模型 | **Singleton** | bge-reranker 常驻 |
| LLM `model_client` | **Singleton**（按模型分组） | Claude Sonnet / Haiku 各一 |
| Agent 定义模板 | Singleton | Prompt、tool schema |
| Agent Team 实例 | **Per-Request** | 内部消息状态隔离 |
| Session 存储 | Singleton | Postgres 连接池 |

```python
# src/api/main.py
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.vector_store = await QdrantClient.connect(...)
    app.state.embedder = await load_bge_m3()
    app.state.reranker = await load_bge_reranker()
    app.state.model_clients = build_model_clients()  # sonnet / haiku
    yield
    await app.state.vector_store.close()
```

#### 4.9.6 中间件与横切关注点

| 中间件 | 作用 | 库/实现 |
|--------|------|--------|
| CORS | 跨域 | `fastapi.middleware.cors` |
| TraceID | 每请求打 `trace_id`，贯穿 Agent/Tool/日志 | 自研 |
| 结构化日志 | JSON 日志 → Loki/ELK | `structlog` |
| 认证 | OAuth2 / JWT | `fastapi-users` 或 自研 |
| 限流 | 按用户/租户 | `slowapi` 或 `fastapi-limiter`(Redis) |
| 请求校验 | 请求体、超长 query 截断 | Pydantic v2 + 自定义 validator |
| 统一异常 | 业务异常 → 标准 error schema | `@app.exception_handler` |
| OpenTelemetry | Trace 到 Langfuse/Tempo | `opentelemetry-instrumentation-fastapi` |

#### 4.9.7 异步任务（文档解析/索引）

上传文档不能阻塞 HTTP。三档选择：

| 方案 | 场景 |
|------|------|
| `BackgroundTasks` | 小文件 < 10MB，单机 | 
| **Arq (Redis)** ⭐ | 中等规模，async 原生 |
| Celery / Dramatiq | 大规模，成熟运维 |

推荐组合：**FastAPI 接收 → 落盘 + 写入 Postgres 任务表 → Arq worker 消费 → 解析/分块/向量化 → 回写状态**。前端轮询 `/documents/{id}/status` 或用 SSE 订阅任务进度。

#### 4.9.8 部署配置

```dockerfile
# docker/Dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN pip install uv && uv sync --frozen
COPY src ./src
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "4", "--loop", "uvloop", "--http", "httptools"]
```

**部署要点**
- Uvicorn workers 数 = `CPU * 2`，但每个 worker 会持有 embedder/reranker 一份 → 大模型场景改用 **1 worker + 内部 asyncio 并发**，或把模型推理拆到独立服务（TEI / vLLM）
- SSE 需要在反向代理（Nginx / Traefik）关闭 buffer：`proxy_buffering off;` `proxy_read_timeout 3600s;`
- K8s 部署时 `readinessProbe` 检查向量库和模型服务是否就绪，避免半初始化状态收流量

#### 4.9.9 契约测试与 OpenAPI

- FastAPI 自动生成 OpenAPI 3.1 → 前端用 `openapi-typescript` 生成 TS 类型
- `pytest` + `httpx.AsyncClient` 覆盖每个路由的 happy / error / 权限路径
- SSE 端点用 `httpx-sse` 消费事件断言

---

## 五、评估方案

### 5.1 数据集
- **黄金集**：50~200 条人工标注 `(question, ground_truth_answer, ground_truth_docs)` 
- **回归集**：每次上线前必跑，指标不能倒退
- **在线日志**：用户真实 query + 点赞/点踩 → 反哺黄金集

### 5.2 指标

**检索阶段**
- Recall@K：Top-K 是否包含 ground_truth 文档
- MRR / NDCG：排序质量
- Context Precision（RAGAS）：召回上下文中相关比例

**生成阶段**
- Faithfulness（忠实度）：回答是否可由上下文支撑，防幻觉
- Answer Relevancy：回答与问题相关性
- Answer Correctness：与标准答案对比（LLM-as-Judge）

**端到端**
- 人工满意度打分
- 引用命中率
- 首 Token 延迟 / 端到端延迟

### 5.3 工具
- **RAGAS**：自动化指标，无需 ground_truth 也能算大部分
- **LangSmith / Langfuse**：链路追踪、回归测试
- **DeepEval**：单元测试化的 LLM 测评

---

## 六、非功能设计

### 6.1 性能与成本
- Embedding 批量化、并行化
- LLM 调用加缓存（Query + 上下文 hash → response）
- 分级模型：先小模型判断能否直接回答，复杂问题才用大模型
- 向量库分片 & HNSW 参数调优（ef_construction / m）

### 6.2 安全与合规
- 文档级 ACL：检索时按用户所属组过滤 payload
- PII 脱敏：入库前跑 Presidio / 自定义规则
- Prompt 注入防护：对用户输入做分类；对工具调用做白名单
- 审计日志：所有 query + 检索结果 + 回答留痕

### 6.3 可观测性
- Trace：Query → 每一步耗时、命中的 chunk、LLM tokens
- Metrics：QPS、P50/P95 延迟、Recall、Faithfulness 趋势
- 告警：错误率、降级、成本异常

---

## 七、目录结构（推荐）

```
rag/
├── docs/                       # 文档（当前文件）
├── configs/                    # 配置（YAML）
│   ├── default.yaml
│   ├── prod.yaml
│   └── agents.yaml             # Agent 角色、模型、工具配置
├── data/
│   ├── raw/                    # 原始文件
│   ├── parsed/                 # 解析后的 Markdown
│   └── eval/                   # 评估集
├── src/
│   ├── ingestion/              # 加载、解析、分块
│   │   ├── loaders/
│   │   ├── parsers/
│   │   └── chunkers/
│   ├── indexing/               # 向量化、入库
│   ├── retrieval/              # Dense / Sparse / Hybrid / Rerank
│   ├── generation/             # Prompt、LLM 调用、引用回填
│   ├── agents/                 # ⭐ AutoGen 多 Agent 编排
│   │   ├── coordinator.py      # CoordinatorAgent / selector
│   │   ├── retriever.py        # RetrieverAgent
│   │   ├── critic.py           # CriticAgent
│   │   ├── writer.py           # WriterAgent
│   │   ├── tools/              # 注册给 Agent 的函数工具
│   │   │   ├── search_tools.py
│   │   │   ├── rerank_tools.py
│   │   │   └── generate_tools.py
│   │   ├── teams.py            # GroupChat / Team 组装
│   │   └── termination.py      # 终止条件
│   ├── pipelines/              # 编排入口（indexing / query）
│   ├── api/                    # ⭐ FastAPI 后端（见 4.9）
│   │   ├── main.py             # FastAPI 实例、lifespan、中间件
│   │   ├── routers/            # documents / indices / query / sessions / feedback / health
│   │   ├── schemas/            # Pydantic v2 请求/响应模型
│   │   ├── dependencies/       # 依赖注入（Singleton / per-request）
│   │   ├── middleware/         # trace_id / 日志 / 限流 / 认证
│   │   ├── streaming.py        # AutoGen 消息流 → SSE 适配器
│   │   └── errors.py           # 统一异常与响应
│   ├── workers/                # Arq 异步任务（文档解析/索引）
│   ├── evaluation/             # RAGAS + Agent 消息回归
│   ├── core/                   # 配置、日志、异常、model_client 工厂
│   └── models/                 # Pydantic 模型
├── tests/
├── scripts/                    # 一次性脚本（初始化、迁移）
├── docker/
│   ├── docker-compose.yml
│   └── Dockerfile
├── frontend/                   # Next.js 前端（可选）
├── pyproject.toml
└── README.md
```

---

## 八、开发计划（分阶段）

### 阶段 0：环境与骨架（0.5 天）
- [ ] Python 3.11 + `uv` / `poetry` 初始化
- [ ] 安装 `autogen-agentchat`、`autogen-core`、`autogen-ext[openai,anthropic]`
- [ ] 目录结构、pre-commit、ruff、pytest
- [ ] Docker Compose：Postgres + Qdrant + Redis
- [ ] 验收：`docker compose up` 起服务，健康检查通过；跑通一个最简 AutoGen 双 Agent Hello World

### 阶段 1：MVP（3~5 天）
- [ ] PDF/MD/TXT 上传 → 解析 → 分块 → bge-m3 向量化 → Qdrant
- [ ] 实现 `hybrid_search` Tool（先只有 dense）
- [ ] **最简 AutoGen 双 Agent**：`RetrieverAgent`（带 search tool）+ `WriterAgent`（带 generate tool），用 `RoundRobinGroupChat` 编排
- [ ] FastAPI + SSE 对接 `on_messages_stream()`
- [ ] 极简前端（Streamlit 或最简单的 Next.js 页面）
- [ ] **验收**：能对 10 篇 PDF 提问并得到带引用答案；AutoGen Studio 能可视化消息流

### 阶段 2：检索增强（3~5 天）
- [ ] 加 BM25，`hybrid_search` Tool 内部融合 Dense + Sparse（RRF）
- [ ] 加 `rerank` Tool（bge-reranker-v2-m3）
- [ ] Contextual Retrieval 生成 chunk 前缀
- [ ] 父子分块
- [ ] **验收**：黄金集 Recall@5 提升 ≥ 20%；Agent 消息数不因优化增加

### 阶段 3：引入 Critic 与选择器（3~4 天）
- [ ] 新增 `CriticAgent`，实现 `score_context` Tool
- [ ] 切换编排为 `SelectorGroupChat`，编写自定义 selector 逻辑
- [ ] 加终止条件：max_turns=8 + TERMINATE 关键字
- [ ] 成本分级：Critic 用 Claude Haiku 4.5，Writer 用 Sonnet 5
- [ ] **验收**：在 badcase 集上，Critic 触发 re-retrieve 后回答正确率提升 ≥ 15%

### 阶段 4：评估、观测与产品化（5~7 天）
- [ ] RAGAS 接入，跑 baseline + Agent 版本对比
- [ ] Langfuse 埋点：Agent 消息、Tool 调用、token 消耗全链路可视
- [ ] 回归脚本 + CI（消息流对比而非仅答案对比）
- [ ] 用户/租户/权限、文档 ACL（检索层强制过滤）
- [ ] 多轮对话 + 会话记忆（AutoGen `MessageContext` 持久化到 Postgres）
- [ ] 流式输出、引用点击跳转
- [ ] 后台管理：知识库/文档/索引管理
- [ ] **验收**：Faithfulness ≥ 0.85，Answer Relevancy ≥ 0.85；至少 1 个真实业务试用

### 阶段 5：进阶优化（按需）
- [ ] 增加 `SQLAgent` / `WebSearchAgent`，实现 CRAG 兜底
- [ ] 切换到 `Swarm` 或嵌套 Team 处理多源问题
- [ ] Query 路由 Agent / HyDE / Multi-Query（放到 Retriever 内部 tool）
- [ ] GraphRAG（新增 `GraphQueryAgent` + Neo4j）
- [ ] 多模态（图片、表格深度解析）
- [ ] 缓存、量化、GPU 加速
- [ ] K8s 部署、蓝绿发布

---

## 九、风险与常见坑

| 风险 | 应对 |
|------|------|
| PDF 解析烂 → 检索全错 | 优先在解析环节投入；用 MinerU / Docling；抽样人工验证 |
| Chunk 切割不合理 → 上下文断裂 | 父子分块 + 语义分块；结合结构信息 |
| 中文 embedding 效果差 | bge-m3 / bge-large-zh；避免用只针对英文优化的模型 |
| 幻觉严重 | 加 Rerank、限制"资料未提及则拒答"、Faithfulness 兜底 |
| Query 是模糊/闲聊 | 加 Query 路由分类，非知识类不触发 RAG |
| 上下文超长 | 上下文压缩（LLMLingua）、父子分块、模型选长上下文 |
| 数据更新不及时 | 增量索引 + 文件系统监听 / Webhook |
| 权限泄露 | 检索层强制 ACL 过滤，绝不能仅在生成端过滤 |
| **Agent 无限对话 / 死循环** | 必设 `max_turns` + `termination_condition`；Critic 打分带阈值和最大重试次数 |
| **Agent 成本失控** | Critic / Coordinator 用小模型；Writer 才用大模型；对 tool 调用次数打点告警 |
| **多 Agent 延迟叠加** | 简单 Query 走 Tool 链绕过 Agent；用缓存；GroupChat 的 selector 用规则而非 LLM |
| **AutoGen 版本变动** | 锁死 `autogen-agentchat` 版本；变更前跑消息流回归 |

---

## 十、参考资料

- Anthropic：*Introducing Contextual Retrieval*（Contextual RAG 原论文级博客）
- Microsoft：*GraphRAG* 系列论文
- Meta：*Self-RAG*、*RAG vs Long-context* 系列研究
- LlamaIndex 官方文档（架构与最佳实践的最佳入门）
- RAGAS 论文与官方文档
- Pinecone Learning Center、Weaviate Blog（工程实践博客质量高）

---

## 十一、下一步

在你确认这份文档方向后，我建议按如下顺序推进：

1. **确认技术栈**：AutoGen v0.4+ 编排层、Qdrant 向量库、bge-m3 embedding、Claude Sonnet 5 生成模型 是否按默认选型
2. **确认使用场景**：企业知识库 / 个人助手 / 垂直领域 / 代码助手，会影响 Agent 角色划分与 Prompt 策略
3. **准备 5~10 篇代表性文档**：作为 MVP 的第一批语料
4. **启动阶段 0 + 阶段 1**：约 1 周内跑通端到端 Demo（含最简双 Agent）

我可以继续帮你：
- 出更细的《AutoGen Agent 角色设计与 Prompt 手册》
- 直接生成阶段 0/1 的项目脚手架代码（含 `agents/` 目录、`RoundRobinGroupChat` 骨架、FastAPI SSE 适配）
- 出一份评估数据集模板 + Agent 消息流回归脚本
- 针对具体业务场景做二次设计

请告诉我你希望优先推进哪一项。
