# RAG 系统架构（测试文档）

## 什么是 RAG

RAG（Retrieval-Augmented Generation，检索增强生成）通过在 LLM 生成回答前，先从外部知识库中检索相关内容作为上下文。核心目的是解决 LLM 的三大痛点：幻觉、知识时效性、私域知识缺失。

## 本项目技术栈

- **编排层**：AutoGen v0.4+，多智能体协作。目前跑双 Agent：Retriever + Writer。
- **后端**：FastAPI 0.115+，SSE 流式返回。
- **向量库**：阶段 1 用 Chroma 本地 SQLite 后端；阶段 2 切换到 Qdrant。
- **Embedding**：走 OpenAI 兼容 API，默认 SiliconFlow 上的 BAAI/bge-m3（1024 维）。
- **文档解析**：pymupdf 处理 PDF，纯文本读取处理 md/txt。
- **分块**：递归字符分块，默认 512 字符，overlap 64。

## 关键 API

- `POST /v1/documents`：上传文档，返回 job_id。
- `GET /v1/documents/jobs/{job_id}`：查询索引进度。
- `POST /v1/query`：主查询接口，SSE 流式返回 AutoGen 消息事件。

## 阶段划分

1. 阶段 0：AutoGen 骨架 + mock 检索。
2. 阶段 1：Chroma dense retrieval + 文档上传 API。
3. 阶段 2：Hybrid 检索（Dense + BM25 + RRF）+ rerank。
4. 阶段 3：Critic Agent + 反思循环 + 评估集。
