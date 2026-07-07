# RAG 系统（阶段 0：骨架 + AutoGen 双 Agent Hello World）

基于 **AutoGen v0.4+ 多 Agent 编排 + FastAPI + SSE** 的 RAG 系统。当前是阶段 0：只跑通端到端管道，检索为 **mock**，无真实向量库。

完整设计见 [docs/RAG系统开发文档.md](docs/RAG系统开发文档.md)。

---

## 环境要求

- Python **3.11+**
- Windows 11 (PowerShell) / Linux / macOS
- （阶段 1 起）Docker Desktop
- 一个 OpenAI 兼容的 LLM API Key（OpenAI / DeepSeek / 阿里通义 / SiliconFlow 等均可）

## 快速开始

### 1. 安装依赖（uv）

```powershell
# 装 uv（若未装）
pip install uv

# 安装项目依赖到 .venv
cd D:\code\rag
uv venv
uv sync
```

若没装 uv，也可直接用 pip：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

### 2. 配置 .env

```powershell
Copy-Item .env.example .env
notepad .env    # 填入 LLM_API_KEY 和 LLM_BASE_URL
```

关键变量：

| 变量 | 说明 | 示例 |
|------|------|------|
| `LLM_BASE_URL` | OpenAI 兼容接口地址 | `https://api.deepseek.com/v1` |
| `LLM_API_KEY` | 你的 API Key | `sk-xxx` |
| `LLM_MODEL_WRITER` | Writer 用的大模型 | `deepseek-chat` / `gpt-4o` |
| `LLM_MODEL_ROUTER` | Retriever 用的小模型 | `deepseek-chat` / `gpt-4o-mini` |

### 3. 启动 API 服务

```powershell
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

打开 http://localhost:8000/docs 查看 OpenAPI。

健康检查：
```powershell
curl http://localhost:8000/healthz
```

### 4. 跑一次查询（SSE 流式）

```powershell
python scripts\test_query.py "什么是 RAG？"
```

你会看到类似输出（AutoGen 消息流转 SSE）：

```
[retriever.tool_call] {"calls": [{"name": "hybrid_search", "arguments": "..."}]}
[retriever.tool_result] {"results": [{"name": "hybrid_search", "content": "..."}]}
[agent.message] {"source": "retriever", "content": "【检索结果】[1] ..."}
[writer.token] {"delta": "RAG"}
[writer.token] {"delta": " 是"}
...
[agent.message] {"source": "writer", "content": "...最终答案... TERMINATE"}
[done] {"stop_reason": "...", "n_messages": 4}
```

---

## 目录结构

```
rag/
├── configs/default.yaml     # Agent prompt、检索参数
├── docs/                    # 设计文档
├── docker/                  # docker-compose + Dockerfile
├── scripts/                 # 一次性脚本（含 SSE 测试客户端）
├── src/
│   ├── agents/              # AutoGen Retriever / Writer / Team
│   │   └── tools/           # 注册给 Agent 的函数工具（mock 检索等）
│   ├── api/                 # FastAPI 路由 / SSE 适配 / schemas
│   ├── core/                # config + logging
│   ├── ingestion/           # 阶段 1 起用
│   ├── indexing/            # 阶段 1 起用
│   ├── retrieval/           # 阶段 1 起用
│   └── ...
└── pyproject.toml
```

---

## 阶段 0 已完成 ✅

- [x] pyproject.toml (uv) + .env + configs
- [x] core.config / core.logging
- [x] FastAPI + healthz/readyz + CORS + lifespan
- [x] AutoGen Retriever + Writer + RoundRobinGroupChat
- [x] SSE 适配 AutoGen 消息流
- [x] Docker Compose（Postgres + Qdrant + Redis，阶段 1 用）
- [x] 端到端最简查询跑通（mock 检索）

## 阶段 1 目标（下一步）

- [ ] 文档上传 → MinerU/Docling 解析 → 分块
- [ ] bge-m3 向量化 → Qdrant 入库
- [ ] `hybrid_search` 从 mock 换成真实 Dense + BM25
- [ ] `POST /v1/documents` 上传接口 + Arq 异步任务

---

## 常见问题

**Q: 我没有 OpenAI Key，能白嫖吗？**  
A: 用国内合规服务，DeepSeek/SiliconFlow 等都有免费额度或极低价格。改 `LLM_BASE_URL` 和 `LLM_API_KEY` 即可。

**Q: SSE 打印乱码？**  
A: PowerShell 需要 `chcp 65001` 切 UTF-8。

**Q: 每次请求都新建 Team，会不会浪费？**  
A: Agent 内部有消息状态，跨请求共享会串数据。真正共享的是 `model_client`（已在 `agents/model_client.py` 里做了 Singleton）。
