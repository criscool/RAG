"""检索工具：Chroma dense retrieval。

阶段 1：dense-only。BM25 融合 + rerank 放到阶段 2 再叠。

保留 `hybrid_search` 这个名字是为了对上层 Agent 稳定：阶段 2 内部改成
真正的 hybrid（Dense + BM25 + RRF）时，函数签名和 Agent 提示词不用动。
如果 `configs/default.yaml` 里 `retrieval.mock: true`，仍走 mock，方便
LLM 通道离线联调。
"""

from __future__ import annotations

from src.core import vector_store
from src.core.config import get_settings
from src.core.logging import get_logger
from src.indexing.embedder import Embedder

logger = get_logger(__name__)

# 阶段 0 兼容：mock 语料。仅当 configs/default.yaml 的 retrieval.mock=true 使用。
_MOCK_CORPUS = [
    {
        "id": "doc1#chunk3",
        "text": "RAG（Retrieval-Augmented Generation）是一种通过在生成前检索外部知识来增强 LLM 输出的技术，核心目的是缓解幻觉、补充私域知识、提升时效性。",
        "source": "rag-overview.md",
        "page": 1,
    },
    {
        "id": "doc2#chunk1",
        "text": "AutoGen 是 Microsoft 开源的多智能体协作框架，v0.4 版本重构为事件驱动的异步架构，核心抽象是 Agent 与 Message。",
        "source": "autogen-intro.md",
        "page": 1,
    },
    {
        "id": "doc3#chunk2",
        "text": "FastAPI 是基于 Starlette 与 Pydantic 的现代 Python Web 框架，原生 async、自动生成 OpenAPI 文档，适合构建高并发的 API 服务。",
        "source": "fastapi-guide.md",
        "page": 2,
    },
]


async def hybrid_search(query: str, top_k: int = 5) -> list[dict]:
    """检索工具，返回相关 chunks。

    - 阶段 1：dense retrieval via Chroma。
    - 阶段 2：改成 Dense + BM25 + RRF + rerank，函数签名不变。
    """
    cfg = get_settings().retrieval_cfg
    top_k = int(cfg.get("top_k", top_k))

    if cfg.get("mock", False):
        return _mock_search(query, top_k)

    return await _dense_search(query, top_k)


async def _dense_search(query: str, top_k: int) -> list[dict]:
    """向量检索。查询串走一次 embedding → Chroma cosine top-k。"""
    async with Embedder() as embedder:
        query_vec = await embedder.embed_one(query)
    hits = vector_store.query(query_embedding=query_vec, top_k=top_k)
    logger.info(
        "hybrid_search.dense",
        query=query[:120],
        top_k=top_k,
        hit_count=len(hits),
    )
    # 归一化返回结构给 Agent（source / page 从 metadata 提上来）
    return [
        {
            "id": h["id"],
            "text": h["text"],
            "score": round(float(h["score"]), 4),
            "source": (h.get("metadata") or {}).get("source"),
            "title": (h.get("metadata") or {}).get("title"),
            "chunk_index": (h.get("metadata") or {}).get("chunk_index"),
        }
        for h in hits
    ]


def _mock_search(query: str, top_k: int) -> list[dict]:
    logger.info("hybrid_search.mock", query=query[:120], top_k=top_k)
    q_tokens = set(query.lower().split())
    scored = []
    for item in _MOCK_CORPUS:
        text_lower = item["text"].lower()
        text_tokens = set(text_lower.split())
        overlap = len(q_tokens & text_tokens)
        contains = sum(1 for t in q_tokens if t in text_lower)
        score = overlap + contains * 0.5
        scored.append({**item, "score": float(score)})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]
