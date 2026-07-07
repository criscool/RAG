"""Chroma 本地向量库封装。

阶段 1 用 Chroma 的 SQLite 后端，无 Docker 依赖。阶段 2+ 可以换成 Qdrant，
只需替换本模块的实现，上层 pipeline / retriever 不变。
"""

from pathlib import Path
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

from src.core.config import get_settings
from src.core.logging import get_logger

logger = get_logger(__name__)

# 单例客户端。Chroma 的 PersistentClient 内部持有一个 SQLite 连接池，
# 全进程共享一个实例即可，避免重复打开文件。
_client: ClientAPI | None = None
_collection: Collection | None = None


def _ensure_client() -> ClientAPI:
    global _client
    if _client is None:
        settings = get_settings()
        persist_dir = Path(settings.chroma_persist_dir).resolve()
        persist_dir.mkdir(parents=True, exist_ok=True)
        logger.info("chroma.init", persist_dir=str(persist_dir))
        _client = chromadb.PersistentClient(path=str(persist_dir))
    return _client


def get_collection() -> Collection:
    """返回默认 collection（懒初始化 + 单例）。

    显式禁用 Chroma 自带的 embedding function —— 我们自己走 embedder.py
    调用 OpenAI 兼容 API 生成向量，避免 Chroma 尝试下载 sentence-transformers
    模型（那会拉几百 MB 的 PyTorch）。
    """
    global _collection
    if _collection is not None:
        return _collection

    client = _ensure_client()
    settings = get_settings()
    _collection = client.get_or_create_collection(
        name=settings.chroma_collection,
        embedding_function=None,  # type: ignore[arg-type]
        metadata={"hnsw:space": "cosine"},
    )
    logger.info(
        "chroma.collection.ready",
        name=settings.chroma_collection,
        count=_collection.count(),
    )
    return _collection


def upsert_chunks(
    ids: list[str],
    embeddings: list[list[float]],
    documents: list[str],
    metadatas: list[dict[str, Any]],
) -> None:
    """批量写入。Chroma 的 upsert 语义 = insert or replace by id。"""
    if not ids:
        return
    collection = get_collection()
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,  # type: ignore[arg-type]
    )


def query(
    query_embedding: list[float],
    top_k: int = 5,
    where: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """向量检索，返回带 score / metadata / text 的 chunk 列表。

    Chroma 返回的 distance 是余弦距离（越小越相似），转成 score = 1 - distance
    对齐"越大越好"的直觉，方便上层做阈值判断。
    """
    collection = get_collection()
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where,  # type: ignore[arg-type]
    )

    ids = result.get("ids", [[]])[0]
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    return [
        {
            "id": chunk_id,
            "text": doc,
            "metadata": meta or {},
            "score": 1.0 - dist,
        }
        for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances, strict=False)
    ]


def delete_by_doc_id(doc_id: str) -> int:
    """删除某个文档的全部 chunk，返回删除数量。"""
    collection = get_collection()
    # 先查再删，方便返回数量给上层 API。
    matching = collection.get(where={"doc_id": doc_id})  # type: ignore[arg-type]
    ids = matching.get("ids") or []
    if ids:
        collection.delete(ids=ids)
    return len(ids)


def stats() -> dict[str, Any]:
    """collection 统计信息，供 /readyz 或 /v1/indices/status 使用。"""
    collection = get_collection()
    return {
        "collection": collection.name,
        "chunk_count": collection.count(),
    }


def reset() -> None:
    """仅测试用：清空 collection。生产不要调。"""
    global _collection
    client = _ensure_client()
    settings = get_settings()
    try:
        client.delete_collection(settings.chroma_collection)
    except Exception:  # noqa: BLE001
        pass
    _collection = None
