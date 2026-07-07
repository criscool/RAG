"""文档索引管道：解析 → 分块 → 嵌入 → 入库。

供 `POST /v1/documents` 的 BackgroundTask 使用。全流程用 doc_id 串联，
写入 Chroma 时以 `<doc_id>#<chunk_index>` 作为主键，重新索引会自动 upsert。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core import vector_store
from src.core.logging import get_logger
from src.indexing.embedder import Embedder
from src.ingestion.chunkers.recursive import chunk_text
from src.ingestion.parsers.document import parse

logger = get_logger(__name__)


@dataclass
class IndexResult:
    doc_id: str
    chunk_count: int
    format: str
    duration_ms: int


def compute_doc_id(file_path: Path) -> str:
    """基于文件路径 + 内容 hash 生成稳定 id。同文件再传会 upsert，不会重复。"""
    h = hashlib.sha256()
    h.update(str(file_path.resolve()).encode("utf-8"))
    h.update(file_path.read_bytes())
    return h.hexdigest()[:16]


async def index_document(
    file_path: Path,
    doc_id: str | None = None,
    title: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> IndexResult:
    """跑一次完整的解析→分块→嵌入→写库流程。"""
    started = datetime.now(timezone.utc)
    resolved_doc_id = doc_id or compute_doc_id(file_path)
    resolved_title = title or file_path.name

    parsed = parse(file_path)
    text = parsed["text"]
    if not text.strip():
        logger.warning("indexing.empty_document", doc_id=resolved_doc_id, path=str(file_path))
        return IndexResult(
            doc_id=resolved_doc_id,
            chunk_count=0,
            format=parsed["metadata"].get("format", "unknown"),
            duration_ms=0,
        )

    chunks = chunk_text(text)
    if not chunks:
        return IndexResult(
            doc_id=resolved_doc_id,
            chunk_count=0,
            format=parsed["metadata"].get("format", "unknown"),
            duration_ms=0,
        )

    async with Embedder() as embedder:
        vectors = await embedder.embed([c.text for c in chunks])

    ids = [f"{resolved_doc_id}#{c.index}" for c in chunks]
    documents = [c.text for c in chunks]
    metadatas: list[dict[str, Any]] = [
        {
            "doc_id": resolved_doc_id,
            "chunk_index": c.index,
            "title": resolved_title,
            "source": str(file_path.name),
            "format": parsed["metadata"].get("format", "unknown"),
            "indexed_at": started.isoformat(),
            **(extra_metadata or {}),
        }
        for c in chunks
    ]

    # 重新索引时先删旧 chunk，避免文档变短后残留孤儿 chunk。
    removed = vector_store.delete_by_doc_id(resolved_doc_id)
    vector_store.upsert_chunks(ids, vectors, documents, metadatas)

    duration_ms = int((datetime.now(timezone.utc) - started).total_seconds() * 1000)
    logger.info(
        "indexing.done",
        doc_id=resolved_doc_id,
        chunk_count=len(chunks),
        removed_stale=removed,
        duration_ms=duration_ms,
    )
    return IndexResult(
        doc_id=resolved_doc_id,
        chunk_count=len(chunks),
        format=parsed["metadata"].get("format", "unknown"),
        duration_ms=duration_ms,
    )
