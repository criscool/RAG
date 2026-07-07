"""文档管理 API：上传 / 状态查询 / 删除。

阶段 1 用 FastAPI BackgroundTasks 做异步索引，够单机跑通端到端；
阶段 2 会切到 Arq (Redis) 队列 + 多 worker。索引状态用进程内 dict 记录，
重启后丢失 —— MVP 可接受，生产改用 Postgres 一张 documents 表。
"""

from __future__ import annotations

import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException, UploadFile
from pydantic import BaseModel

from src.core import vector_store
from src.core.config import get_settings
from src.core.logging import get_logger
from src.indexing.pipeline import index_document
from src.ingestion.parsers.document import is_supported

logger = get_logger(__name__)
router = APIRouter(prefix="/v1/documents", tags=["documents"])


class DocumentJobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "done", "failed"]
    filename: str
    doc_id: str | None = None
    chunk_count: int | None = None
    error: str | None = None
    created_at: str
    updated_at: str


class UploadResponse(BaseModel):
    job_id: str
    filename: str
    status: str
    detail: str


# 进程内 job 状态注册表。阶段 2 会替换成 Postgres 表 + Arq。
_jobs: dict[str, DocumentJobStatus] = {}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _upload_dir() -> Path:
    d = Path(get_settings().chroma_persist_dir).parent / "uploads"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _list_docs_from_index() -> list[dict[str, Any]]:
    """从 Chroma metadata 反查已索引的 doc_id 清单（按 title / doc_id 分组）。"""
    collection = vector_store.get_collection()
    all_meta = collection.get()  # 无 where 返回所有
    metadatas = all_meta.get("metadatas") or []
    seen: dict[str, dict[str, Any]] = {}
    for meta in metadatas:
        if not meta:
            continue
        doc_id = meta.get("doc_id")
        if not doc_id or doc_id in seen:
            continue
        seen[doc_id] = {
            "doc_id": doc_id,
            "title": meta.get("title"),
            "source": meta.get("source"),
            "format": meta.get("format"),
            "indexed_at": meta.get("indexed_at"),
        }
    return list(seen.values())


async def _run_indexing(job_id: str, file_path: Path, original_name: str) -> None:
    job = _jobs.get(job_id)
    if job is None:
        return
    job.status = "running"
    job.updated_at = _now()
    try:
        result = await index_document(file_path, title=original_name)
        job.status = "done"
        job.doc_id = result.doc_id
        job.chunk_count = result.chunk_count
        job.updated_at = _now()
        logger.info(
            "documents.job.done",
            job_id=job_id,
            doc_id=result.doc_id,
            chunks=result.chunk_count,
            duration_ms=result.duration_ms,
        )
    except Exception as e:  # noqa: BLE001
        job.status = "failed"
        job.error = str(e)[:500]
        job.updated_at = _now()
        logger.exception("documents.job.failed", job_id=job_id)


@router.post("", response_model=UploadResponse, status_code=202)
async def upload_document(
    file: UploadFile,
    background_tasks: BackgroundTasks,
) -> UploadResponse:
    """上传文档，异步索引。返回 job_id，客户端拿它轮询状态。"""
    if not file.filename:
        raise HTTPException(status_code=400, detail="filename is required")
    if not is_supported(file.filename):
        raise HTTPException(
            status_code=415,
            detail=f"unsupported file type: {Path(file.filename).suffix}. "
            "supported: .md / .markdown / .txt / .text / .pdf",
        )

    # 落盘到 uploads/，用 UUID 前缀避免同名冲突
    job_id = uuid.uuid4().hex
    safe_name = Path(file.filename).name  # 剥掉客户端可能带的路径
    saved_path = _upload_dir() / f"{job_id}_{safe_name}"
    with saved_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    _jobs[job_id] = DocumentJobStatus(
        job_id=job_id,
        status="queued",
        filename=safe_name,
        created_at=_now(),
        updated_at=_now(),
    )
    background_tasks.add_task(_run_indexing, job_id, saved_path, safe_name)

    logger.info(
        "documents.upload.accepted",
        job_id=job_id,
        filename=safe_name,
        size=saved_path.stat().st_size,
    )
    return UploadResponse(
        job_id=job_id,
        filename=safe_name,
        status="queued",
        detail=f"indexing scheduled; poll GET /v1/documents/jobs/{job_id}",
    )


@router.get("/jobs/{job_id}", response_model=DocumentJobStatus)
async def get_job_status(job_id: str) -> DocumentJobStatus:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


@router.get("")
async def list_documents() -> dict[str, Any]:
    docs = _list_docs_from_index()
    return {"count": len(docs), "documents": docs}


@router.delete("/{doc_id}", status_code=204)
async def delete_document(doc_id: str) -> None:
    removed = vector_store.delete_by_doc_id(doc_id)
    if removed == 0:
        raise HTTPException(status_code=404, detail=f"doc_id {doc_id} not found")
    logger.info("documents.deleted", doc_id=doc_id, chunk_count=removed)
