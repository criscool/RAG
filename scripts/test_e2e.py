"""端到端验证：上传文档 → 等索引 → 查询 → 打印 SSE 事件。

用法：
    python scripts/test_e2e.py                     # 用默认测试文档
    python scripts/test_e2e.py path/to/doc.pdf     # 用你自己的文档
"""

import asyncio
import sys
import time
from pathlib import Path

import httpx
from httpx_sse import aconnect_sse

API_BASE = "http://localhost:8000"
DEFAULT_FILE = Path(__file__).resolve().parent.parent / "data" / "eval" / "test_doc.md"
DEFAULT_QUERY = "本项目阶段 1 用什么向量库？为什么这样选？"


async def upload_and_wait(client: httpx.AsyncClient, file_path: Path) -> str:
    with file_path.open("rb") as f:
        files = {"file": (file_path.name, f, "application/octet-stream")}
        resp = await client.post(f"{API_BASE}/v1/documents", files=files)
    resp.raise_for_status()
    payload = resp.json()
    job_id = payload["job_id"]
    print(f"[upload] queued: job_id={job_id}, file={file_path.name}")

    # 轮询到 done / failed
    for _ in range(60):  # 最多 60 秒
        await asyncio.sleep(1)
        r = await client.get(f"{API_BASE}/v1/documents/jobs/{job_id}")
        r.raise_for_status()
        job = r.json()
        status = job["status"]
        if status == "done":
            print(
                f"[upload] indexed: doc_id={job['doc_id']} "
                f"chunks={job['chunk_count']}"
            )
            return job["doc_id"]
        if status == "failed":
            raise RuntimeError(f"indexing failed: {job.get('error')}")
        print(f"[upload] status={status}")
    raise TimeoutError("indexing took > 60s")


async def query_sse(client: httpx.AsyncClient, question: str) -> None:
    print(f"\n[query] {question}\n")
    started = time.time()
    async with aconnect_sse(
        client,
        "POST",
        f"{API_BASE}/v1/query",
        json={"query": question},
    ) as source:
        async for sse in source.aiter_sse():
            elapsed = f"{time.time() - started:5.2f}s"
            # writer token 太多，聚合打印
            if sse.event == "writer.token":
                print(sse.data.replace('{"delta":', "").replace("}", ""), end="", flush=True)
            else:
                print(f"\n[{elapsed}] [{sse.event}] {sse.data}")
    print()


async def main() -> None:
    file_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FILE
    if not file_arg.exists():
        print(f"file not found: {file_arg}")
        sys.exit(1)

    async with httpx.AsyncClient(timeout=None) as client:
        # health check
        r = await client.get(f"{API_BASE}/healthz")
        r.raise_for_status()
        print(f"[health] {r.json()}")

        # upload + index
        await upload_and_wait(client, file_arg)

        # query
        await query_sse(client, DEFAULT_QUERY)


if __name__ == "__main__":
    asyncio.run(main())
