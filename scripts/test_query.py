"""最简 SSE 客户端：验证 /v1/query 端到端流式。

用法：
    python scripts/test_query.py "什么是 RAG？"
"""

import asyncio
import sys

import httpx
from httpx_sse import aconnect_sse


async def main(query: str) -> None:
    url = "http://localhost:8000/v1/query"
    async with httpx.AsyncClient(timeout=None) as client:
        async with aconnect_sse(
            client,
            "POST",
            url,
            json={"query": query},
        ) as event_source:
            async for sse in event_source.aiter_sse():
                print(f"[{sse.event}] {sse.data}")


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "什么是 RAG？"
    asyncio.run(main(q))
