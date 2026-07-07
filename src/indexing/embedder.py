"""OpenAI 兼容的 embedding 客户端。

走 HTTP，不装本地模型；批量嵌入 + 失败重试。任何遵循 OpenAI /v1/embeddings
schema 的服务都能对接（SiliconFlow、OpenAI、DashScope、DeepInfra 等）。
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from src.core.config import get_settings
from src.core.logging import get_logger

logger = get_logger(__name__)

_TIMEOUT = httpx.Timeout(connect=10.0, read=60.0, write=30.0, pool=30.0)


class Embedder:
    """薄封装。生命周期由使用方控制：入口用 `async with` 或显式 aclose()。"""

    def __init__(self) -> None:
        settings = get_settings()
        self._base_url = settings.embedding_base_url.rstrip("/")
        self._api_key = settings.embedding_api_key
        self._model = settings.embedding_model
        self._batch_size = settings.embedding_batch_size
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=_TIMEOUT,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> Embedder:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """批量嵌入，保序返回。空列表直接短路。"""
        if not texts:
            return []
        # 按 batch_size 切片，超过 API 限额的一次请求会 rate-limit。
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(await self._embed_batch(batch))
        return vectors

    async def embed_one(self, text: str) -> list[float]:
        result = await self.embed([text])
        return result[0]

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        # 3 次指数退避，覆盖偶发 429 / 5xx。
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                resp = await self._client.post(
                    "/embeddings",
                    json={"model": self._model, "input": batch, "encoding_format": "float"},
                )
                if resp.status_code >= 400:
                    body = resp.text[:400]
                    raise RuntimeError(
                        f"embedding api {resp.status_code}: {body}"
                    )
                data = resp.json()
                # OpenAI schema: {"data": [{"index": i, "embedding": [...]}, ...]}
                items = sorted(data["data"], key=lambda x: x["index"])
                return [item["embedding"] for item in items]
            except Exception as e:  # noqa: BLE001
                last_error = e
                wait = 1.0 * (2**attempt)
                logger.warning(
                    "embedder.retry",
                    attempt=attempt + 1,
                    wait=wait,
                    error=str(e)[:200],
                )
                await asyncio.sleep(wait)
        assert last_error is not None
        raise last_error
