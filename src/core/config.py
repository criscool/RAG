"""全局配置：从 .env + configs/default.yaml 加载。"""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = "sk-placeholder"
    llm_model_writer: str = "gpt-4o"
    llm_model_router: str = "gpt-4o-mini"

    # Embedding（阶段 1 起用）
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_api_key: str = "sk-placeholder"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dimensions: int = 1024
    # 单次批量嵌入上限。SiliconFlow / OpenAI 均支持较大 batch，
    # 但取 32 更稳，避免超长请求触发 rate limit。
    embedding_batch_size: int = 32

    # 向量库（Chroma，本地 SQLite 后端）
    chroma_persist_dir: str = "./data/chroma"
    chroma_collection: str = "documents"

    # 分块参数
    chunk_size: int = 512  # 目标字符数
    chunk_overlap: int = 64
    chunk_min_size: int = 40  # 低于此长度的块丢弃（noise 段落）

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])

    # 基础设施（阶段 1 起用）
    qdrant_url: str | None = None
    postgres_dsn: str | None = None
    redis_url: str | None = None

    # 日志
    log_level: str = "INFO"
    log_json: bool = False

    # YAML 配置（懒加载）
    _yaml_cache: dict[str, Any] | None = None

    @property
    def yaml_config(self) -> dict[str, Any]:
        if self._yaml_cache is None:
            path = PROJECT_ROOT / "configs" / "default.yaml"
            with path.open(encoding="utf-8") as f:
                object.__setattr__(self, "_yaml_cache", yaml.safe_load(f) or {})
        return self._yaml_cache  # type: ignore[return-value]

    @property
    def agents_cfg(self) -> dict[str, Any]:
        return self.yaml_config.get("agents", {})

    @property
    def retrieval_cfg(self) -> dict[str, Any]:
        return self.yaml_config.get("retrieval", {})


@lru_cache
def get_settings() -> Settings:
    return Settings()
