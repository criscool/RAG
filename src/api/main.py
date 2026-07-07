"""FastAPI 入口：lifespan + 中间件 + 路由挂载。"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.agents.model_client import close_all_clients
from src.api.routers import documents, health, query
from src.core.config import get_settings
from src.core.logging import get_logger, setup_logging
from src.core.vector_store import get_collection, stats


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    logger = get_logger("rag.startup")
    settings = get_settings()
    logger.info(
        "app.starting",
        llm_base_url=settings.llm_base_url,
        writer_model=settings.llm_model_writer,
        router_model=settings.llm_model_router,
        embedding_base_url=settings.embedding_base_url,
        embedding_model=settings.embedding_model,
    )
    # 预热 Chroma collection：首次访问会创建 SQLite 文件，放到启动时做，
    # 避免第一次 /v1/query 时才卡一下。
    get_collection()
    logger.info("app.vector_store_ready", **stats())
    yield
    logger.info("app.shutting_down")
    await close_all_clients()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="RAG API",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api_cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(query.router)
    app.include_router(documents.router)
    return app


app = create_app()
