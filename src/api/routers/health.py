"""健康检查路由。"""

from fastapi import APIRouter

from src.api.schemas import HealthResponse
from src.core.config import get_settings

router = APIRouter(tags=["health"])


@router.get("/healthz", response_model=HealthResponse)
async def healthz() -> HealthResponse:
    return HealthResponse(status="ok", version="0.1.0")


@router.get("/readyz", response_model=HealthResponse)
async def readyz() -> HealthResponse:
    # 阶段 1+ 在这里加向量库/模型服务的探活
    _ = get_settings()
    return HealthResponse(status="ready", version="0.1.0")
