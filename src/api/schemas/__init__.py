"""统一 Pydantic 请求/响应模型。"""

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="用户提问")
    session_id: str | None = Field(default=None, description="会话 ID（阶段 4 起用）")


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
