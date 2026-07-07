"""查询路由：POST /v1/query，SSE 流式返回 AutoGen 消息。"""

from fastapi import APIRouter, Request
from sse_starlette.sse import EventSourceResponse

from src.agents.teams import build_query_team
from src.api.schemas import QueryRequest
from src.api.streaming import team_stream_to_sse
from src.core.config import get_settings
from src.core.logging import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/v1", tags=["query"])


@router.post("/query")
async def query(req: QueryRequest, request: Request):
    """主查询接口。返回 text/event-stream。

    每个请求构建独立的 Team 实例（Agent 内部消息状态需隔离）。
    """
    logger.info("query.received", query=req.query, session_id=req.session_id)
    team = build_query_team()

    async def event_gen():
        stream = team.run_stream(task=req.query)
        async for sse_event in team_stream_to_sse(stream):
            if await request.is_disconnected():
                logger.info("query.client_disconnected")
                break
            yield sse_event

    ping = get_settings().yaml_config.get("api", {}).get("sse_ping_interval", 15)
    return EventSourceResponse(event_gen(), ping=ping)
