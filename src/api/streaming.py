"""AutoGen 消息流 → SSE 事件适配。

关键点：
- writer.token   → 流式渲染答案
- retriever.tool_result → 展示检索结果给"思考过程"面板
- agent.message  → 完整消息落定（备用）
- done           → 流结束
"""

import json
from collections.abc import AsyncIterator
from typing import Any

from autogen_agentchat.base import TaskResult
from autogen_agentchat.messages import (
    ModelClientStreamingChunkEvent,
    TextMessage,
    ToolCallExecutionEvent,
    ToolCallRequestEvent,
)

from src.core.logging import get_logger

logger = get_logger(__name__)


def _sse(event: str, data: dict[str, Any]) -> dict[str, str]:
    return {"event": event, "data": json.dumps(data, ensure_ascii=False)}


async def team_stream_to_sse(stream: AsyncIterator[Any]) -> AsyncIterator[dict[str, str]]:
    """把 Team.run_stream() 的产物转成 SSE 事件字典。

    在外层包一层 try，任何 Agent/LLM/工具异常都转成 error 事件推给客户端，
    避免服务端 500 导致连接被 peer close，客户端只能看到 RemoteProtocolError。
    """
    try:
        async for msg in stream:
            try:
                # 1) Writer 的 token 级流式
                if isinstance(msg, ModelClientStreamingChunkEvent):
                    if msg.source == "writer":
                        yield _sse("writer.token", {"delta": msg.content})
                    continue

                # 2) Retriever 的工具调用请求
                if isinstance(msg, ToolCallRequestEvent):
                    calls = [
                        {"name": c.name, "arguments": c.arguments}
                        for c in (msg.content or [])
                    ]
                    yield _sse(f"{msg.source}.tool_call", {"calls": calls})
                    continue

                # 3) 工具执行结果
                if isinstance(msg, ToolCallExecutionEvent):
                    results = [
                        {"name": r.name, "content": r.content, "is_error": r.is_error}
                        for r in (msg.content or [])
                    ]
                    yield _sse(f"{msg.source}.tool_result", {"results": results})
                    continue

                # 4) Agent 落定的完整文本消息（非流式）
                if isinstance(msg, TextMessage):
                    yield _sse(
                        "agent.message",
                        {"source": msg.source, "content": msg.content},
                    )
                    continue

                # 5) Team 结束
                if isinstance(msg, TaskResult):
                    yield _sse(
                        "done",
                        {"stop_reason": msg.stop_reason, "n_messages": len(msg.messages)},
                    )
                    continue

            except Exception as e:  # noqa: BLE001
                logger.warning("sse.adapter.msg_error", error=str(e), msg_type=type(msg).__name__)
                yield _sse("error", {"message": str(e), "type": type(e).__name__})

    except Exception as e:  # noqa: BLE001
        # 顶层：AutoGen 内部（LLM 调用、工具执行等）抛异常时走这里
        logger.exception("sse.adapter.stream_error")
        yield _sse(
            "error",
            {
                "message": str(e),
                "type": type(e).__name__,
                "hint": "看 uvicorn 服务端日志获取完整堆栈",
            },
        )
        yield _sse("done", {"stop_reason": f"error: {type(e).__name__}"})
