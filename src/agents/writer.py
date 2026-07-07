"""WriterAgent：基于 Retriever 提供的上下文生成带引用的最终回答。"""

from autogen_agentchat.agents import AssistantAgent

from src.agents.model_client import get_model_client
from src.core.config import get_settings


def build_writer_agent() -> AssistantAgent:
    cfg = get_settings().agents_cfg.get("writer", {})
    return AssistantAgent(
        name="writer",
        model_client=get_model_client("writer"),
        system_message=cfg.get("system_message", "你是回答智能体"),
        model_client_stream=True,  # 启用 token 级流式，便于 SSE 推 delta
    )
