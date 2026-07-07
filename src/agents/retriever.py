"""RetrieverAgent：负责调用检索工具、把结果格式化后交给 Writer。"""

from autogen_agentchat.agents import AssistantAgent

from src.agents.model_client import get_model_client
from src.agents.tools.search_tools import hybrid_search
from src.core.config import get_settings


def build_retriever_agent() -> AssistantAgent:
    cfg = get_settings().agents_cfg.get("retriever", {})
    return AssistantAgent(
        name="retriever",
        model_client=get_model_client("router"),
        tools=[hybrid_search],
        system_message=cfg.get("system_message", "你是检索智能体"),
        reflect_on_tool_use=True,  # 工具返回后让模型总结成【检索结果】
    )
