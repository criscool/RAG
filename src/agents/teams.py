"""AutoGen Team 组装：MVP 用 RoundRobin（Retriever → Writer）。"""

from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat

from src.agents.retriever import build_retriever_agent
from src.agents.writer import build_writer_agent
from src.core.config import get_settings


def build_query_team() -> RoundRobinGroupChat:
    """每个请求调用一次；Team 内部持有消息状态，不可跨请求共享。"""
    cfg = get_settings().agents_cfg
    max_turns = cfg.get("max_turns", 6)
    terminate_kw = cfg.get("termination_keyword", "TERMINATE")

    retriever = build_retriever_agent()
    writer = build_writer_agent()

    termination = TextMentionTermination(terminate_kw) | MaxMessageTermination(max_turns)

    return RoundRobinGroupChat(
        participants=[retriever, writer],
        termination_condition=termination,
        max_turns=max_turns,
    )
