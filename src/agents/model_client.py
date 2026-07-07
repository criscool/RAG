"""LLM 客户端工厂：走 OpenAI 兼容接口，任何兼容服务都能用。"""

from autogen_ext.models.openai import OpenAIChatCompletionClient

from src.core.config import get_settings

_clients: dict[str, OpenAIChatCompletionClient] = {}


def get_model_client(role: str = "writer") -> OpenAIChatCompletionClient:
    """按角色返回缓存的模型客户端。role: writer | router"""
    if role in _clients:
        return _clients[role]

    settings = get_settings()
    model = settings.llm_model_writer if role == "writer" else settings.llm_model_router

    client = OpenAIChatCompletionClient(
        model=model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        # 关闭对非 OpenAI 官方模型的严格校验，兼容 DeepSeek/Qwen 等
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "family": "unknown",
            "structured_output": True,
        },
    )
    _clients[role] = client
    return client


async def close_all_clients() -> None:
    for client in _clients.values():
        await client.close()
    _clients.clear()
