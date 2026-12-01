"""联网工具：搜索 / 网页提取（按工具管理中选择的服务商）+ 图片查看。"""

import logging
from typing import Any

import aiohttp

from sophos import observability, runtime_config, search_providers
from sophos.tools.base import Tool

logger = logging.getLogger(__name__)

_IMAGE_MAX_BYTES = 10 * 1024 * 1024  # 10 MB


def _scope(context: dict):
    values = {"conversation_id": context["conversation_id"]} if "conversation_id" in context else {}
    return observability.scope(**values)


class WebSearchTool(Tool):
    """联网搜索。"""

    @property
    def group(self) -> str:
        return "web"

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return (
            "联网搜索。返回搜索结果列表，部分服务商附带摘要。"
            "search_depth 可选 basic（快速）或 advanced（更详细，仅部分服务商支持，消耗更多额度）。"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
                "search_depth": {
                    "type": "string",
                    "enum": ["basic", "advanced"],
                    "description": "搜索深度，默认 basic",
                },
            },
            "required": ["query"],
        }

    async def execute(self, params: dict[str, Any], context: dict[str, Any]) -> Any:
        provider = search_providers.resolve(self.name)
        if provider is None:
            return {"error": "未配置可用的搜索服务商"}
        with _scope(context):
            return await search_providers.search(
                self.name, provider, params["query"],
                max_results=runtime_config.get("web_search_max_results"),
                depth=params.get("search_depth", "basic"),
            )


class WebFetchTool(Tool):
    """网页内容提取。"""

    @property
    def group(self) -> str:
        return "web"

    @property
    def name(self) -> str:
        return "web_fetch"

    @property
    def description(self) -> str:
        return "获取网页正文内容。传入 URL 列表（最多 5 个），返回各页面的提取文本。"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "urls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "要提取内容的 URL 列表，最多 5 个",
                },
            },
            "required": ["urls"],
        }

    async def execute(self, params: dict[str, Any], context: dict[str, Any]) -> Any:
        provider = search_providers.resolve(self.name)
        if provider is None:
            return {"error": "未配置可用的网页提取服务商"}
        with _scope(context):
            return await search_providers.fetch(self.name, provider, params["urls"][:5])


class ViewImageTool(Tool):
    """抓取网络图片并通过 VLM 描述。"""

    @property
    def group(self) -> str:
        return "vision"

    @property
    def name(self) -> str:
        return "view_image"

    @property
    def description(self) -> str:
        return "查看网络图片。传入图片 URL，返回图片的视觉描述。抓取失败则返回错误。"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "图片 URL"},
            },
            "required": ["url"],
        }

    async def execute(self, params: dict[str, Any], context: dict[str, Any]) -> Any:
        vision_provider = context.get("vision_provider")
        if not vision_provider:
            return {"error": "vision provider 未配置"}
        url = params["url"]
        try:
            async with (
                aiohttp.ClientSession() as session,
                session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp,
            ):
                if resp.status != 200:
                    return {"error": f"HTTP {resp.status}"}
                ct = resp.content_type or ""
                if not ct.startswith("image/"):
                    return {"error": f"非图片类型: {ct}"}
                data = await resp.read()
                if len(data) > _IMAGE_MAX_BYTES:
                    return {"error": "图片过大（>10MB）"}
        except Exception as e:
            return {"error": f"抓取失败: {e}"}
        mime_type = ct.split(";")[0].strip()
        from sophos.vision import describe_image

        try:
            desc = await describe_image(vision_provider, data, mime_type)
        except Exception as e:
            logger.warning("VLM describe_image failed: %s", e)
            return {"error": f"VLM 描述失败: {e}"}
        return {"description": desc}


WEB_TOOLS: list[Tool] = [
    WebSearchTool(),
    WebFetchTool(),
    ViewImageTool(),
]
