"""联网搜索服务商管理 API。"""

from aiohttp import web

from sophos import search_providers

routes = web.RouteTableDef()


def _key_id(request: web.Request) -> int:
    try:
        return int(request.match_info["key_id"])
    except ValueError:
        raise web.HTTPBadRequest(reason="key_id 无效") from None


@routes.get("/api/search-providers")
async def list_search_providers(request: web.Request) -> web.Response:
    return web.json_response({
        "providers": await search_providers.list_providers(),
        "kinds": search_providers.kinds_info(),
    })


@routes.post("/api/search-providers")
async def create_search_provider(request: web.Request) -> web.Response:
    payload = await request.json()
    try:
        await search_providers.create(
            str(payload.get("alias", "")), str(payload.get("kind", "")), payload.get("api_keys"),
        )
    except ValueError as exc:
        raise web.HTTPBadRequest(reason=str(exc)) from exc
    return web.json_response({"message": "搜索服务商已添加"})


@routes.delete("/api/search-providers/{alias}")
async def delete_search_provider(request: web.Request) -> web.Response:
    try:
        await search_providers.remove(request.match_info["alias"])
    except LookupError as exc:
        raise web.HTTPNotFound(reason=str(exc)) from exc
    except ValueError as exc:
        raise web.HTTPBadRequest(reason=str(exc)) from exc
    return web.json_response({"message": "搜索服务商已删除"})


@routes.post("/api/search-providers/{alias}/keys")
async def add_search_provider_keys(request: web.Request) -> web.Response:
    payload = await request.json()
    try:
        added = await search_providers.add_keys(request.match_info["alias"], payload.get("api_keys"))
    except LookupError as exc:
        raise web.HTTPNotFound(reason=str(exc)) from exc
    except ValueError as exc:
        raise web.HTTPBadRequest(reason=str(exc)) from exc
    return web.json_response({"message": f"已添加 {added} 个 Key"})


@routes.get("/api/search-providers/{alias}/keys/{key_id}")
async def reveal_search_provider_key(request: web.Request) -> web.Response:
    try:
        api_key = search_providers.reveal_key(request.match_info["alias"], _key_id(request))
    except LookupError as exc:
        raise web.HTTPNotFound(reason=str(exc)) from exc
    return web.json_response({"api_key": api_key})


@routes.delete("/api/search-providers/{alias}/keys/{key_id}")
async def delete_search_provider_key(request: web.Request) -> web.Response:
    try:
        await search_providers.remove_key(request.match_info["alias"], _key_id(request))
    except LookupError as exc:
        raise web.HTTPNotFound(reason=str(exc)) from exc
    return web.json_response({"message": "Key 已删除"})
