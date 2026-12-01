"""联网搜索服务商：每个服务商可配多个 Key，轮询负载均衡，失败的 Key 进入冷却并回退到其他 Key。"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import aiohttp
import asyncpg

from sophos import observability


@dataclass(frozen=True)
class Kind:
    label: str
    capabilities: frozenset[str]
    unit: str | None


KINDS: dict[str, Kind] = {
    "tavily": Kind("Tavily", frozenset({"search", "fetch"}), "credits"),
    "exa": Kind("Exa", frozenset({"search", "fetch"}), "USD"),
    "firecrawl": Kind("Firecrawl", frozenset({"search", "fetch"}), "credits"),
    "jina": Kind("Jina", frozenset({"search", "fetch"}), "tokens"),
    "brave": Kind("Brave", frozenset({"search"}), None),
    "serper": Kind("Serper", frozenset({"search"}), "credits"),
    "bocha": Kind("博查", frozenset({"search"}), None),
}

TOOL_CAPABILITY: dict[str, str] = {"web_search": "search", "web_fetch": "fetch"}

ENDPOINTS: dict[str, str] = {
    "tavily": "https://api.tavily.com",
    "exa": "https://api.exa.ai",
    "firecrawl": "https://api.firecrawl.dev/v2",
    "jina_search": "https://s.jina.ai",
    "jina_reader": "https://r.jina.ai",
    "brave": "https://api.search.brave.com/res/v1",
    "serper": "https://google.serper.dev",
    "bocha": "https://api.bochaai.com/v1",
}

_TIMEOUT = aiohttp.ClientTimeout(total=30)
_SNIPPET_CHARS = 2000


@dataclass
class Key:
    id: int
    api_key: str
    cooldown_until: float = 0.0
    last_error: str | None = None


@dataclass
class Provider:
    id: int
    alias: str
    kind: str
    keys: list[Key] = field(default_factory=list)
    cursor: int = 0

    @property
    def label(self) -> str:
        return KINDS[self.kind].label

    def key_order(self) -> list[Key]:
        """可用 Key 轮询排在前面；冷却中的 Key 按恢复时间排在最后，作为兜底。"""
        now = time.monotonic()
        ready = [k for k in self.keys if k.cooldown_until <= now]
        cooling = sorted((k for k in self.keys if k.cooldown_until > now), key=lambda k: k.cooldown_until)
        if ready:
            start = self.cursor % len(ready)
            self.cursor += 1
            ready = ready[start:] + ready[:start]
        return ready + cooling


_pool: asyncpg.Pool | None = None
_providers: dict[str, Provider] = {}
_selections: dict[str, str | None] = {}


async def init(pool: asyncpg.Pool) -> None:
    global _pool  # noqa: PLW0603
    _pool = pool
    await reload()


def _require_pool() -> asyncpg.Pool:
    if _pool is None:
        raise RuntimeError("search providers not initialized")
    return _pool


async def reload() -> None:
    pool = _require_pool()
    rows = await pool.fetch(
        """
        SELECT p.id, p.alias, p.kind, k.id AS key_id, k.api_key
        FROM search_providers p
        LEFT JOIN search_provider_keys k ON k.provider_id = p.id
        ORDER BY p.id, k.id
        """
    )
    old_keys = {k.id: k for p in _providers.values() for k in p.keys}
    old_cursors = {p.alias: p.cursor for p in _providers.values()}
    providers: dict[str, Provider] = {}
    for row in rows:
        provider = providers.get(row["alias"])
        if provider is None:
            provider = Provider(row["id"], row["alias"], row["kind"], cursor=old_cursors.get(row["alias"], 0))
            providers[row["alias"]] = provider
        if row["key_id"] is not None:
            old = old_keys.get(row["key_id"])
            provider.keys.append(old if old else Key(row["key_id"], row["api_key"]))
    _providers.clear()
    _providers.update(providers)

    selection_rows = await pool.fetch(
        "SELECT name, provider_alias FROM custom_tools WHERE name = ANY($1::text[])",
        list(TOOL_CAPABILITY),
    )
    _selections.clear()
    _selections.update({r["name"]: r["provider_alias"] for r in selection_rows})


def supports(provider: Provider, tool: str) -> bool:
    return TOOL_CAPABILITY[tool] in KINDS[provider.kind].capabilities


def resolve(tool: str) -> Provider | None:
    """工具实际使用的服务商：显式选择优先，未选择时取第一个支持该能力且有 Key 的服务商。"""
    alias = _selections.get(tool)
    if alias:
        provider = _providers.get(alias)
        return provider if provider and provider.keys and supports(provider, tool) else None
    return next((p for p in _providers.values() if p.keys and supports(p, tool)), None)


def selection(tool: str) -> str | None:
    return _selections.get(tool)


def mask(api_key: str) -> str:
    if len(api_key) <= 8:
        return "*" * len(api_key)
    return f"{api_key[:4]}{'*' * max(len(api_key) - 8, 4)}{api_key[-4:]}"


def _clean_keys(api_keys: Any) -> list[str]:
    if not isinstance(api_keys, list):
        raise ValueError("api_keys 必须是数组")
    keys = list(dict.fromkeys(str(k).strip() for k in api_keys if str(k).strip()))
    if not keys:
        raise ValueError("至少提供一个 API Key")
    return keys


async def list_providers() -> list[dict[str, Any]]:
    pool = _require_pool()
    usage_rows = await pool.fetch(
        """
        SELECT key_id, count(*)::int AS calls, count(*) FILTER (WHERE NOT success)::int AS failures
        FROM tool_usage
        WHERE key_id IS NOT NULL AND created_at >= now() - interval '24 hours'
        GROUP BY key_id
        """
    )
    usage = {r["key_id"]: dict(r) for r in usage_rows}
    now = time.monotonic()
    result = []
    for provider in _providers.values():
        keys = []
        for key in provider.keys:
            stats = usage.get(key.id, {})
            keys.append({
                "id": key.id,
                "masked": mask(key.api_key),
                "cooldown_seconds": max(0, math.ceil(key.cooldown_until - now)),
                "last_error": key.last_error,
                "calls": stats.get("calls", 0),
                "failures": stats.get("failures", 0),
            })
        result.append({
            "alias": provider.alias,
            "kind": provider.kind,
            "keys": keys,
            "tools": [tool for tool in TOOL_CAPABILITY if resolve(tool) is provider],
        })
    return result


def kinds_info() -> list[dict[str, Any]]:
    return [
        {"kind": kind, "label": info.label, "capabilities": sorted(info.capabilities), "unit": info.unit}
        for kind, info in KINDS.items()
    ]


async def create(alias: str, kind: str, api_keys: Any) -> None:
    alias = alias.strip()
    if not alias:
        raise ValueError("名称不能为空")
    if kind not in KINDS:
        raise ValueError(f"不支持的服务商类型: {kind}")
    keys = _clean_keys(api_keys)
    pool = _require_pool()
    async with pool.acquire() as conn, conn.transaction():
        provider_id = await conn.fetchval(
            "INSERT INTO search_providers (alias, kind) VALUES ($1, $2) ON CONFLICT (alias) DO NOTHING RETURNING id",
            alias, kind,
        )
        if provider_id is None:
            raise ValueError(f"服务商 '{alias}' 已存在")
        await conn.executemany(
            "INSERT INTO search_provider_keys (provider_id, api_key) VALUES ($1, $2)",
            [(provider_id, key) for key in keys],
        )
    await reload()


def _get(alias: str) -> Provider:
    provider = _providers.get(alias)
    if provider is None:
        raise LookupError(f"服务商 '{alias}' 不存在")
    return provider


async def add_keys(alias: str, api_keys: Any) -> int:
    provider = _get(alias)
    keys = _clean_keys(api_keys)
    pool = _require_pool()
    added = 0
    for key in keys:
        result = await pool.execute(
            "INSERT INTO search_provider_keys (provider_id, api_key) VALUES ($1, $2) ON CONFLICT DO NOTHING",
            provider.id, key,
        )
        added += result == "INSERT 0 1"
    await reload()
    return added


async def remove_key(alias: str, key_id: int) -> None:
    provider = _get(alias)
    result = await _require_pool().execute(
        "DELETE FROM search_provider_keys WHERE id = $1 AND provider_id = $2", key_id, provider.id,
    )
    if result == "DELETE 0":
        raise LookupError("Key 不存在")
    await reload()


def reveal_key(alias: str, key_id: int) -> str:
    provider = _get(alias)
    for key in provider.keys:
        if key.id == key_id:
            return key.api_key
    raise LookupError("Key 不存在")


async def remove(alias: str) -> None:
    _get(alias)
    bound = [tool for tool, selected in _selections.items() if selected == alias]
    if bound:
        raise ValueError(f"无法删除服务商 '{alias}'，仍被以下工具选择: {', '.join(bound)}")
    await _require_pool().execute("DELETE FROM search_providers WHERE alias = $1", alias)
    await reload()


def validate_selection(tool: str, alias: str | None) -> None:
    if tool not in TOOL_CAPABILITY:
        raise ValueError(f"工具 '{tool}' 不支持选择搜索服务商")
    if alias is None:
        return
    provider = _get(alias)
    if not supports(provider, tool):
        raise ValueError(f"{provider.label} 不支持 {tool}")


# ── 请求发送：负载均衡 + 失败回退 ─────────────────────────


# 只有请求本身有问题时才直接返回；其余失败（含 Tavily 432/433 额度用尽等私有状态码）都换 Key。
_REQUEST_ERRORS = frozenset({400, 404, 413, 422})


def _retryable(status: int | None) -> bool:
    return status not in _REQUEST_ERRORS


def _cooldown_seconds(status: int | None) -> float:
    if status in {401, 403}:
        return 600
    if status in {402, 432, 433}:
        return 3600
    if status == 429:
        return 60
    return 30


def _amount(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
        return float(value)
    return None


Inspect = Callable[[dict, observability.ToolCall], None]


async def _send(
    tool: str,
    provider: Provider,
    method: str,
    url: str,
    auth: Callable[[str], dict[str, str]],
    *,
    body: dict | None = None,
    params: dict | None = None,
    inspect: Inspect | None = None,
) -> dict:
    """一次逻辑请求。每个 HTTP 请求单独计数；可重试的失败换下一个 Key。"""
    last_error = "没有可用的 API Key"
    for key in provider.key_order():
        async with observability.tool_call(tool, provider=provider.alias, key_id=key.id) as call:
            status: int | None = None
            data: Any = None
            try:
                async with (
                    aiohttp.ClientSession() as session,
                    session.request(
                        method, url, json=body, params=params, headers=auth(key.api_key), timeout=_TIMEOUT,
                    ) as resp,
                ):
                    status = resp.status
                    if status == 200:
                        data = await resp.json(content_type=None)
                        if not isinstance(data, dict):
                            status, data = None, None
                            call.error = "响应格式无效"
                    else:
                        call.error = f"HTTP {status}"
            except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
                call.error = observability.error_summary(exc)
            if data is not None:
                key.cooldown_until = 0.0
                key.last_error = None
                if inspect:
                    inspect(data, call)
                return data
            last_error = call.error or "请求失败"
            if not _retryable(status):
                return {"error": f"{provider.label} 请求失败（{last_error}）"}
            key.cooldown_until = time.monotonic() + _cooldown_seconds(status)
            key.last_error = last_error
    return {"error": f"{provider.label} 请求失败（{last_error}）"}


def _bearer(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"}


def _credits(path: Callable[[dict], Any]) -> Inspect:
    def inspect(data: dict, call: observability.ToolCall) -> None:
        try:
            call.credits = _amount(path(data))
        except (AttributeError, TypeError):
            call.credits = None
    return inspect


def _snippet(text: Any) -> str:
    text = str(text or "")
    return text if len(text) <= _SNIPPET_CHARS else text[:_SNIPPET_CHARS] + "…"


async def search(tool: str, provider: Provider, query: str, *, max_results: int, depth: str) -> dict[str, Any]:
    kind = provider.kind
    answer = None
    if kind == "tavily":
        def inspect(data: dict, call: observability.ToolCall) -> None:
            call.credits = _amount((data.get("usage") or {}).get("credits"))
            if data.get("error"):
                call.error = "Tavily 返回错误"
        data = await _send(tool, provider, "POST", f"{ENDPOINTS['tavily']}/search", _bearer, body={
            "query": query, "search_depth": depth, "max_results": max_results,
            "include_answer": True, "include_usage": True,
        }, inspect=inspect)
        results = [
            {"title": r.get("title", ""), "url": r.get("url", ""), "content": r.get("content", "")}
            for r in data.get("results", [])
        ]
        answer = data.get("answer")
    elif kind == "exa":
        data = await _send(
            tool, provider, "POST", f"{ENDPOINTS['exa']}/search", lambda k: {"x-api-key": k},
            body={"query": query, "numResults": max_results, "contents": {"highlights": True}},
            inspect=_credits(lambda d: d["costDollars"]["total"]),
        )
        results = [
            {
                "title": r.get("title") or "", "url": r.get("url", ""),
                "content": "\n".join(r.get("highlights") or []) or _snippet(r.get("text") or r.get("summary")),
            }
            for r in data.get("results", [])
        ]
    elif kind == "firecrawl":
        data = await _send(
            tool, provider, "POST", f"{ENDPOINTS['firecrawl']}/search", _bearer,
            body={"query": query, "limit": max_results}, inspect=_credits(lambda d: d["creditsUsed"]),
        )
        web = (data.get("data") or {}).get("web", []) if isinstance(data.get("data"), dict) else []
        results = [
            {"title": r.get("title", ""), "url": r.get("url", ""), "content": r.get("description", "")} for r in web
        ]
    elif kind == "jina":
        data = await _send(
            tool, provider, "GET", f"{ENDPOINTS['jina_search']}/",
            lambda k: {**_bearer(k), "Accept": "application/json"},
            params={"q": query}, inspect=_credits(lambda d: d["meta"]["usage"]["tokens"]),
        )
        results = [
            {"title": r.get("title", ""), "url": r.get("url", ""),
             "content": _snippet(r.get("description") or r.get("content"))}
            for r in (data.get("data") or [])[:max_results]
        ]
    elif kind == "brave":
        data = await _send(
            tool, provider, "GET", f"{ENDPOINTS['brave']}/web/search",
            lambda k: {"X-Subscription-Token": k, "Accept": "application/json"},
            params={"q": query, "count": max_results},
        )
        results = [
            {"title": r.get("title", ""), "url": r.get("url", ""), "content": r.get("description", "")}
            for r in (data.get("web") or {}).get("results", [])
        ]
    elif kind == "serper":
        data = await _send(
            tool, provider, "POST", f"{ENDPOINTS['serper']}/search", lambda k: {"X-API-KEY": k},
            body={"q": query, "num": max_results}, inspect=_credits(lambda d: d["credits"]),
        )
        results = [
            {"title": r.get("title", ""), "url": r.get("link", ""), "content": r.get("snippet", "")}
            for r in data.get("organic", [])
        ]
        box = data.get("answerBox") or {}
        answer = box.get("answer") or box.get("snippet")
    elif kind == "bocha":
        def inspect(data: dict, call: observability.ToolCall) -> None:
            if data.get("code") not in (None, 200):
                call.error = f"博查返回错误 {data.get('code')}"
        data = await _send(
            tool, provider, "POST", f"{ENDPOINTS['bocha']}/web-search", _bearer,
            body={"query": query, "count": max_results, "summary": True}, inspect=inspect,
        )
        pages = ((data.get("data") or {}).get("webPages") or {}).get("value", [])
        results = [
            {"title": r.get("name", ""), "url": r.get("url", ""), "content": r.get("summary") or r.get("snippet", "")}
            for r in pages
        ]
    else:
        return {"error": f"不支持的服务商类型: {kind}"}
    if data.get("error") and not results:
        return {"error": data["error"] if isinstance(data["error"], str) else f"{provider.label} 返回错误"}
    out: dict[str, Any] = {"results": results}
    if answer:
        out["answer"] = answer
    return out


async def fetch(tool: str, provider: Provider, urls: list[str]) -> dict[str, Any]:
    kind = provider.kind
    results: list[dict[str, str]] = []
    failed: list[dict[str, str]] = []
    if kind == "tavily":
        def inspect(data: dict, call: observability.ToolCall) -> None:
            call.credits = _amount((data.get("usage") or {}).get("credits"))
            if data.get("failed_results"):
                call.error = f"{len(data['failed_results'])} 个页面提取失败"
            if data.get("error"):
                call.error = "Tavily 返回错误"
        data = await _send(
            tool, provider, "POST", f"{ENDPOINTS['tavily']}/extract", _bearer,
            body={"urls": urls, "include_usage": True}, inspect=inspect,
        )
        if data.get("error"):
            return {"error": data["error"] if isinstance(data["error"], str) else "Tavily 返回错误"}
        results = [{"url": r.get("url", ""), "content": r.get("raw_content", "")} for r in data.get("results", [])]
        failed = [{"url": f.get("url", ""), "error": f.get("error", "")} for f in data.get("failed_results", [])]
    elif kind == "exa":
        def inspect(data: dict, call: observability.ToolCall) -> None:
            call.credits = _amount((data.get("costDollars") or {}).get("total"))
            errors = [s for s in data.get("statuses", []) if s.get("status") == "error"]
            if errors:
                call.error = f"{len(errors)} 个页面提取失败"
        data = await _send(
            tool, provider, "POST", f"{ENDPOINTS['exa']}/contents", lambda k: {"x-api-key": k},
            body={"urls": urls, "text": True}, inspect=inspect,
        )
        if data.get("error"):
            return {"error": data["error"] if isinstance(data["error"], str) else "Exa 返回错误"}
        results = [{"url": r.get("url", ""), "content": r.get("text", "")} for r in data.get("results", [])]
        failed = [
            {"url": s.get("id", ""), "error": str((s.get("error") or {}).get("tag", "failed"))}
            for s in data.get("statuses", []) if s.get("status") == "error"
        ]
    elif kind in {"firecrawl", "jina"}:
        for url in urls:
            if kind == "firecrawl":
                def inspect(data: dict, call: observability.ToolCall) -> None:
                    if not data.get("success", True):
                        call.error = "Firecrawl 提取失败"
                data = await _send(
                    tool, provider, "POST", f"{ENDPOINTS['firecrawl']}/scrape", _bearer,
                    body={"url": url, "formats": ["markdown"], "onlyMainContent": True}, inspect=inspect,
                )
                content = (data.get("data") or {}).get("markdown") if isinstance(data.get("data"), dict) else None
            else:
                data = await _send(
                    tool, provider, "POST", f"{ENDPOINTS['jina_reader']}/",
                    lambda k: {**_bearer(k), "Accept": "application/json"},
                    body={"url": url}, inspect=_credits(lambda d: d["data"]["usage"]["tokens"]),
                )
                content = (data.get("data") or {}).get("content") if isinstance(data.get("data"), dict) else None
            if content is None:
                error = data.get("error")
                failed.append({"url": url, "error": error if isinstance(error, str) else "提取失败"})
            else:
                results.append({"url": url, "content": content})
        if not results and failed:
            return {"error": failed[0]["error"], "failed": failed}
    else:
        return {"error": f"{provider.label} 不支持网页提取"}
    out: dict[str, Any] = {"results": results}
    if failed:
        out["failed"] = failed
    return out
