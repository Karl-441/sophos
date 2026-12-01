"""档案注入 — 构建本能记忆 prompt 块。"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sophos.memory.store import MemoryStore


async def build_core_profile_block(
    store: MemoryStore,
    *,
    scope_type: str,
    scope_id: int,
) -> str:
    """构建会话级静态核心档案块（自我档案 + 当前会话档案），放入静态 system 前缀。"""
    parts: list[str] = []
    self_content = await store.get_profile_self()
    if self_content:
        parts.append(f"自我: {self_content}")
    ctx_content = await store.get_profile_context(scope_type, scope_id)
    if ctx_content:
        parts.append(f"当前会话: {ctx_content}")
    if not parts:
        return ""
    return "[档案]\n" + "\n".join(parts)


async def build_user_profile_block(
    store: MemoryStore,
    *,
    context_user_ids: list[int],
    context_text: str,
) -> str:
    """构建动态匹配的用户档案块（按 user_id 升序），放入本轮尾部瞬态上下文。"""
    by_id = await store.get_profile_users_by_ids(sorted(set(context_user_ids)))
    by_kw = await store.get_profile_users_by_keyword(context_text)
    merged: dict[int, str] = {}
    for m in by_id + by_kw:
        uid = int(m["user_id"])
        if uid not in merged:
            merged[uid] = m["content"]
    if not merged:
        return ""
    user_lines = [f"- user_id={uid}: {merged[uid]}" for uid in sorted(merged)]
    return "[相关用户档案]\n" + "\n".join(user_lines)


async def build_profile_block(
    store: MemoryStore,
    *,
    scope_type: str,
    scope_id: int,
    context_user_ids: list[int],
    context_text: str,
) -> str:
    """构建完整档案 prompt 块。无内容时返回空字符串。"""
    parts: list[str] = []

    self_content = await store.get_profile_self()
    if self_content:
        parts.append(f"自我: {self_content}")

    ctx_content = await store.get_profile_context(scope_type, scope_id)
    if ctx_content:
        parts.append(f"当前会话: {ctx_content}")

    by_id = await store.get_profile_users_by_ids(sorted(set(context_user_ids)))
    by_kw = await store.get_profile_users_by_keyword(context_text)

    merged: dict[int, str] = {}
    for m in by_id + by_kw:
        uid = int(m["user_id"])
        if uid not in merged:
            merged[uid] = m["content"]
    if merged:
        parts.append("用户:\n" + "\n".join(f"- user_id={uid}: {merged[uid]}" for uid in sorted(merged)))

    if not parts:
        return ""
    return "[档案]\n" + "\n".join(parts)
