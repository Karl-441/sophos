"""Platform-neutral conversation and member management tools.

Read tools are ``input`` (collector), write tools are ``output`` (actor). Each tool requires
exactly one adapter capability; adapters implement the matching ``ConversationAdmin`` method.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from typing import Any, cast

from sophos.messaging import MessageService
from sophos.platform import Capability, ConversationAdmin, ConversationRef, MemberInfo, MemberRole
from sophos.tools.base import Tool

_CONVERSATION_PARAM = {"type": "integer", "description": "内部会话 ID；默认当前会话"}
_USER_PARAM = {"type": "integer", "description": "目标内部用户 ID"}


def serialize_member(member: MemberInfo) -> dict[str, Any]:
    data = asdict(member)
    data["role"] = member.role.value
    for key, value in list(data.items()):
        if isinstance(value, datetime):
            data[key] = value.isoformat()
        elif value in (None, "", {}):
            data.pop(key)
    return data


class _AdminTool(Tool):
    capability: Capability
    category = "output"
    group = "moderation"

    @property
    def required_capabilities(self) -> frozenset[str]:
        return frozenset({self.capability.value})

    async def _target(
        self, params: dict[str, Any], context: dict[str, Any]
    ) -> tuple[ConversationRef, ConversationAdmin]:
        service: MessageService = context["message_service"]
        conversation_id = int(params.get("conversation_id") or context["conversation_id"])
        conversation = await service.platform_store.get_conversation(conversation_id)
        if conversation is None:
            raise ValueError(f"会话不存在: {conversation_id}")
        adapter = service.router.for_account(conversation.account_id, self.capability)
        return conversation, cast(ConversationAdmin, adapter)

    @staticmethod
    def _ok(conversation: ConversationRef, **fields: Any) -> dict[str, Any]:
        return {"status": "ok", "conversation_id": conversation.conversation_id, **fields}


class ListConversationMembersTool(_AdminTool):
    capability = Capability.MEMBER_LIST
    category = "input"
    group = "directory"
    name = "list_conversation_members"
    description = "列出会话成员，返回内部用户 ID、显示名和角色（owner/admin/member）"
    parameters = {"type": "object", "properties": {"conversation_id": _CONVERSATION_PARAM}}

    async def execute(self, params: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        conversation, adapter = await self._target(params, context)
        members = await adapter.list_conversation_members(conversation)
        return {
            "conversation_id": conversation.conversation_id,
            "count": len(members),
            "members": [{"user_id": m.user_id, "display_name": m.display_name, "role": m.role.value} for m in members],
        }


class GetConversationMemberTool(_AdminTool):
    capability = Capability.MEMBER_INFO
    category = "input"
    group = "directory"
    name = "get_conversation_member"
    description = "查询会话中某个成员的详细信息：会话内昵称（群名片）、头衔、角色、入群时间、最后发言时间、禁言截止时间"
    parameters = {
        "type": "object",
        "properties": {"user_id": _USER_PARAM, "conversation_id": _CONVERSATION_PARAM},
        "required": ["user_id"],
    }

    async def execute(self, params: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        conversation, adapter = await self._target(params, context)
        member = await adapter.get_member_info(conversation, int(params["user_id"]))
        return {"conversation_id": conversation.conversation_id, **serialize_member(member)}


class KickMemberTool(_AdminTool):
    capability = Capability.MEMBER_KICK
    name = "kick_member"
    description = "将成员移出会话；block=true 时同时拒绝其再次加入"
    parameters = {
        "type": "object",
        "properties": {
            "user_id": _USER_PARAM,
            "conversation_id": _CONVERSATION_PARAM,
            "block": {"type": "boolean", "description": "是否拒绝再次加入，默认 false"},
            "reason": {"type": "string", "description": "原因；平台不支持时仅用于审计"},
        },
        "required": ["user_id"],
    }

    async def execute(self, params: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        conversation, adapter = await self._target(params, context)
        user_id = int(params["user_id"])
        await adapter.kick_member(
            conversation, user_id, block=bool(params.get("block", False)), reason=params.get("reason")
        )
        return self._ok(conversation, user_id=user_id)


class MuteMemberTool(_AdminTool):
    capability = Capability.MEMBER_MUTE
    name = "mute_member"
    description = "禁言成员指定秒数；duration_seconds=0 表示解除禁言"
    parameters = {
        "type": "object",
        "properties": {
            "user_id": _USER_PARAM,
            "duration_seconds": {"type": "integer", "minimum": 0, "description": "禁言秒数，0 为解除"},
            "conversation_id": _CONVERSATION_PARAM,
            "reason": {"type": "string", "description": "原因；平台不支持时仅用于审计"},
        },
        "required": ["user_id", "duration_seconds"],
    }

    async def execute(self, params: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        conversation, adapter = await self._target(params, context)
        user_id = int(params["user_id"])
        duration = max(int(params["duration_seconds"]), 0)
        await adapter.mute_member(conversation, user_id, duration_seconds=duration, reason=params.get("reason"))
        return self._ok(conversation, user_id=user_id, duration_seconds=duration)


class SetMemberNicknameTool(_AdminTool):
    capability = Capability.MEMBER_NICKNAME
    name = "set_member_nickname"
    description = "设置成员在会话内的昵称（QQ 群名片）；可以修改自己的。nickname 为空字符串表示清除"
    parameters = {
        "type": "object",
        "properties": {
            "user_id": _USER_PARAM,
            "nickname": {"type": "string", "description": "新的会话内昵称"},
            "conversation_id": _CONVERSATION_PARAM,
        },
        "required": ["user_id", "nickname"],
    }

    async def execute(self, params: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        conversation, adapter = await self._target(params, context)
        user_id = int(params["user_id"])
        await adapter.set_member_nickname(conversation, user_id, str(params["nickname"]))
        return self._ok(conversation, user_id=user_id, nickname=str(params["nickname"]))


class SetMemberTitleTool(_AdminTool):
    capability = Capability.MEMBER_TITLE
    name = "set_member_title"
    description = "设置成员的专属头衔；title 为空字符串表示清除。QQ 上需要机器人是群主"
    parameters = {
        "type": "object",
        "properties": {
            "user_id": _USER_PARAM,
            "title": {"type": "string", "description": "头衔文本"},
            "conversation_id": _CONVERSATION_PARAM,
        },
        "required": ["user_id", "title"],
    }

    async def execute(self, params: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        conversation, adapter = await self._target(params, context)
        user_id = int(params["user_id"])
        await adapter.set_member_title(conversation, user_id, str(params["title"]))
        return self._ok(conversation, user_id=user_id, title=str(params["title"]))


class SetMemberRoleTool(_AdminTool):
    capability = Capability.MEMBER_ROLE
    name = "set_member_role"
    description = "设置成员角色：admin 设为管理员，member 取消管理员。QQ 上需要机器人是群主"
    parameters = {
        "type": "object",
        "properties": {
            "user_id": _USER_PARAM,
            "role": {"type": "string", "enum": [MemberRole.ADMIN.value, MemberRole.MEMBER.value]},
            "conversation_id": _CONVERSATION_PARAM,
        },
        "required": ["user_id", "role"],
    }

    async def execute(self, params: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        conversation, adapter = await self._target(params, context)
        user_id = int(params["user_id"])
        role = MemberRole(str(params["role"]))
        await adapter.set_member_role(conversation, user_id, role)
        return self._ok(conversation, user_id=user_id, role=role.value)


class GetConversationInfoTool(_AdminTool):
    capability = Capability.CONVERSATION_INFO
    category = "input"
    group = "directory"
    name = "get_conversation_info"
    description = "从平台实时查询会话名称、成员数量等信息"
    parameters = {"type": "object", "properties": {"conversation_id": _CONVERSATION_PARAM}}

    async def execute(self, params: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        conversation, adapter = await self._target(params, context)
        info = await adapter.get_conversation_info(conversation)
        return {key: value for key, value in asdict(info).items() if value not in (None, "", {})}


class RenameConversationTool(_AdminTool):
    capability = Capability.CONVERSATION_RENAME
    name = "rename_conversation"
    description = "修改会话名称（QQ 群名）"
    parameters = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "新名称"},
            "conversation_id": _CONVERSATION_PARAM,
        },
        "required": ["name"],
    }

    async def execute(self, params: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        conversation, adapter = await self._target(params, context)
        name = str(params["name"]).strip()
        if not name:
            return {"error": "名称不能为空"}
        await adapter.rename_conversation(conversation, name)
        return self._ok(conversation, name=name)


class SetConversationMuteAllTool(_AdminTool):
    capability = Capability.CONVERSATION_MUTE_ALL
    name = "set_conversation_mute_all"
    description = "开启或关闭全员禁言"
    parameters = {
        "type": "object",
        "properties": {
            "enabled": {"type": "boolean", "description": "true 开启，false 关闭"},
            "conversation_id": _CONVERSATION_PARAM,
        },
        "required": ["enabled"],
    }

    async def execute(self, params: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        conversation, adapter = await self._target(params, context)
        enabled = bool(params["enabled"])
        await adapter.set_conversation_mute_all(conversation, enabled)
        return self._ok(conversation, enabled=enabled)


class PostAnnouncementTool(_AdminTool):
    capability = Capability.CONVERSATION_ANNOUNCE
    name = "post_announcement"
    description = "在会话中发布公告（QQ 群公告）"
    parameters = {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "公告正文"},
            "conversation_id": _CONVERSATION_PARAM,
        },
        "required": ["text"],
    }

    async def execute(self, params: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        conversation, adapter = await self._target(params, context)
        text = str(params["text"]).strip()
        if not text:
            return {"error": "公告内容不能为空"}
        await adapter.post_announcement(conversation, text)
        return self._ok(conversation)


class SetMessagePinnedTool(_AdminTool):
    capability = Capability.MESSAGE_PIN
    name = "set_message_pinned"
    description = "置顶或取消置顶一条消息（QQ 上为设为/移出精华消息）"
    parameters = {
        "type": "object",
        "properties": {
            "message_id": {"type": "integer", "description": "内部消息 ID"},
            "pinned": {"type": "boolean", "description": "true 置顶，false 取消，默认 true"},
        },
        "required": ["message_id"],
    }

    async def execute(self, params: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        service: MessageService = context["message_service"]
        message_id = int(params["message_id"])
        locator = await service.store.get_delivery_locator(message_id)
        if locator is None:
            return {"error": f"消息不存在或未投递: {message_id}"}
        binding_id, conversation_id, external_message_id = locator
        conversation = await service.platform_store.get_conversation(conversation_id)
        if conversation is None:
            return {"error": f"会话不存在: {conversation_id}"}
        adapter = cast(ConversationAdmin, service.router.for_binding(binding_id, self.capability))
        pinned = bool(params.get("pinned", True))
        await adapter.set_message_pinned(conversation, external_message_id, pinned)
        return self._ok(conversation, message_id=message_id, pinned=pinned)


class LeaveConversationTool(_AdminTool):
    capability = Capability.CONVERSATION_LEAVE
    name = "leave_conversation"
    description = "让机器人退出会话（退群）。不可撤销，仅在 Master 明确要求时使用"
    parameters = {"type": "object", "properties": {"conversation_id": _CONVERSATION_PARAM}}

    async def execute(self, params: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        conversation, adapter = await self._target(params, context)
        await adapter.leave_conversation(conversation)
        return self._ok(conversation)


CONVERSATION_ADMIN_TOOLS: list[Tool] = [
    ListConversationMembersTool(),
    GetConversationMemberTool(),
    GetConversationInfoTool(),
    KickMemberTool(),
    MuteMemberTool(),
    SetMemberNicknameTool(),
    SetMemberTitleTool(),
    SetMemberRoleTool(),
    RenameConversationTool(),
    SetConversationMuteAllTool(),
    PostAnnouncementTool(),
    SetMessagePinnedTool(),
    LeaveConversationTool(),
]
