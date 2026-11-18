import unittest
from unittest.mock import AsyncMock, Mock, patch

from sophos import observability, pipeline
from sophos.platform import ConversationKind


class PipelineFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_workflow_is_recorded_without_sending_a_chat_message(self):
        ctx = Mock(conversation_id=42, user_id=3, self_user_id=5, state={}, store=AsyncMock())
        ctx.message.conversation.kind = ConversationKind.GROUP
        ctx.message_service.send_message = AsyncMock()
        ctx.adapter.capabilities = frozenset()
        ctx.store.get_recent_global.return_value = []
        pool = AsyncMock()
        pool.fetch.return_value = []
        failure = ValueError("malformed tool call")
        trace = observability.ResponseTrace()
        with (
            observability.scope(conversation_id=42, response=trace),
            patch.object(pipeline, "get_pool", return_value=pool),
            patch.object(pipeline, "build_prompt_values", new=AsyncMock(return_value={})),
            patch.object(pipeline, "build_chat_context_snapshot", new=AsyncMock(return_value=([], 0))),
            patch.object(pipeline, "_load_tool_disabled_state", new=AsyncMock()),
            patch("sophos.user_policy._ensure_cache", new=AsyncMock(return_value={})),
            patch("sophos.permission.get_tool_whitelist", new=AsyncMock(return_value=None)),
            patch.object(pipeline.WorkflowEngine, "run", new=AsyncMock(side_effect=failure)),
            patch.object(observability, "record_error", new_callable=AsyncMock) as record_error,
            self.assertLogs("sophos", level="ERROR"),
        ):
            await pipeline._handle_llm_trigger(ctx)

        record_error.assert_awaited_once_with("workflow", failure)
        self.assertTrue(trace.failed)
        ctx.message_service.send_message.assert_not_awaited()
