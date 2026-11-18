import json
import unittest
from unittest.mock import AsyncMock, patch

from sophos import runtime_config
from sophos.llm.context import _build_flat, _build_multi_turn, format_image_descriptions, format_new_messages
from sophos.message_store import MessageStore
from sophos.tools.messaging import QueryMessagesTool


class EnrichmentContextTests(unittest.TestCase):
    def test_non_text_message_starts_pending(self) -> None:
        segments = [{"type": "text", "data": {"text": "看图"}}, {"type": "image", "data": {"url": "x"}}]
        self.assertEqual(MessageStore._initial_enrichment_status(segments), "pending")

    def test_text_message_starts_completed(self) -> None:
        segments = [{"type": "text", "data": {"text": "文本"}}]
        self.assertEqual(MessageStore._initial_enrichment_status(segments), "completed")

    def test_failed_image_is_visible_as_explicit_placeholder(self) -> None:
        row = {
            "enrichment_status": "failed",
            "raw_message": [{"type": "image", "data": {"url": "x"}}],
            "extra": {"images": [{"status": "failed", "error": "timeout"}]},
        }
        self.assertEqual(format_image_descriptions(row), "[图片解析失败]")

    def test_interrupted_image_without_extra_has_failure_placeholder(self) -> None:
        row = {
            "enrichment_status": "failed",
            "raw_message": [{"type": "image", "data": {"url": "x"}}],
            "extra": None,
        }
        self.assertEqual(format_image_descriptions(row), "[图片解析失败]")

    def test_deferred_image_is_shown_as_recognizing(self) -> None:
        row = {"enrichment_status": "completed", "extra": {"images_recognizing": True}}
        self.assertEqual(format_image_descriptions(row), "[图片识别中]")


class HistoryDisplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_mixed_reply_has_one_representation_in_every_history_view(self):
        row = {
            "id": 902, "reply_to_message_id": 901, "source": "sophos", "plain_text": "看这张，然后看文件",
            "raw_message": json.dumps([
                {"type": "reply", "data": {"external_message_id": "opaque"}},
                {"type": "mention", "data": {"display_name": "小林", "user_id": 3}},
                {"type": "text", "data": {"text": "看这张"}},
                {"type": "image", "data": {"url": "private-media-url"}},
                {"type": "text", "data": {"text": "，然后看文件"}},
                {"type": "file", "data": {"name": "表格.csv", "size": 22}},
                {"type": "message_bundle", "data": {"external_id": "opaque"}},
            ]),
            "extra": {"images": [{"hash": "abc", "description": "销量图"}],
                      "rich_previews": ["[合并转发 共1条:\n  小林: 周三最高\n]"]},
        }
        store = AsyncMock()
        store.query_by_time_range.return_value = [row]
        with patch.dict(runtime_config._cache, {"llm_bot_schema": "#{{mid}}：{{message}}"}):
            message = _build_multi_turn([row], "prompt")[1]
            flat = _build_flat([row], "prompt")[1]["content"]
            incremental = format_new_messages([row])
            query = await QueryMessagesTool().execute({}, {"store": store, "conversation_id": 1})
        expected = ("#902 · 回复 #901：@小林看这张[图片(abc): 销量图]，然后看文件[文件: 表格.csv 22 B]"
                    "[合并转发 共1条:\n  小林: 周三最高\n]")
        self.assertEqual(message, {"role": "assistant", "content": expected})
        self.assertTrue(flat.endswith(expected))
        self.assertTrue(incremental.endswith(expected))
        self.assertEqual(query["messages"], expected)

    def test_plain_history_with_literal_call_is_preserved(self):
        text = 'send_message(text="示例")'
        with patch.dict(runtime_config._cache, {"llm_user_schema": "{{message}}"}):
            self.assertEqual(_build_multi_turn([{"plain_text": text}], "")[1], {"role": "user", "content": text})


if __name__ == "__main__":
    unittest.main()
