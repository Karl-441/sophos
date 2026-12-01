import json
import unittest
from unittest.mock import AsyncMock, patch

from sophos import runtime_config
from sophos.llm.context import _build_flat, _build_multi_turn, format_image_descriptions, format_new_messages
from sophos.message_store import MessageStore, reset_window_anchors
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


class AnchoredContextWindowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        reset_window_anchors()

    def tearDown(self) -> None:
        reset_window_anchors()

    async def test_anchored_window_grows_until_high_watermark_then_steps(self) -> None:
        all_rows = [{"id": i} for i in range(1, 200)]

        async def fake_fetch(sql: str, *args):
            if "m.id >= $2" in sql:
                anchor_id, limit = args[1], args[2]
                eligible = [r for r in all_rows if r["id"] <= current_max and r["id"] >= anchor_id]
                return list(reversed(eligible))[:limit]
            limit = args[1]
            eligible = [r for r in all_rows if r["id"] <= current_max]
            return list(reversed(eligible))[:limit]

        pool = AsyncMock()
        pool.fetch.side_effect = fake_fetch
        store = MessageStore(pool)

        with patch.dict(runtime_config._cache, {"max_context_messages": 100}):
            # Cold start at message 100 -> loads low_watermark=80 rows (21..100), anchors at 21
            current_max = 100
            r1 = await store.get_context(conversation_id=9)
            self.assertEqual((r1[0]["id"], r1[-1]["id"], len(r1)), (21, 100, 80))

            # Advance to message 140 -> stays anchored at 21, grows to high_watermark=120 rows (21..140)
            current_max = 140
            r2 = await store.get_context(conversation_id=9)
            self.assertEqual((r2[0]["id"], r2[-1]["id"], len(r2)), (21, 140, 120))

            # Advance to message 141 -> exceeds 120, steps back to 80 rows (62..141), new anchor=62
            current_max = 141
            r3 = await store.get_context(conversation_id=9)
            self.assertEqual((r3[0]["id"], r3[-1]["id"], len(r3)), (62, 141, 80))

            # Idle expiry resets back to 80 rows even below 120
            current_max = 155
            r4 = await store.get_context(conversation_id=9)
            self.assertEqual((r4[0]["id"], r4[-1]["id"], len(r4)), (62, 155, 94))
            r5 = await store.get_context(conversation_id=9, idle_ttl=-1.0)
            self.assertEqual((r5[0]["id"], r5[-1]["id"], len(r5)), (76, 155, 80))


if __name__ == "__main__":
    unittest.main()
