import json
import unittest
from collections import deque
from unittest.mock import AsyncMock, patch

import aiohttp

from sophos.llm.anthropic import AnthropicProvider
from sophos.llm.gemini import GeminiProvider, GeminiToolCallFormatError
from sophos.llm.openai_compat import OpenAICompatProvider
from sophos.llm.provider import CachePlan, OpenAIRequestPolicy, ProviderRequestOptions
from sophos.llm.schema import (
    compile_openai_strict_schema,
    strip_boundary_nulls,
)
from sophos.tools.messaging import SendMessageTool

TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Lookup an item",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
                "filters": {
                    "type": "object",
                    "properties": {"owner": {"type": "string"}},
                },
            },
            "required": ["query"],
        },
    },
}


class StrictSchemaTests(unittest.TestCase):
    def test_openai_compilation_is_recursive_and_preserves_canonical_schema(self) -> None:
        canonical = TOOL["function"]["parameters"]
        compiled = compile_openai_strict_schema(canonical)

        self.assertNotIn("additionalProperties", canonical)
        self.assertEqual(compiled["required"], ["query", "limit", "filters"])
        self.assertFalse(compiled["additionalProperties"])
        self.assertEqual(compiled["properties"]["limit"]["type"], ["integer", "null"])
        nested = compiled["properties"]["filters"]
        self.assertFalse(nested["additionalProperties"])
        self.assertEqual(nested["required"], ["owner"])

    def test_boundary_nulls_are_removed_only_for_optional_fields(self) -> None:
        canonical = TOOL["function"]["parameters"]
        params = {"query": "x", "limit": None, "filters": {"owner": None}}
        self.assertEqual(strip_boundary_nulls(params, canonical), {"query": "x", "filters": {}})


class ProviderCompilationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.messages = [
            {"role": "system", "content": "stable"},
            {"role": "user", "content": "dynamic"},
        ]
        self.options = ProviderRequestOptions(
            tool_choice="required",
            cache=CachePlan(key="workflow:collector", preferred_ttl_seconds=3600),
        )

    def test_openai_compatible_enables_strict_tools_and_cache_key(self) -> None:
        provider = OpenAICompatProvider(
            base_url="https://gateway.example/v1",
            api_key="test",
            model="model",
        )
        payload = provider._build_payload(self.messages, [TOOL], None, None, self.options)

        function = payload["tools"][0]["function"]
        self.assertTrue(function["strict"])
        self.assertFalse(function["parameters"]["additionalProperties"])
        self.assertEqual(payload["tool_choice"], "required")
        self.assertEqual(payload["prompt_cache_key"], "workflow:collector")

    def test_openai_cache_retention_policy_is_compiled_when_configured(self) -> None:
        provider = OpenAICompatProvider(
            base_url="https://api.openai.com/v1",
            api_key="test",
            model="gpt-5",
            request_policy=OpenAIRequestPolicy(cache_retention="24h"),
        )
        payload = provider._build_payload(self.messages, [TOOL], None, None, self.options)
        self.assertEqual(payload["prompt_cache_retention"], "24h")

    def test_openai_policy_filters_unsupported_body_parameters(self) -> None:
        policy = OpenAIRequestPolicy(
            allowed_body_parameters=frozenset({"model", "messages", "max_tokens", "tools"}),
            accumulated_message_fields=frozenset({"reasoning_content"}),
            requires_assistant_content_for_tool_calls=True,
            strict_optional_mode="required",
        )
        provider = OpenAICompatProvider(
            base_url="https://api.deepseek.com/beta",
            api_key="test",
            model="deepseek-v4-flash",
            default_temperature=0.0,
            extra_body={"thinking": {"type": "enabled"}},
            request_policy=policy,
        )
        payload = provider._build_payload(self.messages, [TOOL], None, None, self.options)

        self.assertEqual(set(payload), {"model", "messages", "max_tokens", "tools"})
        self.assertTrue(payload["tools"][0]["function"]["strict"])
        self.assertEqual(
            payload["tools"][0]["function"]["parameters"]["properties"]["limit"]["type"],
            "integer",
        )

    def test_openai_policy_keeps_reasoning_history_and_required_content(self) -> None:
        provider = OpenAICompatProvider(
            base_url="https://api.deepseek.com/beta",
            api_key="test",
            model="deepseek-v4-flash",
            request_policy=OpenAIRequestPolicy(
                accumulated_message_fields=frozenset({"reasoning_content"}),
                requires_assistant_content_for_tool_calls=True,
            ),
        )
        response = provider._parse_response(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "reasoning_content": "full reasoning",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {"name": "lookup", "arguments": "{}"},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        )

        self.assertEqual(response["message"]["reasoning_content"], "full reasoning")
        self.assertEqual(response["message"]["content"], "")

    def test_openai_payload_strips_private_fields_and_repairs_tool_sequences(self) -> None:
        provider = OpenAICompatProvider(
            base_url="https://gateway.example/v1",
            api_key="test",
            model="model",
            request_policy=OpenAIRequestPolicy(
                accumulated_message_fields=frozenset({"reasoning_content"}),
            ),
        )
        messages = [
            {"role": "system", "content": "stable"},
            {
                "role": "assistant",
                "content": "thinking",
                "reasoning_content": "keep me",
                "function_call": {"name": "legacy"},
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                        "thought_signature": "secret",
                    }
                ],
            },
            {"role": "user", "content": "follow up"},
        ]
        payload = provider._build_payload(messages, [TOOL], None, None, self.options)
        sent = payload["messages"]

        self.assertEqual(sent[1]["reasoning_content"], "keep me")
        self.assertNotIn("function_call", sent[1])
        self.assertNotIn("tool_calls", sent[1])
        self.assertEqual(sent[1]["content"], "thinking")
        self.assertEqual(sent[2]["role"], "user")

    def test_openai_payload_keeps_matched_tool_results(self) -> None:
        provider = OpenAICompatProvider(
            base_url="https://gateway.example/v1",
            api_key="test",
            model="model",
        )
        messages = [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "name": "lookup", "content": "{}"},
        ]
        payload = provider._build_payload(messages, [TOOL], None, None, self.options)
        sent = payload["messages"]
        self.assertEqual(sent[1]["tool_calls"][0]["id"], "call-1")
        self.assertEqual(sent[2]["role"], "tool")
        self.assertNotIn("thought_signature", sent[1]["tool_calls"][0])


class ProviderStreamingPolicyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.messages = [
            {"role": "system", "content": "stable"},
            {"role": "user", "content": "dynamic"},
        ]
        self.options = ProviderRequestOptions(
            tool_choice="required",
            cache=CachePlan(key="workflow:collector", preferred_ttl_seconds=3600),
        )

    async def test_reasoning_content_is_accumulated_across_stream_chunks(self) -> None:
        class Content:
            def __init__(self) -> None:
                second_chunk = {
                    "choices": [
                        {
                            "delta": {
                                "reasoning_content": "second",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call-1",
                                        "type": "function",
                                        "function": {
                                            "name": "lookup",
                                            "arguments": "{}",
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
                self.lines = deque(
                    [
                        b'data: {"choices":[{"delta":{"reasoning_content":"first "}}]}\n',
                        f"data: {json.dumps(second_chunk)}\n".encode(),
                        b"data: [DONE]\n",
                    ]
                )

            async def readline(self) -> bytes:
                return self.lines.popleft() if self.lines else b""

        class Response:
            content = Content()

        provider = OpenAICompatProvider(
            base_url="https://api.deepseek.com/beta",
            api_key="test",
            model="deepseek-v4-flash",
            request_policy=OpenAIRequestPolicy(
                accumulated_message_fields=frozenset({"reasoning_content"}),
                requires_assistant_content_for_tool_calls=True,
            ),
        )
        response = await provider._consume_stream(Response())  # type: ignore[arg-type]

        self.assertEqual(response["message"]["reasoning_content"], "first second")
        self.assertEqual(response["message"]["content"], "")

    def test_anthropic_uses_native_strict_and_cache_controls(self) -> None:
        provider = AnthropicProvider(
            base_url="https://api.anthropic.com",
            api_key="test",
            model="model",
        )
        messages = [
            {"role": "system", "content": "stable"},
            {"role": "user", "content": "msg-1"},
            {"role": "user", "content": "msg-2"},
            {"role": "user", "content": "<runtime_context>ephemeral</runtime_context>"},
        ]
        options = ProviderRequestOptions(
            tool_choice="required",
            cache=CachePlan(
                key="workflow:collector:7",
                preferred_ttl_seconds=3600,
                message_checkpoints=(1, 2),
            ),
        )
        payload = provider._build_payload(messages, [TOOL], None, None, options)

        self.assertTrue(payload["tools"][0]["strict"])
        self.assertFalse(payload["tools"][0]["input_schema"]["additionalProperties"])
        self.assertEqual(payload["tool_choice"], {"type": "any"})
        self.assertNotIn("cache_control", payload)
        expected_cc = {"type": "ephemeral", "ttl": "1h"}
        self.assertEqual(payload["system"], [{"type": "text", "text": "stable", "cache_control": expected_cc}])
        # Consecutive user messages coalesce into distinct blocks of a single user turn,
        # preserving exact block boundaries before ephemeral tail blocks.
        self.assertEqual(len(payload["messages"]), 1)
        user_blocks = payload["messages"][0]["content"]
        self.assertEqual(
            user_blocks,
            [
                {"type": "text", "text": "msg-1", "cache_control": expected_cc},
                {"type": "text", "text": "msg-2", "cache_control": expected_cc},
                {"type": "text", "text": "<runtime_context>ephemeral</runtime_context>"},
            ],
        )

    def test_gemini_coalesces_consecutive_same_role_text_turns(self) -> None:
        provider = GeminiProvider(
            base_url="https://generativelanguage.googleapis.com",
            api_key="test",
            model="model",
        )
        _, contents = provider._convert_messages(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u1"},
                {"role": "user", "content": "u2"},
                {"role": "assistant", "content": "a1"},
                {"role": "assistant", "content": "a2"},
                {"role": "user", "content": "<runtime_context>tail</runtime_context>"},
            ]
        )
        self.assertEqual([c["role"] for c in contents], ["user", "model", "user"])
        self.assertEqual(contents[0]["parts"], [{"text": "u1"}, {"text": "u2"}])
        self.assertEqual(contents[1]["parts"], [{"text": "a1"}, {"text": "a2"}])
        self.assertEqual(contents[2]["parts"], [{"text": "<runtime_context>tail</runtime_context>"}])

    def test_gemini_keeps_user_text_separate_from_function_response_turn(self) -> None:
        provider = GeminiProvider(
            base_url="https://aiplatform.googleapis.com/v1/publishers/google",
            api_key="test",
            model="model",
        )
        _, contents = provider._convert_messages(
            [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"q":"a"}'},
                            "thought_signature": "sig-1",
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-1",
                    "name": "lookup",
                    "content": '{"ok":true}',
                },
                {"role": "user", "content": "[新消息] 1"},
                {"role": "user", "content": "[新消息] 2"},
            ]
        )
        self.assertEqual([c["role"] for c in contents], ["user", "model", "user", "user"])
        self.assertEqual(
            contents[2]["parts"],
            [{"functionResponse": {"name": "lookup", "response": {"ok": True}}}],
        )
        self.assertEqual(
            contents[3]["parts"],
            [{"text": "[新消息] 1"}, {"text": "[新消息] 2"}],
        )

    def test_gemini_uses_validated_or_any_function_calling(self) -> None:
        provider = GeminiProvider(
            base_url="https://generativelanguage.googleapis.com",
            api_key="test",
            model="model",
        )
        required_payload = provider._build_payload(
            self.messages,
            [TOOL],
            None,
            None,
            self.options,
        )
        auto_payload = provider._build_payload(
            self.messages,
            [TOOL],
            None,
            None,
            ProviderRequestOptions(),
        )

        self.assertEqual(
            required_payload["toolConfig"]["functionCallingConfig"]["mode"],
            "ANY",
        )
        self.assertEqual(
            auto_payload["toolConfig"]["functionCallingConfig"]["mode"],
            "VALIDATED",
        )

    def test_gemini_removes_unsupported_additional_properties_recursively(self) -> None:
        tool = {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "filters": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {"owner": {"type": "string"}},
                        }
                    },
                },
            },
        }
        provider = GeminiProvider(
            base_url="https://generativelanguage.googleapis.com",
            api_key="test",
            model="model",
        )

        payload = provider._build_payload(self.messages, [tool], None, None, self.options)

        parameters = payload["tools"][0]["functionDeclarations"][0]["parameters"]
        self.assertNotIn("additionalProperties", parameters)
        self.assertNotIn("additionalProperties", parameters["properties"]["filters"])
        self.assertFalse(tool["function"]["parameters"]["additionalProperties"])

    def test_gemini_replays_imported_and_signed_calls_as_native_parts(self) -> None:
        provider = GeminiProvider(
            base_url="https://generativelanguage.googleapis.com",
            api_key="test",
            model="model",
        )
        messages = [
            {"role": "system", "content": "stable"},
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "gemini-1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"query":"a"}'},
                        "thought_signature": "sig-1",
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "gemini-1",
                "name": "lookup",
                "content": '{"ok":true}',
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "collector-1",
                        "type": "function",
                        "function": {
                            "name": "query_messages",
                            "arguments": '{"limit":40}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "collector-1",
                "name": "query_messages",
                "content": '{"messages":"log"}',
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "gemini-2",
                        "type": "function",
                        "function": {"name": "send_message", "arguments": '{"text":"hi"}'},
                        "thought_signature": "sig-2",
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "gemini-2",
                "name": "send_message",
                "content": '{"status":"ok"}',
            },
        ]

        _, contents = provider._convert_messages(messages)

        self.assertEqual(
            [content["role"] for content in contents],
            ["user", "model", "user", "model", "user", "model", "user"],
        )
        self.assertEqual(
            contents[1]["parts"],
            [
                {
                    "functionCall": {"name": "lookup", "args": {"query": "a"}},
                    "thoughtSignature": "sig-1",
                }
            ],
        )
        self.assertEqual(contents[2]["parts"][0]["functionResponse"]["name"], "lookup")
        self.assertEqual(contents[3]["parts"], [{
            "functionCall": {"name": "query_messages", "args": {"limit": 40}},
            "thoughtSignature": "skip_thought_signature_validator",
        }])
        self.assertEqual(contents[4]["parts"], [{
            "functionResponse": {"name": "query_messages", "response": {"messages": "log"}},
        }])
        self.assertEqual(
            contents[5]["parts"],
            [
                {
                    "functionCall": {"name": "send_message", "args": {"text": "hi"}},
                    "thoughtSignature": "sig-2",
                }
            ],
        )
        self.assertEqual(
            [call.get("thought_signature") for call in messages[2]["tool_calls"]],
            ["sig-1"],
        )

    def test_native_cache_usage_is_preserved(self) -> None:
        response = GeminiProvider._parse_gemini_response(
            {
                "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "candidatesTokenCount": 5,
                    "totalTokenCount": 105,
                    "cachedContentTokenCount": 80,
                },
                "responseId": "response-1",
            }
        )

        usage = response["usage"]
        assert usage is not None
        self.assertEqual(usage["cached_input_tokens"], 80)
        self.assertEqual(response["native_metadata"]["responseId"], "response-1")


class GeminiRetryTests(unittest.IsolatedAsyncioTestCase):
    class Response:
        def __init__(
            self,
            status: int,
            *,
            body: str = "",
            data: dict | None = None,
            headers: dict[str, str] | None = None,
        ) -> None:
            self.status = status
            self._body = body
            self._data = data or {}
            self.headers = headers or {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def text(self) -> str:
            return self._body

        async def json(self) -> dict:
            return self._data

    class Session:
        closed = False

        def __init__(self, outcomes: list) -> None:
            self.outcomes = deque(outcomes)
            self.post_count = 0

        def post(self, *args, **kwargs):
            self.post_count += 1
            outcome = self.outcomes.popleft()
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    @staticmethod
    def _provider(session) -> GeminiProvider:
        provider = GeminiProvider(
            base_url="https://generativelanguage.googleapis.com",
            api_key="test",
            model="model",
            stream=False,
        )
        provider._session = session
        return provider

    async def _text_chat(self, text, *, required=True, native=False, stream=False, reason="STOP"):
        parts = [{"text": text}]
        if native:
            parts.append({"functionCall": {"name": "send_message", "args": {"text": "native"}}})
        data = {"candidates": [{"content": {"parts": parts}, "finishReason": reason}]}
        reply = self.Response(200, data=data)
        if stream:
            chunks = [{"candidates": [{"content": {"parts": [{"text": text[:3]}]}}]},
                      {"candidates": [{"content": {"parts": [{"text": text[3:]}]}, "finishReason": reason}]}]
            reply.content = AsyncMock()
            reply.content.readline.side_effect = [*(f"data: {json.dumps(c)}\n".encode() for c in chunks), b""]
        provider = self._provider(self.Session([reply]))
        provider._stream = stream
        return await provider.chat(
            [{"role": "user", "content": "hi"}], [SendMessageTool().to_function_schema()],
            request_options=ProviderRequestOptions(tool_choice="required" if required else "auto"),
        )

    async def test_recovers_one_declared_call_with_reply_target(self):
        for text, stream in [
            ('send_message(reply_to_message_id=123, text="好 (OK)")', True),
            ('send_message(reply_to_message_id=123) 好 (OK)', False),
            ('send_message({"text":"好 (OK)", "reply_to_message_id":123})', False),
        ]:
            with self.subTest(text=text):
                response = await self._text_chat(text, stream=stream)
                self.assertEqual(response["finish_reason"], "tool_calls")
                self.assertNotIn("content", response["message"])
                call, = response["message"]["tool_calls"]
                self.assertEqual(call["function"]["name"], "send_message")
                self.assertEqual(json.loads(call["function"]["arguments"]),
                                 {"reply_to_message_id": 123, "text": "好 (OK)"})

    async def test_malformed_or_unavailable_text_call_fails_closed(self):
        for text in ['例如 send_message(text="hi")', '```send_message(text="hi")```', 'recall_message(message_id=23)',
                     'send_message(text=other())', 'send_message(text=3)', 'send_message()',
                     'send_message(text="first"); send_message(text="second")']:
            with self.subTest(text=text), self.assertRaises(GeminiToolCallFormatError):
                await self._text_chat(text)
        with self.assertRaises(GeminiToolCallFormatError):
            await self._text_chat('send_message(reply_to_message_id=1) partial', stream=True, reason="MAX_TOKENS")

    async def test_native_call_and_auto_text_take_precedence(self):
        text = 'send_message(text="plain")'
        response = await self._text_chat(text, native=True)
        call, = response["message"]["tool_calls"]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"text": "native"})
        auto = await self._text_chat(text, required=False)
        self.assertEqual(auto["message"], {"role": "assistant", "content": text})

    async def test_retries_transient_response_and_honors_retry_after(self) -> None:
        session = self.Session(
            [
                self.Response(
                    503,
                    body='{"error":{"code":503}}',
                    headers={"Retry-After": "2"},
                ),
                self.Response(
                    200,
                    data={
                        "candidates": [
                            {"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}
                        ]
                    },
                ),
            ]
        )
        provider = self._provider(session)

        with patch("sophos.llm.gemini.asyncio.sleep", new=AsyncMock()) as sleep:
            response = await provider.chat([{"role": "user", "content": "hello"}])

        self.assertEqual(response["message"]["content"], "ok")
        self.assertEqual(session.post_count, 2)
        sleep.assert_awaited_once_with(2.0)

    async def test_does_not_retry_gateway_429_wrapping_upstream_400(self) -> None:
        body = '{"error":{"message":"invalid schema","code":"400"}}'
        session = self.Session([self.Response(429, body=body)])
        provider = self._provider(session)

        with (
            patch("sophos.llm.gemini.asyncio.sleep", new=AsyncMock()) as sleep,
            self.assertRaisesRegex(RuntimeError, "Gemini API error 429"),
        ):
            await provider.chat([{"role": "user", "content": "hello"}])

        self.assertEqual(session.post_count, 1)
        sleep.assert_not_awaited()

    async def test_retries_connection_failure_with_exponential_backoff(self) -> None:
        session = self.Session(
            [
                aiohttp.ClientConnectionError("disconnected"),
                aiohttp.ClientConnectionError("disconnected"),
                self.Response(
                    200,
                    data={
                        "candidates": [
                            {"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}
                        ]
                    },
                ),
            ]
        )
        provider = self._provider(session)

        with patch("sophos.llm.gemini.asyncio.sleep", new=AsyncMock()) as sleep:
            await provider.chat([{"role": "user", "content": "hello"}])

        self.assertEqual(session.post_count, 3)
        self.assertEqual([call.args for call in sleep.await_args_list], [(1.0,), (2.0,)])


if __name__ == "__main__":
    unittest.main()
