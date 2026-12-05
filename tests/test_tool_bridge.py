"""Unit tests for the OpenAI <-> ACP tool-calling bridge."""

import json
import pytest

from acpbox.config import ACPProviderConfig
from acpbox.models import ChatCompletionRequest, ChatMessageInput
from acpbox.providers.acp import GenericACPProvider
from acpbox.tool_bridge import (
    ToolCallStreamBuffer,
    format_messages_with_tools,
    parse_tool_calls,
)


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


def test_format_messages_with_tools_and_history():
    """Verify prompt formatting includes tool schemas, tool_choice, prior tool_calls, and tool role messages."""
    req = ChatCompletionRequest(
        model="gemini-4-hydrogen-high",
        tools=SAMPLE_TOOLS,
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
        messages=[
            ChatMessageInput(role="system", content="Be concise."),
            ChatMessageInput(role="user", content="Weather in Tokyo?"),
            ChatMessageInput(
                role="assistant",
                content=None,
                tool_calls=[
                    {
                        "id": "call_abc123",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Tokyo"}',
                        },
                    }
                ],
            ),
            ChatMessageInput(
                role="tool",
                tool_call_id="call_abc123",
                name="get_weather",
                content='{"temp_c": 22}',
            ),
        ],
    )

    prompt = format_messages_with_tools(req)
    assert "[External Tool Calling Instructions]" in prompt
    assert "Do NOT invoke any built-in or internal agent tools" in prompt
    assert "get_weather" in prompt
    assert "You MUST call the declared external tool named 'get_weather'" in prompt
    assert "[System Instruction]\nBe concise." in prompt
    assert "[User]\nWeather in Tokyo?" in prompt
    assert '<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>' in prompt
    assert '[Tool Result (name=get_weather, tool_call_id=call_abc123)]\n{"temp_c": 22}' in prompt


def test_format_messages_without_tools_or_tool_choice_none():
    """Verify tool instruction block is omitted when tools are absent or tool_choice='none'."""
    req = ChatCompletionRequest(
        model="m",
        tools=SAMPLE_TOOLS,
        tool_choice="none",
        messages=[ChatMessageInput(role="user", content="Hello")],
    )
    prompt = format_messages_with_tools(req)
    assert "[External Tool Calling Instructions]" not in prompt
    assert prompt == "[User]\nHello"


def test_parse_tool_calls_single_parallel_mixed_and_malformed():
    """Verify parse_tool_calls handles single, parallel, fenced, mixed text, and malformed JSON."""
    # Single + mixed text
    text1 = 'Let me check.\n<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
    rem1, calls1 = parse_tool_calls(text1)
    assert rem1 == "Let me check."
    assert len(calls1) == 1
    assert calls1[0]["id"].startswith("call_")
    assert calls1[0]["type"] == "function"
    assert calls1[0]["function"]["name"] == "get_weather"
    assert json.loads(calls1[0]["function"]["arguments"]) == {"city": "Paris"}

    # Parallel + code fence
    text2 = (
        '<tool_call>\n```json\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n```\n</tool_call>\n'
        '<tool_call>{"name": "get_weather", "arguments": {"city": "Seoul"}}</tool_call>'
    )
    rem2, calls2 = parse_tool_calls(text2)
    assert rem2 == ""
    assert len(calls2) == 2
    assert json.loads(calls2[0]["function"]["arguments"]) == {"city": "Tokyo"}
    assert json.loads(calls2[1]["function"]["arguments"]) == {"city": "Seoul"}

    # Malformed JSON should not crash and should stay in remaining text
    text3 = "Oops <tool_call>{bad json</tool_call>"
    rem3, calls3 = parse_tool_calls(text3)
    assert calls3 == []
    assert "<tool_call>{bad json</tool_call>" in rem3


def test_tool_call_stream_buffer_split_chunks():
    """Verify ToolCallStreamBuffer buffers partial <tool_call> prefixes across arbitrary chunk splits."""
    buf = ToolCallStreamBuffer()
    raw = 'Sure! <tool_call>{"name": "get_weather", "arguments": {"city": "NYC"}}</tool_call>'
    emitted = []
    for ch in raw:
        out = buf.feed(ch)
        if out:
            emitted.append(out)
    rem, calls = buf.finalize()

    assert "".join(emitted) == "Sure! "
    assert "<tool_call" not in "".join(emitted)
    assert rem == ""
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "NYC"}


def test_tool_call_stream_buffer_releases_normal_angle_brackets():
    """Verify normal '<' characters not matching <tool_call> are streamed promptly."""
    buf = ToolCallStreamBuffer()
    out1 = buf.feed("2 <")
    out2 = buf.feed(" 3")
    rem, calls = buf.finalize()
    assert (out1 or "") + (out2 or "") + rem == "2 < 3"
    assert calls == []


@pytest.mark.asyncio
async def test_acp_provider_complete_and_stream_tool_calls():
    """Verify GenericACPProvider emits OpenAI tool_calls and finish_reason='tool_calls'."""
    cfg = ACPProviderConfig(id="agy", models=["gemini-4-hydrogen-high"])
    provider = GenericACPProvider(cfg)

    async def mock_stream_turn(prompt, model=None):
        yield (None, "Planning call...", None)
        yield ("Checking ", None, None)
        yield ("<to", None, None)
        yield ('ol_call>{"name": "get_weather", "arguments": {"city": "Berlin"}}</tool_call>', None, None)
        yield (None, None, {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30})

    provider.stream_turn = mock_stream_turn

    req = ChatCompletionRequest(
        model="gemini-4-hydrogen-high",
        tools=SAMPLE_TOOLS,
        messages=[ChatMessageInput(role="user", content="Weather in Berlin?")],
        stream=False,
    )
    res = await provider.complete_chat(req)
    assert res.choices[0].finish_reason == "tool_calls"
    assert res.choices[0].message.content == "Checking"
    assert res.choices[0].message.tool_calls is not None
    assert res.choices[0].message.tool_calls[0]["function"]["name"] == "get_weather"

    # Streaming mode
    req_stream = req.model_copy(update={"stream": True})
    chunks = [c async for c in provider.stream_chat(req_stream)]
    assert chunks[0].choices[0].delta.role == "assistant"
    assert any(c.choices[0].delta.reasoning_content == "Planning call..." for c in chunks)
    content_str = "".join(c.choices[0].delta.content or "" for c in chunks)
    assert content_str == "Checking "
    assert "<tool_call" not in content_str

    tc_chunks = [c for c in chunks if c.choices[0].delta.tool_calls]
    assert len(tc_chunks) == 1
    assert tc_chunks[0].choices[0].delta.tool_calls[0]["index"] == 0
    assert tc_chunks[0].choices[0].delta.tool_calls[0]["function"]["name"] == "get_weather"
    assert chunks[-1].choices[0].finish_reason == "tool_calls"
