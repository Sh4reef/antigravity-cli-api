"""Unit tests for GenericACPProvider."""

import json
import pytest
from acpbox.backend import ACPBackendError
from acpbox.config import ACPProviderConfig
from acpbox.models import ChatCompletionRequest, ChatMessageInput
from acpbox.providers.acp import GenericACPProvider
from acpbox.providers.base import LLMProvider


def test_provider_protocol_conformance():
    """Verify GenericACPProvider satisfies LLMProvider protocol."""
    cfg = ACPProviderConfig(
        id="opencode",
        command=["opencode", "acp"],
        models=["claude-3-5-sonnet", "gpt-4o"],
    )
    provider = GenericACPProvider(cfg)
    assert isinstance(provider, LLMProvider)
    assert provider.provider_id == "opencode"
    assert provider.provider_type == "acp"


@pytest.mark.asyncio
async def test_acp_provider_get_models():
    """Verify get_models returns tagged ModelItem instances."""
    cfg = ACPProviderConfig(
        id="opencode",
        command=["opencode", "acp"],
        models=["claude-3-5-sonnet", "gpt-4o"],
    )
    provider = GenericACPProvider(cfg)
    models = await provider.get_models()
    assert len(models) == 2
    assert models[0].id == "claude-3-5-sonnet"
    assert models[0].owned_by == "acp:opencode"
    assert models[1].id == "gpt-4o"
    assert models[1].owned_by == "acp:opencode"


@pytest.mark.asyncio
async def test_acp_provider_stream_chat():
    """Verify stream_chat emits role, reasoning, content, and stop chunks."""
    cfg = ACPProviderConfig(
        id="agy",
        command=["agy", "acp", "--stdio"],
        models=["gemini-3.8-flash-high"],
    )
    provider = GenericACPProvider(cfg)

    # Mock stream_turn
    async def mock_stream_turn(prompt, model=None):
        yield (None, "Analyzing problem...", None)
        yield ("Hello ", None, None)
        yield ("world!", None, None)
        yield (None, None, {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})

    provider.stream_turn = mock_stream_turn

    req = ChatCompletionRequest(
        model="gemini-3.8-flash-high",
        messages=[ChatMessageInput(role="user", content="say hello")],
        stream=True,
    )

    chunks = []
    async for chunk in provider.stream_chat(req):
        chunks.append(chunk)

    assert len(chunks) == 5  # role + thought + text1 + text2 + stop
    assert chunks[0].choices[0].delta.role == "assistant"
    assert chunks[1].choices[0].delta.reasoning_content == "Analyzing problem..."
    assert chunks[2].choices[0].delta.content == "Hello "
    assert chunks[3].choices[0].delta.content == "world!"
    assert chunks[4].choices[0].finish_reason == "stop"


@pytest.mark.asyncio
async def test_acp_provider_complete_chat():
    """Verify complete_chat returns non-streaming response with text and usage."""
    cfg = ACPProviderConfig(
        id="agy",
        command=["agy", "acp", "--stdio"],
        models=["gemini-3.8-flash-high"],
    )
    provider = GenericACPProvider(cfg)

    async def mock_stream_turn(prompt, model=None):
        yield ("Combined ", None, None)
        yield ("result.", None, None)
        yield (None, None, {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12})

    provider.stream_turn = mock_stream_turn

    req = ChatCompletionRequest(
        model="gemini-3.8-flash-high",
        messages=[ChatMessageInput(role="user", content="compute")],
        stream=False,
    )

    res = await provider.complete_chat(req)
    assert res.choices[0].message.content == "Combined result."
    assert res.choices[0].finish_reason == "stop"
    assert res.usage.prompt_tokens == 8
    assert res.usage.completion_tokens == 4
    assert res.usage.total_tokens == 12


@pytest.mark.asyncio
async def test_acp_provider_health():
    """Verify health reports status correctly."""
    cfg = ACPProviderConfig(id="test_acp", command=["agy", "acp"])
    provider = GenericACPProvider(cfg)
    st = await provider.health()
    assert st.provider_id == "test_acp"
    assert st.provider_type == "acp"
    assert st.healthy is False
    assert st.status == "stopped"


def test_acp_provider_fixed_models_flag():
    """Verify has_fixed_models is True when models is non-empty, False when empty."""
    cfg_fixed = ACPProviderConfig(id="agy", models=["gemini-3.8-flash-high"])
    provider_fixed = GenericACPProvider(cfg_fixed)
    assert provider_fixed.has_fixed_models is True
    assert provider_fixed.available_models == ["gemini-3.8-flash-high"]

    cfg_dynamic = ACPProviderConfig(id="agy", models=[])
    provider_dynamic = GenericACPProvider(cfg_dynamic)
    assert provider_dynamic.has_fixed_models is False
    assert provider_dynamic.available_models == []


@pytest.mark.asyncio
async def test_acp_provider_security_and_sandboxing(tmp_path):
    """Verify GenericACPProvider blocks tools by default and sandboxes fs access when enabled."""
    workspace = tmp_path / "ws"
    outside = tmp_path / "outside.txt"
    workspace.mkdir()
    outside.write_text("secret")

    # 1. Proxy mode (default allow_agent_tools=False)
    cfg_locked = ACPProviderConfig(id="agy", cwd=str(workspace))
    assert cfg_locked.allow_agent_tools is False
    assert cfg_locked.dangerously_skip_permissions is False
    provider_locked = GenericACPProvider(cfg_locked)
    replies = []

    async def capture(data):
        replies.append(data)

    provider_locked._send_json = capture
    await provider_locked._handle_client_request({"id": 1, "method": "fs/read_text_file", "params": {"path": "x"}})
    assert replies[-1]["error"]["code"] == -32601

    # 2. Sandboxed mode (allow_agent_tools=True)
    cfg_tools = ACPProviderConfig(id="agy", cwd=str(workspace), allow_agent_tools=True)
    provider_tools = GenericACPProvider(cfg_tools)
    replies.clear()
    provider_tools._send_json = capture

    await provider_tools._handle_client_request({
        "id": 2,
        "method": "fs/write_text_file",
        "params": {"path": str(workspace / "ok.txt"), "content": "hello"},
    })
    assert "result" in replies[-1]

    await provider_tools._handle_client_request({
        "id": 3,
        "method": "fs/read_text_file",
        "params": {"path": str(outside)},
    })
    assert replies[-1]["error"]["code"] == -32001

    await provider_tools._handle_client_request({"id": 4, "method": "terminal/create", "params": {}})
    assert replies[-1]["error"]["code"] == -32601


@pytest.mark.asyncio
async def test_acp_provider_stateless_sessions_errors_and_cancel():
    """Verify GenericACPProvider creates a fresh session per turn, raises on RPC error, and sends session/cancel."""
    provider = GenericACPProvider(ACPProviderConfig(id="agy", models=["gemini-3.8-flash-high"]))

    class DummyStdout:
        def __init__(self, lines):
            self._lines = list(lines)

        async def readline(self):
            if not self._lines:
                return b""
            return (json.dumps(self._lines.pop(0)) + "\n").encode("utf-8")

    class DummyProc:
        def __init__(self, lines):
            self.returncode = None
            self.stdout = DummyStdout(lines)

    session_counter = 0
    sent = []

    async def mock_create_session():
        nonlocal session_counter
        session_counter += 1
        return f"sess-{session_counter}", "gemini-3.8-flash-high"

    async def mock_send_json(data):
        sent.append(data)

    provider._create_session = mock_create_session
    provider._send_json = mock_send_json

    # Turn 1
    provider.proc = DummyProc([
        {"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "one"}}}},
        {"jsonrpc": "2.0", "id": 1, "result": {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}}},
    ])
    c1 = [c async for c in provider.stream_turn("first")]
    assert c1[0][0] == "one"

    # Turn 2 -> distinct session
    provider.proc = DummyProc([
        {"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "two"}}}},
        {"jsonrpc": "2.0", "id": 2, "result": {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}}},
    ])
    c2 = [c async for c in provider.stream_turn("second")]
    assert c2[0][0] == "two"

    prompt_reqs = [r for r in sent if r.get("method") == "session/prompt"]
    assert [r["params"]["sessionId"] for r in prompt_reqs] == ["sess-1", "sess-2"]

    # Turn 3 -> JSON-RPC error
    provider.proc = DummyProc([
        {"jsonrpc": "2.0", "id": 3, "error": {"code": -32000, "message": "Rate limited"}},
    ])
    with pytest.raises(ACPBackendError, match="Rate limited"):
        async for _ in provider.stream_turn("third"):
            pass

    # Turn 4 -> early close sends session/cancel
    sent.clear()
    provider.proc = DummyProc([
        {"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "part"}}}},
        {"jsonrpc": "2.0", "id": 4, "result": {"stopReason": "cancelled"}},
    ])
    gen = provider.stream_turn("fourth")
    first = await gen.__anext__()
    assert first[0] == "part"
    await gen.aclose()

    cancel_reqs = [r for r in sent if r.get("method") == "session/cancel"]
    assert len(cancel_reqs) == 1
    assert cancel_reqs[0]["params"]["sessionId"] == "sess-4"
