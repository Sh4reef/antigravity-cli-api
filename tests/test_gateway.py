"""Tests for the OpenAI-compatible HTTP Gateway exposing agy acp."""

import json
import pytest
from httpx import ASGITransport, AsyncClient

from acpbox.backend import ACPBackendError, AgyACPBackend
from acpbox.server import create_app


def test_agy_backend_command_flags():
    """Verifies that agy acp is launched with --disable-telemetry and required flags."""
    backend = AgyACPBackend(
        disable_telemetry=True,
        dangerously_skip_permissions=True,
        agent="code-reviewer",
        add_dir=["/tmp/workspace"],
    )

    cmd = backend.command
    assert "agy" in cmd[0]
    assert "acp" in cmd[1]
    assert "--stdio" in cmd
    assert "--disable-telemetry" in cmd
    assert "--dangerously-skip-permissions" in cmd
    assert "--agent" in cmd and "code-reviewer" in cmd
    assert "--add-dir" in cmd and "/tmp/workspace" in cmd


@pytest.mark.asyncio
async def test_get_models_endpoint():
    """Verifies GET /v1/models returns the list of available models."""
    backend = AgyACPBackend()
    backend.available_models = ["gemini-3.8-flash-high", "claude-sonnet-4-6"]

    app = create_app(backend=backend)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        res = await ac.get("/v1/models")
        assert res.status_code == 200
        data = res.json()
        assert data["object"] == "list"
        model_ids = [m["id"] for m in data["data"]]
        assert "gemini-3.8-flash-high" in model_ids
        assert "claude-sonnet-4-6" in model_ids


@pytest.mark.asyncio
async def test_chat_completions_non_streaming():
    """Verifies POST /v1/chat/completions returns standard OpenAI JSON."""
    backend = AgyACPBackend()

    async def mock_stream_turn(prompt, model=None):
        yield ("Hello ", None, None)
        yield ("world from agy!", None, None)
        yield (None, None, {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17})

    backend.stream_turn = mock_stream_turn

    app = create_app(backend=backend)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        req_payload = {
            "model": "gemini-3.8-flash-high",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
        }
        res = await ac.post("/v1/chat/completions", json=req_payload)
        assert res.status_code == 200
        data = res.json()
        assert data["object"] == "chat.completion"
        assert data["choices"][0]["message"]["content"] == "Hello world from agy!"
        assert data["choices"][0]["finish_reason"] == "stop"
        assert data["usage"]["total_tokens"] == 17


@pytest.mark.asyncio
async def test_chat_completions_streaming():
    """Verifies POST /v1/chat/completions with stream=True returns SSE stream."""
    backend = AgyACPBackend()

    async def mock_stream_turn(prompt, model=None):
        yield (None, "Thinking about greeting...", None)
        yield ("Hello ", None, None)
        yield ("there!", None, None)
        yield (None, None, {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14})

    backend.stream_turn = mock_stream_turn

    app = create_app(backend=backend)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        req_payload = {
            "model": "gemini-3.8-flash-high",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }
        res = await ac.post("/v1/chat/completions", json=req_payload)
        assert res.status_code == 200
        assert "text/event-stream" in res.headers["content-type"]

        lines = res.text.strip().splitlines()
        data_lines = [l for l in lines if l.startswith("data: ")]
        assert len(data_lines) >= 4  # role chunk + thought chunk + text chunk 1 + text chunk 2 + finish + [DONE]
        assert data_lines[-1] == "data: [DONE]"

        # Check content assembly
        assembled_content = ""
        assembled_thought = ""
        for dl in data_lines[:-1]:
            payload = json.loads(dl[6:])
            delta = payload["choices"][0]["delta"]
            if delta.get("content"):
                assembled_content += delta["content"]
            if delta.get("reasoning_content"):
                assembled_thought += delta["reasoning_content"]

        assert assembled_content == "Hello there!"
        assert assembled_thought == "Thinking about greeting..."


@pytest.mark.asyncio
async def test_chat_completions_forwards_model():
    """Verifies that requested model is forwarded to backend.stream_turn for both streaming and non-streaming."""
    backend = AgyACPBackend()
    received_models = []

    async def mock_stream_turn(prompt, model=None):
        received_models.append(model)
        yield ("Hello", None, None)

    backend.stream_turn = mock_stream_turn

    app = create_app(backend=backend)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        # Non-streaming
        res1 = await ac.post(
            "/v1/chat/completions",
            json={"model": "gemini-3.8-flash-medium", "messages": [{"role": "user", "content": "hi"}], "stream": False},
        )
        assert res1.status_code == 200

        # Streaming
        res2 = await ac.post(
            "/v1/chat/completions",
            json={"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert res2.status_code == 200

    assert received_models == ["gemini-3.8-flash-medium", "claude-sonnet-4-6"]


@pytest.mark.asyncio
async def test_backend_ensure_model_switches_when_different():
    """Verifies that _ensure_model issues session/set_model RPC only when model changes."""
    backend = AgyACPBackend()
    backend.session_id = "test-session-123"
    backend.current_model = "gemini-3.8-flash-high"

    sent_requests = []

    async def mock_send_json(data):
        sent_requests.append(data)

    async def mock_read_json_response(req_id):
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    backend._send_json = mock_send_json
    backend._read_json_response = mock_read_json_response

    # Same model or default -> no RPC
    await backend._ensure_model("gemini-3.8-flash-high")
    await backend._ensure_model("default")
    await backend._ensure_model(None)
    assert len(sent_requests) == 0

    # New model -> sends session/set_model
    await backend._ensure_model("gemini-3.8-flash-medium")
    assert len(sent_requests) == 1
    assert sent_requests[0]["method"] == "session/set_model"
    assert sent_requests[0]["params"]["modelId"] == "gemini-3.8-flash-medium"
    assert sent_requests[0]["params"]["sessionId"] == "test-session-123"
    assert backend.current_model == "gemini-3.8-flash-medium"


def test_agy_backend_default_security_flags():
    """Verifies safe defaults: agent tools and skip-permissions are opt-in."""
    backend = AgyACPBackend()
    assert backend.dangerously_skip_permissions is False
    assert backend.allow_agent_tools is False
    assert "--dangerously-skip-permissions" not in backend.command
    assert "--disable-telemetry" in backend.command


@pytest.mark.asyncio
async def test_handle_client_request_disabled_in_proxy_mode(tmp_path):
    """Verifies all agent-initiated tool requests are rejected when allow_agent_tools=False."""
    backend = AgyACPBackend(cwd=str(tmp_path), allow_agent_tools=False)
    replies = []

    async def mock_send_json(data):
        replies.append(data)

    backend._send_json = mock_send_json

    await backend._handle_client_request({"id": 1, "method": "fs/read_text_file", "params": {"path": "a.txt"}})
    await backend._handle_client_request({"id": 2, "method": "fs/write_text_file", "params": {"path": "a.txt", "content": "x"}})
    await backend._handle_client_request({"id": 3, "method": "terminal/create", "params": {}})

    assert len(replies) == 3
    for reply in replies:
        assert "error" in reply
        assert reply["error"]["code"] == -32601


@pytest.mark.asyncio
async def test_handle_client_request_workspace_sandboxing(tmp_path):
    """Verifies fs requests are sandboxed to cwd/add_dir and unknown methods return -32601."""
    workspace = tmp_path / "ws"
    extra = tmp_path / "extra"
    outside = tmp_path / "outside.txt"
    workspace.mkdir()
    extra.mkdir()
    outside.write_text("secret")

    backend = AgyACPBackend(cwd=str(workspace), add_dir=[str(extra)], allow_agent_tools=True)
    replies = []

    async def mock_send_json(data):
        replies.append(data)

    backend._send_json = mock_send_json

    await backend._handle_client_request({
        "id": 1,
        "method": "fs/write_text_file",
        "params": {"path": str(workspace / "hello.txt"), "content": "world"},
    })
    assert "result" in replies[-1]

    await backend._handle_client_request({
        "id": 2,
        "method": "fs/read_text_file",
        "params": {"path": str(workspace / "hello.txt")},
    })
    assert replies[-1]["result"]["content"] == "world"

    await backend._handle_client_request({
        "id": 3,
        "method": "fs/write_text_file",
        "params": {"path": str(extra / "ok.txt"), "content": "ok"},
    })
    assert "result" in replies[-1]

    await backend._handle_client_request({
        "id": 4,
        "method": "fs/read_text_file",
        "params": {"path": str(workspace / ".." / "outside.txt")},
    })
    assert replies[-1]["error"]["code"] == -32001

    await backend._handle_client_request({
        "id": 5,
        "method": "fs/read_text_file",
        "params": {"path": str(outside)},
    })
    assert replies[-1]["error"]["code"] == -32001

    await backend._handle_client_request({"id": 6, "method": "terminal/create", "params": {}})
    assert replies[-1]["error"]["code"] == -32601


@pytest.mark.asyncio
async def test_api_key_authentication():
    """Verifies Bearer auth protects /v1/* endpoints while leaving /health accessible."""
    backend = AgyACPBackend()

    async def mock_stream_turn(prompt, model=None):
        yield ("ok", None, None)

    backend.stream_turn = mock_stream_turn
    app = create_app(backend=backend, api_key="secret-token")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        assert (await ac.get("/health")).status_code == 200
        assert (await ac.get("/v1/models")).status_code == 401
        assert (await ac.get("/v1/models", headers={"Authorization": "Bearer wrong"})).status_code == 401
        assert (
            await ac.post("/v1/chat/completions", json={"model": "default", "messages": [{"role": "user", "content": "hi"}]})
        ).status_code == 401

        headers = {"Authorization": "Bearer secret-token"}
        assert (await ac.get("/v1/models", headers=headers)).status_code == 200
        res = await ac.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": "default", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert res.status_code == 200


@pytest.mark.asyncio
async def test_cors_defaults_to_localhost():
    """Verifies CORS allows localhost origins and blocks external origins by default."""
    app = create_app(backend=AgyACPBackend())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        ok_res = await ac.get("/health", headers={"Origin": "http://localhost:3000"})
        assert ok_res.headers.get("access-control-allow-origin") == "http://localhost:3000"

        blocked_res = await ac.get("/health", headers={"Origin": "https://evil.example.com"})
        assert "access-control-allow-origin" not in blocked_res.headers


@pytest.mark.asyncio
async def test_chat_completions_error_propagation():
    """Verifies ACPBackendError returns HTTP 502 (non-streaming) and finish_reason=error (streaming)."""
    backend = AgyACPBackend()

    async def failing_stream_turn(prompt, model=None):
        raise ACPBackendError(-32000, "Backend failure")
        yield  # pragma: no cover

    backend.stream_turn = failing_stream_turn
    app = create_app(backend=backend)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        res_non_stream = await ac.post(
            "/v1/chat/completions",
            json={"model": "default", "messages": [{"role": "user", "content": "hi"}], "stream": False},
        )
        assert res_non_stream.status_code == 502
        assert "Backend failure" in res_non_stream.text

        res_stream = await ac.post(
            "/v1/chat/completions",
            json={"model": "default", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert res_stream.status_code == 200
        data_lines = [l for l in res_stream.text.splitlines() if l.startswith("data: ")]
        assert data_lines[-1] == "data: [DONE]"
        last_chunk = json.loads(data_lines[-2][6:])
        assert last_chunk["choices"][0]["finish_reason"] == "error"
