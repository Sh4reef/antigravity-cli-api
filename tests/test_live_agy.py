"""Integration test verifying communication between AgyACPBackend / GenericACPProvider and live 'agy acp'."""

import asyncio
import json
import shutil
import pytest
from httpx import ASGITransport, AsyncClient

from acpbox.backend import AgyACPBackend
from acpbox.config import ACPProviderConfig
from acpbox.daemon import is_process_alive
from acpbox.models import ChatCompletionRequest, ChatMessageInput
from acpbox.providers.acp import GenericACPProvider
from acpbox.router import ModelRouter
from acpbox.server import create_app


@pytest.mark.asyncio
async def test_live_agy_acp_handshake(tmp_path):
    """Verifies that AgyACPBackend starts live 'agy acp', performs handshake, and discovers models."""
    if not shutil.which("agy"):
        pytest.skip("'agy' command is not available in PATH")

    backend = AgyACPBackend(
        cwd=str(tmp_path),
        disable_telemetry=True,
        dangerously_skip_permissions=True,
    )

    try:
        await backend.start()
        assert backend.session_id is not None
        assert len(backend.session_id) > 0
        assert len(backend.available_models) > 0
        assert any("gemini" in m or "claude" in m for m in backend.available_models)
        assert backend.current_model is not None
    finally:
        await backend.stop()


@pytest.mark.asyncio
async def test_live_agy_acp_set_model(tmp_path):
    """Verifies that AgyACPBackend can switch models in live agy acp session."""
    if not shutil.which("agy"):
        pytest.skip("'agy' command is not available in PATH")

    backend = AgyACPBackend(
        cwd=str(tmp_path),
        disable_telemetry=True,
        dangerously_skip_permissions=True,
    )

    try:
        await backend.start()
        initial_model = backend.current_model
        assert initial_model is not None

        # Pick another model from available_models
        target_model = next((m for m in backend.available_models if m != initial_model), None)
        if target_model:
            await backend._ensure_model(target_model)
            assert backend.current_model == target_model
    finally:
        await backend.stop()


@pytest.mark.asyncio
async def test_live_agy_per_request_concurrent_sessions(tmp_path):
    """Verify two concurrent live per_request calls get distinct session_ids and zero lingering child processes."""
    if not shutil.which("agy"):
        pytest.skip("'agy' command is not available in PATH")

    cfg = ACPProviderConfig(
        id="agy",
        command=["agy", "acp", "--stdio"],
        cwd=str(tmp_path),
        process_mode="per_request",
        max_concurrency=2,
        allow_agent_tools=False,
        include_default_customizations=False,
        disable_telemetry=True,
        dangerously_skip_permissions=False,
        models=["gemini-4-hydrogen-high"],
    )
    provider = GenericACPProvider(cfg)
    await provider.start()

    created_sessions = []
    orig_create = provider._create_session

    def tracked_create():
        sess = orig_create()
        created_sessions.append(sess)
        return sess

    provider._create_session = tracked_create  # type: ignore[method-assign]

    observed_session_ids = []
    observed_pids = []
    orig_session_prompt = None

    async def run_req(idx: int):
        req = ChatCompletionRequest(
            model="gemini-4-hydrogen-high",
            messages=[ChatMessageInput(role="user", content=f"Reply with only the number {idx}.")],
            stream=False,
        )
        return await provider.complete_chat(req)

    # Wrap _ACPSession.start to capture live session_id and pid before close() resets them
    from acpbox.providers.acp import _ACPSession

    orig_start = _ACPSession.start

    async def tracked_start(self):
        res = await orig_start(self)
        observed_session_ids.append(self.session_id)
        if self.proc is not None:
            observed_pids.append(self.proc.pid)
        return res

    _ACPSession.start = tracked_start  # type: ignore[method-assign]
    try:
        r1, r2 = await asyncio.gather(run_req(1), run_req(2))
    finally:
        _ACPSession.start = orig_start  # type: ignore[method-assign]
        await provider.stop()

    assert r1.choices[0].message.content
    assert r2.choices[0].message.content
    assert len(observed_session_ids) == 2
    assert len(set(observed_session_ids)) == 2
    assert len(provider._active_sessions) == 0
    for pid in observed_pids:
        assert not is_process_alive(pid)


@pytest.mark.asyncio
async def test_live_agy_hermes_tool_calling(tmp_path):
    """Verify live agy acp emits OpenAI tool_calls rather than executing its own tools."""
    if not shutil.which("agy"):
        pytest.skip("'agy' command is not available in PATH")

    cfg = ACPProviderConfig(
        id="agy",
        command=["agy", "acp", "--stdio"],
        cwd=str(tmp_path),
        process_mode="per_request",
        max_concurrency=2,
        allow_agent_tools=False,
        include_default_customizations=False,
        disable_telemetry=True,
        dangerously_skip_permissions=False,
        models=["gemini-4-hydrogen-high"],
    )
    provider = GenericACPProvider(cfg)
    router = ModelRouter(providers={"agy": provider}, default_provider_id="agy")
    app = create_app(router=router)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a given city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            res = await ac.post(
                "/v1/chat/completions",
                json={
                    "model": "gemini-4-hydrogen-high",
                    "tools": tools,
                    "tool_choice": "required",
                    "messages": [
                        {
                            "role": "user",
                            "content": "What is the current weather in Tokyo? Use the get_weather tool.",
                        }
                    ],
                    "stream": False,
                },
            )
        assert res.status_code == 200
        data = res.json()
        choice = data["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["tool_calls"] is not None
        assert len(choice["message"]["tool_calls"]) >= 1
        tc = choice["message"]["tool_calls"][0]
        assert tc["type"] == "function"
        assert tc["function"]["name"] == "get_weather"
        args = json.loads(tc["function"]["arguments"])
        assert "Tokyo" in args.get("city", "")
    finally:
        await provider.stop()
