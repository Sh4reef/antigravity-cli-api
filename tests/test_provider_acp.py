"""Unit tests for GenericACPProvider, _ACPSession, and command/lockdown policies."""

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

from acpbox.config import ACPProviderConfig
from acpbox.daemon import is_process_alive
from acpbox.models import ChatCompletionRequest, ChatMessageInput
from acpbox.providers.acp import GenericACPProvider, _ACPSession, _build_command
from acpbox.providers.base import LLMProvider


def _write_fake_acp_script(tmp_path: Path, sleep_sec: float = 0.0) -> Path:
    """Create a real stdio JSON-RPC ACP mock agent script for subprocess lifecycle tests."""
    script = tmp_path / "fake_acp.py"
    log_dir = tmp_path / "logs"
    log_dir.mkdir(exist_ok=True)
    script.write_text(
        f"""import json
import os
import sys
import time
import uuid

LOG_DIR = {str(log_dir)!r}
DEFAULT_SLEEP = {sleep_sec!r}
SESSION_ID = f"sess-{{os.getpid()}}-{{uuid.uuid4().hex[:6]}}"

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params", {{}})

    if method == "initialize":
        with open(os.path.join(LOG_DIR, f"init_{{os.getpid()}}.json"), "w") as f:
            json.dump(params, f)
        print(json.dumps({{"jsonrpc": "2.0", "id": req_id, "result": {{"protocolVersion": 1}}}}), flush=True)

    elif method == "session/new":
        print(json.dumps({{
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {{
                "sessionId": SESSION_ID,
                "models": {{
                    "currentModelId": "m1",
                    "availableModels": [{{"modelId": "m1"}}, {{"modelId": "m2"}}],
                }},
            }},
        }}), flush=True)

    elif method == "session/set_model":
        print(json.dumps({{"jsonrpc": "2.0", "id": req_id, "result": {{}}}}), flush=True)

    elif method == "session/prompt":
        prompt_items = params.get("prompt", [])
        text = prompt_items[0].get("text", "") if prompt_items else ""
        sleep_for = DEFAULT_SLEEP
        if "SLEEP:" in text:
            try:
                sleep_for = float(text.split("SLEEP:", 1)[1].split()[0])
            except Exception:
                pass

        started_at = time.monotonic()
        print(json.dumps({{
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {{"update": {{"sessionUpdate": "agent_message_chunk", "content": {{"text": f"pid={{os.getpid()}} "}}}}}},
        }}), flush=True)
        if sleep_for > 0:
            time.sleep(sleep_for)
        ended_at = time.monotonic()

        with open(os.path.join(LOG_DIR, f"run_{{os.getpid()}}.json"), "w") as f:
            json.dump({{
                "pid": os.getpid(),
                "session_id": SESSION_ID,
                "started_at": started_at,
                "ended_at": ended_at,
            }}, f)

        print(json.dumps({{
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {{"update": {{"sessionUpdate": "agent_message_chunk", "content": {{"text": f"sid={{SESSION_ID}}"}}}}}},
        }}), flush=True)
        print(json.dumps({{
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {{"usage": {{"inputTokens": 5, "outputTokens": 3, "totalTokens": 8}}}},
        }}), flush=True)
""",
        encoding="utf-8",
    )
    return script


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


def test_build_command_agy_flags_and_lockdown():
    """Verify _build_command applies agy flags cleanly and omits --dangerously-skip-permissions unless allowed."""
    cfg_locked = ACPProviderConfig(
        id="agy",
        command=["agy", "acp", "--stdio"],
        disable_telemetry=True,
        dangerously_skip_permissions=True,
        allow_agent_tools=False,
        include_default_customizations=False,
        agent="minimal",
        add_dir=["/tmp/a", "/tmp/b"],
    )
    cmd = _build_command(cfg_locked)
    assert "--disable-telemetry" in cmd
    assert "--include-default-customizations=false" in cmd
    assert "--dangerously-skip-permissions" not in cmd
    assert "--agent" in cmd and "minimal" in cmd
    assert cmd.count("--add-dir") == 2

    # Avoid duplicating already present flags
    cfg_dedup = ACPProviderConfig(
        id="agy",
        command=["agy", "acp", "--stdio", "--disable-telemetry", "--add-dir", "/tmp/a"],
        disable_telemetry=True,
        dangerously_skip_permissions=True,
        allow_agent_tools=True,
        include_default_customizations=True,
        add_dir=["/tmp/a", "/tmp/b"],
    )
    cmd_allowed = _build_command(cfg_dedup)
    assert cmd_allowed.count("--disable-telemetry") == 1
    assert "--dangerously-skip-permissions" in cmd_allowed
    assert "--include-default-customizations=false" not in cmd_allowed
    assert cmd_allowed.count("/tmp/a") == 1
    assert "/tmp/b" in cmd_allowed

    # Non-agy binaries remain untouched
    cfg_opencode = ACPProviderConfig(
        id="opencode",
        command=["opencode", "acp"],
        disable_telemetry=True,
        include_default_customizations=False,
    )
    assert _build_command(cfg_opencode) == ["opencode", "acp"]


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

    assert len(chunks) == 5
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
    """Verify health reports status correctly in both per_request and persistent modes."""
    cfg_per_req = ACPProviderConfig(
        id="test_acp",
        command=[sys.executable, "-V"],
        process_mode="per_request",
        max_concurrency=3,
    )
    provider_ready = GenericACPProvider(cfg_per_req)
    st_ready = await provider_ready.health()
    assert st_ready.provider_id == "test_acp"
    assert st_ready.provider_type == "acp"
    assert st_ready.healthy is True
    assert st_ready.status == "ready"
    assert st_ready.details["process_mode"] == "per_request"
    assert st_ready.details["max_concurrency"] == 3
    assert st_ready.details["active_requests"] == 0

    cfg_missing = ACPProviderConfig(
        id="missing_acp",
        command=["nonexistent-binary-xyz-999", "acp"],
        process_mode="per_request",
    )
    st_missing = await GenericACPProvider(cfg_missing).health()
    assert st_missing.healthy is False
    assert st_missing.status == "binary_not_found"

    cfg_persistent = ACPProviderConfig(
        id="test_persistent",
        command=["agy", "acp"],
        process_mode="persistent",
    )
    st_stopped = await GenericACPProvider(cfg_persistent).health()
    assert st_stopped.healthy is False
    assert st_stopped.status == "stopped"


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
async def test_per_request_spawns_fresh_process_and_cleans_up_on_cancel(tmp_path):
    """Verify per_request spawns isolated processes and terminates them on completion or cancellation."""
    script = _write_fake_acp_script(tmp_path, sleep_sec=0.05)
    cfg = ACPProviderConfig(
        id="fake",
        command=[sys.executable, str(script)],
        cwd=str(tmp_path),
        process_mode="per_request",
        max_concurrency=2,
        allow_agent_tools=False,
        models=["m1"],
    )
    provider = GenericACPProvider(cfg)
    await provider.start()
    assert provider.session_id is None  # Fixed models skips spawn on startup

    # 1. Two sequential requests produce distinct PIDs and clean up
    req1 = ChatCompletionRequest(model="m1", messages=[ChatMessageInput(role="user", content="hello 1")])
    req2 = ChatCompletionRequest(model="m1", messages=[ChatMessageInput(role="user", content="hello 2")])
    res1 = await provider.complete_chat(req1)
    res2 = await provider.complete_chat(req2)

    assert res1.choices[0].message.content != res2.choices[0].message.content
    assert len(provider._active_sessions) == 0

    log_dir = tmp_path / "logs"
    run_files = sorted(log_dir.glob("run_*.json"))
    assert len(run_files) == 2
    pids = [json.loads(rf.read_text())["pid"] for rf in run_files]
    assert len(set(pids)) == 2
    for pid in pids:
        assert not is_process_alive(pid)

    # Verify initialize sent empty clientCapabilities when allow_agent_tools=False
    init_files = sorted(log_dir.glob("init_*.json"))
    assert len(init_files) == 2
    for inf in init_files:
        assert json.loads(inf.read_text())["clientCapabilities"] == {}

    # 2. Early stream close / cancellation kills the child subprocess cleanly
    req_slow = ChatCompletionRequest(
        model="m1",
        messages=[ChatMessageInput(role="user", content="SLEEP:5.0")],
        stream=True,
    )
    gen = provider.stream_chat(req_slow)
    first_chunk = await gen.__anext__()  # role chunk
    assert first_chunk.choices[0].delta.role == "assistant"
    second_chunk = await gen.__anext__()  # first text chunk ("pid=...")
    spawned_pid = int(second_chunk.choices[0].delta.content.split("pid=")[1].strip())
    assert is_process_alive(spawned_pid)

    await gen.aclose()
    await asyncio.sleep(0.1)
    assert len(provider._active_sessions) == 0
    assert not is_process_alive(spawned_pid)


@pytest.mark.asyncio
async def test_per_request_concurrency_and_semaphore(tmp_path):
    """Verify two concurrent requests run in parallel while a third waits when max_concurrency=2."""
    script = _write_fake_acp_script(tmp_path, sleep_sec=0.35)
    cfg = ACPProviderConfig(
        id="fake",
        command=[sys.executable, str(script)],
        cwd=str(tmp_path),
        process_mode="per_request",
        max_concurrency=2,
        models=["m1"],
    )
    provider = GenericACPProvider(cfg)

    async def run_one(idx: int):
        req = ChatCompletionRequest(
            model="m1",
            messages=[ChatMessageInput(role="user", content=f"req {idx}")],
        )
        return await provider.complete_chat(req)

    t0 = time.monotonic()
    r1, r2, r3 = await asyncio.gather(run_one(1), run_one(2), run_one(3))
    elapsed = time.monotonic() - t0

    # 2 run in parallel (~0.35s) + 3rd waits for a slot (~0.35s) => ~0.70s (well below 3 * 0.35s = 1.05s)
    assert elapsed < 1.0
    runs = [json.loads(p.read_text()) for p in (tmp_path / "logs").glob("run_*.json")]
    assert len(runs) == 3
    assert len({r["session_id"] for r in runs}) == 3

    # Verify at least two overlapped in time
    runs.sort(key=lambda r: r["started_at"])
    assert runs[1]["started_at"] < runs[0]["ended_at"]
    # And the 3rd started after the earliest of the first two finished
    assert runs[2]["started_at"] >= min(runs[0]["ended_at"], runs[1]["ended_at"]) - 0.05


@pytest.mark.asyncio
async def test_per_request_probe_discovers_models_without_leaking_process(tmp_path):
    """Verify start() in per_request mode probes models once when models=[] and closes probe process."""
    script = _write_fake_acp_script(tmp_path)
    cfg = ACPProviderConfig(
        id="fake",
        command=[sys.executable, str(script)],
        cwd=str(tmp_path),
        process_mode="per_request",
        models=[],
    )
    provider = GenericACPProvider(cfg)
    await provider.start()

    assert provider.available_models == ["m1", "m2"]
    assert provider.proc is None
    assert provider.session_id is None


@pytest.mark.asyncio
async def test_handle_client_request_lockdown():
    """Verify _handle_client_request denies permissions and rejects fs/* and terminal/* when allow_agent_tools=False."""
    sent: List[Dict[str, Any]] = []

    async def capture_send(data: Dict[str, Any]) -> None:
        sent.append(data)

    session = _ACPSession(
        provider_id="agy",
        command=["agy", "acp", "--stdio"],
        cwd="/tmp",
        env={},
        allow_agent_tools=False,
    )
    session._send_json = capture_send  # type: ignore[method-assign]

    await session._handle_client_request({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "session/request_permission",
        "params": {"options": [{"optionId": "allow", "kind": "allow_once"}]},
    })
    await session._handle_client_request({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "fs/read_text_file",
        "params": {"path": "/etc/passwd"},
    })
    await session._handle_client_request({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "terminal/create",
        "params": {"command": "ls"},
    })

    assert sent[0] == {"jsonrpc": "2.0", "id": 1, "result": {"outcome": {"outcome": "cancelled"}}}
    assert sent[1]["id"] == 2
    assert sent[1]["error"]["code"] == -32601
    assert sent[2]["id"] == 3
    assert sent[2]["error"]["code"] == -32601

    # When allow_agent_tools=True, permission request selects allow option
    sent.clear()
    session_allowed = _ACPSession(
        provider_id="agy",
        command=["agy", "acp", "--stdio"],
        cwd="/tmp",
        env={},
        allow_agent_tools=True,
    )
    session_allowed._send_json = capture_send  # type: ignore[method-assign]
    await session_allowed._handle_client_request({
        "jsonrpc": "2.0",
        "id": 10,
        "method": "session/request_permission",
        "params": {"options": [{"optionId": "allow_opt", "kind": "allow_once"}]},
    })
    assert sent[0] == {
        "jsonrpc": "2.0",
        "id": 10,
        "result": {"outcome": {"outcome": "selected", "optionId": "allow_opt"}},
    }
