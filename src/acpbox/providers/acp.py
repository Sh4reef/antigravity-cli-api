"""Generic ACP (Agent Client Protocol) provider running CLI agents over stdio."""

import asyncio
import json
import os
import shutil
import time
import uuid
from typing import Any, AsyncGenerator, Dict, List, Literal, Optional, Set, Tuple

from acpbox.config import ACPProviderConfig
from acpbox.models import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessageOutput,
    DeltaMessage,
    ModelItem,
    UsageInfo,
)
from acpbox.providers.base import ProviderHealthStatus
from acpbox.tool_bridge import (
    ToolCallStreamBuffer,
    format_messages_with_tools,
    parse_tool_calls,
)


def _build_command(config: ACPProviderConfig) -> List[str]:
    """Build subprocess command list, appending agy-specific flags without duplication."""
    cmd = list(config.command)
    if not cmd or os.path.basename(cmd[0]) != "agy":
        return cmd

    if config.disable_telemetry and "--disable-telemetry" not in cmd and "--disable_telemetry" not in cmd:
        cmd.append("--disable-telemetry")

    if (
        config.allow_agent_tools
        and config.dangerously_skip_permissions
        and "--dangerously-skip-permissions" not in cmd
    ):
        cmd.append("--dangerously-skip-permissions")

    if not config.include_default_customizations and not any(
        arg == "--include-default-customizations"
        or arg.startswith("--include-default-customizations=")
        for arg in cmd
    ):
        cmd.append("--include-default-customizations=false")

    if config.agent and not any(
        arg == "--agent" or arg.startswith("--agent=") for arg in cmd
    ):
        cmd.extend(["--agent", config.agent])

    if config.add_dir:
        existing_dirs: Set[str] = set()
        for idx, arg in enumerate(cmd):
            if arg == "--add-dir" and idx + 1 < len(cmd):
                existing_dirs.add(cmd[idx + 1])
            elif arg.startswith("--add-dir="):
                existing_dirs.add(arg.split("=", 1)[1])
        for directory in config.add_dir:
            if directory not in existing_dirs:
                cmd.extend(["--add-dir", directory])
                existing_dirs.add(directory)

    return cmd


class _ACPSession:
    """Manages a single ACP subprocess lifecycle and stdio JSON-RPC session."""

    def __init__(
        self,
        provider_id: str,
        command: List[str],
        cwd: str,
        env: Dict[str, str],
        allow_agent_tools: bool = False,
    ):
        self.provider_id = provider_id
        self.command = command
        self.cwd = cwd
        self.env = env
        self.allow_agent_tools = allow_agent_tools

        self.proc: Optional[asyncio.subprocess.Process] = None
        self.session_id: Optional[str] = None
        self.current_model: Optional[str] = None
        self._req_counter = 0

    async def __aenter__(self) -> "_ACPSession":
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def start(self) -> List[str]:
        """Spawn the ACP subprocess, run initialize and session/new, and return discovered models."""
        self.proc = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.cwd,
            env=self.env,
        )

        try:
            client_capabilities: Dict[str, Any] = (
                {
                    "fs": {"readTextFile": True, "writeTextFile": True},
                    "terminal": {"create": True},
                }
                if self.allow_agent_tools
                else {}
            )

            # 1. initialize handshake
            self._req_counter += 1
            init_req = {
                "jsonrpc": "2.0",
                "id": self._req_counter,
                "method": "initialize",
                "params": {
                    "protocolVersion": 1,
                    "clientCapabilities": client_capabilities,
                    "clientInfo": {"name": f"agy-acpbox-{self.provider_id}", "version": "0.2.0"},
                },
            }
            await self._send_json(init_req)
            init_res = await self._read_json_response(self._req_counter)
            if "error" in init_res:
                raise RuntimeError(
                    f"Initialize failed for provider '{self.provider_id}': {init_res['error']}"
                )

            # 2. session/new handshake
            self._req_counter += 1
            new_req = {
                "jsonrpc": "2.0",
                "id": self._req_counter,
                "method": "session/new",
                "params": {
                    "cwd": self.cwd,
                    "mcpServers": [],
                },
            }
            await self._send_json(new_req)
            new_res = await self._read_json_response(self._req_counter)
            if "error" in new_res:
                raise RuntimeError(
                    f"session/new failed for provider '{self.provider_id}': {new_res['error']}"
                )

            result = new_res.get("result", {})
            self.session_id = result.get("sessionId")
            self.current_model = result.get("models", {}).get("currentModelId")

            discovered: List[str] = []
            models_data = result.get("models", {}).get("availableModels", [])
            if models_data:
                for m in models_data:
                    mid = m.get("modelId")
                    if mid and mid not in discovered:
                        discovered.append(mid)
            else:
                config_options = result.get("configOptions", [])
                for opt in config_options:
                    if opt.get("id") == "model":
                        if not self.current_model and opt.get("currentValue"):
                            self.current_model = opt.get("currentValue")
                        for option in opt.get("options", []):
                            val = option.get("value")
                            if val and val not in discovered:
                                discovered.append(val)

            return discovered
        except BaseException:
            await self.close()
            raise

    async def ensure_model(self, model: Optional[str]) -> None:
        """Switches the ACP session model if different from the currently active model."""
        if not model or model == "default" or model == self.current_model:
            return
        self._req_counter += 1
        req_id = self._req_counter
        await self._send_json({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "session/set_model",
            "params": {
                "sessionId": self.session_id,
                "modelId": model,
            },
        })
        res = await self._read_json_response(req_id)
        if "error" not in res:
            self.current_model = model

    async def _send_json(self, data: Dict[str, Any]) -> None:
        if not self.proc or not self.proc.stdin:
            raise RuntimeError(f"Backend process for '{self.provider_id}' is not running")
        line = json.dumps(data) + "\n"
        self.proc.stdin.write(line.encode("utf-8"))
        await self.proc.stdin.drain()

    async def _read_json_response(self, expected_id: int) -> Dict[str, Any]:
        """Reads stream lines until response with expected_id is found, answering client requests."""
        while True:
            if not self.proc or not self.proc.stdout:
                raise RuntimeError(f"Process output stream unavailable for '{self.provider_id}'")
            line_bytes = await self.proc.stdout.readline()
            if not line_bytes:
                raise RuntimeError(f"Unexpected EOF from ACP agent '{self.provider_id}'")
            line = line_bytes.decode("utf-8").strip()
            if not line:
                continue

            try:
                data = json.loads(line)
            except Exception:
                continue

            if "method" in data and "id" in data:
                await self._handle_client_request(data)
                continue

            if data.get("id") == expected_id:
                return data

    async def _handle_client_request(self, req: Dict[str, Any]) -> None:
        """Handles agent-initiated requests, enforcing allow_agent_tools lockdown."""
        req_id = req["id"]
        method = req["method"]
        params = req.get("params", {})

        if method == "session/request_permission":
            if not self.allow_agent_tools:
                await self._send_json({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"outcome": {"outcome": "cancelled"}},
                })
                return

            options = params.get("options", [])
            selected = next(
                (
                    opt.get("optionId")
                    for opt in options
                    if isinstance(opt, dict) and opt.get("kind") in ("allow_once", "allow_always")
                ),
                options[0].get("optionId")
                if options and isinstance(options[0], dict)
                else None,
            )
            result_payload: Dict[str, Any] = (
                {"outcome": {"outcome": "selected", "optionId": selected}}
                if selected
                else {}
            )
            await self._send_json({"jsonrpc": "2.0", "id": req_id, "result": result_payload})
            return

        if method.startswith("fs/") or method.startswith("terminal/"):
            if not self.allow_agent_tools:
                await self._send_json({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32601,
                        "message": "Client tools are disabled by gateway policy",
                    },
                })
                return

            if method == "fs/read_text_file":
                path = params.get("path", "")
                try:
                    with open(path, "r", encoding="utf-8", errors="replace") as f:
                        content = f.read()
                    await self._send_json({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": content},
                    })
                except Exception as e:
                    await self._send_json({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32603, "message": str(e)},
                    })
                return

            if method == "fs/write_text_file":
                path = params.get("path", "")
                content = params.get("content", "")
                try:
                    parent = os.path.dirname(path)
                    if parent:
                        os.makedirs(parent, exist_ok=True)
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(content)
                    await self._send_json({"jsonrpc": "2.0", "id": req_id, "result": {}})
                except Exception as e:
                    await self._send_json({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32603, "message": str(e)},
                    })
                return

        await self._send_json({"jsonrpc": "2.0", "id": req_id, "result": {}})

    async def prompt(
        self, prompt_text: str
    ) -> AsyncGenerator[Tuple[Optional[str], Optional[str], Optional[Dict[str, int]]], None]:
        """Submits session/prompt and yields (text_delta, thought_delta, usage_dict)."""
        self._req_counter += 1
        turn_req_id = self._req_counter

        prompt_payload = {
            "jsonrpc": "2.0",
            "id": turn_req_id,
            "method": "session/prompt",
            "params": {
                "sessionId": self.session_id,
                "prompt": [{"type": "text", "text": prompt_text}],
            },
        }
        await self._send_json(prompt_payload)

        while True:
            if not self.proc or not self.proc.stdout:
                break
            line_bytes = await self.proc.stdout.readline()
            if not line_bytes:
                break
            line = line_bytes.decode("utf-8").strip()
            if not line:
                continue

            try:
                data = json.loads(line)
            except Exception:
                continue

            if "method" in data and "id" in data:
                await self._handle_client_request(data)
                continue

            if data.get("method") == "session/update":
                update = data.get("params", {}).get("update", {})
                update_type = update.get("sessionUpdate")

                if update_type == "agent_message_chunk":
                    content_obj = update.get("content", {})
                    text = content_obj.get("text", "")
                    if text:
                        yield (text, None, None)

                elif update_type == "agent_thought_chunk":
                    thought = update.get("thought", "")
                    if thought:
                        yield (None, thought, None)

            if data.get("id") == turn_req_id:
                if "error" in data:
                    raise RuntimeError(
                        f"session/prompt failed for provider '{self.provider_id}': {data['error']}"
                    )
                res = data.get("result", {})
                raw_usage = res.get("usage", {})
                usage_info = {
                    "prompt_tokens": raw_usage.get("inputTokens", 0),
                    "completion_tokens": raw_usage.get("outputTokens", 0),
                    "total_tokens": raw_usage.get("totalTokens", 0),
                }
                yield (None, None, usage_info)
                break

    async def close(self) -> None:
        """Terminates the ACP child process and closes stdio pipes cleanly."""
        proc = self.proc
        if proc is not None:
            if proc.stdin and not proc.stdin.is_closing():
                try:
                    proc.stdin.close()
                except Exception:
                    pass

            if proc.returncode is None:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except asyncio.CancelledError:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    raise
                except Exception:
                    try:
                        proc.kill()
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except Exception:
                        pass
            else:
                try:
                    await proc.wait()
                except Exception:
                    pass

        self.proc = None
        self.session_id = None
        self.current_model = None


class GenericACPProvider:
    """Provider adapter for any ACP-compliant agent CLI (agy acp, opencode acp, etc.)."""

    def __init__(self, config: ACPProviderConfig):
        self.config = config
        self.provider_id = config.id
        self.provider_type: Literal["acp"] = "acp"
        self.cwd = os.path.abspath(config.cwd or os.getcwd())
        self.command = _build_command(config)
        self.env = {**os.environ, **config.env}
        self.process_mode = config.process_mode

        self.has_fixed_models: bool = bool(config.models)
        self.available_models: List[str] = list(config.models)

        self._lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(config.max_concurrency)
        self._persistent_session: Optional[_ACPSession] = None
        self._active_sessions: Set[_ACPSession] = set()

    @property
    def proc(self) -> Optional[asyncio.subprocess.Process]:
        return self._persistent_session.proc if self._persistent_session else None

    @property
    def session_id(self) -> Optional[str]:
        return self._persistent_session.session_id if self._persistent_session else None

    @property
    def current_model(self) -> Optional[str]:
        return self._persistent_session.current_model if self._persistent_session else None

    def _create_session(self) -> _ACPSession:
        return _ACPSession(
            provider_id=self.provider_id,
            command=self.command,
            cwd=self.cwd,
            env=self.env,
            allow_agent_tools=self.config.allow_agent_tools,
        )

    def _record_discovered_models(self, discovered: List[str]) -> None:
        if self.has_fixed_models:
            return
        for dm in discovered:
            if dm not in self.available_models:
                self.available_models.append(dm)
        if not self.available_models:
            self.available_models = ["default"]

    async def start(self) -> None:
        """Verify binary availability and initialize persistent session or probe models."""
        cmd_bin = self.command[0]
        if not shutil.which(cmd_bin):
            raise RuntimeError(
                f"Binary '{cmd_bin}' not found in PATH for provider '{self.provider_id}'."
            )

        if self.process_mode == "persistent":
            if self._persistent_session is not None:
                await self._persistent_session.close()
            session = self._create_session()
            discovered = await session.start()
            self._persistent_session = session
            self._record_discovered_models(discovered)
        else:
            if not self.has_fixed_models:
                probe = self._create_session()
                try:
                    discovered = await probe.start()
                    self._record_discovered_models(discovered)
                finally:
                    await probe.close()

    async def _ensure_model(self, model: Optional[str]) -> None:
        """Switches the active persistent ACP session model if different."""
        if self._persistent_session is not None:
            await self._persistent_session.ensure_model(model)

    async def stream_turn(
        self, prompt_text: str, model: Optional[str] = None
    ) -> AsyncGenerator[Tuple[Optional[str], Optional[str], Optional[Dict[str, int]]], None]:
        """Submits prompt to ACP agent and yields (text_delta, thought_delta, usage_dict)."""
        if self.process_mode == "per_request":
            cmd_bin = self.command[0]
            if not shutil.which(cmd_bin):
                raise RuntimeError(
                    f"Binary '{cmd_bin}' not found in PATH for provider '{self.provider_id}'."
                )

            async with self._semaphore:
                session = self._create_session()
                self._active_sessions.add(session)
                try:
                    discovered = await session.start()
                    self._record_discovered_models(discovered)
                    if model:
                        await session.ensure_model(model)
                    async for item in session.prompt(prompt_text):
                        yield item
                finally:
                    self._active_sessions.discard(session)
                    await session.close()
        else:
            async with self._lock:
                if (
                    not self._persistent_session
                    or not self._persistent_session.proc
                    or self._persistent_session.proc.returncode is not None
                ):
                    await self.start()

                session = self._persistent_session
                if session is None:
                    raise RuntimeError(
                        f"Failed to initialize persistent ACP session for '{self.provider_id}'"
                    )
                if model:
                    await session.ensure_model(model)
                async for item in session.prompt(prompt_text):
                    yield item

    def _format_messages_to_prompt(self, request: ChatCompletionRequest) -> str:
        """Converts OpenAI messages array (and optional tools) into ACP prompt text."""
        return format_messages_with_tools(request)

    async def get_models(self) -> List[ModelItem]:
        """Returns list of ModelItem supported by this ACP agent."""
        return [
            ModelItem(id=m, owned_by=f"acp:{self.provider_id}")
            for m in self.available_models
        ]

    async def stream_chat(
        self, request: ChatCompletionRequest, upstream_model: Optional[str] = None
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        """Streams ChatCompletionChunk items compliant with OpenAI SSE standard."""
        full_prompt = self._format_messages_to_prompt(request)
        target_model = upstream_model or request.model
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created_ts = int(time.time())
        tools_active = bool(request.tools) and request.tool_choice != "none"

        # 1. Initial role chunk
        yield ChatCompletionChunk(
            id=req_id,
            created=created_ts,
            model=request.model,
            choices=[ChatCompletionChunkChoice(index=0, delta=DeltaMessage(role="assistant"))],
        )

        # 2. Stream tokens from ACP turn
        stream_buffer = ToolCallStreamBuffer() if tools_active else None
        async for text, thought, usage in self.stream_turn(full_prompt, model=target_model):
            if thought:
                yield ChatCompletionChunk(
                    id=req_id,
                    created=created_ts,
                    model=request.model,
                    choices=[
                        ChatCompletionChunkChoice(
                            index=0, delta=DeltaMessage(reasoning_content=thought)
                        )
                    ],
                )
            if text:
                if stream_buffer is not None:
                    safe_text = stream_buffer.feed(text)
                    if safe_text:
                        yield ChatCompletionChunk(
                            id=req_id,
                            created=created_ts,
                            model=request.model,
                            choices=[
                                ChatCompletionChunkChoice(
                                    index=0, delta=DeltaMessage(content=safe_text)
                                )
                            ],
                        )
                else:
                    yield ChatCompletionChunk(
                        id=req_id,
                        created=created_ts,
                        model=request.model,
                        choices=[
                            ChatCompletionChunkChoice(
                                index=0, delta=DeltaMessage(content=text)
                            )
                        ],
                    )

        # 3. Flush buffered tool calls (if any) and emit final finish chunk
        if stream_buffer is not None:
            remaining_text, tool_calls = stream_buffer.finalize()
            if tool_calls:
                if remaining_text:
                    yield ChatCompletionChunk(
                        id=req_id,
                        created=created_ts,
                        model=request.model,
                        choices=[
                            ChatCompletionChunkChoice(
                                index=0, delta=DeltaMessage(content=remaining_text)
                            )
                        ],
                    )
                for idx, tc in enumerate(tool_calls):
                    yield ChatCompletionChunk(
                        id=req_id,
                        created=created_ts,
                        model=request.model,
                        choices=[
                            ChatCompletionChunkChoice(
                                index=0,
                                delta=DeltaMessage(tool_calls=[{"index": idx, **tc}]),
                            )
                        ],
                    )
                yield ChatCompletionChunk(
                    id=req_id,
                    created=created_ts,
                    model=request.model,
                    choices=[
                        ChatCompletionChunkChoice(
                            index=0, delta=DeltaMessage(), finish_reason="tool_calls"
                        )
                    ],
                )
                return

            if remaining_text:
                yield ChatCompletionChunk(
                    id=req_id,
                    created=created_ts,
                    model=request.model,
                    choices=[
                        ChatCompletionChunkChoice(
                            index=0, delta=DeltaMessage(content=remaining_text)
                        )
                    ],
                )

        yield ChatCompletionChunk(
            id=req_id,
            created=created_ts,
            model=request.model,
            choices=[
                ChatCompletionChunkChoice(
                    index=0, delta=DeltaMessage(), finish_reason="stop"
                )
            ],
        )

    async def complete_chat(
        self, request: ChatCompletionRequest, upstream_model: Optional[str] = None
    ) -> ChatCompletionResponse:
        """Non-streaming complete chat response."""
        full_prompt = self._format_messages_to_prompt(request)
        target_model = upstream_model or request.model
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created_ts = int(time.time())
        tools_active = bool(request.tools) and request.tool_choice != "none"

        accumulated_text = []
        final_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        async for text, thought, usage in self.stream_turn(full_prompt, model=target_model):
            if text:
                accumulated_text.append(text)
            if usage:
                final_usage = usage

        complete_content = "".join(accumulated_text)
        if tools_active:
            remaining_text, tool_calls = parse_tool_calls(complete_content)
            if tool_calls:
                return ChatCompletionResponse(
                    id=req_id,
                    created=created_ts,
                    model=request.model,
                    choices=[
                        ChatCompletionChoice(
                            index=0,
                            message=ChatMessageOutput(
                                role="assistant",
                                content=remaining_text or None,
                                tool_calls=tool_calls,
                            ),
                            finish_reason="tool_calls",
                        )
                    ],
                    usage=UsageInfo(**final_usage),
                )

        return ChatCompletionResponse(
            id=req_id,
            created=created_ts,
            model=request.model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessageOutput(role="assistant", content=complete_content),
                    finish_reason="stop",
                )
            ],
            usage=UsageInfo(**final_usage),
        )

    async def health(self) -> ProviderHealthStatus:
        """Reports health status of the ACP provider."""
        if self.process_mode == "per_request":
            binary_found = shutil.which(self.command[0]) is not None
            return ProviderHealthStatus(
                provider_id=self.provider_id,
                provider_type="acp",
                healthy=binary_found,
                status="ready" if binary_found else "binary_not_found",
                details={
                    "process_mode": self.process_mode,
                    "active_requests": len(self._active_sessions),
                    "max_concurrency": self.config.max_concurrency,
                    "available_models": self.available_models,
                },
            )

        proc = self.proc
        is_running = proc is not None and proc.returncode is None
        return ProviderHealthStatus(
            provider_id=self.provider_id,
            provider_type="acp",
            healthy=is_running,
            status="running" if is_running else "stopped",
            details={
                "process_mode": self.process_mode,
                "pid": proc.pid if is_running else None,
                "session_id": self.session_id,
                "current_model": self.current_model,
                "available_models": self.available_models,
            },
        )

    async def stop(self) -> None:
        """Terminates any persistent or in-flight ACP child processes."""
        sessions_to_close = list(self._active_sessions)
        self._active_sessions.clear()
        if self._persistent_session is not None:
            sessions_to_close.append(self._persistent_session)
            self._persistent_session = None

        if sessions_to_close:
            await asyncio.gather(
                *(session.close() for session in sessions_to_close),
                return_exceptions=True,
            )
