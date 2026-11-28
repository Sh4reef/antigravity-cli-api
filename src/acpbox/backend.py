"""Backend process manager running 'agy acp' over stdio."""

import asyncio
import json
import os
import shutil
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple


class ACPBackendError(RuntimeError):
    """Error returned by an ACP agent over JSON-RPC."""

    def __init__(self, code: int, message: str):
        self.code = code
        self.message = message
        super().__init__(f"ACP error {code}: {message}")


class AgyACPBackend:
    def __init__(
        self,
        command: Optional[List[str]] = None,
        cwd: Optional[str] = None,
        disable_telemetry: bool = True,
        dangerously_skip_permissions: bool = False,
        allow_agent_tools: bool = False,
        agent: Optional[str] = None,
        add_dir: Optional[List[str]] = None,
    ):
        self.cwd = os.path.abspath(cwd or os.getcwd())
        self.disable_telemetry = disable_telemetry
        self.dangerously_skip_permissions = dangerously_skip_permissions
        self.allow_agent_tools = allow_agent_tools
        self.agent = agent
        self.add_dir = add_dir or []

        if command:
            self.command = command
        else:
            base_cmd = ["agy", "acp", "--stdio"]
            if self.disable_telemetry:
                base_cmd.append("--disable-telemetry")
            if self.dangerously_skip_permissions:
                base_cmd.append("--dangerously-skip-permissions")
            if self.agent:
                base_cmd.extend(["--agent", self.agent])
            for d in self.add_dir:
                base_cmd.extend(["--add-dir", d])
            self.command = base_cmd

        self.proc: Optional[asyncio.subprocess.Process] = None
        self.session_id: Optional[str] = None
        self.current_model: Optional[str] = None
        self.available_models: List[str] = [
            "gemini-3.8-flash-high",
            "gemini-3.8-flash-medium",
            "gemini-3.8-flash-low",
            "claude-sonnet-4-6",
            "claude-opus-4-6-thinking",
            "gpt-oss-120b-medium",
        ]
        self._req_counter = 0
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        """Launches the agy acp process and performs initialize and session/new handshakes."""
        if not shutil.which(self.command[0]):
            raise RuntimeError(f"Binary '{self.command[0]}' not found in PATH.")

        self.proc = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.cwd,
        )

        # 1. initialize
        self._req_counter += 1
        client_capabilities: Dict[str, Any] = {}
        if self.allow_agent_tools:
            client_capabilities = {
                "fs": {"readTextFile": True, "writeTextFile": True},
            }
        init_req = {
            "jsonrpc": "2.0",
            "id": self._req_counter,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": client_capabilities,
                "clientInfo": {"name": "agy-acpbox-gateway", "version": "0.1.0"},
            },
        }
        await self._send_json(init_req)
        init_res = await self._read_json_response(self._req_counter)
        if "error" in init_res:
            err = init_res["error"]
            raise ACPBackendError(err.get("code", -32603), err.get("message", str(err)))

        # 2. Initial session/new to verify readiness and discover available models
        self.session_id, self.current_model = await self._create_session()

    async def _create_session(self) -> Tuple[str, Optional[str]]:
        """Creates a fresh ACP session and updates discovered models."""
        self._req_counter += 1
        req_id = self._req_counter
        new_req = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "session/new",
            "params": {
                "cwd": self.cwd,
                "mcpServers": [],
            },
        }
        await self._send_json(new_req)
        new_res = await self._read_json_response(req_id)
        if "error" in new_res:
            err = new_res["error"]
            raise ACPBackendError(err.get("code", -32603), err.get("message", str(err)))

        result = new_res.get("result", {})
        session_id = result.get("sessionId")
        current_model = result.get("models", {}).get("currentModelId")

        # Extract available models if provided by agy acp
        models_data = result.get("models", {}).get("availableModels", [])
        if models_data:
            self.available_models = [m.get("modelId") for m in models_data if "modelId" in m]

        return session_id, current_model

    async def _ensure_model(
        self,
        model: Optional[str],
        session_id: Optional[str] = None,
        current_model: Optional[str] = None,
    ) -> Optional[str]:
        """Switches the ACP session model if different from the currently active model."""
        target_session_id = session_id or self.session_id
        active_model = current_model if session_id is not None else self.current_model
        if not model or model == "default" or model == active_model:
            return active_model
        self._req_counter += 1
        req_id = self._req_counter
        await self._send_json({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "session/set_model",
            "params": {
                "sessionId": target_session_id,
                "modelId": model,
            },
        })
        res = await self._read_json_response(req_id)
        if "error" not in res:
            if session_id is None or session_id == self.session_id:
                self.current_model = model
            return model
        return active_model

    async def _send_json(self, data: Dict[str, Any]) -> None:
        if not self.proc or not self.proc.stdin:
            raise RuntimeError("Backend process not running")
        line = json.dumps(data) + "\n"
        self.proc.stdin.write(line.encode("utf-8"))
        await self.proc.stdin.drain()

    async def _read_json_response(self, expected_id: int) -> Dict[str, Any]:
        """Reads stream lines until the response with expected_id is found, answering client requests on the fly."""
        while True:
            if not self.proc or not self.proc.stdout:
                raise RuntimeError("Process output stream unavailable")
            line_bytes = await self.proc.stdout.readline()
            if not line_bytes:
                raise RuntimeError("Unexpected EOF from agy acp")
            line = line_bytes.decode("utf-8").strip()
            if not line:
                continue

            try:
                data = json.loads(line)
            except Exception:
                continue

            # Check if agy acp sent a client request (e.g. fs/read_text_file)
            if "method" in data and "id" in data:
                await self._handle_client_request(data)
                continue

            if data.get("id") == expected_id:
                return data

    def _is_path_allowed(self, path: str) -> bool:
        """Checks whether a target path resolves inside the configured workspace roots."""
        if not path:
            return False
        allowed_roots = [os.path.realpath(self.cwd)] + [
            os.path.realpath(d) for d in self.add_dir
        ]
        target = os.path.realpath(path if os.path.isabs(path) else os.path.join(self.cwd, path))
        for root in allowed_roots:
            try:
                if os.path.commonpath([root, target]) == root:
                    return True
            except ValueError:
                continue
        return False

    async def _handle_client_request(self, req: Dict[str, Any]) -> None:
        """Handles agent-initiated requests like reading or writing a file."""
        req_id = req["id"]
        method = req["method"]
        params = req.get("params", {})

        if not self.allow_agent_tools:
            await self._send_json({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32601,
                    "message": f"Capability '{method}' is disabled in proxy mode",
                },
            })
            return

        if method == "fs/read_text_file":
            path = params.get("path", "")
            if not self._is_path_allowed(path):
                await self._send_json({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32001, "message": "Access denied: path outside allowed workspace"},
                })
                return
            try:
                resolved = path if os.path.isabs(path) else os.path.join(self.cwd, path)
                with open(resolved, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read()
                await self._send_json({"jsonrpc": "2.0", "id": req_id, "result": {"content": content}})
            except Exception as e:
                await self._send_json({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": str(e)}})

        elif method == "fs/write_text_file":
            path = params.get("path", "")
            content = params.get("content", "")
            if not self._is_path_allowed(path):
                await self._send_json({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32001, "message": "Access denied: path outside allowed workspace"},
                })
                return
            try:
                resolved = path if os.path.isabs(path) else os.path.join(self.cwd, path)
                parent = os.path.dirname(resolved)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(resolved, "w", encoding="utf-8") as f:
                    f.write(content)
                await self._send_json({"jsonrpc": "2.0", "id": req_id, "result": {}})
            except Exception as e:
                await self._send_json({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": str(e)}})
        else:
            await self._send_json({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })

    async def _cancel_and_drain(self, session_id: str, turn_req_id: int, timeout: float = 2.0) -> None:
        """Sends session/cancel and drains stdout until turn_req_id finishes, or resets subprocess on timeout."""
        try:
            await self._send_json({
                "jsonrpc": "2.0",
                "method": "session/cancel",
                "params": {"sessionId": session_id},
            })
        except Exception:
            await self.stop()
            return

        async def _drain() -> None:
            while True:
                if not self.proc or not self.proc.stdout:
                    raise RuntimeError("Process output stream unavailable")
                line_bytes = await self.proc.stdout.readline()
                if not line_bytes:
                    raise RuntimeError("Unexpected EOF while draining cancelled turn")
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
                if data.get("id") == turn_req_id:
                    return

        try:
            await asyncio.wait_for(_drain(), timeout=timeout)
        except Exception:
            await self.stop()

    async def stream_turn(
        self, prompt_text: str, model: Optional[str] = None
    ) -> AsyncGenerator[Tuple[Optional[str], Optional[str], Optional[Dict[str, int]]], None]:
        """
        Creates a fresh ACP session, submits prompt to agy acp, and yields tuples of:
        (text_delta, thought_delta, usage_dict)
        """
        async with self._lock:
            if not self.proc or self.proc.returncode is not None:
                await self.start()

            active_session_id, active_model = await self._create_session()
            self.session_id = active_session_id
            self.current_model = active_model

            if model:
                self.current_model = await self._ensure_model(
                    model, session_id=active_session_id, current_model=active_model
                )

            self._req_counter += 1
            turn_req_id = self._req_counter

            prompt_payload = {
                "jsonrpc": "2.0",
                "id": turn_req_id,
                "method": "session/prompt",
                "params": {
                    "sessionId": active_session_id,
                    "prompt": [{"type": "text", "text": prompt_text}],
                },
            }
            await self._send_json(prompt_payload)

            completed = False
            try:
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

                    # Handle client requests if any
                    if "method" in data and "id" in data:
                        await self._handle_client_request(data)
                        continue

                    # Handle streaming update notifications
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

                    # Check if final response is reached
                    if data.get("id") == turn_req_id:
                        completed = True
                        if "error" in data:
                            err = data["error"]
                            raise ACPBackendError(
                                err.get("code", -32603),
                                err.get("message", str(err)),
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
            finally:
                if not completed and active_session_id:
                    await self._cancel_and_drain(active_session_id, turn_req_id)

    async def stop(self) -> None:
        """Terminates the agy acp process."""
        if self.proc:
            try:
                self.proc.terminate()
                await asyncio.wait_for(self.proc.wait(), timeout=2.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
            self.session_id = None
            self.current_model = None
