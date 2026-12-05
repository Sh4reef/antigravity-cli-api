# Implementation Plan: Per-Request `agy acp` & Hermes Tool-Calling Support

## Overview

This plan covers three coordinated upgrades to `agy-acpbox`:

1. **Per-request `agy acp` execution:** Spawn an isolated `agy acp` subprocess per `/v1/chat/completions` request (with configurable concurrency limits and guaranteed cleanup) instead of sharing one persistent process and session across all requests.
2. **Tool lockdown for `agy acp`:** Prevent `agy acp` from executing its own local/client tools when acting as an LLM backend for an external agent framework (such as Hermes Agent).
3. **OpenAI tool-calling support:** Add full `tools`, `tool_choice`, `tool_calls`, and `role="tool"` support to the OpenAI schemas, translate tool calls over ACP in `GenericACPProvider`, and pass them through in `OpenAIHttpProvider`.

---

## Phase 1: Configuration & CLI Flag Alignment

**Files:** `src/acpbox/config.py`, `config.yaml`, `src/acpbox/providers/acp.py`

### Changes
1. Extend `ACPProviderConfig` in `src/acpbox/config.py`:
   ```python
   process_mode: Literal["persistent", "per_request"] = Field(
       default="per_request",
       description="Spawn a fresh ACP subprocess per request or keep one persistent process.",
   )
   max_concurrency: int = Field(
       default=4,
       ge=1,
       description="Maximum concurrent ACP subprocesses allowed in per_request mode.",
   )
   allow_agent_tools: bool = Field(
       default=False,
       description="Allow the ACP agent to invoke client fs/terminal tools or auto-approve permissions.",
   )
   include_default_customizations: bool = Field(
       default=False,
       description="Pass --include-default-customizations to agy acp.",
   )
   ```
2. Fix flag propagation in `GenericACPProvider.__init__` (`src/acpbox/providers/acp.py`):
   - Currently, `GenericACPProvider` copies `config.command` directly and ignores `disable_telemetry`, `dangerously_skip_permissions`, `agent`, and `add_dir` when loaded from YAML.
   - Add a helper `_build_command(config: ACPProviderConfig) -> List[str]` that appends `agy`-specific flags only when `command[0]` is `agy` (and avoids duplicating flags already present in `command`):
     - `--disable-telemetry` when `config.disable_telemetry` is `True`.
     - `--dangerously-skip-permissions` **only** when `config.allow_agent_tools` and `config.dangerously_skip_permissions` are both `True`.
     - `--include-default-customizations=false` when `config.include_default_customizations` is `False`.
     - `--agent <name>` and `--add-dir <dir>` when configured.
3. Update `config.yaml` for the `agy` provider:
   ```yaml
   acp_providers:
     - id: "agy"
       command: ["agy", "acp", "--stdio"]
       process_mode: "per_request"
       max_concurrency: 4
       allow_agent_tools: false
       include_default_customizations: false
       disable_telemetry: true
       dangerously_skip_permissions: false
       models:
         - "gemini-4-hydrogen-high"
   ```

---

## Phase 2: Per-Request ACP Lifecycle & Tool Lockdown

**Files:** `src/acpbox/providers/acp.py`, `src/acpbox/server.py`

### 2.1 Extract `_ACPSession` Context Manager
Move per-process state (`proc`, `session_id`, `current_model`, `_req_counter`) out of `GenericACPProvider` into an internal `_ACPSession` class:
- `async def start()` → spawns `asyncio.create_subprocess_exec(*command, ...)`, runs `initialize` and `session/new`, and returns discovered models.
- `async def ensure_model(model: Optional[str])` → sends `session/set_model` if `model` differs from `current_model`.
- `async def prompt(prompt_text: str)` → sends `session/prompt` and yields `(text_delta, thought_delta, usage_dict)`.
- `async def close()` → terminates the subprocess (`terminate()` → `wait_for(wait(), timeout=2.0)` → fallback `kill()` + `wait()`), closing pipes cleanly so no zombie `agy` processes remain.

### 2.2 Per-Request Mode in `GenericACPProvider`
- **`start()`**:
  - Verify the binary exists via `shutil.which(self.command[0])`.
  - If `process_mode == "persistent"`: launch and hold a single `_ACPSession` as before.
  - If `process_mode == "per_request"`:
    - If `has_fixed_models` is `True`, do not spawn `agy acp` on startup.
    - If `has_fixed_models` is `False`, run a one-shot probe session (`start()` → cache `available_models` → `close()`) so `GET /v1/models` is populated without leaving an idle process running.
- **`stream_turn()`**:
  - In `per_request` mode:
    - Acquire `self._semaphore` (`asyncio.Semaphore(self.config.max_concurrency)`).
    - Track the active `_ACPSession` in `self._active_sessions: set[_ACPSession]` so `stop()` can clean up in-flight requests on server shutdown.
    - Use `try ... finally` around session execution so client disconnects (`asyncio.CancelledError` / `GeneratorExit`) always terminate the subprocess.
  - In `persistent` mode:
    - Keep `async with self._lock:` around the shared `_ACPSession` for backward compatibility.
- **`health()`**:
  - In `per_request` mode: check `shutil.which(self.command[0]) is not None` and return:
    - `healthy=True`, `status="ready"` (or `healthy=False`, `status="binary_not_found"`).
    - `details`: `process_mode`, `active_requests`, `max_concurrency`, `available_models`.
  - In `persistent` mode: keep existing running-process check.
- **`stop()`**:
  - Close the persistent session (if any) and concurrently close all sessions in `self._active_sessions`.

### 2.3 Disable `agy acp` Tools When `allow_agent_tools=False`
1. **`initialize` handshake:**
   - When `allow_agent_tools` is `False`, send `"clientCapabilities": {}` instead of advertising `fs.readTextFile`, `fs.writeTextFile`, and `terminal.create`.
2. **Client request handler (`_handle_client_request`):**
   - If `method == "session/request_permission"` and `not allow_agent_tools`:
     - Return a denial/cancelled result (`{"outcome": {"outcome": "cancelled"}}`) so `agy acp` cannot execute tools requiring permission.
   - If `method.startswith("fs/")` or `method.startswith("terminal/")` and `not allow_agent_tools`:
     - Return a JSON-RPC error (`{"code": -32601, "message": "Client tools are disabled by gateway policy"}`).

### 2.4 Health Endpoint Adjustment (`src/acpbox/server.py`)
- Ensure `GET /health` continues returning `"running": health_info["status"] == "healthy"` with `session_id: None` in `per_request` mode so `agy-acpbox --status` works cleanly when idle.

---

## Phase 3: OpenAI Tool-Calling Schemas

**File:** `src/acpbox/models.py`

Update Pydantic models to match OpenAI's Chat Completions tool-calling specification without breaking existing fields:

1. **`ChatMessageInput`**:
   - Change `content` to `Optional[Union[str, List[Dict[str, Any]]]] = None` (required because assistant messages with `tool_calls` commonly send `content: null`).
   - Add:
     - `tool_calls: Optional[List[Dict[str, Any]]] = None`
     - `tool_call_id: Optional[str] = None`
2. **`ChatCompletionRequest`**:
   - Add:
     - `tools: Optional[List[Dict[str, Any]]] = None`
     - `tool_choice: Optional[Union[str, Dict[str, Any]]] = None`
3. **`ChatMessageOutput`**:
   - Change `content` to `Optional[str] = None`.
   - Add `tool_calls: Optional[List[Dict[str, Any]]] = None`.
4. **`DeltaMessage`**:
   - Add `tool_calls: Optional[List[Dict[str, Any]]] = None`.

---

## Phase 4: Tool-Calling Bridge & Provider Updates

**Files:** `src/acpbox/tool_bridge.py` (new), `src/acpbox/providers/acp.py`, `src/acpbox/providers/openai_http.py`

### 4.1 New Helper Module (`src/acpbox/tool_bridge.py`)
Keep prompt formatting and tool-call parsing isolated and unit-testable:

1. **`format_messages_with_tools(request: ChatCompletionRequest) -> str`**:
   - When `request.tools` is present (and `tool_choice != "none"`):
     - Prepend a strict system instruction block containing the JSON tool definitions and `tool_choice` constraint.
     - Explicitly instruct the model:
       - Do **not** invoke any built-in/internal agent tools.
       - To call one or more external tools, emit each call inside `<tool_call>{"name": "<tool_name>", "arguments": { ... }}</tool_call>` and stop generating once the tool call(s) are emitted.
   - Format conversation history across all roles:
     - `system`, `user`, `assistant` (including prior `tool_calls` serialized cleanly), and `tool` (labeled with `tool_call_id` and tool name if present).
2. **`parse_tool_calls(text: str) -> Tuple[str, List[Dict[str, Any]]]`**:
   - Extract all `<tool_call>...</tool_call>` blocks (parsing JSON safely and normalizing `arguments` to a JSON string per OpenAI spec).
   - Assign each parsed call an OpenAI-compliant structure:
     ```json
     {
       "id": "call_<12-hex>",
       "type": "function",
       "function": {
         "name": "...",
         "arguments": "{...}"
       }
     }
     ```
   - Return `(remaining_text, tool_calls)`.
3. **Streaming handling (`stream_chat` in `GenericACPProvider`)**:
   - When `request.tools` is **not** set: stream `delta.content` chunks immediately as today.
   - When `request.tools` **is** set:
     - Buffer text once a potential `<tool_call` prefix appears (or buffer the turn output while streaming `reasoning_content` live) so raw `<tool_call>` XML never leaks into `delta.content`.
     - If tool calls are parsed, emit indexed `delta.tool_calls` SSE chunks (`index`, `id`, `type`, `function: {name, arguments}`) followed by a final chunk with `finish_reason="tool_calls"`.
     - Otherwise emit the text content and `finish_reason="stop"`.

### 4.2 Complete & Stream Chat in `GenericACPProvider`
- Update `complete_chat()` to parse tool calls via `parse_tool_calls()`, setting `message.content = remaining_text or None`, `message.tool_calls = tool_calls`, and `finish_reason = "tool_calls"` when tool calls are present.
- Update `stream_chat()` to use the streaming tool-call buffer when `request.tools` is provided.

### 4.3 Passthrough in `OpenAIHttpProvider` (`src/acpbox/providers/openai_http.py`)
- Forward `request.tools` and `request.tool_choice` in `_build_payload()` when present.
- Preserve `message.tool_calls` and `finish_reason` in `complete_chat()`.
- Preserve `delta.tool_calls` and `finish_reason` in `stream_chat()`.

---

## Phase 5: Testing & Verification Plan

### Unit Tests
1. **`tests/test_config.py`**:
   - Validate new `ACPProviderConfig` fields (`process_mode`, `max_concurrency`, `allow_agent_tools`, `include_default_customizations`) and YAML loading.
2. **`tests/test_provider_acp.py`**:
   - Verify `_build_command()` applies `--disable-telemetry`, `--include-default-customizations=false`, and omits `--dangerously-skip-permissions` when `allow_agent_tools=False`.
   - Verify `per_request` mode spawns a fresh subprocess per request and terminates it cleanly on normal completion **and** on `asyncio.CancelledError` / early stream close.
   - Verify two concurrent requests run in parallel without blocking on a single lock, while a third request waits when `max_concurrency=2`.
   - Verify `health()` returns `healthy=True`, `status="ready"` when idle in `per_request` mode.
   - Verify `initialize` sends `clientCapabilities: {}` and `_handle_client_request()` denies `session/request_permission` and rejects `fs/*` calls when `allow_agent_tools=False`.
3. **`tests/test_tool_bridge.py` (new)**:
   - Prompt formatting with `tools`, `tool_choice`, assistant `tool_calls`, `content=None`, and `role="tool"` messages.
   - Parsing single and parallel `<tool_call>` blocks, malformed JSON handling, and mixed text + tool call outputs.
   - Streaming and non-streaming OpenAI `tool_calls` formatting and `finish_reason="tool_calls"`.
4. **`tests/test_provider_http.py` & `tests/test_gateway.py`**:
   - Verify `OpenAIHttpProvider` forwards `tools`/`tool_choice` and parses upstream `tool_calls`.
   - Verify `/v1/chat/completions` accepts Hermes-style multi-turn tool payloads (`content: null` + `tool_calls`, followed by `role: "tool"`).

### Live Integration Tests
5. **`tests/test_live_agy.py`**:
   - Run two concurrent live requests in `per_request` mode and verify distinct `session_id`s and zero lingering child processes afterward.
   - Send a `/v1/chat/completions` request with a sample Hermes tool schema (e.g., `get_weather` or `run_terminal`) and verify `agy acp` returns `finish_reason="tool_calls"` with valid `tool_calls` JSON rather than executing its own tools.

---

## Risks & Follow-Up Options

- **Cold-start latency:** Spawning `agy acp` on every request adds CLI startup + handshake latency before the first token. If latency is noticeable in practice, a follow-up optimization is a small pre-warmed pool of idle `_ACPSession` instances (already past `initialize` and `session/new`) that hands out a fresh session per request and replenishes in the background.
- **Built-in read-only tools in `agy`:** Because `agy acp` has no `--no-tools` CLI flag, some read-only built-in tools might not trigger `session/request_permission`. Combining `--include-default-customizations=false`, empty `clientCapabilities`, permission denial, and strong prompt guardrails mitigates this; if needed, a custom minimal `--agent` profile in `.gemini` can restrict built-in tools further.
