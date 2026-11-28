# agy-acpbox

> **Local OpenAI-Compatible Unified Gateway for ACP Agents and External OpenAI Providers**

`agy-acpbox` exposes local Agent Client Protocol (ACP) agents (`agy acp`, `opencode acp`, etc.) and external OpenAI-compatible HTTP providers behind a single **OpenAI-compatible HTTP server** (`/v1/chat/completions`, `/v1/models`, and `/health`). Any OpenAI-compatible chat client (Open WebUI, Continue.dev, `openai` SDK, `curl`) can route across all configured models locally.

---

## Key Features

- **Unified OpenAI-Compatible Gateway:** Routes `GET /v1/models` and `POST /v1/chat/completions` across multiple ACP agents and external OpenAI-compatible HTTP providers with virtual model aliases, streaming SSE, dynamic ACP model switching (`session/set_model`), and thought extraction (`reasoning_content`).
- **Stateless ACP Session Isolation:** Creates a fresh ACP session (`session/new`) for every `/v1/chat/completions` request, matching OpenAI's stateless contract and preventing context bleeding across conversations.
- **Safe Proxy Defaults:**
  - Telemetry disabled by default (`--disable-telemetry`).
  - Agent file/terminal tools disabled by default (`--allow-agent-tools` and `--dangerously-skip-permissions` are opt-in; when enabled, filesystem operations are sandboxed to `--workspace` / `cwd` and `--add-dir`).
  - CORS restricted to `localhost` / `127.0.0.1` by default (configurable via `--cors-origin` or `gateway.cors_origins`).
  - Optional Bearer token authentication via `--api-key`, `ACPBOX_API_KEY`, or `gateway.api_key`.
- **Disconnect Cancellation & Error Propagation:** Sends `session/cancel` when an SSE client disconnects and surfaces ACP JSON-RPC errors as HTTP `502` (non-streaming) or `finish_reason: "error"` (streaming).
- **Daemon & Auto-Start Support:** Run in the background (`-d`, `--status`, `--stop`) or as a user-level macOS `launchd` / Linux `systemd --user` service (`--install-autostart`).

---

## Scope & Limitations

`agy-acpbox` is designed as a **local, single-user OpenAI-compatible chat gateway**:
- Requests to each local ACP agent are serialized through its subprocess.
- For ACP providers, OpenAI tool/function calling (`tools`, `tool_choice`, `tool_calls`), multimodal image inputs, and sampling overrides (`temperature`, `top_p`, `max_tokens`) are not forwarded.

---

## Installation & Setup

- Python 3.11+
- Package manager: [`uv`](https://docs.astral.sh/uv/) or `pip`

```bash
# Clone the repository
git clone https://github.com/your-org/agy-acpbox.git
cd agy-acpbox

# Install dependencies with uv
uv sync
```

---

## Usage

### Start the Gateway

Start the gateway server on port 8001 (telemetry disabled and chat-only safe defaults):

```bash
# Start with multi-provider config file (routes across agy, opencode, wusrouter, logfare)
uv run agy-acpbox --config config.yaml

# Foreground execution (defaulting to agy acp on port 8001)
uv run agy-acpbox --host 127.0.0.1 --port 8001

# With Bearer API key authentication
uv run agy-acpbox --port 8001 --api-key "my-secret-key"

# Opt into sandboxed workspace file tools for ACP agents
uv run agy-acpbox --port 8001 --workspace /path/to/repo --allow-agent-tools --dangerously-skip-permissions

# Background execution (detached daemon)
uv run agy-acpbox -d --port 8001

# Check running daemon status and provider breakdown
uv run agy-acpbox --status

# Stop background daemon
uv run agy-acpbox --stop
```

### Run Automatically on Reboot (macOS LaunchAgent / Linux systemd)

```bash
# Install and enable auto-start on boot/login
uv run agy-acpbox --install-autostart --port 8001 --config config.yaml

# Check auto-start service status
uv run agy-acpbox --autostart-status

# Remove auto-start service
uv run agy-acpbox --uninstall-autostart
```

> [!NOTE]
> Auto-start runs entirely in user-space (no `sudo` required):
> - **macOS:** Uses `launchd` via `~/Library/LaunchAgents/com.antigravity.agy-acpbox.plist`
> - **Linux:** Uses `systemd --user` via `~/.config/systemd/user/agy-acpbox.service`

### Example Requests

#### cURL (Virtual Model Alias):
```bash
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "fast-free",
    "messages": [{"role": "user", "content": "Explain binary search in one sentence."}]
  }'
```

#### cURL (Streaming SSE with Reasoning):
```bash
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "reasoning-flash",
    "messages": [{"role": "user", "content": "Write a python quicksort function."}],
    "stream": true
  }'
```

#### List Available Models (Aggregated from all providers):
```bash
curl http://127.0.0.1:8001/v1/models
```

#### Check Multi-Provider Health Status:
```bash
curl http://127.0.0.1:8001/health
```

#### Python `openai` SDK:
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8001/v1", api_key="my-secret-key")

response = client.chat.completions.create(
    model="gemini-3.8-flash-high",
    messages=[{"role": "user", "content": "Hello agy acp!"}],
    stream=True,
)

for chunk in response:
    content = chunk.choices[0].delta.content
    if content:
        print(content, end="", flush=True)
```

---

## Testing

```bash
uv run pytest -v
```
