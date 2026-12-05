"""Prompt formatting and tool-call parsing bridge for OpenAI tool calling over ACP."""

import json
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple, Union

from acpbox.models import ChatCompletionRequest

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_CODE_FENCE_START_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?")
_CODE_FENCE_END_RE = re.compile(r"\n?```\s*$")


def _serialize_message_content(content: Optional[Union[str, List[Dict[str, Any]]]]) -> str:
    """Normalize OpenAI message content (None, str, or content-parts list) into text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content

    parts: List[str] = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
            parts.append(item["text"])
        else:
            parts.append(json.dumps(item))
    return "\n".join(parts)


def _format_tool_choice_instruction(tool_choice: Optional[Union[str, Dict[str, Any]]]) -> str:
    """Render an explicit natural-language constraint for OpenAI tool_choice."""
    if tool_choice == "required":
        return "You MUST call at least one of the declared external tools in this turn."
    if isinstance(tool_choice, dict):
        fn_name = None
        if isinstance(tool_choice.get("function"), dict):
            fn_name = tool_choice["function"].get("name")
        elif isinstance(tool_choice.get("name"), str):
            fn_name = tool_choice.get("name")
        if fn_name:
            return f"You MUST call the declared external tool named '{fn_name}' in this turn."
        return "You MUST call a tool matching the specified tool_choice constraint in this turn."
    return (
        "You may call one or more of the declared external tools when needed, "
        "or answer directly in plain text if no tool call is necessary."
    )


def format_messages_with_tools(request: ChatCompletionRequest) -> str:
    """Format OpenAI chat messages and optional tool definitions into an ACP prompt."""
    sections: List[str] = []

    tools_active = bool(request.tools) and request.tool_choice != "none"
    if tools_active:
        choice_rule = _format_tool_choice_instruction(request.tool_choice)
        tools_json = json.dumps(request.tools, indent=2)
        sections.append(
            "[External Tool Calling Instructions]\n"
            "You are acting strictly as a text/tool-planning model for an external orchestrator.\n"
            "- Do NOT invoke any built-in or internal agent tools (such as filesystem, terminal, search, or workspace tools).\n"
            f"- {choice_rule}\n"
            "- To invoke one or more external tools, output each call inside <tool_call>...</tool_call> tags as JSON with keys \"name\" and \"arguments\":\n"
            "  <tool_call>{\"name\": \"<tool_name>\", \"arguments\": { ... }}</tool_call>\n"
            "- You may emit multiple <tool_call>...</tool_call> blocks in one turn for parallel calls.\n"
            "- Immediately stop generating once you have emitted the <tool_call> block(s); do not fabricate tool outputs.\n\n"
            f"Available External Tools (JSON Schema):\n{tools_json}"
        )

    for msg in request.messages:
        content = _serialize_message_content(msg.content)

        if msg.role == "system":
            sections.append(f"[System Instruction]\n{content}")
        elif msg.role == "user":
            sections.append(f"[User]\n{content}")
        elif msg.role == "assistant":
            if msg.tool_calls:
                parts: List[str] = []
                if content:
                    parts.append(content)
                for tc in msg.tool_calls:
                    fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                    name = fn.get("name", "")
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, str):
                        try:
                            parsed_args: Any = json.loads(raw_args)
                        except Exception:
                            parsed_args = raw_args
                    else:
                        parsed_args = raw_args
                    call_payload = {"name": name, "arguments": parsed_args}
                    parts.append(f"<tool_call>{json.dumps(call_payload)}</tool_call>")
                sections.append("[Assistant]\n" + "\n".join(parts))
            else:
                sections.append(f"[Assistant]\n{content}")
        elif msg.role == "tool":
            meta_parts: List[str] = []
            if msg.name:
                meta_parts.append(f"name={msg.name}")
            if msg.tool_call_id:
                meta_parts.append(f"tool_call_id={msg.tool_call_id}")
            meta = f" ({', '.join(meta_parts)})" if meta_parts else ""
            sections.append(f"[Tool Result{meta}]\n{content}")
        else:
            sections.append(f"[{msg.role}]\n{content}")

    return "\n\n".join(sections)


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_START_RE.sub("", cleaned, count=1)
        cleaned = _CODE_FENCE_END_RE.sub("", cleaned, count=1)
    return cleaned.strip()


def parse_tool_calls(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract <tool_call>...</tool_call> JSON blocks into OpenAI tool_calls format."""
    if not text:
        return ("", [])

    tool_calls: List[Dict[str, Any]] = []
    spans_to_remove: List[Tuple[int, int]] = []

    for match in _TOOL_CALL_RE.finditer(text):
        inner = _strip_code_fences(match.group(1))
        if not inner:
            continue
        try:
            parsed = json.loads(inner)
        except Exception:
            continue

        if not isinstance(parsed, dict):
            continue

        name = parsed.get("name")
        if not isinstance(name, str) or not name.strip():
            continue

        raw_args = parsed.get("arguments", {})
        if raw_args is None:
            arguments_str = "{}"
        elif isinstance(raw_args, str):
            arguments_str = raw_args
        else:
            arguments_str = json.dumps(raw_args)

        tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": name.strip(),
                    "arguments": arguments_str,
                },
            }
        )
        spans_to_remove.append((match.start(), match.end()))

    if not spans_to_remove:
        return (text.strip(), [])

    remaining_parts: List[str] = []
    cursor = 0
    for start, end in spans_to_remove:
        remaining_parts.append(text[cursor:start])
        cursor = end
    remaining_parts.append(text[cursor:])

    remaining_text = "".join(remaining_parts).strip()
    return (remaining_text, tool_calls)


class ToolCallStreamBuffer:
    """Buffers streaming text once a potential <tool_call prefix appears."""

    TAG_PREFIX = "<tool_call"

    def __init__(self) -> None:
        self._buffer = ""
        self._capturing_tag = False

    def feed(self, text: str) -> Optional[str]:
        """Consume a delta text chunk and return safe text that cannot be part of a <tool_call> tag."""
        if not text:
            return None
        self._buffer += text
        if self._capturing_tag:
            return None

        tag_idx = self._buffer.find(self.TAG_PREFIX)
        if tag_idx != -1:
            safe = self._buffer[:tag_idx]
            self._buffer = self._buffer[tag_idx:]
            self._capturing_tag = True
            return safe or None

        max_hold = min(len(self._buffer), len(self.TAG_PREFIX) - 1)
        hold_len = 0
        for k in range(max_hold, 0, -1):
            if self.TAG_PREFIX.startswith(self._buffer[-k:]):
                hold_len = k
                break

        if hold_len == 0:
            safe = self._buffer
            self._buffer = ""
            return safe or None

        safe = self._buffer[:-hold_len]
        self._buffer = self._buffer[-hold_len:]
        return safe or None

    def finalize(self) -> Tuple[str, List[Dict[str, Any]]]:
        """Flush buffered text and return (remaining_text, parsed_tool_calls)."""
        if not self._buffer:
            return ("", [])
        remaining, tool_calls = parse_tool_calls(self._buffer)
        self._buffer = ""
        self._capturing_tag = False
        return (remaining, tool_calls)
