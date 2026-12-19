"""Map text-only OpenAI messages to the checkpoint's native template and back."""

import html
import json
import re
import uuid

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,127}")
INVOCATION = re.compile(
    r'\s*<atem:function_calls>\s*<atem:invoke name="([^"]+)">(.*?)</atem:invoke>\s*</atem:function_calls>\s*',
    re.S,
)
PARAM = re.compile(r'\s*<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', re.S)


def prepare(data):
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages required")
    tools = data.get("tools") or []
    if data.get("tool_choice") == "none":
        tools = []
    elif data.get("tool_choice") not in ("auto", None):
        raise ValueError("Only auto and none tool selection supported")
    defs = {}
    for item in tools:
        if item.get("type") != "function":
            raise ValueError("Only function tools are supported")
        f = item["function"]
        if not NAME.fullmatch(f["name"]) or f["name"] in {"self", "user", "commentary"}:
            raise ValueError("Unsupported tool name")
        if f["name"] in defs:
            raise ValueError("Duplicate tool name")
        defs[f["name"]] = f.get("parameters", {})
    for m in messages:
        if m.get("role") not in ("user", "system", "developer", "assistant", "tool"):
            raise ValueError("Unsupported role")
        if isinstance(m.get("content"), list):
            if any(
                p.get("type") not in ("text", "input_text", "output_text")
                for p in m["content"]
            ):
                raise ValueError("Text inputs only")
        elif m.get("content") is not None and not isinstance(m["content"], str):
            raise ValueError("Text inputs only")
        m.pop("reasoning", None)
        m.pop("reasoning_content", None)
        for t in m.get("tool_calls") or []:
            f = t["function"]
            if isinstance(f["arguments"], str):
                f["arguments"] = json.loads(f["arguments"])
            if not isinstance(f["arguments"], dict):
                raise ValueError("Tool arguments must be an object")
    return messages, tools, defs


def decode(text, defs):
    """Parse only addressed tool messages. Never forward the private channel."""
    public = []
    calls = []
    for part in ("assistant" + text).split("<|start|>"):
        header, sep, body = part.partition("<|message|>")
        if not sep:
            continue
        body = body.split("<|eo")[0].strip()
        if header in ("assistant", "assistant to=user"):
            public.append(body)
            continue
        if not header.startswith("assistant to="):
            continue
        dest = header[13:]
        if dest in ("self", "commentary"):
            continue
        match = INVOCATION.fullmatch(body)
        if not match:
            raise ValueError("Malformed function call")
        name = html.unescape(match[1])
        if dest not in (name, "tool") or name not in defs:
            raise ValueError("Unknown function")
        args = {}
        spec = defs[name]
        fields = spec.get("properties", {})
        tail = match[2]
        while tail.strip():
            param = PARAM.match(tail)
            if not param:
                raise ValueError("Malformed parameter")
            key = html.unescape(param[1])
            if key in args or key not in fields:
                raise ValueError("Unrecognized or duplicate parameter")
            value = param[2]
            if fields[key].get("type") in (
                "integer",
                "number",
                "boolean",
                "object",
                "array",
                "null",
            ):
                value = json.loads(value)
            args[key] = value
            tail = tail[param.end() :]
        if set(spec.get("required", [])) - args.keys():
            raise ValueError("Missing tool argument")
        calls.append(
            {
                "id": "call_" + uuid.uuid4().hex[:16],
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )
    return "\n".join(public), calls
