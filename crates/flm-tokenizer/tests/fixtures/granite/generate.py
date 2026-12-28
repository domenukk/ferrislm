#!/usr/bin/env python3
"""Renders the checked-in Granite templates with Jinja2 into golden.json.

The templates are the unmodified `chat_template.jinja` files of a Granite-Docling and two
Granite 4 text checkpoints (Apache-2.0). Needs `pip install jinja2`.
"""

import json
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

HERE = Path(__file__).resolve().parent
TEMPLATES = ("granite_docling", "granite_4_0", "granite_4_1")

SYSTEM = {"role": "system", "content": "You are terse."}
QUESTION = {"role": "user", "content": "  What is the weather in Zürich & Bern?\n"}
CALL = {"name": "get_weather", "arguments": {"city": "Zürich", "days": [1, 2]}}
SECOND_CALL = {"name": "get_weather", "arguments": {"city": "Bern", "days": []}}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Look up a forecast.",
            "parameters": {
                "properties": {
                    "city": {"type": "string"},
                    "days": {"items": {"type": "integer"}, "type": "array"},
                },
                "required": ["city"],
                "type": "object",
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "now",
            "description": "Current time.",
            "parameters": {"properties": {}, "type": "object"},
        },
    },
]
ANSWER = {"role": "assistant", "content": "Sunny."}
FOLLOW_UP = {"role": "user", "content": "Thanks"}


def assistant_calls(content, *calls):
    return {"role": "assistant", "content": content, "tool_calls": [{"function": c} for c in calls]}


def tool(content):
    return {"role": "tool", "content": content}


# The docling template has no tool support, so it only gets the plain conversations.
PLAIN = {
    "user_only": [QUESTION],
    "system_and_history": [SYSTEM, QUESTION, ANSWER, FOLLOW_UP],
    "later_system_turn": [QUESTION, ANSWER, SYSTEM, FOLLOW_UP],
}
WITH_TOOLS = {
    "tools_without_system": [QUESTION],
    "tools_with_system": [SYSTEM, QUESTION],
    "one_call": [QUESTION, assistant_calls("", CALL), tool('{"sky": "clear"}')],
    "text_and_two_calls": [
        SYSTEM,
        QUESTION,
        assistant_calls("Checking.", CALL, SECOND_CALL),
        tool("clear"),
        tool("rain"),
        ANSWER,
        FOLLOW_UP,
    ],
}


def tojson(value, indent=None):
    return json.dumps(value, ensure_ascii=False, indent=indent)


def main():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = tojson
    cases = []
    for name in TEMPLATES:
        template = env.from_string((HERE / f"{name}.jinja").read_text(encoding="utf-8"))
        groups = [(PLAIN, [])]
        if name != "granite_docling":
            groups.append((WITH_TOOLS, TOOLS))
        for conversations, tools in groups:
            for case, messages in conversations.items():
                for generate in (True, False):
                    cases.append(
                        {
                            "template": name,
                            "case": case,
                            "messages": messages,
                            "tools": tools,
                            "add_generation_prompt": generate,
                            "expected": template.render(
                                messages=messages,
                                tools=tools or None,
                                add_generation_prompt=generate,
                            ),
                        }
                    )
    payload = {
        "_golden_header": {
            "generator": "crates/flm-tokenizer/tests/fixtures/granite/generate.py",
            "upstream_commit": "5efab5107",
            "command": "python3 crates/flm-tokenizer/tests/fixtures/granite/generate.py",
        },
        "cases": cases,
    }
    out = json.dumps(payload, ensure_ascii=False, indent=1) + "\n"
    (HERE / "golden.json").write_text(out, encoding="utf-8")


if __name__ == "__main__":
    main()
