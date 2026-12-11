---
name: tool_syntax_prompted
description: Tool calling instructions for prompted JSON parser format

params:
  - tools = list(name = untrusted str, description = untrusted str, parameters_json = untrusted str)
---

Use JSON tool call blocks:
<tool_call>{"name": "tool_name", "arguments": { ... }}</tool_call>

Available tools:

> {% for tool in tools %}

- {{ tool.name }}: {{ tool.description }} | schema: {{ tool.parameters_json }}

> {% /for %}
