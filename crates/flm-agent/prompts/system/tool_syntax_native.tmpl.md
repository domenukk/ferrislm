---
name: tool_syntax_native
description: Tool calling instructions for native XML tool call format

params:
  - tools = list(name = untrusted str, description = untrusted str, parameters_json = untrusted str)
---

Use XML tool call tags:
<tool_call>{function-name}
<arg_key>{arg-key}</arg_key>
<arg_value>{arg-value}</arg_value>
</tool_call>

Available tools:

> {% for tool in tools %}

- {{ tool.name }}: {{ tool.description }} | schema: {{ tool.parameters_json }}

> {% /for %}
