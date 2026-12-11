---
name: malformed_tool_call
description: Dialect-aware corrective observation injected when emitted tool call blocks cannot be parsed
types:
  - ToolCallDialect = enum(ChatMlJson, BailingXml, QwenXml, MiniCpmXml, Gemma4, DeepSeek3, Ministral, Harmony, GigaChat4Gcml, Inkling2Json, Native)

params:
  - dialect = ToolCallDialect
  - problems = list(reason = untrusted str, name = untrusted str, excerpt = untrusted str)
  - valid_tools = list(untrusted str)
  - retries_left = int
---

<tool_error>
Tool call parse failed; not executed. Retries left: {{ retries_left }}.

> {% for problem in problems %}

- reason={{ problem.reason }} name={{ problem.name }} raw={{ problem.excerpt }}

> {% /for %}

> {% match dialect %}
> {% case ChatMlJson %}

Format: <tool_call>{"name": "<tool>", "arguments": {...}}</tool_call> (`arguments`: JSON object).

> {% case BailingXml %}

Format:
<tool_call><tool>
<arg_key><arg></arg_key>
<arg_value><val></arg_value>
</tool_call>

> {% case QwenXml %}

Format:
<tool_call>
<function=<tool>>
<parameter=<arg>>
<val>
</parameter>
</function>
</tool_call>

> {% case MiniCpmXml %}

Format: <function name="<tool>"><param name="<arg>"><val></param></function>

> {% case Gemma4 %}

Format: <|tool_call>call:<tool>{<arg>:<val>}<tool_call|>

> {% case DeepSeek3 %}

Format: <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜><tool> with JSON object {"<arg>": <val>}<｜tool▁call▁end｜><｜tool▁calls▁end｜>

> {% case Ministral %}

Format: [TOOL_CALLS][{"name": "<tool>", "arguments": {...}}] (`arguments`: JSON object).

> {% case Harmony %}

Format: <|start|>assistant<|channel|>commentary to=functions.<tool><|constrain|>json<|message|>{...}<|call|>

> {% case GigaChat4Gcml %}

Format: <｜GCML｜tool_calls><｜GCML｜invoke name="<tool>"><｜GCML｜parameter name="<arg>" string="true|false"><val></｜GCML｜parameter></｜GCML｜invoke></｜GCML｜tool_calls>

> {% case Inkling2Json %}

Format: <|message_model|><tool><|content_invoke_tool_json|>{"name":"<tool>","args":{...}}<|end_message|>

> {% case Native %}

Format: native function call; `arguments` JSON object matching schema.

> {% /match %}

Valid tools: {{ valid_tools | join(", ") }}
</tool_error>
