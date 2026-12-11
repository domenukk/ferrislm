---
name: quarantine_output
description: Sanitize LLM control tokens and optionally wrap untrusted tool output in a quarantine tag
params:
  - payload = untrusted str
  - wrap_tag = bool
---

> {% if wrap_tag %}

{{ payload | sanitize_tokens | quarantine("untrusted_tool_output") }}

> {% else %}

{{ payload | sanitize_tokens }}

> {% /if %}
