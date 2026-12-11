---
name: inbox_wakeup_batch
description: Render deterministically sorted Zone 2 <inbox_batch> and <turn_context_delta> tail block
params:
  - envelopes = list(untrusted str)
  - has_context_delta = bool
  - context_delta = untrusted str
---

<inbox_batch>
{{ envelopes | join("\n") }}
</inbox_batch>

> {% if has_context_delta %}

{{ context_delta | trim | sanitize_tokens | quarantine("turn_context_delta") }}

> {% /if %}
