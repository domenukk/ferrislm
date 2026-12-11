---
name: tool_directory
description: One-line directory of active tool names appended to compact local system prompts
params:
  - names = list(untrusted str)
---

Available tools: {{ names | join(",") }}.
