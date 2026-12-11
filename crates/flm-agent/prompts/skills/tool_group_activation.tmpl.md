---
name: tool_group_activation
description: Activated tool category listing each enabled tool with its parameter schema
params:
  - group_name = untrusted str
  - group_description = untrusted str
  - tool_count = int
  - tools = list(name = untrusted str, description = untrusted str, parameters_json = untrusted str)
---

# Tool Category `{{ group_name }}` ({{ group_description }})

Activated {{ tool_count }} tool(s) in this category:

> {% for tool in tools %}

- **{{ tool.name }}**: {{ tool.description }} | schema: `{{ tool.parameters_json }}`

> {% /for %}
