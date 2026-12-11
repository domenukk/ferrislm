---
name: tool_group_skill
description: Built-in SKILL.md document advertising one lazily loaded tool category
params:
  - group_name = untrusted str
  - group_description = untrusted str
  - tool_names = list(untrusted str)
---

---

name: {{ group_name }}
description: {{ group_description }}
triggers: [{{ group_name }}]
allowed_tools: [{{ tool_names | join(", ") }}]

---

# Tool Category: `{{ group_name }}`

{{ group_description }}.

Call `read_skill(name="{{ group_name }}")` to activate this category. Its enabled tools then become callable directly or inside `batch`.
