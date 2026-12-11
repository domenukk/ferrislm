---
name: spawn_subagent
description: Delegate independent sub-tasks to child agents in a uniform-model scheduling wave
---

Delegate independent sub-tasks to child agents in ONE scheduling wave (`tasks: [{role, prompt}]` waits for wave completion; or single `prompt` + `wait: true`). Default capabilities are read-only; pass `requested_capabilities: ["pure", "read_local", "write_local"]` (add `"execute"` for shell) when children edit files. Optional: `worker_model`, `allowed_tools`. Children cannot spawn subagents and finish via `report_to_parent`.
