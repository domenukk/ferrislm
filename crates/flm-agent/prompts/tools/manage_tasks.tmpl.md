---
name: manage_tasks
description: List, inspect, log, steer, await, subscribe to, or cancel background tasks, subagents, and timers
params:
  - operations = list(untrusted str)
---

Control background tasks, spawned subagents, and armed timers via action ({{ operations | join(", ") }}). Optional per operation: `id` (`"task_0001"`, `"sub_0001"`, `"tmr_0001"`), `handles` (non-empty array for `wait_for`), `input` + `delivery_mode` (`send_input`), `window` (`logs`), `spec` (`subscribe`), `cascade` + `reason` (`cancel`), or `filter` (`list`).
