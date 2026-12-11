---
name: subagent_termination_reminder
description: Corrective prompt injected when a subagent attempts to finish without calling report_to_parent
---

Termination rejected: call `report_to_parent` with `status`, `summary`, and a non-empty `artifacts` list before concluding.
