---
name: send_message
description: Send a steering or peer message to a spawned subagent or parent agent
---

Send a message to a peer or child agent by recipient (`"@auditor"`, `"sub_0001"`, `"parent"`, or run handle) with message text. Optional `mode` (`"steer"` to queue at next turn boundary or `"interrupt"` to preempt an in-flight turn). Returns `message_id`, `resolved_target_id`, `sender_model_id`, and `delivered: true`.
