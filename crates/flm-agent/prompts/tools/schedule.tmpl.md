---
name: schedule
description: Schedule a one-shot or recurring wakeup timer or background script
---

Schedule wakeup timer or background script (`prompt`, `script_path`, or `python_code`) delivering results to inbox. Specify one trigger: `delay_seconds` (`delay_secs`), `fire_at_iso` (RFC-3339/ISO-8601 or epoch ms), `interval_seconds` (`interval_secs`), or 5-field `cron_expr`. Optional: `max_iterations`, `cancel_condition` (`"never"`, `"on_any_inbox_message"`, `"on_task_completed:<task_id>"`), `notify_user_os`. Never use shell sleep.
