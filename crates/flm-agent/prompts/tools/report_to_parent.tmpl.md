---
name: report_to_parent
description: Conclude subagent execution and deliver structured report and artifacts to the parent agent
---

Conclude subagent run and hand typed result back to parent (`"completed"`, `"failed"`, or `"cancelled_by_user"`) with >=1 verified output file/ID. Optional: `key_findings`, `modified_files`. Call once as final action.
