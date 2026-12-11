---
name: repeated_tool_call
description: Nudge observation returned instead of re-executing a repeated tool call
params:
  - tool = untrusted str
  - details = untrusted str
---

<loop_nudge>
Not executed: `{{ tool }}` repeats an earlier call ({{ details }}) and the workspace has not changed since. Use the earlier result, change arguments, or try another approach. Repeating again ends the turn.
</loop_nudge>
