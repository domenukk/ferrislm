---
name: config_set
description: Update one agent configuration setting with an explanation
---

Update an agent configuration setting dot path (e.g. `sampling.temperature`). Returns `patch_kind` and `status`. Direct writes to `.ferrislm/*` via file tools are rejected — use this.
