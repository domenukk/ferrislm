---
name: project_context
description: Workspace working-directory zone injected into the system prompt
params:
  - cwd = untrusted str
---

<project_context>

## Working Directory (`cwd`)

{{ cwd }}
Use paths relative to `cwd` (e.g. `index.html`, `src/app.ts`).
</project_context>
