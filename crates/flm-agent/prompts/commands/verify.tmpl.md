---
name: verify
description: Four-stage build, launch, probe, and skill-persistence verification loop
params:
  - recipe_target = untrusted str
  - build_cmd = untrusted str
  - launch_cmd = untrusted str
  - probe_spec = untrusted str
---

Execute 4-stage live verification for `<task>{{ recipe_target | trim }}</task>`:

1. Build in terminal session: `{{ build_cmd | trim }}`
2. Launch as a managed background task: `{{ launch_cmd | trim }}`
3. Probe live service/UI/CLI: `{{ probe_spec | trim }}`
4. Emit structured verification receipt and optional `.agents/skills/verify-{{ recipe_target | trim }}/skill.tmpl.md`.
