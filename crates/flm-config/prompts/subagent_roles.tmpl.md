---
name: subagent_roles
description: Canonical specialist subagent role taxonomy for model tier routing
types:
  - SubagentRole = enum(Explore, Coder, Plan, Verifier, Reviewer)

params:
  - role = SubagentRole
---

{{ kind(role) | lower }}
