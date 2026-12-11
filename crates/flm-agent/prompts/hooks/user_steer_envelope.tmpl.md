---
name: user_steer_envelope
description: Render mid-turn user steering observation envelope into Zone 2
types:
  - SteerMode = enum(Interrupt, AfterCurrentTool, NextTurn)

params:
  - mode = SteerMode
  - prompt = untrusted str
---

<user_steer>
[mode={{ kind(mode) | lower }}]
{{ prompt }}
</user_steer>
