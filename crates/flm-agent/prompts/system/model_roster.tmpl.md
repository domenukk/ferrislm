---
name: model_roster
description: Model roster zone injected when spawn_subagent is enabled and >=2 models are usable
params:
  - rows = untrusted str
---

<model_roster>
Active model runs with zero swap cost. Parked/unloaded models cost one swap per wave.
| id | class | state | tok/s | ctx | worker |
{{ rows }}
Pick `worker_model` only when the active model cannot do the task. Same model for all tasks in one call.
</model_roster>
