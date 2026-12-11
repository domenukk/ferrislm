---
name: grep_trajectories
description: Regex-search across recorded agent and subagent trajectories
---

Regex-search recorded trajectories. Optional: `trajectory_id` (default all), `limit` (default 20). Returns matches with `turn_index`, `byte_offset`, and matching line. Follow up with `read_trajectory_slice` at the returned offset.
