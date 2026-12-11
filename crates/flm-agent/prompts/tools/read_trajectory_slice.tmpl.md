---
name: read_trajectory_slice
description: Read a byte-offset slice from a recorded trajectory
---

Read a recorded trajectory slice. Optional: `start_byte_offset` (default 0), `max_bytes` (default 8 KiB). Returns `content`, `next_byte_offset`, and `truncated` (UTF-8 boundary aligned). Get offsets from `grep_trajectories`.
