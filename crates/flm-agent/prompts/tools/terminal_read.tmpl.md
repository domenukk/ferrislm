---
name: terminal_read
description: Read recent user terminal command blocks, specific block output line ranges, or parsed diagnostics
---

Read recent user terminal command blocks, output line ranges, or compiler diagnostics. Optional: `block_id`, `start_line`, `end_line`, `last_n_blocks` (default 10), `diagnostics_only` (true for failing blocks and error spans). Fails if terminal session privacy gate (`share_with_agent`) is disabled.
