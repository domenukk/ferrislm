---
name: file_read
description: Read a UTF-8 text file from the sandboxed workspace
---

Read UTF-8 file at path. Optional: `max_bytes` (default 32 KiB), `start_line`, `end_line` (1-indexed), `numbered` (prefix `N: ...`). Returns `content`, `bytes_read`, `total_bytes`, `truncated`. Fails if missing, symlink, or outside sandbox.
