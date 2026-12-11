---
name: edit_file
description: Replace a substring in a workspace file and return a unified diff
---

Replace exact unique `old_str` with `new_str` in workspace `path`. Optional: `start_line`/`end_line` (1-indexed), `expected_count`, `expected_sha256`. Returns `bytes_written`, `unified_diff`, `lines_added`, `lines_removed`; fails atomically on mismatch.
