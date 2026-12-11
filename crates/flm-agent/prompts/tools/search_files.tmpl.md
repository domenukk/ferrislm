---
name: search_files
description: Grep workspace files by regex or literal text and return matching lines
---

Grep workspace files for `query`. Optional: `path` (default `.`), `file_pattern` (`*.rs`, `Cargo.toml`), `is_regex`, `case_sensitive` (default `true`), `max_results` (default 100, max 1000). Returns `matches` (`{path, line_number, line_content}`), `total_matches`, `truncated`.
