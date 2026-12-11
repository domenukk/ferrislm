---
name: list_dir
description: List entries of a workspace directory, optionally recursive and filtered
---

List workspace directory entries. Optional: `path` (default root), `recursive` (default `false`, max 5000 entries), `pattern` (substring/glob filter). Returns `path`, `count`, `entries` [`{name, is_dir, is_symlink, size_bytes}`].
