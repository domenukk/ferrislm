---
name: file_write
description: Write or append UTF-8 text to a file in the sandboxed workspace
---

Write UTF-8 content to workspace file at path (creates parent dirs). Optional: `overwrite` (default `false`; pass `true` to replace an existing file), `append` (default `false`). Returns `bytes_written` and unified diff. Fails outside sandbox or on symlinks.
