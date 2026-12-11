---
name: shell
description: Run one shell execution in the workspace and capture stdout, stderr, and exit code
---

Run one workspace shell command (`command`; optional `cwd`, `timeout_secs` default 30/max 300, `daemon` for background servers). Supports pipes, redirects, `&&`/`||`, `python3`, and standard POSIX text/archive utilities. Returns `stdout`, `stderr`, `exit_code`, `truncated` (>32 KiB clipped).
