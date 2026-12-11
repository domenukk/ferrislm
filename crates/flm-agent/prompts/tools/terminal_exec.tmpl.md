---
name: terminal_exec
description: Run a shell line visibly inside the active user terminal session
---

Run shell line visibly inside active user terminal session. Optional: `engine` (`flm_box`, `monty_repl`, `sandboxed_shell`, `pty_host`), `cwd`, `await_completion` (default true). Records stdout, stderr, exit code, and diagnostics. Blocked when `share_with_agent` is false.
