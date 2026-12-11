---
name: terminal_send_input
description: Send stdin bytes or a POSIX control interrupt to an active user terminal session
---

Send stdin bytes or POSIX interrupt (`SIGINT`, `SIGTERM`, `SIGEOF`, `SIGKILL`, `SIGTSTP`) to active user terminal session. Optional: `block_id`. Blocked when `share_with_agent` is false.
