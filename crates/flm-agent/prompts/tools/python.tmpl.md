---
name: python
description: Execute a sandboxed Python 3 script that can call enabled agent tools
params:
  - max_memory_mb = int
  - max_suspensions = int
---

Run sandboxed stdlib-only Python 3 (`code`, optional `inputs`; no `pip`, {{ max_memory_mb }} MiB RAM, {{ max_suspensions }} tool calls max). Call tools via `tools.<name>(**kwargs)`, inspect via `tools.list()`/`tools.help("name")`, output via `print(...)`. Supports local `http.server` (`127.0.0.1`, port `0`, no `threading`).
