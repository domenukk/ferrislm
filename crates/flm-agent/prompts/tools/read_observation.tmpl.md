---
name: read_observation
description: Recall the full bytes of a tool output that was truncated or elided from context
---

Recall full bytes of truncated/elided tool output by reference (ref) without re-running. Pass `offset`+`length` (max 16 KiB, UTF-8 aligned) OR `pattern` (regex, max 16 matches) — never both. Returns `provenance`, `sha256`, and slice/matches.
