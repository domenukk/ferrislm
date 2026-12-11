---
name: trajectory_search
description: Search this agent's own turn history by keyword, including compacted turns
---

Search own turn history by keyword (including compacted turns). Optional: `scope` (`"active"` default, `"compacted"`, `"all"`), `role` (`"user"`, `"assistant"`, `"tool"`), `limit` (default 10). Returns `turn_index`, `role`, snippet. For cross-conversation search use `conversation_search`.
