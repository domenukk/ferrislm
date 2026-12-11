---
name: tier_router_triage_user
description: Minimal per-turn user message for cached-Zone-0 pre-agent tier triage
params:
  - user_request = untrusted str
---

{{ user_request | trim | sanitize_tokens | quarantine("user_request") }}
Output JSON only:
