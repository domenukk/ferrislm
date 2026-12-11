---
name: changelog
description: Draft changelog entry from diff
params:
  - since = untrusted str
---

Draft concise changelog (features, fixes, breaking changes) since `{{ since | trim }}`.
