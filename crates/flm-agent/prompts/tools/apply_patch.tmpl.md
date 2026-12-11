---
name: apply_patch
description: Edit one or more workspace files with a patch (unified diff, V4A, or SEARCH/REPLACE); fuzzy matching, atomic rollback
---

Edit workspace files atomically. Accepts any of: unified diff (`--- a/f` / `+++ b/f` / `@@`), V4A (`*** Begin Patch` / `*** Update File: f` / `*** Add File: f` / `*** Delete File: f` / `*** End Patch`), or `<<<<<<< SEARCH` / `=======` / `>>>>>>> REPLACE` blocks. Optional `path` names the file when the patch has no file header. Context is matched fuzzily (whitespace, small line drift); all files roll back if any hunk fails.
