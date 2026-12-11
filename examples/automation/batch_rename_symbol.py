"""Rename a symbol across every workspace file that mentions it.

Uses `search_files` to locate candidates and `edit_file` with an explicit `expected_count`,
so a file whose occurrence count changed between the search and the edit fails loudly
instead of being partially rewritten.

Required inputs:
    old_symbol    literal text to replace
    new_symbol    replacement text
    file_pattern  extension or filename filter passed to `search_files`, e.g. "rs"

Prints one line per rewritten file plus a final machine-readable dict.
"""

SEARCH_MATCH_LIMIT = 1000


def require_input(name):
    """Return `inputs[name]`, failing loudly rather than substituting a default."""
    if name not in inputs:
        raise ValueError("missing required input: " + name)
    return inputs[name]


def occurrences_by_path(symbol, file_pattern):
    """Map each matching file path to its number of matching lines."""
    found = tools.search_files(
        query=symbol,
        file_pattern=file_pattern,
        is_regex=False,
        max_results=SEARCH_MATCH_LIMIT,
    )
    if found["truncated"]:
        raise ValueError(
            "too many matches for '"
            + symbol
            + "'; narrow file_pattern rather than renaming a partial set"
        )
    per_path = {}
    for match in found["matches"]:
        path = match["path"]
        per_path[path] = per_path.get(path, 0) + 1
    return per_path


old_symbol = require_input("old_symbol")
new_symbol = require_input("new_symbol")
file_pattern = require_input("file_pattern")

if old_symbol == new_symbol:
    raise ValueError("old_symbol and new_symbol are identical; nothing to rename")

targets = occurrences_by_path(old_symbol, file_pattern)
receipts = []
for path in sorted(targets):
    expected = targets[path]
    receipt = tools.edit_file(
        path=path,
        old_str=old_symbol,
        new_str=new_symbol,
        expected_count=expected,
    )
    receipts.append(
        {
            "path": path,
            "occurrences": expected,
            "lines_added": receipt["lines_added"],
            "lines_removed": receipt["lines_removed"],
        }
    )
    print(path + ": " + str(expected) + " occurrence(s) rewritten")

print("files rewritten: " + str(len(receipts)))

{
    "old_symbol": old_symbol,
    "new_symbol": new_symbol,
    "files_rewritten": len(receipts),
    "receipts": receipts,
}
