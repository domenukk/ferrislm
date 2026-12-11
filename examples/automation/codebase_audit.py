"""Audit a workspace for review markers and oversized files.

Runs inside the agent's sandboxed Python VM, so every filesystem access goes through the
agent's own tools and therefore through its policy and sandbox.

Required inputs:
    file_pattern  extension or filename filter passed to `search_files`, e.g. "rs"
    max_bytes     files at or above this size are reported as oversized

Prints one summary line per section plus a final machine-readable dict.
"""

REVIEW_MARKERS = ("TODO", "FIXME", "XXX", "HACK")
MARKER_MATCH_LIMIT = 200
AUDIT_ROOT = "."


def require_input(name):
    """Return `inputs[name]`, failing loudly rather than substituting a default."""
    if name not in inputs:
        raise ValueError("missing required input: " + name)
    return inputs[name]


def count_marker_hits(file_pattern):
    """Map each review marker to how many times it occurs under `file_pattern`."""
    counts = {}
    for marker in REVIEW_MARKERS:
        found = tools.search_files(
            query=marker,
            file_pattern=file_pattern,
            is_regex=False,
            max_results=MARKER_MATCH_LIMIT,
        )
        counts[marker] = found["total_matches"]
    return counts


def find_oversized_files(max_bytes):
    """Return `(path, size)` pairs for regular files at or above `max_bytes`."""
    listing = tools.list_dir(path=AUDIT_ROOT, recursive=True)
    oversized = []
    for entry in listing["entries"]:
        if entry["is_dir"]:
            continue
        if entry["size_bytes"] >= max_bytes:
            oversized.append((entry["name"], entry["size_bytes"]))
    oversized.sort(key=lambda pair: pair[1], reverse=True)
    return oversized


file_pattern = require_input("file_pattern")
max_bytes = require_input("max_bytes")

marker_counts = count_marker_hits(file_pattern)
oversized_files = find_oversized_files(max_bytes)

for marker in REVIEW_MARKERS:
    print(marker + ": " + str(marker_counts[marker]))
print("oversized files: " + str(len(oversized_files)))
for path, size in oversized_files:
    print("  " + path + " (" + str(size) + " bytes)")

{
    "marker_counts": marker_counts,
    "oversized_files": [{"path": p, "size": s} for p, s in oversized_files],
    "total_markers": sum(marker_counts[m] for m in REVIEW_MARKERS),
}
