"""Write a timestamped workspace digest, suitable for a recurring `schedule` job.

Pairs with the `schedule` tool: register this script to run on a cron expression and it will
overwrite `report_path` with a fresh Markdown snapshot on every tick.

Required inputs:
    report_path   workspace-relative path of the Markdown report to write
    file_pattern  extension or filename filter passed to `search_files`, e.g. "rs"

Prints the report path and its size, and returns the digest as a dict.
"""

REVIEW_MARKERS = ("TODO", "FIXME")
MARKER_MATCH_LIMIT = 500
DIGEST_ROOT = "."


def require_input(name):
    """Return `inputs[name]`, failing loudly rather than substituting a default."""
    if name not in inputs:
        raise ValueError("missing required input: " + name)
    return inputs[name]


def workspace_totals():
    """Return `(file_count, byte_count)` for every regular file in the workspace."""
    listing = tools.list_dir(path=DIGEST_ROOT, recursive=True)
    files = 0
    total_bytes = 0
    for entry in listing["entries"]:
        if entry["is_dir"]:
            continue
        files += 1
        total_bytes += entry["size_bytes"]
    return files, total_bytes


def render_report(generated_at, file_count, total_bytes, marker_counts):
    """Build the Markdown report body."""
    lines = [
        "# Workspace digest",
        "",
        "Generated at " + generated_at + ".",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        "| Files | " + str(file_count) + " |",
        "| Bytes | " + str(total_bytes) + " |",
    ]
    for marker in REVIEW_MARKERS:
        lines.append("| " + marker + " | " + str(marker_counts[marker]) + " |")
    lines.append("")
    return "\n".join(lines)


report_path = require_input("report_path")
file_pattern = require_input("file_pattern")

generated_at = tools.clock(format="iso8601")["iso8601"]
file_count, total_bytes = workspace_totals()

marker_counts = {}
for marker in REVIEW_MARKERS:
    found = tools.search_files(
        query=marker,
        file_pattern=file_pattern,
        is_regex=False,
        max_results=MARKER_MATCH_LIMIT,
    )
    marker_counts[marker] = found["total_matches"]

report = render_report(generated_at, file_count, total_bytes, marker_counts)
receipt = tools.file_write(path=report_path, content=report)
print(report_path + ": " + str(receipt["bytes_written"]) + " bytes")

{
    "generated_at": generated_at,
    "report_path": report_path,
    "file_count": file_count,
    "total_bytes": total_bytes,
    "marker_counts": marker_counts,
}
