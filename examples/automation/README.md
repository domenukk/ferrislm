# Automation examples

 <img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Python scripts that drive the agent's own tools. Run them with the `python` tool:

```
python(code=<contents of the script>, inputs={...})
```

Everything the scripts touch goes through `tools.*`, so they inherit the agent's sandbox,
policy, and approval prompts. They never use raw file I/O.

| Script                   | What it does                                                  | Required inputs                            |
| ------------------------ | ------------------------------------------------------------- | ------------------------------------------ |
| `codebase_audit.py`      | Counts review markers and lists oversized files               | `file_pattern`, `max_bytes`                |
| `batch_rename_symbol.py` | Renames a symbol across every file that mentions it           | `old_symbol`, `new_symbol`, `file_pattern` |
| `scheduled_digest.py`    | Writes a timestamped Markdown digest, for use with `schedule` | `report_path`, `file_pattern`              |

Each script raises on a missing input instead of guessing a default.

`crates/flm-agent/tests/test_python_automation_examples.rs` runs all three against a
throwaway workspace, so they cannot silently rot when a tool's arguments change.

#### License

<sup>
Licensed under either of <a href="../../LICENSE-APACHE">Apache License, Version
2.0</a> or <a href="../../LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this project by you, as defined in the Apache-2.0 license,
shall be dual licensed as above, without any additional terms or conditions.
</sub>
