// verification-level: V5
#![forbid(unsafe_code)]
//! A tool call that passes schema validation reaches the tool under the same canonical argument
//! keys: aliases that `ToolSpec::validate_args` accepts (`contents`/`text` -> `content`,
//! `file_path` -> `path`) must not be rejected later when the tool deserializes its arguments.
//!
//! Observed on device: a local model called `write_file` with `"contents"` and the call failed with
//! `missing required argument: 'content'`, forcing an extra decode round trip.

use flm_agent::{AgentConfig, Policy, ToolName, ToolRegistry};

#[tokio::test]
async fn write_file_accepts_validated_content_aliases_end_to_end()
-> Result<(), Box<dyn std::error::Error>> {
    let workspace = tempfile::tempdir()?;
    let mut cfg = AgentConfig::default();
    cfg.sandbox.app_local_root = workspace.path().to_string_lossy().into_owned();
    let registry = ToolRegistry::with_builtins_and_config(Policy::default_desktop(), &cfg);
    let write_file = ToolName::new("write_file");

    for (file, alias_key, payload) in [
        (
            "contents_alias.txt",
            "contents",
            "name = ferris\ncolor = teal\n",
        ),
        ("text_alias.txt", "text", "via text alias\n"),
        (
            "file_contents_alias.txt",
            "file_contents",
            "via file_contents alias\n",
        ),
    ] {
        let args = serde_json::json!({ "path": file, alias_key: payload });
        registry
            .dispatch_authorized(&write_file, &args)
            .await
            .map_err(|err| format!("write_file with '{alias_key}' failed: {err}"))?;
        let written = std::fs::read_to_string(workspace.path().join(file))?;
        assert_eq!(
            written, payload,
            "'{alias_key}' must be written as the file content"
        );
    }

    let canonical = serde_json::json!({ "path": "canonical.txt", "content": "canonical\n" });
    registry
        .dispatch_authorized(&write_file, &canonical)
        .await?;
    assert_eq!(
        std::fs::read_to_string(workspace.path().join("canonical.txt"))?,
        "canonical\n"
    );
    Ok(())
}
