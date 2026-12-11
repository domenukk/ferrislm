// verification-level: V5
//! Integration tests for `EditFileTool` (`edit_file`) and `SearchFilesTool` (`search_files`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
};

use flm_agent::{
    FlmConfig, HostCapabilities, ModelCapabilities, Permission, SessionExecutionMode, TokenCount,
    Tool, ToolError,
    profile::AgentProfile,
    tools::{EditFileResult, EditFileTool, FsSandbox, SearchFilesResult, SearchFilesTool},
    types::ToolName,
};
use serde_json::json;

const SAMPLE_HELLO_SRC: &str = "fn greet() {\n    println!(\"hello\");\n}\n";
const SAMPLE_WORLD_SRC: &str = "fn greet() {\n    println!(\"world\");\n}\n";
const SAMPLE_MULTI_OCCURRENCE_SRC: &str = "item = 1;\nitem = 2;\nitem = 3;\n";
const SAMPLE_BOUNDED_SRC: &str = "alpha_token\nbeta_token\ngamma_token\nbeta_token\ndelta_token\n";

const TARGET_HELLO: &str = "hello";
const REPLACEMENT_WORLD: &str = "world";
const TARGET_ITEM: &str = "item";
const REPLACEMENT_NEW_ITEM: &str = "entry";
const TARGET_DUP: &str = "beta_token";
const REPLACEMENT_UNIQUE: &str = "first_unique";
const TARGET_MISSING: &str = "nonexistent_pattern_string";

const PATH_GREET_RS: &str = "greet.rs";
const PATH_MULTI_RS: &str = "multi.rs";
const PATH_BOUNDED_RS: &str = "bounded.rs";
const PATH_OUTSIDE_TXT: &str = "../outside.txt";

const SEARCH_QUERY_LITERAL: &str = "fn execute";
const SEARCH_QUERY_REGEX: &str = r"fn\s+execute_[a-z]+";

const PATH_SEARCH_A_RS: &str = "a.rs";
const PATH_SEARCH_B_TXT: &str = "b.txt";
const PATH_SEARCH_SUB_C_RS: &str = "sub/c.rs";
const PATH_SEARCH_GIT_CONFIG: &str = ".git/config";
const PATH_SEARCH_BINARY: &str = "blob.bin";

const CONTENT_SEARCH_A: &str = "fn execute() {\n    // first handler\n}\n";
const CONTENT_SEARCH_B: &str = "fn execute_helper() -> bool {\n    true\n}\n";
const CONTENT_SEARCH_C: &str = "fn execute_task() {\n    fn execute_sub() {}\n}\n";
const CONTENT_SEARCH_CASE: &str = "const TOKEN: &str = \"CaseSensitiveMatch\";\n";
const CONTENT_SEARCH_GIT: &str = "fn execute() {\n    git_internal();\n}\n";

const PATTERN_RS_GLOB: &str = "*.rs";
const PATTERN_TXT_EXT: &str = "txt";
const SUBDIR_PATH: &str = "sub";
const GIT_DIR_PATH: &str = ".git";

const MAX_RESULTS_FIVE: usize = 5;
const TOTAL_DUPLICATE_LINES: usize = 20;

/// Temporary test sandbox directory guard.
struct TempSandboxDir {
    path: PathBuf,
}

impl TempSandboxDir {
    fn new(prefix: &str) -> Result<Self, Box<dyn Error>> {
        let temp_base = std::env::temp_dir();
        let unique_id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let path = temp_base.join(format!("flm_test_edit_search_{prefix}_{unique_id}"));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    #[must_use]
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempSandboxDir {
    fn drop(&mut self) {
        if self.path.exists()
            && let Err(e) = fs::remove_dir_all(&self.path)
        {
            tracing::warn!(
                "failed to cleanup temp sandbox dir {}: {e}",
                self.path.display()
            );
        }
    }
}

#[test]
fn test_edit_file_exact_match_success() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("exact_match")?;
    let sandbox = FsSandbox::new(temp.path())?;
    let edit_tool = EditFileTool::new(sandbox);

    let file_path = temp.path().join(PATH_GREET_RS);
    fs::write(&file_path, SAMPLE_HELLO_SRC)?;

    let res_val = edit_tool.execute_sync(&json!({
        "path": PATH_GREET_RS,
        "old_str": TARGET_HELLO,
        "new_str": REPLACEMENT_WORLD,
    }))?;

    let res: EditFileResult = serde_json::from_value(res_val)?;
    assert_eq!(res.path, PATH_GREET_RS);
    assert_eq!(res.lines_added, 1);
    assert_eq!(res.lines_removed, 1);
    assert!(res.unified_diff.contains("-    println!(\"hello\");"));
    assert!(res.unified_diff.contains("+    println!(\"world\");"));

    let disk_content = fs::read_to_string(&file_path)?;
    assert_eq!(disk_content, SAMPLE_WORLD_SRC);

    Ok(())
}

#[test]
fn test_edit_file_rejection_when_not_found() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("not_found")?;
    let sandbox = FsSandbox::new(temp.path())?;
    let edit_tool = EditFileTool::new(sandbox);

    let file_path = temp.path().join(PATH_GREET_RS);
    fs::write(&file_path, SAMPLE_HELLO_SRC)?;

    let err = edit_tool.execute_sync(&json!({
        "path": PATH_GREET_RS,
        "old_str": TARGET_MISSING,
        "new_str": REPLACEMENT_WORLD,
    }));

    match err {
        Err(ToolError::ExecutionFailed { message, .. }) => {
            assert!(message.contains("was not found"));
        }
        other => panic!("expected ExecutionFailed error, got: {other:?}"),
    }

    let disk_content = fs::read_to_string(&file_path)?;
    assert_eq!(disk_content, SAMPLE_HELLO_SRC);

    Ok(())
}

#[test]
fn test_edit_file_rejection_multiple_occurrences() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("multi_occurrences")?;
    let sandbox = FsSandbox::new(temp.path())?;
    let edit_tool = EditFileTool::new(sandbox);

    let file_path = temp.path().join(PATH_MULTI_RS);
    fs::write(&file_path, SAMPLE_MULTI_OCCURRENCE_SRC)?;

    let err = edit_tool.execute_sync(&json!({
        "path": PATH_MULTI_RS,
        "old_str": TARGET_ITEM,
        "new_str": REPLACEMENT_NEW_ITEM,
    }));

    match err {
        Err(ToolError::InvalidArgs { reason, .. }) => {
            assert!(
                reason.contains("occurs 3 times"),
                "unexpected reason: {reason}"
            );
        }
        other => panic!("expected InvalidArgs error, got: {other:?}"),
    }

    let disk_content = fs::read_to_string(&file_path)?;
    assert_eq!(disk_content, SAMPLE_MULTI_OCCURRENCE_SRC);

    Ok(())
}

#[test]
fn test_edit_file_line_bounds_scoping() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("line_bounds")?;
    let sandbox = FsSandbox::new(temp.path())?;
    let edit_tool = EditFileTool::new(sandbox);

    let file_path = temp.path().join(PATH_BOUNDED_RS);
    fs::write(&file_path, SAMPLE_BOUNDED_SRC)?;

    // Bounded to lines 1..=3: 'beta_token' appears exactly once (on line 2)
    let res_val = edit_tool.execute_sync(&json!({
        "path": PATH_BOUNDED_RS,
        "old_str": TARGET_DUP,
        "new_str": REPLACEMENT_UNIQUE,
        "start_line": 1,
        "end_line": 3,
    }))?;

    let res: EditFileResult = serde_json::from_value(res_val)?;
    assert!(res.lines_added >= 1);
    assert!(res.lines_removed >= 1);

    let disk_content = fs::read_to_string(&file_path)?;
    assert_eq!(
        disk_content,
        "alpha_token\nfirst_unique\ngamma_token\nbeta_token\ndelta_token\n"
    );

    // Unbounded: 'beta_token' now occurs once on line 4, can be replaced
    let res_val2 = edit_tool.execute_sync(&json!({
        "path": PATH_BOUNDED_RS,
        "old_str": TARGET_DUP,
        "new_str": "second_unique",
    }))?;

    let res2: EditFileResult = serde_json::from_value(res_val2)?;
    assert_eq!(res2.lines_added, 1);
    assert_eq!(res2.lines_removed, 1);

    let disk_content2 = fs::read_to_string(&file_path)?;
    assert_eq!(
        disk_content2,
        "alpha_token\nfirst_unique\ngamma_token\nsecond_unique\ndelta_token\n"
    );

    Ok(())
}

#[test]
fn test_edit_file_path_traversal_denied() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("traversal_denied")?;
    let sandbox = FsSandbox::new(temp.path())?;
    let edit_tool = EditFileTool::new(sandbox);

    let err = edit_tool.execute_sync(&json!({
        "path": PATH_OUTSIDE_TXT,
        "old_str": TARGET_HELLO,
        "new_str": REPLACEMENT_WORLD,
    }));

    match err {
        Err(ToolError::PermissionDenied {
            name, permission, ..
        }) => {
            assert_eq!(name, ToolName::new("edit_file"));
            assert_eq!(permission, Permission::WriteLocal);
        }
        other => panic!("expected PermissionDenied error, got: {other:?}"),
    }

    Ok(())
}

#[test]
fn test_edit_file_virtual_config_rejected() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("virtual_cfg")?;
    let user_config_path = temp.path().join("agent.toml");

    let mut initial_cfg = FlmConfig::default();
    initial_cfg.tools.allow_agent_config_edit = true;

    let loader = flm_config::ConfigLoader::from_layer_paths(flm_config::LayerPaths::user_only(
        user_config_path,
    ))
    .with_env_prefix(None);
    let saved_toml = loader.save_user_config(&initial_cfg)?;
    assert_ne!(saved_toml, "");
    let engine = flm_config::HotReloadConfigEngine::new(loader)?;

    let sandbox = FsSandbox::new(temp.path())?.with_hot_reload_engine(engine);
    let edit_tool = EditFileTool::new(sandbox);

    // Edit .ferrislm/agent.toml must be rejected with PermissionDenied pointing to config_set
    let err = edit_tool.execute_sync(&json!({
        "path": ".ferrislm/agent.toml",
        "old_str": "default_mode = \"standard\"",
        "new_str": "default_mode = \"yolo\"",
    }));

    match err {
        Err(ToolError::PermissionDenied { reason, .. }) => {
            assert!(
                reason.contains("config_set"),
                "error must direct agent to config_set: {reason}"
            );
        }
        other => {
            panic!("expected PermissionDenied for editing .ferrislm/agent.toml, got: {other:?}")
        }
    }

    // Edit .ferrislm/mcp.json must also be rejected with PermissionDenied pointing to config_set
    let err_mcp = edit_tool.execute_sync(&json!({
        "path": ".ferrislm/mcp.json",
        "old_str": "{",
        "new_str": "{\n",
    }));

    match err_mcp {
        Err(ToolError::PermissionDenied { reason, .. }) => {
            assert!(
                reason.contains("config_set"),
                "error must direct agent to config_set: {reason}"
            );
        }
        other => panic!("expected PermissionDenied for editing .ferrislm/mcp.json, got: {other:?}"),
    }

    Ok(())
}

#[test]
fn test_search_files_in_virtual_ferrislm_config() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("search_virtual_cfg")?;
    let user_config_path = temp.path().join("agent.toml");

    let mut initial_cfg = FlmConfig::default();
    initial_cfg.tools.allow_agent_config_edit = true;

    let loader = flm_config::ConfigLoader::from_layer_paths(flm_config::LayerPaths::user_only(
        user_config_path,
    ))
    .with_env_prefix(None);
    let saved_toml = loader.save_user_config(&initial_cfg)?;
    assert_ne!(saved_toml, "");
    let engine = flm_config::HotReloadConfigEngine::new(loader)?;

    let sandbox = FsSandbox::new(temp.path())?.with_hot_reload_engine(engine);
    let search_tool = SearchFilesTool::new(sandbox);

    // Search in .ferrislm/agent.toml specifically
    let res_val = search_tool.execute_sync(&json!({
        "path": ".ferrislm/agent.toml",
        "query": "allow_agent_config_edit",
    }))?;
    let res: SearchFilesResult = serde_json::from_value(res_val)?;
    assert!(
        !res.matches.is_empty(),
        "should find match in .ferrislm/agent.toml"
    );
    assert_eq!(res.matches[0].path, ".ferrislm/agent.toml");

    // Search in .ferrislm directory
    let res_val_dir = search_tool.execute_sync(&json!({
        "path": ".ferrislm",
        "query": "allow_agent_config_edit",
    }))?;
    let res_dir: SearchFilesResult = serde_json::from_value(res_val_dir)?;
    assert!(
        !res_dir.matches.is_empty(),
        "should find match when searching .ferrislm dir"
    );

    Ok(())
}

#[test]
fn test_search_files_literal_and_regex() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("search_literal_regex")?;
    let sandbox = FsSandbox::new(temp.path())?;
    let search_tool = SearchFilesTool::new(sandbox);

    fs::write(temp.path().join(PATH_SEARCH_A_RS), CONTENT_SEARCH_A)?;
    fs::write(temp.path().join(PATH_SEARCH_B_TXT), CONTENT_SEARCH_B)?;
    fs::create_dir_all(temp.path().join(SUBDIR_PATH))?;
    fs::write(temp.path().join(PATH_SEARCH_SUB_C_RS), CONTENT_SEARCH_C)?;

    // 1. Literal search
    let res_val = search_tool.execute_sync(&json!({
        "query": SEARCH_QUERY_LITERAL,
        "is_regex": false,
    }))?;

    let res: SearchFilesResult = serde_json::from_value(res_val)?;
    assert!(res.total_matches >= 3);
    assert!(!res.truncated);

    // 2. Regex search
    let res_regex = search_tool.execute_sync(&json!({
        "query": SEARCH_QUERY_REGEX,
        "is_regex": true,
    }))?;

    let res_reg: SearchFilesResult = serde_json::from_value(res_regex)?;
    // Should match execute_helper (b.txt) and execute_task (sub/c.rs)
    assert!(res_reg.total_matches >= 2);
    for m in &res_reg.matches {
        assert!(m.line_content.contains("execute_"));
    }

    Ok(())
}

#[test]
fn test_search_files_case_sensitivity() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("case_sensitivity")?;
    let sandbox = FsSandbox::new(temp.path())?;
    let search_tool = SearchFilesTool::new(sandbox);

    fs::write(temp.path().join(PATH_SEARCH_A_RS), CONTENT_SEARCH_CASE)?;

    // Case sensitive: no match because query is lowercase
    let res_sensitive = search_tool.execute_sync(&json!({
        "query": "casesensitivematch",
        "case_sensitive": true,
    }))?;
    let res_sens: SearchFilesResult = serde_json::from_value(res_sensitive)?;
    assert_eq!(res_sens.total_matches, 0);

    // Case insensitive: matches 1
    let res_insensitive = search_tool.execute_sync(&json!({
        "query": "casesensitivematch",
        "case_sensitive": false,
    }))?;
    let res_insens: SearchFilesResult = serde_json::from_value(res_insensitive)?;
    assert_eq!(res_insens.total_matches, 1);
    assert_eq!(res_insens.matches.len(), 1);
    assert_eq!(res_insens.matches[0].line_number, 1);

    Ok(())
}

#[test]
fn test_search_files_pattern_filtering() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("pattern_filter")?;
    let sandbox = FsSandbox::new(temp.path())?;
    let search_tool = SearchFilesTool::new(sandbox);

    fs::write(temp.path().join(PATH_SEARCH_A_RS), CONTENT_SEARCH_A)?;
    fs::write(temp.path().join(PATH_SEARCH_B_TXT), CONTENT_SEARCH_B)?;

    // Only .rs files
    let res_rs = search_tool.execute_sync(&json!({
        "query": SEARCH_QUERY_LITERAL,
        "file_pattern": PATTERN_RS_GLOB,
    }))?;
    let res_rs_typed: SearchFilesResult = serde_json::from_value(res_rs)?;
    assert!(res_rs_typed.matches.iter().all(|m| {
        Path::new(&m.path)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("rs"))
    }));

    // Only .txt files
    let res_txt = search_tool.execute_sync(&json!({
        "query": SEARCH_QUERY_LITERAL,
        "file_pattern": PATTERN_TXT_EXT,
    }))?;
    let res_txt_typed: SearchFilesResult = serde_json::from_value(res_txt)?;
    assert!(res_txt_typed.matches.iter().all(|m| {
        Path::new(&m.path)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("txt"))
    }));

    Ok(())
}

#[test]
fn test_search_files_path_scoping_and_git_skip() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("scoping_and_git")?;
    let sandbox = FsSandbox::new(temp.path())?;
    let search_tool = SearchFilesTool::new(sandbox);

    fs::write(temp.path().join(PATH_SEARCH_A_RS), CONTENT_SEARCH_A)?;
    fs::create_dir_all(temp.path().join(SUBDIR_PATH))?;
    fs::write(temp.path().join(PATH_SEARCH_SUB_C_RS), CONTENT_SEARCH_C)?;

    fs::create_dir_all(temp.path().join(GIT_DIR_PATH))?;
    fs::write(temp.path().join(PATH_SEARCH_GIT_CONFIG), CONTENT_SEARCH_GIT)?;

    // Path scoping to sub/
    let res_sub = search_tool.execute_sync(&json!({
        "query": SEARCH_QUERY_LITERAL,
        "path": SUBDIR_PATH,
    }))?;
    let res_sub_typed: SearchFilesResult = serde_json::from_value(res_sub)?;
    assert_eq!(res_sub_typed.matches.len(), 2);
    for m in &res_sub_typed.matches {
        assert!(m.path.starts_with("sub/"));
    }

    // Default search skips .git directory
    let res_all = search_tool.execute_sync(&json!({
        "query": "git_internal",
    }))?;
    let res_all_typed: SearchFilesResult = serde_json::from_value(res_all)?;
    assert_eq!(res_all_typed.total_matches, 0);

    // Explicit path targeting .git inspects it
    let res_git = search_tool.execute_sync(&json!({
        "query": "git_internal",
        "path": GIT_DIR_PATH,
    }))?;
    let res_git_typed: SearchFilesResult = serde_json::from_value(res_git)?;
    assert_eq!(res_git_typed.total_matches, 1);

    Ok(())
}

#[test]
fn test_search_files_skips_binary_files() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("binary_skip")?;
    let sandbox = FsSandbox::new(temp.path())?;
    let search_tool = SearchFilesTool::new(sandbox);

    let bin_path = temp.path().join(PATH_SEARCH_BINARY);
    let mut bin_data = Vec::new();
    bin_data.extend_from_slice(b"hello world\0embedded null byte fn execute");
    fs::write(&bin_path, bin_data)?;

    let res_val = search_tool.execute_sync(&json!({
        "query": SEARCH_QUERY_LITERAL,
    }))?;
    let res: SearchFilesResult = serde_json::from_value(res_val)?;
    assert_eq!(res.total_matches, 0);

    Ok(())
}

#[test]
fn test_search_files_max_results_truncation() -> Result<(), Box<dyn Error>> {
    use std::fmt::Write as _;
    let temp = TempSandboxDir::new("truncation")?;
    let sandbox = FsSandbox::new(temp.path())?;
    let search_tool = SearchFilesTool::new(sandbox);

    let mut lines = String::new();
    for i in 0..TOTAL_DUPLICATE_LINES {
        writeln!(lines, "fn execute_{i}() {{}}")?;
    }
    fs::write(temp.path().join("many.rs"), lines)?;

    let res_val = search_tool.execute_sync(&json!({
        "query": "execute",
        "max_results": MAX_RESULTS_FIVE,
    }))?;
    let res: SearchFilesResult = serde_json::from_value(res_val)?;
    assert_eq!(res.matches.len(), MAX_RESULTS_FIVE);
    assert_eq!(res.total_matches, TOTAL_DUPLICATE_LINES);
    assert!(res.truncated);

    Ok(())
}

#[test]
fn test_profile_assemble_registers_edit_and_search() -> Result<(), Box<dyn Error>> {
    let host = HostCapabilities::desktop();
    let caps = ModelCapabilities::local_default(TokenCount::new(8192));

    // Anonymous profile: search_files present, edit_file absent
    let mut anon_cfg = FlmConfig::default();
    anon_cfg.execution.default_mode = SessionExecutionMode::Anonymous;
    let anon_profile = AgentProfile::assemble(&anon_cfg, host, &caps)?;
    assert!(
        anon_profile
            .registry
            .get(&ToolName::new("search_files"))
            .is_some()
    );
    assert!(
        anon_profile
            .registry
            .get(&ToolName::new("edit_file"))
            .is_none()
    );

    // Authenticated profile: both present
    let auth_cfg = FlmConfig::default();
    let auth_profile = AgentProfile::assemble(&auth_cfg, host, &caps)?;
    assert!(
        auth_profile
            .registry
            .get(&ToolName::new("search_files"))
            .is_some()
    );
    assert!(
        auth_profile
            .registry
            .get(&ToolName::new("edit_file"))
            .is_some()
    );

    Ok(())
}
