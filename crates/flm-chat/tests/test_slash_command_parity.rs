// verification-level: V5
//! Acceptance test suite for unified slash command parity.
//!
//! Verifies that `flm_agent::SlashCommand` is the single typed parser and
//! validator across CLI and `ChatApp`, every variant dispatches cleanly,
//! unknown commands report suggestions via `SlashCommandError::Unknown`,
//! boolean arguments are validated (`SlashCommandError::InvalidArgument`),
//! surface availability is enforced (`SlashCommandError::NotAvailableHere`),
//! and CLI + `ChatApp` expose the exact same canonical command set.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    AdvisorCommand, BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, SlashCommand, SlashCommandError, SlashCommandSurface,
    SlashThinkingMode, TokenCount, TokenEvent,
};
use flm_chat::{ChatApp, ChatConfig, types::PresetId};
use tempfile::tempdir;

const MOCK_CONTEXT_LENGTH: u32 = 4096;
const MOCK_RESPONSE_TEXT: &str = "mock assistant reply";

const SAMPLE_ARG_MODE: &str = "auto";
const SAMPLE_ARG_MODEL: &str = "gemma-4-e4b";
const SAMPLE_ARG_ATTACH: &str = "run-1";
const SAMPLE_ARG_STEER_ID: &str = "run-1";
const SAMPLE_ARG_STEER_DIRECTIVE: &str = "keep functions pure";
const SAMPLE_ARG_QUESTION: &str = "what is the cache block size?";
const SAMPLE_ARG_BRANCH: &str = "alt-approach";
const SAMPLE_ARG_SIDE: &str = "explore alternative parser";
const SAMPLE_ARG_FORK: &str = "deep-dive fork";
const SAMPLE_ARG_ADVISOR_MODEL: &str = "claude-opus-4-6";
const SAMPLE_ARG_DIFF: &str = "HEAD";
const SAMPLE_ARG_GOAL: &str = "run cargo check";
const SAMPLE_ARG_SIMPLIFY: &str = "src/lib.rs";
const SAMPLE_ARG_VERIFY: &str = "cargo test";
const SAMPLE_ARG_REVIEW: &str = "HEAD";
const SAMPLE_ARG_SECURITY_REVIEW: &str = "HEAD";
const SAMPLE_ARG_REMOTE: &str = "http://127.0.0.1:8080";
const SAMPLE_ARG_SCHEDULE: &str = "0 * * * * check build";
const SAMPLE_ARG_BOOKMARK_SUB: &str = "list";

const UNKNOWN_INPUT_CLERA: &str = "/clera";
const EXPECTED_SUGGESTION_CLEAR: &str = "/clear";
const INVALID_PLAN_INPUT: &str = "/plan banana";
const EXPECTED_CMD_PLAN: &str = "/plan";
const EXPECTED_ARG_MODE: &str = "mode";
const SURFACE_RESTRICTED_CMD: &str = "/schedule 0 * * * * ping";
const EXPECTED_CMD_SCHEDULE: &str = "/schedule";

#[derive(Debug)]
struct SimpleMockHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for SimpleMockHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct ParityMockBackend {
    caps: BackendCaps,
}

impl ParityMockBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(MOCK_CONTEXT_LENGTH),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for ParityMockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let events = vec![
            TokenEvent::Content(MOCK_RESPONSE_TEXT.to_owned()),
            TokenEvent::Finish,
        ];
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(SimpleMockHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

async fn create_parity_app() -> (ChatApp, tempfile::TempDir) {
    let dir = tempdir().expect("tempdir created");
    let backend = Arc::new(ParityMockBackend::new());
    let mut cfg = ChatConfig::new(dir.path());
    cfg.agent_config.sandbox.app_local_root = dir.path().to_string_lossy().into_owned();
    let app = ChatApp::open(cfg, backend).await.expect("chat app opened");
    (app, dir)
}

fn all_slash_command_samples() -> Vec<SlashCommand> {
    vec![
        SlashCommand::New,
        SlashCommand::Clear,
        SlashCommand::Help,
        SlashCommand::Exit,
        SlashCommand::Btw {
            question: SAMPLE_ARG_QUESTION.to_owned(),
        },
        SlashCommand::Side {
            initial_prompt: Some(SAMPLE_ARG_SIDE.to_owned()),
        },
        SlashCommand::Branch {
            branch_name: Some(SAMPLE_ARG_BRANCH.to_owned()),
        },
        SlashCommand::Fork {
            initial_prompt: Some(SAMPLE_ARG_FORK.to_owned()),
        },
        SlashCommand::Compact {
            mode: SAMPLE_ARG_MODE.to_owned(),
            extra_args: Vec::new(),
        },
        SlashCommand::Undo,
        SlashCommand::Redo,
        SlashCommand::Diff {
            path: Some(SAMPLE_ARG_DIFF.to_owned()),
        },
        SlashCommand::Files { filter: None },
        SlashCommand::Ledger { filter: None },
        SlashCommand::Worktree { subcommand: None },
        SlashCommand::Review {
            scope: Some(SAMPLE_ARG_REVIEW.to_owned()),
            auto_fix: false,
        },
        SlashCommand::SecurityReview {
            base_ref: Some(SAMPLE_ARG_SECURITY_REVIEW.to_owned()),
        },
        SlashCommand::Simplify {
            target: Some(SAMPLE_ARG_SIMPLIFY.to_owned()),
        },
        SlashCommand::Verify {
            recipe: Some(SAMPLE_ARG_VERIFY.to_owned()),
            save_skill: false,
        },
        SlashCommand::Agents,
        SlashCommand::Attach {
            id: SAMPLE_ARG_ATTACH.to_owned(),
        },
        SlashCommand::Steer {
            id: SAMPLE_ARG_STEER_ID.to_owned(),
            directive: SAMPLE_ARG_STEER_DIRECTIVE.to_owned(),
        },
        SlashCommand::Model {
            name: Some(SAMPLE_ARG_MODEL.to_owned()),
        },
        SlashCommand::Preset {
            name: Some("assistant".to_owned()),
        },
        SlashCommand::Advisor {
            cmd: AdvisorCommand::SetModel {
                model: SAMPLE_ARG_ADVISOR_MODEL.to_owned(),
            },
        },
        SlashCommand::Remote {
            url: SAMPLE_ARG_REMOTE.to_owned(),
        },
        SlashCommand::Think {
            mode: SlashThinkingMode::On,
        },
        SlashCommand::Agent { enabled: true },
        SlashCommand::Plan {
            mode: true,
            approve: false,
        },
        SlashCommand::Goal {
            description: SAMPLE_ARG_GOAL.to_owned(),
        },
        SlashCommand::Schedule {
            cron: SAMPLE_ARG_SCHEDULE.to_owned(),
        },
        SlashCommand::Tools,
        SlashCommand::Mcp { subcommand: None },
        SlashCommand::Stats,
        SlashCommand::Cost,
        SlashCommand::CreateSkill {
            skill_name: "sample-skill".to_owned(),
            summary: Some("Sample skill".to_owned()),
        },
        SlashCommand::Context { subcommand: None },
        SlashCommand::Effort {
            level: Some(flm_config::ReasoningEffortLevel::High),
        },
        SlashCommand::Insights { html: false },
        SlashCommand::Loop {
            raw_args: "5m check tests".to_owned(),
        },
        SlashCommand::Plugin {
            subcommand: Some("list".to_owned()),
        },
        SlashCommand::Recap,
        SlashCommand::RemoteControl {
            action: Some("status".to_owned()),
        },
        SlashCommand::Retro,
        SlashCommand::Bookmark {
            subcommand: SAMPLE_ARG_BOOKMARK_SUB.to_owned(),
            raw_rest: String::new(),
        },
        SlashCommand::Prompts,
        SlashCommand::Doctor { deep: false },
        SlashCommand::Rewind {
            turns: 1,
            mode: flm_agent::commands::RewindMode::ConversationOnly,
        },
        SlashCommand::Approve,
        SlashCommand::Batch {
            instruction: "refactor parser".to_owned(),
        },
        SlashCommand::Cancel {
            run_id: SAMPLE_ARG_ATTACH.to_owned(),
        },
        SlashCommand::Copy {
            response_index: Some(0),
        },
        SlashCommand::Export {
            format: "markdown".to_owned(),
            filename: None,
        },
        SlashCommand::FewerPermissionPrompts,
        SlashCommand::Grant {
            run_id: SAMPLE_ARG_ATTACH.to_owned(),
            extra_tokens: 1024,
        },
        SlashCommand::Init,
        SlashCommand::Memory {
            subcommand: flm_agent::commands::MemorySubcommand::List,
            content: None,
        },
        SlashCommand::Permissions {
            profile: Some("auto-edit".to_owned()),
        },
        SlashCommand::Ps,
        SlashCommand::Recover { path: None },
        SlashCommand::ReloadSkills,
        SlashCommand::SkillDoctor,
        SlashCommand::Skills,
        SlashCommand::Stop {
            target: Some(SAMPLE_ARG_ATTACH.to_owned()),
        },
    ]
}

#[tokio::test]
async fn every_slash_command_variant_has_a_dispatch_arm() {
    let (app, _dir) = Box::pin(create_parity_app()).await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    let samples = all_slash_command_samples();
    assert_eq!(
        samples.len() + 2,
        SlashCommand::all_names().len(),
        "sample list must cover every SlashCommand variant (excluding /quit and /learn aliases)"
    );

    for cmd in samples {
        let cmd_name = cmd.name();
        if matches!(cmd, SlashCommand::Undo) {
            let mut tree = app
                .get_conversation(&conv_id)
                .await
                .expect("load conversation before /undo");
            if tree.cursor.is_none() {
                let _msg_id = tree
                    .append_user_message("seed turn for undo/redo parity".to_owned(), Vec::new())
                    .expect("append seed user message");
                app.save_conversation(&conv_id, tree)
                    .await
                    .expect("save seeded conversation");
            }
        }
        let outcome = app
            .execute_parsed_slash_command(&conv_id, cmd, cmd_name)
            .await
            .expect("dispatch arm should succeed without returning ChatError");
        assert!(
            !format!("{outcome:?}").is_empty(),
            "variant {cmd_name} must produce a valid SlashCommandOutcome"
        );
    }
}

#[tokio::test]
async fn rewind_four_way_mode_selector_end_to_end() {
    let (app, _dir) = Box::pin(create_parity_app()).await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    for (raw_cmd, expected_mode) in [
        (
            "/rewind 1 conversation",
            flm_agent::commands::RewindMode::ConversationOnly,
        ),
        ("/rewind 1 code", flm_agent::commands::RewindMode::CodeOnly),
        ("/rewind 1 both", flm_agent::commands::RewindMode::Both),
        (
            "/rewind 1 summarize",
            flm_agent::commands::RewindMode::SummarizeFromHere,
        ),
    ] {
        let parsed = SlashCommand::parse(raw_cmd).expect("parse /rewind mode selector");
        assert_eq!(
            parsed,
            SlashCommand::Rewind {
                turns: 1,
                mode: expected_mode,
            }
        );
        let outcome = app
            .execute_slash_command(&conv_id, raw_cmd)
            .await
            .expect("execute /rewind mode selector");
        let md = outcome.to_display_markdown();
        let decoded = flm_chat::rewind::RewindOutcome::decode_outcome_markdown(&md)
            .expect("decode rewind outcome envelope");
        assert_eq!(decoded.turns, 1);
        assert_eq!(decoded.mode, expected_mode.as_str());
    }
}

#[tokio::test]
async fn unknown_command_reports_suggestions_not_silence() {
    let parse_err = SlashCommand::parse(UNKNOWN_INPUT_CLERA)
        .expect_err("unknown slash command must return SlashCommandError");
    match parse_err {
        SlashCommandError::Unknown {
            ref input,
            ref suggestions,
        } => {
            assert_eq!(input, UNKNOWN_INPUT_CLERA);
            assert!(
                suggestions.contains(&EXPECTED_SUGGESTION_CLEAR),
                "expected /clear in suggestions for /clera, got {suggestions:?}"
            );
        }
        other => panic!("expected SlashCommandError::Unknown, got {other:?}"),
    }

    let (app, _dir) = Box::pin(create_parity_app()).await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");
    let chat_err = app
        .execute_slash_command(&conv_id, UNKNOWN_INPUT_CLERA)
        .await
        .expect_err("unknown command must return structured error with suggestions");
    let err_msg = chat_err.to_string();
    assert!(
        err_msg.contains(EXPECTED_SUGGESTION_CLEAR),
        "ChatApp error for unknown command should include suggestion, got: {err_msg}"
    );
}

#[test]
fn plan_rejects_non_boolean_argument() {
    let err = SlashCommand::parse(INVALID_PLAN_INPUT)
        .expect_err("/plan with non-boolean argument must fail validation");
    match err {
        SlashCommandError::InvalidArgument {
            command,
            argument,
            reason,
        } => {
            assert_eq!(command, EXPECTED_CMD_PLAN);
            assert_eq!(argument, EXPECTED_ARG_MODE);
            assert_ne!(reason, "");
        }
        other => panic!("expected SlashCommandError::InvalidArgument, got {other:?}"),
    }
}

#[test]
fn command_unavailable_in_surface_reports_reason() {
    let err = SlashCommand::parse_for_surface(
        SURFACE_RESTRICTED_CMD,
        SlashCommandSurface::AnonymousSession,
    )
    .expect_err("/schedule should report NotAvailableHere on AnonymousSession surface");
    match err {
        SlashCommandError::NotAvailableHere { command, reason } => {
            assert_eq!(command, EXPECTED_CMD_SCHEDULE);
            assert_ne!(reason, "");
        }
        other => panic!("expected SlashCommandError::NotAvailableHere, got {other:?}"),
    }
}

#[test]
fn unit_command_rejects_unexpected_trailing_arguments() {
    let err = SlashCommand::parse("/clear unexpected")
        .expect_err("unit command with trailing arguments must return InvalidArgument");
    match err {
        SlashCommandError::InvalidArgument {
            command,
            argument,
            reason,
        } => {
            assert_eq!(command, "/clear");
            assert_eq!(argument, "args");
            assert!(reason.contains("unexpected"));
        }
        other => panic!("expected SlashCommandError::InvalidArgument, got {other:?}"),
    }
}

#[test]
fn cli_and_app_expose_the_same_command_set() {
    let agent_names = SlashCommand::all_names();
    let app_names = ChatApp::supported_slash_commands();
    assert_eq!(
        agent_names, app_names,
        "CLI (flm_agent::SlashCommand) and ChatApp must expose identical canonical command lists"
    );
    for &name in agent_names {
        let parsed = SlashCommand::parse_command_head_for_test(name);
        if name == "/quit" {
            assert_eq!(parsed, "/exit");
        } else if name == "/learn" {
            assert_eq!(parsed, "/retro");
        } else {
            assert_eq!(parsed, name);
        }
    }
}

trait ParseHeadExt {
    fn parse_command_head_for_test(head: &str) -> &'static str;
}

impl ParseHeadExt for SlashCommand {
    fn parse_command_head_for_test(head: &str) -> &'static str {
        let probe = match head {
            "/btw" => "/btw test",
            "/attach" => "/attach run-1",
            "/steer" => "/steer run-1 directive",
            "/model" => "/model gemma-4-e4b",
            "/remote" => "/remote http://127.0.0.1:8080",
            "/goal" => "/goal verify tests",
            "/schedule" => "/schedule 0 * * * * ping",
            "/batch" => "/batch refactor module",
            "/cancel" => "/cancel run-1",
            "/create-skill" => "/create-skill sample-skill",
            "/grant" => "/grant run-1 1024",
            "/loop" => "/loop list",
            other => other,
        };
        Self::parse(probe)
            .expect("canonical command head must parse")
            .name()
    }
}

#[tokio::test]
async fn runtime_slash_descriptors_and_skill_invocation_work_end_to_end() {
    let (app, dir) = Box::pin(create_parity_app()).await;
    let skill_dir = dir.path().join(".agents").join("skills").join("changelog");
    std::fs::create_dir_all(&skill_dir).expect("create skill dir");
    let skill_file = skill_dir.join("SKILL.md");
    let skill_contents = "---\nname: changelog\ndescription: Draft a changelog entry from recent commits\nallowed_tools: [file_read]\n---\nSummarize recent changes cleanly.\n";
    std::fs::write(&skill_file, skill_contents).expect("write SKILL.md");

    let catalog = app.discover_zone_0c_skills(32_768);
    assert_ne!(catalog.injected_skills.len(), 0);

    let descriptors = app.runtime_slash_command_descriptors();
    assert!(
        descriptors
            .iter()
            .any(|d| d.name == "/clear" && d.source == flm_agent::SlashCommandSource::Builtin),
        "runtime descriptors must include built-in /clear"
    );
    assert!(
        descriptors.iter().any(
            |d| d.name == "/mcp reload" && d.source == flm_agent::SlashCommandSource::McpServer
        ),
        "runtime descriptors must include /mcp reload"
    );
    assert!(
        descriptors
            .iter()
            .any(|d| d.name == "/changelog" && d.source == flm_agent::SlashCommandSource::Skill),
        "runtime descriptors must include discovered /changelog skill"
    );

    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    let skill_outcome = app
        .execute_slash_command(&conv_id, "/changelog v1.0..HEAD")
        .await
        .expect("invoking /changelog skill should succeed");
    match skill_outcome {
        flm_chat::SlashCommandOutcome::Message(rendered) => {
            assert!(
                rendered.contains("Activated Skill `/changelog` (`v1.0..HEAD`)"),
                "expected skill activation header in {rendered}"
            );
        }
        other => {
            panic!("expected SlashCommandOutcome::Message for skill invocation, got {other:?}")
        }
    }
}
