//! Helper parser functions for slash commands (`crates/flm-agent/src/commands.rs`).

use super::{SlashCommand, SlashCommandError, SlashThinkingMode};

pub(super) fn parse_remote(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let url = parts
        .next()
        .ok_or(SlashCommandError::MissingArgument {
            command: "/remote",
            argument: "url",
        })?
        .to_owned();
    Ok(SlashCommand::Remote { url })
}

pub(super) fn parse_think(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let mode_str = parts.next().unwrap_or("on");
    let mode = match mode_str {
        "on" => SlashThinkingMode::On,
        "off" => SlashThinkingMode::Off,
        "auto" => SlashThinkingMode::Auto,
        "compact" => SlashThinkingMode::Compact,
        other => {
            return Err(SlashCommandError::InvalidArgument {
                command: "/think",
                argument: "mode",
                reason: format!("expected one of `on`, `off`, `auto`, `compact`; got `{other}`"),
            });
        }
    };
    Ok(SlashCommand::Think { mode })
}

pub(super) fn parse_agent(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let flag = parts.next().unwrap_or("on");
    let enabled = match flag {
        "on" | "true" => true,
        "off" | "false" => false,
        other => {
            return Err(SlashCommandError::InvalidArgument {
                command: "/agent",
                argument: "enabled",
                reason: format!("expected `on` or `off`; got `{other}`"),
            });
        }
    };
    Ok(SlashCommand::Agent { enabled })
}

pub(super) fn parse_plan(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let token = parts.next().unwrap_or("on");
    match token {
        "on" | "true" => Ok(SlashCommand::Plan {
            mode: true,
            approve: false,
        }),
        "off" | "false" => Ok(SlashCommand::Plan {
            mode: false,
            approve: false,
        }),
        "approve" => Ok(SlashCommand::Plan {
            mode: false,
            approve: true,
        }),
        other => Err(SlashCommandError::InvalidArgument {
            command: "/plan",
            argument: "mode",
            reason: format!("expected `on`, `off`, or `approve`; got `{other}`"),
        }),
    }
}

pub(super) fn parse_goal(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let description = parts.collect::<Vec<_>>().join(" ");
    if description.trim().is_empty() {
        return Err(SlashCommandError::MissingArgument {
            command: "/goal",
            argument: "description",
        });
    }
    Ok(SlashCommand::Goal { description })
}

pub(super) fn parse_schedule(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let cron = parts.collect::<Vec<_>>().join(" ");
    if cron.trim().is_empty() {
        return Err(SlashCommandError::MissingArgument {
            command: "/schedule",
            argument: "cron",
        });
    }
    Ok(SlashCommand::Schedule { cron })
}

pub(super) fn parse_bookmark(
    trimmed: &str,
    parts: &mut std::str::SplitWhitespace<'_>,
) -> SlashCommand {
    let subcommand = parts.next().unwrap_or("list").to_owned();
    let raw_rest = trimmed
        .strip_prefix("/bookmark")
        .map_or("", str::trim)
        .to_owned();
    SlashCommand::Bookmark {
        subcommand,
        raw_rest,
    }
}

pub(super) fn parse_doctor(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    SlashCommand::Doctor {
        deep: parts.any(|p| p == "--deep"),
    }
}

fn collect_optional_rest(parts: &mut std::str::SplitWhitespace<'_>) -> Option<String> {
    let joined = parts.collect::<Vec<_>>().join(" ");
    let trimmed = joined.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

pub(super) fn parse_context(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    SlashCommand::Context {
        subcommand: collect_optional_rest(parts),
    }
}

pub(super) fn parse_files(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    SlashCommand::Files {
        filter: collect_optional_rest(parts),
    }
}

pub(super) fn parse_ledger(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    SlashCommand::Ledger {
        filter: collect_optional_rest(parts),
    }
}

pub(super) fn parse_mcp(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    SlashCommand::Mcp {
        subcommand: collect_optional_rest(parts),
    }
}

pub(super) fn parse_worktree(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    SlashCommand::Worktree {
        subcommand: collect_optional_rest(parts),
    }
}

pub(super) fn parse_create_skill(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let Some(name) = parts.next() else {
        return Err(SlashCommandError::MissingArgument {
            command: "/create-skill",
            argument: "name",
        });
    };
    Ok(SlashCommand::CreateSkill {
        skill_name: name.to_owned(),
        summary: collect_optional_rest(parts),
    })
}

pub(super) fn parse_effort(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let Some(raw) = parts.next() else {
        return Ok(SlashCommand::Effort { level: None });
    };
    let Some(level) = flm_config::ReasoningEffortLevel::parse_token(raw) else {
        return Err(SlashCommandError::InvalidArgument {
            command: "/effort",
            argument: "level",
            reason: format!("expected one of low, medium, high, max; got '{raw}'"),
        });
    };
    Ok(SlashCommand::Effort { level: Some(level) })
}

pub(super) fn parse_insights(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    let html =
        parts.any(|tok| tok.eq_ignore_ascii_case("--html") || tok.eq_ignore_ascii_case("html"));
    SlashCommand::Insights { html }
}

pub(super) fn parse_loop(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let rest = parts.collect::<Vec<_>>().join(" ");
    if rest.trim().is_empty() {
        return Err(SlashCommandError::MissingArgument {
            command: "/loop",
            argument: "interval and prompt (or list|stop)",
        });
    }
    Ok(SlashCommand::Loop { raw_args: rest })
}

pub(super) fn parse_plugin(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    SlashCommand::Plugin {
        subcommand: collect_optional_rest(parts),
    }
}

pub(super) fn parse_remote_control(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    SlashCommand::RemoteControl {
        action: collect_optional_rest(parts),
    }
}

#[cfg(test)]
mod tests {
    use super::super::{SlashCommand, SlashCommandError};

    #[test]
    fn test_unified_slash_commands_parse_cleanly() {
        assert_eq!(
            SlashCommand::parse("/files"),
            Ok(SlashCommand::Files { filter: None })
        );
        assert_eq!(
            SlashCommand::parse("/files src/lib.rs"),
            Ok(SlashCommand::Files {
                filter: Some("src/lib.rs".to_owned()),
            })
        );
        assert_eq!(
            SlashCommand::parse("/ledger"),
            Ok(SlashCommand::Ledger { filter: None })
        );
        assert_eq!(
            SlashCommand::parse("/ledger edited"),
            Ok(SlashCommand::Ledger {
                filter: Some("edited".to_owned()),
            })
        );
        assert_eq!(SlashCommand::parse("/redo"), Ok(SlashCommand::Redo));
        assert!(matches!(
            SlashCommand::parse("/redo unexpected"),
            Err(SlashCommandError::InvalidArgument {
                command: "/redo",
                ..
            })
        ));
        assert_eq!(
            SlashCommand::parse("/worktree"),
            Ok(SlashCommand::Worktree { subcommand: None })
        );
        assert_eq!(
            SlashCommand::parse("/worktree list"),
            Ok(SlashCommand::Worktree {
                subcommand: Some("list".to_owned()),
            })
        );
        assert_eq!(
            SlashCommand::parse("/worktree create feature-x"),
            Ok(SlashCommand::Worktree {
                subcommand: Some("create feature-x".to_owned()),
            })
        );
        assert_eq!(
            SlashCommand::parse("/context"),
            Ok(SlashCommand::Context { subcommand: None })
        );
        assert_eq!(
            SlashCommand::parse("/context breakdown"),
            Ok(SlashCommand::Context {
                subcommand: Some("breakdown".to_owned()),
            })
        );
        assert_eq!(
            SlashCommand::parse("/mcp"),
            Ok(SlashCommand::Mcp { subcommand: None })
        );
        assert_eq!(
            SlashCommand::parse("/mcp reload"),
            Ok(SlashCommand::Mcp {
                subcommand: Some("reload".to_owned()),
            })
        );
        assert_eq!(
            SlashCommand::parse("/mcp tools"),
            Ok(SlashCommand::Mcp {
                subcommand: Some("tools".to_owned()),
            })
        );
    }

    #[test]
    fn test_all_slash_command_names_remain_sorted_and_parseable() {
        let names = SlashCommand::all_names();
        let mut sorted = names.to_vec();
        sorted.sort_unstable();
        assert_eq!(names, sorted.as_slice());
        for &cmd_name in names {
            let sample = SlashCommand::sample_invocation(cmd_name);
            let parsed = SlashCommand::parse(sample).expect("sample invocation must parse");
            if cmd_name == "/quit" {
                assert_eq!(parsed.name(), "/exit");
            } else if cmd_name == "/learn" {
                assert_eq!(parsed.name(), "/retro");
            } else {
                assert_eq!(parsed.name(), cmd_name);
            }
        }
    }
}
