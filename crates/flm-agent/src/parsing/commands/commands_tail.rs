//! Submodule `commands_tail` extracted from `commands.rs` (`L113.B`).

pub(super) use super::*;

pub(super) fn parse_export(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let format = parts.next().unwrap_or("markdown").to_ascii_lowercase();
    if !matches!(format.as_str(), "markdown" | "md" | "json") {
        return Err(SlashCommandError::InvalidArgument {
            command: "/export",
            argument: "format",
            reason: format!("expected `markdown` or `json`, got `{format}`"),
        });
    }
    let filename = parts.next().map(str::to_owned);
    Ok(SlashCommand::Export { format, filename })
}

pub(super) fn parse_grant(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let run_id = parts
        .next()
        .ok_or(SlashCommandError::MissingArgument {
            command: "/grant",
            argument: "run_id",
        })?
        .to_owned();
    let extra_tokens = match parts.next() {
        Some(raw) => raw
            .parse::<u32>()
            .map_err(|err| SlashCommandError::InvalidArgument {
                command: "/grant",
                argument: "extra_tokens",
                reason: format!("expected positive token count, got `{raw}` ({err})"),
            })?,
        None => 4096,
    };
    Ok(SlashCommand::Grant {
        run_id,
        extra_tokens,
    })
}

pub(super) fn parse_memory(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let subcommand = match parts.next() {
        Some(raw) => MemorySubcommand::parse_token(raw).ok_or_else(|| {
            SlashCommandError::InvalidArgument {
                command: "/memory",
                argument: "subcommand",
                reason: format!(
                    "expected one of [{}], got `{raw}`",
                    ALL_MEMORY_SUBCOMMANDS.join(", ")
                ),
            }
        })?,
        None => MemorySubcommand::List,
    };
    let rest = parts.collect::<Vec<_>>().join(" ");
    Ok(SlashCommand::Memory {
        subcommand,
        content: (!rest.trim().is_empty()).then_some(rest),
    })
}

pub(super) fn parse_permissions(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let Some(raw) = parts.next() else {
        return Ok(SlashCommand::Permissions { profile: None });
    };
    let lower = raw.to_ascii_lowercase();
    if !matches!(
        lower.as_str(),
        "read-only"
            | "readonly"
            | "read_only"
            | "standard"
            | "default"
            | "auto"
            | "autonomous"
            | "yolo"
    ) {
        return Err(SlashCommandError::InvalidArgument {
            command: "/permissions",
            argument: "profile",
            reason: format!("expected `read-only`, `standard`, or `auto`, got `{raw}`"),
        });
    }
    Ok(SlashCommand::Permissions {
        profile: Some(lower),
    })
}

pub(super) fn parse_stop(parts: &mut std::str::SplitWhitespace<'_>) -> SlashCommand {
    SlashCommand::Stop {
        target: parts.next().map(str::to_owned),
    }
}

pub(super) fn parse_rewind(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let Some(first) = parts.next() else {
        return Ok(SlashCommand::Rewind {
            turns: 1,
            mode: RewindMode::Both,
        });
    };
    match first.parse::<usize>() {
        Ok(turns) => {
            if turns == 0 {
                return Err(SlashCommandError::InvalidArgument {
                    command: "/rewind",
                    argument: "turns",
                    reason: "turn count N must be >= 1".to_owned(),
                });
            }
            let mode = match parts.next() {
                Some(raw_mode) => RewindMode::parse_token(raw_mode).ok_or_else(|| {
                    SlashCommandError::InvalidArgument {
                        command: "/rewind",
                        argument: "mode",
                        reason: format!(
                            "expected `conversation`, `code`, `both`, or `summarize`, got `{raw_mode}`"
                        ),
                    }
                })?,
                None => RewindMode::Both,
            };
            Ok(SlashCommand::Rewind { turns, mode })
        }
        Err(not_an_int) => {
            tracing::trace!(error = %not_an_int, token = first, "/rewind first arg is not integer; trying RewindMode");
            let mode = RewindMode::parse_token(first).ok_or_else(|| {
                SlashCommandError::InvalidArgument {
                    command: "/rewind",
                    argument: "mode",
                    reason: format!(
                        "expected turn count or mode (`conversation`, `code`, `both`, `summarize`), got `{first}`"
                    ),
                }
            })?;
            Ok(SlashCommand::Rewind { turns: 1, mode })
        }
    }
}

pub(super) fn parse_advisor(
    parts: &mut std::str::SplitWhitespace<'_>,
) -> Result<SlashCommand, SlashCommandError> {
    let sub = parts.next().unwrap_or("status");
    match sub {
        "status" => Ok(SlashCommand::Advisor {
            cmd: AdvisorCommand::Status,
        }),
        "off" | "disable" | "none" => Ok(SlashCommand::Advisor {
            cmd: AdvisorCommand::Off,
        }),
        "ask" => {
            let question = parts.collect::<Vec<_>>().join(" ");
            if question.trim().is_empty() {
                return Err(SlashCommandError::MissingArgument {
                    command: "/advisor",
                    argument: "question",
                });
            }
            Ok(SlashCommand::Advisor {
                cmd: AdvisorCommand::Ask { question },
            })
        }
        "set" => {
            let model = parts
                .next()
                .ok_or(SlashCommandError::MissingArgument {
                    command: "/advisor",
                    argument: "model",
                })?
                .to_owned();
            Ok(SlashCommand::Advisor {
                cmd: AdvisorCommand::SetModel { model },
            })
        }
        model_id => Ok(SlashCommand::Advisor {
            cmd: AdvisorCommand::SetModel {
                model: model_id.to_owned(),
            },
        }),
    }
}
