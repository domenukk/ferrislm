#![forbid(unsafe_code)]
//! Memory, bookmark, file-access ledger, model-switch compaction, and diagnostic `/doctor`
//! slash command handlers extracted from `slash_commands_ext.rs` and `slash_commands_ext_tail.rs`.

use std::fmt::Write as _;

use flm_agent::Role;

use crate::{
    ChatApp, ChatError, ChatEvent, ConversationId, MessageId, slash_commands::SlashCommandOutcome,
};

const MODEL_PREFIX_CLOUD: &str = "cloud:";
const MODEL_PREFIX_REMOTE: &str = "remote:";

impl ChatApp {
    fn handle_memory_add(&self, content: Option<&str>) -> SlashCommandOutcome {
        use flm_agent::{
            DEFAULT_MEMORY_NOTE_BODY, DEFAULT_MEMORY_NOTE_KEY, MEMORY_BOOKMARK_SOURCE,
            MEMORY_TOPIC_NAMESPACE_PREFIX,
        };
        let mem_store_opt = self.inner.tools().memory_store();
        let raw = content.unwrap_or(DEFAULT_MEMORY_NOTE_BODY).trim();
        let (key, body) = match raw.split_once(char::is_whitespace) {
            Some((k, rest)) if k.contains('/') || k.starts_with(MEMORY_TOPIC_NAMESPACE_PREFIX) => {
                (k.trim(), rest.trim())
            }
            _ => (
                DEFAULT_MEMORY_NOTE_KEY,
                if raw.is_empty() {
                    DEFAULT_MEMORY_NOTE_BODY
                } else {
                    raw
                },
            ),
        };
        if let Some(ref ms) = mem_store_opt {
            let prev = ms.put(key, body);
            tracing::trace!(
                key,
                replaced = prev.is_some(),
                "saved workspace memory entry"
            );
        }
        let entry = self.inner.bookmarks.add(
            flm_agent::BookmarkKind::Constraint {
                source: MEMORY_BOOKMARK_SOURCE.to_owned(),
            },
            MEMORY_BOOKMARK_SOURCE,
            raw,
            0,
        );
        SlashCommandOutcome::Message(format!("Saved memory [{key} / {}]: {body}", entry.id))
    }

    pub(crate) fn resolve_explicit_or_best_compaction_backend(
        &self,
        requested_model: Option<&str>,
    ) -> Result<std::sync::Arc<dyn flm_agent::InferenceBackend>, ChatError> {
        let Some(raw_model) = requested_model else {
            return Ok(self.inner.backend_router.best_compaction_backend());
        };
        let target = raw_model.trim();
        if let Some(found) = self
            .inner
            .backend_router
            .registered_backend_for_model(target)
        {
            return Ok(found);
        }
        let active = self.inner.backend_router.active_backend();
        let active_mid = active.model_id().trim();
        if !active_mid.is_empty()
            && active_mid != crate::names::MODEL_ID_UNCONFIGURED
            && active_mid.eq_ignore_ascii_case(target)
        {
            return Ok(active);
        }
        Err(ChatError::InvalidArgument {
            reason: format!(
                "compaction model '{target}' is not registered or mounted; omit `--model` to use the active compaction backend"
            ),
        })
    }

    async fn handle_memory_condense(&self, content: Option<&str>) -> SlashCommandOutcome {
        let Some(ms) = self.inner.tools().memory_store() else {
            return SlashCommandOutcome::Message("No workspace MemoryStore attached.".to_owned());
        };
        let raw_tail = content.unwrap_or("").trim();
        let req = flm_agent::parse_compact_command_args(raw_tail);
        let compactor = match self
            .resolve_explicit_or_best_compaction_backend(req.compactor_model.as_deref())
        {
            Ok(backend) => backend,
            Err(err) => {
                tracing::warn!(error = %err, "memory condense rejected unregistered --model");
                return SlashCommandOutcome::Message(format!("Error: {err}"));
            }
        };
        let rep = ms.condense_with_backend(Some(compactor.as_ref())).await;
        SlashCommandOutcome::Message(format!(
            "Condensed workspace memory via `{}`: {} -> {} topics ({} clusters merged, {} LLM-distilled, {} -> {} tokens).",
            compactor.model_id(),
            rep.before_topics,
            rep.after_topics,
            rep.merged_clusters,
            rep.llm_summarized_clusters,
            rep.before_tokens,
            rep.after_tokens,
        ))
    }

    pub(crate) async fn handle_memory_command(
        &self,
        subcommand: flm_agent::commands::MemorySubcommand,
        content: Option<&str>,
    ) -> SlashCommandOutcome {
        use flm_agent::{commands::MemorySubcommand, tools::DEFAULT_MEMORY_SEARCH_LIMIT};

        let mem_store_opt = self.inner.tools().memory_store();
        match subcommand {
            MemorySubcommand::On => {
                if let Some(ref ms) = mem_store_opt {
                    ms.set_enabled(true);
                }
                SlashCommandOutcome::Message(
                    "Workspace memory enabled (`memory.enabled = true`).".to_owned(),
                )
            }
            MemorySubcommand::Off => {
                if let Some(ref ms) = mem_store_opt {
                    ms.set_enabled(false);
                }
                SlashCommandOutcome::Message(
                    "Workspace memory disabled (`memory.enabled = false`, 0 tokens injected)."
                        .to_owned(),
                )
            }
            MemorySubcommand::Add => self.handle_memory_add(content),
            MemorySubcommand::Remove => {
                let key = content.unwrap_or("").trim();
                let removed = mem_store_opt
                    .as_ref()
                    .and_then(|ms| ms.remove(key))
                    .is_some();
                SlashCommandOutcome::Message(format!("Removed memory `{key}` (found={removed})."))
            }
            MemorySubcommand::Search => {
                let query = content.unwrap_or("").trim();
                let hits = mem_store_opt
                    .as_ref()
                    .map_or_else(Vec::new, |ms| ms.search(query, DEFAULT_MEMORY_SEARCH_LIMIT));
                let formatted: Vec<String> = hits
                    .iter()
                    .map(|h| format!("`{}` ({:.3}): {}", h.key, h.rrf_score, h.description))
                    .collect();
                SlashCommandOutcome::Message(format!(
                    "Memory search `{query}` ({} hits): [{}]",
                    hits.len(),
                    formatted.join(", ")
                ))
            }
            MemorySubcommand::Condense => self.handle_memory_condense(content).await,
            MemorySubcommand::Clear => {
                if let Some(ref ms) = mem_store_opt {
                    ms.clear();
                }
                self.inner.bookmarks.clear();
                SlashCommandOutcome::Message("Cleared workspace memory.".to_owned())
            }
            MemorySubcommand::List => {
                let (enabled, topics_count, cat_tokens) =
                    mem_store_opt.as_ref().map_or((true, 0, 0), |ms| {
                        (ms.is_enabled(), ms.len(), ms.catalog_token_estimate())
                    });
                let bm_count = self.inner.bookmarks.list().len();
                SlashCommandOutcome::Message(format!(
                    "Workspace memory entries ({}) | topics: {topics_count} | enabled: {enabled} | catalog tokens: {cat_tokens}/{}.",
                    bm_count.max(topics_count),
                    flm_agent::prompts::MAX_MEMORY_CATALOG_TOKENS
                ))
            }
        }
    }

    pub(crate) fn build_live_deep_doctor_input(
        &self,
    ) -> crate::permissions_doctor::DeepDoctorInput {
        let mut config_layers = Vec::new();
        match self.inner.config_service.snapshot() {
            Ok(snap) => {
                let mut layer_map: std::collections::BTreeMap<String, Vec<String>> =
                    std::collections::BTreeMap::new();
                for item in &snap.provenance {
                    layer_map
                        .entry(item.layer.clone())
                        .or_default()
                        .push(item.key.clone());
                }
                if layer_map.is_empty() {
                    config_layers.push(("Default".to_owned(), vec!["model".to_owned()]));
                    if !snap.config.mcp.servers.is_empty() {
                        config_layers.push(("User".to_owned(), vec!["mcp.servers".to_owned()]));
                    }
                } else {
                    config_layers.extend(layer_map);
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failed to snapshot config service for deep doctor input");
                config_layers.push(("Default".to_owned(), vec!["model".to_owned()]));
            }
        }
        let mcp_ping_latencies_ms = {
            let mgr = self
                .inner
                .subsystems
                .mcp_manager
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            let latencies: std::collections::HashMap<String, u64> = mgr
                .traffic_logs(None, None)
                .into_iter()
                .filter(|e| e.latency_ms > 0)
                .map(|e| (e.server_id, e.latency_ms))
                .collect();
            mgr.server_summaries()
                .into_iter()
                .map(|s| {
                    let lat = latencies.get(&s).map_or(0, |&v| v);
                    (s, lat)
                })
                .collect()
        };
        let skill_usage = {
            let loader = self
                .inner
                .subsystems
                .skill_loader
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            let to_usize = |val: u32, name: &str, field: &str| {
                usize::try_from(val).unwrap_or_else(|err| {
                    tracing::warn!(error = %err, skill = %name, field, "skill counter overflowed usize");
                    usize::MAX
                })
            };
            loader
                .loaded_skills
                .iter()
                .map(|sk| {
                    (
                        sk.metadata.name.clone(),
                        to_usize(sk.token_count, &sk.metadata.name, "token_count"),
                        to_usize(sk.invocation_count, &sk.metadata.name, "invocation_count"),
                    )
                })
                .collect()
        };
        crate::permissions_doctor::DeepDoctorInput {
            config_layers,
            mcp_ping_latencies_ms,
            skill_usage,
        }
    }

    pub(crate) async fn handle_doctor_command(
        &self,
        deep: bool,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let caps = self.inner.backend.caps();
        let store_dir = self.store_dir();
        let workdir = self.workdir();
        let cat_count = self.inner.catalogue.read().await.list_models().len();
        let tools_count = self.inner.tools().llm_definitions().len();
        let sup = |b: bool| if b { "supported" } else { "unsupported" };
        let ex = |p: &std::path::Path| if p.exists() { "ok" } else { "missing" };
        let mut report = format!(
            "### Diagnostic Report\n- **Execution Path**: {:?}\n- **Context Length**: {} tokens\n- **Native Reasoning**: {}\n- **Native Tools**: {}\n- **Storage Directory**: `{}` (status: {})\n- **Workspace Directory**: `{}` (status: {})\n- **Installed Models**: {}\n- **Active Tools**: {}",
            caps.execution_path,
            caps.max_context_length,
            sup(caps.supports_reasoning),
            sup(caps.supports_tools),
            store_dir.display(),
            ex(store_dir),
            workdir.display(),
            ex(&workdir),
            cat_count,
            tools_count,
        );
        if deep {
            let deep_report =
                self.execute_deep_doctor_command(&workdir, &self.build_live_deep_doctor_input());
            if let Err(err) = write!(
                report,
                "\n\n### Deep Diagnostics\n- **Config Layers**: {}\n- **Shadowed Keys**: {}\n- **Slow MCP Servers**: {}\n- **Unused Skill Waste**: {} tokens\n- **Bloated Instruction Files**: {}",
                deep_report.config_precedence_chain.join(" -> "),
                deep_report.shadowed_config_keys.len(),
                deep_report.slow_mcp_servers.len(),
                deep_report.unused_skill_token_waste,
                deep_report.bloated_instruction_files.len(),
            ) {
                tracing::debug!(error = %err, "formatting deep doctor report failed");
            }
        }
        Ok(SlashCommandOutcome::Doctor { report })
    }

    async fn format_active_and_available_models(
        &self,
        preset_id: &crate::types::PresetId,
    ) -> SlashCommandOutcome {
        let active_model = self
            .inner
            .presets
            .read()
            .await
            .get(preset_id)
            .and_then(|p| p.model.clone())
            .unwrap_or_else(|| crate::DEFAULT_MODEL_NAME.to_owned());
        let mut models = self.list_model_cards().await;
        if models.is_empty() {
            if let Err(err) = self.scan_catalogue().await {
                tracing::warn!(error = %err, "failed to scan catalogue for /model command");
            } else {
                models = self.list_model_cards().await;
            }
        }
        let available: Vec<String> = models
            .into_iter()
            .map(|m| format!("{} ({:?})", m.id, m.residency))
            .collect();
        let avail_str = if available.is_empty() {
            crate::DEFAULT_MODEL_NAME.to_owned()
        } else {
            available.join(", ")
        };
        SlashCommandOutcome::Message(format!(
            "Active model: `{active_model}` | Available models: [{avail_str}]. Use `/model <model_id>` to switch."
        ))
    }

    pub(crate) async fn compact_tree_after_model_switch(
        &self,
        conv_id: &ConversationId,
        tree: &mut crate::tree::ConversationTree,
    ) -> bool {
        const MODEL_SWITCH_SAFETY_MARGIN_TOKENS: u32 = 256;
        let active_msgs = tree.active_messages();
        let mut all_tool_specs = self.inner.tools().tool_specs();
        crate::turn_prompt::canonicalize_tool_specs_for_prefix_cache(&mut all_tool_specs);
        let target_backend = self.inner.backend_router.active_backend();
        let budget_cfg = flm_agent::ContextBudgetConfig::from_backend_caps(
            target_backend.caps(),
            None,
            MODEL_SWITCH_SAFETY_MARGIN_TOKENS,
        );
        let compactor = self.inner.backend_router.best_compaction_backend();
        let planner = flm_agent::ContextPlanner::new(
            budget_cfg,
            std::sync::Arc::new(flm_agent::BackendTokenCounter::new(target_backend)),
        )
        .with_compaction_backend(std::sync::Arc::clone(&compactor));
        let full_bd = planner.compute_breakdown(&active_msgs, &all_tool_specs);
        let tool_specs: &[flm_agent::ToolSpec] =
            if full_bd.system_tokens.saturating_add(full_bd.tools_tokens)
                >= full_bd.available_tokens
            {
                &[]
            } else {
                &all_tool_specs
            };
        if !planner
            .compute_breakdown(&active_msgs, tool_specs)
            .exceeds_budget()
        {
            return false;
        }
        match planner
            .plan_and_compact_with_backend(
                &active_msgs,
                tool_specs,
                Some(&self.inner.bookmarks),
                Some(compactor.as_ref()),
            )
            .await
        {
            Ok((compacted_msgs, Some(event))) => {
                tree.apply_compacted_messages(&compacted_msgs);
                let summary_id = event
                    .summary_message_id
                    .clone()
                    .unwrap_or_else(|| MessageId::new("summary_node"));
                let chat_ev = ChatEvent::ContextCompacted {
                    before_tokens: event.before_tokens,
                    after_tokens: event.after_tokens,
                    evicted_turns: event.evicted_turns,
                    removed_messages: event.removed_messages,
                    preserved_bookmarks_count: event.preserved_bookmarks_count,
                    preserved_user_prompts_count: event.preserved_user_prompts_count,
                    summary_preview: event.summary_preview,
                    summary: summary_id,
                };
                self.inner
                    .last_compaction_events
                    .write()
                    .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                    .insert(conv_id.clone(), chat_ev.clone());
                if let Err(err) = self.inner.event_tx.send(chat_ev) {
                    tracing::trace!(
                        "no active ChatApp event subscribers for model-switch compaction: {err}"
                    );
                }
                true
            }
            Ok((_, None)) => false,
            Err(err) => {
                tracing::warn!(error = %err, "failed compacting context during model switch");
                false
            }
        }
    }

    async fn is_known_ready_or_configured_model(&self, canonical_id: &str) -> bool {
        let trimmed = canonical_id.trim();
        if trimmed.is_empty() {
            return false;
        }
        let unprefixed = trimmed
            .strip_prefix(MODEL_PREFIX_CLOUD)
            .or_else(|| trimmed.strip_prefix(MODEL_PREFIX_REMOTE))
            .unwrap_or(trimmed)
            .trim();

        if self
            .inner
            .backend_router
            .registered_backend_for_model(trimmed)
            .is_some()
            || self
                .inner
                .backend_router
                .registered_backend_for_model(unprefixed)
                .is_some()
        {
            return true;
        }

        let active_backend = self.inner.backend_router.active_backend();
        let active_mid = active_backend.model_id().trim();
        if !active_mid.is_empty()
            && active_mid != crate::names::MODEL_ID_UNCONFIGURED
            && (active_mid.eq_ignore_ascii_case(trimmed)
                || active_mid.eq_ignore_ascii_case(unprefixed))
        {
            return true;
        }

        let cfg = self.config_snapshot();
        if let Some(slot_raw) = trimmed.strip_prefix(crate::backend::MODEL_SELECTOR_TIER_PREFIX) {
            match slot_raw.trim().parse::<flm_config::ModelTierSlot>() {
                Ok(slot) => {
                    if cfg.model_tiers.active.get(slot).is_some() {
                        return true;
                    }
                }
                Err(err) => {
                    tracing::trace!(
                        selector = %slot_raw,
                        error = %err,
                        "tier selector in /model did not parse as ModelTierSlot"
                    );
                }
            }
        }
        if cfg.model_tiers.find_remote_model(unprefixed).is_some() {
            return true;
        }
        if cfg.backends.remote.iter().any(|remote| {
            remote.id.eq_ignore_ascii_case(unprefixed)
                || remote
                    .resolved_default_model()
                    .is_some_and(|m| m.eq_ignore_ascii_case(unprefixed))
                || remote
                    .models
                    .iter()
                    .any(|m| m.eq_ignore_ascii_case(unprefixed))
        }) {
            return true;
        }
        if flm_config::is_os_system_model_id(unprefixed)
            && self.inner.resolve_os_system_backend(unprefixed).is_some()
        {
            return true;
        }

        let folder_candidates = flm_get::candidate_folder_names(unprefixed);
        let matches_ready_catalogue = |entries: &[crate::catalogue::ModelEntry]| -> bool {
            entries.iter().any(|entry| {
                entry.status.is_ready()
                    && (entry.id.eq_ignore_ascii_case(trimmed)
                        || entry.id.eq_ignore_ascii_case(unprefixed)
                        || folder_candidates
                            .iter()
                            .any(|cand| entry.id.eq_ignore_ascii_case(cand)))
            })
        };
        let mut catalogue_entries = self.inner.catalogue.read().await.list_models();
        if catalogue_entries.is_empty() {
            if let Err(err) = self.scan_catalogue().await {
                tracing::debug!(error = %err, "catalogue scan skipped during /model validation");
            } else {
                catalogue_entries = self.inner.catalogue.read().await.list_models();
            }
        }
        matches_ready_catalogue(&catalogue_entries)
    }

    pub(crate) async fn handle_model_command(
        &self,
        conv_id: &ConversationId,
        name: Option<String>,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let mut tree = self.get_conversation(conv_id).await?;
        let trimmed_opt = name.map(|s| s.trim().to_owned()).filter(|s| {
            !s.is_empty()
                && !["list", "ls", "status"]
                    .iter()
                    .any(|kw| s.eq_ignore_ascii_case(kw))
        });
        let Some(id) = trimmed_opt else {
            return Ok(self.format_active_and_available_models(&tree.preset).await);
        };
        let is_auto = id.eq_ignore_ascii_case(crate::backend::MODEL_SELECTOR_AUTO)
            || id.eq_ignore_ascii_case(crate::backend::MODEL_SELECTOR_TIER_AUTO);
        let canonical_id = if is_auto {
            crate::backend::MODEL_SELECTOR_AUTO.to_owned()
        } else {
            id
        };
        if !is_auto && !self.is_known_ready_or_configured_model(&canonical_id).await {
            let active_backend = self.inner.backend_router.active_backend();
            let active_mid = active_backend.model_id().trim();
            let cfg = self.config_snapshot();
            let is_anonymous_mock_harness = active_backend.caps().execution_path
                == flm_agent::ExecutionPath::Mock
                && active_mid.is_empty()
                && cfg.model_tiers.remote_models.is_empty()
                && cfg.backends.remote.is_empty()
                && self
                    .inner
                    .backend_router
                    .local_backends_snapshot()
                    .is_empty()
                && !canonical_id.contains('/')
                && !canonical_id
                    .to_ascii_lowercase()
                    .starts_with(MODEL_PREFIX_CLOUD);
            if !is_anonymous_mock_harness {
                return Err(ChatError::InvalidArgument {
                    reason: format!(
                        "model '{canonical_id}' is not installed locally (Ready) or configured as a remote model; install or configure it before switching with `/model`"
                    ),
                });
            }
        }
        {
            let mut guard = self.inner.presets.write().await;
            let mut preset = guard
                .get(&tree.preset)
                .cloned()
                .unwrap_or_else(crate::presets::Preset::default_assistant);
            preset.model = Some(canonical_id.clone());
            guard.register(preset);
        }
        if !is_auto {
            let switched = self
                .inner
                .backend_router
                .switch_to_local_model(&canonical_id)?;
            tracing::debug!(
                model_id = %canonical_id,
                switched,
                "switched local model in backend router"
            );

            let compacted = self
                .compact_tree_after_model_switch(conv_id, &mut tree)
                .await;
            tracing::trace!(?compacted, "compacted tree after model switch");
        }

        tree.updated_at = crate::types::current_timestamp_secs();
        self.save_tree(conv_id, tree, Vec::new()).await?;
        Ok(SlashCommandOutcome::ModelSwitched {
            model_id: canonical_id,
        })
    }

    pub(crate) fn handle_help_command() -> Result<SlashCommandOutcome, ChatError> {
        let mut text = String::from("Available commands:\n");
        for desc in Self::supported_slash_command_descriptors() {
            writeln!(text, "  {:<28} - {}", desc.usage, desc.description).map_err(|e| {
                ChatError::Internal {
                    details: e.to_string(),
                }
            })?;
        }
        Ok(SlashCommandOutcome::Help { text })
    }

    pub(crate) async fn handle_bookmark_command(
        &self,
        conv_id: &ConversationId,
        cmd_str: &str,
        parts: &[&str],
    ) -> Result<SlashCommandOutcome, ChatError> {
        let sub_raw = parts.get(1).copied().map_or("list", str::trim);
        match sub_raw.to_ascii_lowercase().as_str() {
            "list" | "ls" => {
                let list = self.inner.bookmarks.list();
                if list.is_empty() {
                    return Ok(SlashCommandOutcome::Message(
                        "No active bookmarks.".to_owned(),
                    ));
                }
                let mut out = format!("Active Bookmarks ({}):\n", list.len());
                for b in list {
                    if let Err(err) = writeln!(
                        out,
                        "  [{}] ({:?}) {} — {}",
                        b.id, b.kind, b.title, b.content
                    ) {
                        tracing::debug!(error = %err, "formatting bookmark entry failed");
                    }
                }
                Ok(SlashCommandOutcome::Message(out))
            }
            "add" => {
                let trimmed_cmd = cmd_str.trim();
                let after_bookmark = if trimmed_cmd
                    .get(..9)
                    .is_some_and(|p| p.eq_ignore_ascii_case("/bookmark"))
                {
                    trimmed_cmd.get(9..).map_or("", str::trim_start)
                } else {
                    ""
                };
                let rest = if after_bookmark
                    .get(..3)
                    .is_some_and(|p| p.eq_ignore_ascii_case("add"))
                {
                    after_bookmark.get(3..).map_or("", str::trim)
                } else {
                    ""
                };
                if rest.is_empty() {
                    return Err(ChatError::Internal {
                        details: "Usage: /bookmark add <title> | <content>".into(),
                    });
                }
                let (title, content) = rest
                    .split_once('|')
                    .map_or((rest, rest), |(t, c)| (t.trim(), c.trim()));
                let conv = self.get_conversation(conv_id).await?;
                let user_cnt = conv
                    .active_messages()
                    .iter()
                    .filter(|m| m.role == Role::User)
                    .count();
                let current_turn = match u32::try_from(user_cnt).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                let kind = flm_agent::BookmarkKind::Finding {
                    category: "user".to_owned(),
                };
                let entry = self.inner.bookmarks.add(kind, title, content, current_turn);
                Ok(SlashCommandOutcome::Message(format!(
                    "Added bookmark [{}]: {}",
                    entry.id, entry.title
                )))
            }
            "rm" | "remove" | "del" | "delete" => {
                let id = parts
                    .get(2)
                    .copied()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ChatError::Internal {
                        details: "Usage: /bookmark rm <id>".into(),
                    })?;
                if self.inner.bookmarks.remove(id) {
                    Ok(SlashCommandOutcome::Message(format!(
                        "Removed bookmark [{id}]."
                    )))
                } else {
                    Err(ChatError::Internal {
                        details: format!("Bookmark [{id}] not found."),
                    })
                }
            }
            "clear" => {
                self.inner.bookmarks.clear();
                Ok(SlashCommandOutcome::Message(
                    "Cleared all bookmarks.".to_owned(),
                ))
            }
            _ => Err(ChatError::Internal {
                details: format!("Unknown /bookmark subcommand: {sub_raw}"),
            }),
        }
    }

    /// Returns the shared [`flm_agent::tools::fs::ledger::FileAccessLedger`] if registered.
    #[must_use]
    pub fn file_access_ledger(
        &self,
    ) -> Option<std::sync::Arc<flm_agent::tools::fs::ledger::FileAccessLedger>> {
        self.inner.tools().file_access_ledger()
    }

    fn handle_file_ledger_blame(
        &self,
        ledger: &flm_agent::tools::fs::ledger::FileAccessLedger,
        target_path: Option<&str>,
    ) -> SlashCommandOutcome {
        let Some(target_path) = target_path else {
            return SlashCommandOutcome::Message("Usage: `/files blame <path>`".to_owned());
        };
        match self.inner.workspace_vcs.try_read() {
            Ok(guard) => {
                if let Some(engine) = guard.as_ref() {
                    match engine.blame_file(target_path) {
                        Ok(lines) if !lines.is_empty() => {
                            let mut out = format!(
                                "### Jujutsu Line Blame (`{target_path}`)\n\n| Line | Commit | Actor | Tool / Script | Code |\n| ---: | :--- | :--- | :--- | :--- |\n"
                            );
                            for b in lines {
                                let short_cid: String = b.commit_id.0.chars().take(8).collect();
                                let (actor_str, script_str) =
                                    format_vcs_attribution(b.attribution.as_ref());
                                let escaped = b.line_content.replace('|', "\\|");
                                if let Err(err) = writeln!(
                                    out,
                                    "| {} | `{short_cid}` | {actor_str} | `{script_str}` | `{escaped}` |",
                                    b.line_number
                                ) {
                                    tracing::debug!(error = %err, "formatting blame row failed");
                                }
                            }
                            return SlashCommandOutcome::Message(out);
                        }
                        Ok(_) => {}
                        Err(err) => {
                            return SlashCommandOutcome::Message(format!(
                                "Failed to compute Jujutsu blame for `{target_path}`: {err}"
                            ));
                        }
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "workspace_vcs lock busy during /files blame");
            }
        }
        SlashCommandOutcome::Message(ledger.format_markdown_report())
    }

    fn handle_file_ledger_history(
        &self,
        ledger: &flm_agent::tools::fs::ledger::FileAccessLedger,
        target_path: Option<&str>,
    ) -> SlashCommandOutcome {
        let Some(target_path) = target_path else {
            return SlashCommandOutcome::Message("Usage: `/files history <path>`".to_owned());
        };
        match self.inner.workspace_vcs.try_read() {
            Ok(guard) => {
                if let Some(engine) = guard.as_ref() {
                    match engine.file_provenance_history(target_path) {
                        Ok(events) if !events.is_empty() => {
                            let mut out = format!(
                                "### Jujutsu File Provenance History (`{target_path}`)\n\n| Kind | Commit | Change | Actor | Tool / Script | Description |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n"
                            );
                            for ev in events {
                                let short_cid: String = ev.commit_id.0.chars().take(8).collect();
                                let short_chg: String = ev.change_id.0.chars().take(12).collect();
                                let (actor_str, script_str) =
                                    format_vcs_attribution(ev.attribution.as_ref());
                                let first_line = ev.description.lines().next().unwrap_or("-");
                                if let Err(err) = writeln!(
                                    out,
                                    "| `{:?}` | `{short_cid}` | `{short_chg}` | {actor_str} | `{script_str}` | {first_line} |",
                                    ev.status
                                ) {
                                    tracing::debug!(error = %err, "formatting provenance history row failed");
                                }
                            }
                            return SlashCommandOutcome::Message(out);
                        }
                        Ok(_) => {}
                        Err(err) => {
                            return SlashCommandOutcome::Message(format!(
                                "Failed to query Jujutsu provenance history for `{target_path}`: {err}"
                            ));
                        }
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "workspace_vcs lock busy during /files history");
            }
        }
        SlashCommandOutcome::Message(ledger.format_markdown_report())
    }

    /// Handles `/files` and `/ledger` slash commands (`L98.D.1`).
    #[must_use]
    pub fn handle_file_ledger_slash_command(&self, cmd_str: &str) -> SlashCommandOutcome {
        let Some(ledger) = self.file_access_ledger() else {
            return SlashCommandOutcome::Message(
                "No workspace filesystem sandbox is active in this session.".to_owned(),
            );
        };
        let parts: Vec<&str> = cmd_str.split_whitespace().collect();
        let sub = parts.get(1).copied().unwrap_or("markdown");
        match sub.to_ascii_lowercase().as_str() {
            "clear" | "reset" => {
                ledger.clear();
                SlashCommandOutcome::Message(
                    "Cleared Workspace File Access & Provenance Ledger.".to_owned(),
                )
            }
            "blame" => self.handle_file_ledger_blame(&ledger, parts.get(2).copied()),
            "history" => self.handle_file_ledger_history(&ledger, parts.get(2).copied()),
            "cli" | "ansi" => SlashCommandOutcome::Message(ledger.format_cli_report()),
            _ => SlashCommandOutcome::Message(ledger.format_markdown_report()),
        }
    }
}

fn format_vcs_attribution(attr: Option<&flm_vcs::VcsAttribution>) -> (String, String) {
    let Some(a) = attr else {
        return ("`external_user`".to_owned(), "-".to_owned());
    };
    let script = a
        .script_or_command
        .as_deref()
        .or(a.tool_name.as_deref())
        .unwrap_or("-")
        .to_owned();
    (
        format!("`{:?}:{}` ({})", a.actor_kind, a.agent_id, a.agent_role),
        script,
    )
}
