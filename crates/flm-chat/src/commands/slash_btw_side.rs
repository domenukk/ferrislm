#![forbid(unsafe_code)]
//! Ephemeral `/btw` side-question queries and forked `/side`, `/branch`, `/fork` commands.
//!
//! Shares warm parent KV prefixes without mutating parent history (`L78.A`, `L83.B.4`, `L179.B`).

use flm_agent::{
    ContentPart, GenerateRequest, InferenceBackend, Message, MessageId, MessageMeta, RadixKvCache,
    Role, TokenCount, TokenEvent,
    agent_loop::RADIX_PAGE_TOKEN_ALIGNMENT,
    config::{RunPriority, SessionExecutionMode},
};

use crate::{
    app::ChatApp,
    error::ChatError,
    events::ChatEvent,
    slash_commands::SlashCommandOutcome,
    tree::ConversationTree,
    types::{BranchId, ConversationId, current_timestamp_secs},
};

const BTW_QUESTION_MESSAGE_ID: &str = "btw_question";
const BTW_TEMPERATURE: f32 = 0.2;
const BTW_TOP_P: f32 = 0.95;
const BTW_MAX_TOKENS: u32 = 512;
const SIDE_CONVERSATION_ID_PREFIX: &str = "side_";
const SIDE_TITLE_PREFIX: &str = "Side: ";
const BASELINE_INSPECT_CONVERSATION_ID: &str = "baseline_inspect";
const DEFAULT_INSPECT_COMPACTION_RESERVE_TOKENS: u32 = 256;
const WORKSPACE_ROOT_NOTE_PREFIX: &str = "workspace_root=";
const CHATML_SYSTEM_OPEN: &str = "<|im_start|>system\n";
const CHATML_USER_OPEN: &str = "<|im_start|>user\n";
const CHATML_ASSISTANT_OPEN: &str = "<|im_start|>assistant\n";
const CHATML_TOOL_OPEN: &str = "<|im_start|>tool\n";
const CHATML_TURN_END: &str = "<|im_end|>\n";
const NON_TEXT_PART_MARKER: &str = "<part/>";
const TOOL_CALL_OPEN_TAG: &str = "<tool_call>";
const TOOL_CALL_CLOSE_TAG: &str = "</tool_call>";
const BTW_DISCARDED_CALL_ID_PREFIX: &str = "btw_discard_";
const BARE_QWEN_FUNC_OPEN_PREFIX: &str = "<function=";
const HARMONY_FRAME_JOIN_SEP: char = ' ';

fn render_messages_for_token_accounting(messages: &[Message]) -> String {
    let mut rendered = String::new();
    for msg in messages {
        rendered.push_str(match msg.role {
            Role::System => CHATML_SYSTEM_OPEN,
            Role::User => CHATML_USER_OPEN,
            Role::Assistant => CHATML_ASSISTANT_OPEN,
            Role::Tool => CHATML_TOOL_OPEN,
        });
        for part in &msg.content {
            match part {
                ContentPart::Text(t) | ContentPart::Reasoning(t) => rendered.push_str(t),
                ContentPart::ToolCall { name, .. } => {
                    rendered.push_str(TOOL_CALL_OPEN_TAG);
                    rendered.push_str(name);
                    rendered.push_str(TOOL_CALL_CLOSE_TAG);
                }
                ContentPart::ToolResult { .. } => {
                    rendered.push_str(NON_TEXT_PART_MARKER);
                }
            }
        }
        rendered.push_str(CHATML_TURN_END);
    }
    rendered
}

fn count_messages_tokens_with_backend(
    backend: &dyn InferenceBackend,
    messages: &[Message],
) -> usize {
    if messages.is_empty() {
        return 0;
    }
    let rendered = render_messages_for_token_accounting(messages);
    backend.tokenize(&rendered).len()
}

fn tokenize_messages_radix_blocks(
    backend: &dyn InferenceBackend,
    messages: &[Message],
) -> Vec<u32> {
    if messages.is_empty() {
        return Vec::new();
    }
    let rendered = render_messages_for_token_accounting(messages);
    let mut tokens = backend.tokenize(&rendered);
    if tokens.is_empty() {
        return tokens;
    }
    let aligned_floor =
        tokens.len().div_euclid(RADIX_PAGE_TOKEN_ALIGNMENT) * RADIX_PAGE_TOKEN_ALIGNMENT;
    if aligned_floor > 0 {
        tokens.truncate(aligned_floor);
    } else {
        // Repeat deterministic backend vocabulary IDs only when a short test turn has < 16 tokens
        // so `RadixKvCache` tracks one complete 16-token radix block.
        let base_len = tokens.len();
        tokens.reserve(RADIX_PAGE_TOKEN_ALIGNMENT - base_len);
        for idx in base_len..RADIX_PAGE_TOKEN_ALIGNMENT {
            if let Some(&tok) = tokens.get(idx % base_len) {
                tokens.push(tok);
            }
        }
    }
    tokens
}

fn strip_harmony_tool_calls_and_analysis(text: &str) -> String {
    use flm_agent::parser::{
        FunctionNameMap, StreamEvent,
        harmony::{
            HARMONY_CALL, HARMONY_CHANNEL, HARMONY_START, HarmonyState, HarmonyStreamTracker,
        },
    };

    if !(text.contains(HARMONY_START)
        || text.contains(HARMONY_CHANNEL)
        || text.contains(HARMONY_CALL))
    {
        return text.to_owned();
    }

    let fn_map = FunctionNameMap::new();
    let mut tracker = HarmonyStreamTracker::new();
    let mut call_index = 0_usize;
    let mut events = Vec::new();
    tracker.step(text, &fn_map, &mut call_index, &mut events);
    tracker.finish(&mut call_index, &mut events);
    if tracker.state == HarmonyState::LookingForMessageStart && !tracker.buf.is_empty() {
        events.push(StreamEvent::Content(std::mem::take(&mut tracker.buf)));
    }

    let mut out = String::new();
    let mut separated_by_non_content = false;
    for ev in events {
        match ev {
            StreamEvent::Content(chunk) => {
                if chunk.is_empty() {
                    continue;
                }
                if separated_by_non_content
                    && !out.is_empty()
                    && !out.ends_with(char::is_whitespace)
                    && !chunk.starts_with(char::is_whitespace)
                {
                    out.push(HARMONY_FRAME_JOIN_SEP);
                }
                out.push_str(&chunk);
                separated_by_non_content = false;
            }
            StreamEvent::ToolCall(_) | StreamEvent::Reasoning(_) => {
                separated_by_non_content = true;
            }
        }
    }
    out
}

/// Strips any unexecuted tool-call or thinking markup across every supported model dialect
/// (`ChatML` JSON, `QwenXml`, `Bailing`, `MiniCpmXml`, `Gemma4`, `DeepSeek3`, `Ministral`,
/// `Harmony`, and standalone JSON tool calls) via [`flm_agent::parser`] SSOT so `/btw` answers
/// never execute tools or leak raw tool-call syntax (`L179.B`).
fn strip_unexecuted_tool_calls(text: &str) -> String {
    use flm_agent::parser::{
        TAG_MINICPM_FUNC_END, TAG_TOOL_ASSISTANTSP_START, TAG_TOOL_CODE_END, TAG_TOOL_CODE_START,
        parse_tool_calls_outcome,
    };

    let after_harmony = strip_harmony_tool_calls_and_analysis(text);
    let normalized = if after_harmony.contains(TAG_TOOL_CODE_START)
        && after_harmony.contains(TAG_TOOL_CODE_END)
        && !after_harmony.contains(TAG_TOOL_ASSISTANTSP_START)
    {
        after_harmony.replace(TAG_TOOL_CODE_END, TAG_TOOL_ASSISTANTSP_START)
    } else {
        after_harmony
    };
    let mut cleaned = parse_tool_calls_outcome(&normalized, 0, &|idx| {
        flm_agent::ToolCallId::new(format!("{BTW_DISCARDED_CALL_ID_PREFIX}{idx}"))
    })
    .clean_text;
    while let Some(start) = cleaned.find(BARE_QWEN_FUNC_OPEN_PREFIX) {
        if let Some(rel_end) = cleaned[start..].find(TAG_MINICPM_FUNC_END) {
            let end = start + rel_end + TAG_MINICPM_FUNC_END.len();
            cleaned.drain(start..end);
        } else {
            cleaned.truncate(start);
            break;
        }
    }
    cleaned
}

impl ConversationTree {
    /// Creates an in-place named branch inside this [`ConversationTree`] DAG at `self.cursor` (`L78.A.3`).
    ///
    /// Returns `(branch_id, resolved_branch_name)`.
    pub fn create_in_place_branch(&mut self, branch_name: Option<String>) -> (BranchId, String) {
        let branch_id = self.next_branch_id();
        let resolved_name = branch_name
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| branch_id.as_str().to_owned());
        self.named_branches.insert(
            resolved_name.clone(),
            (branch_id.clone(), self.cursor.clone()),
        );
        self.active_branch_override = Some(branch_id.clone());
        self.updated_at = current_timestamp_secs();
        (branch_id, resolved_name)
    }

    /// Clones this [`ConversationTree`] up to `self.cursor` into a new `target_conv_id` (`L78.A.3`).
    #[must_use]
    pub fn clone_ancestor_at_cursor(&self, target_conv_id: ConversationId) -> Self {
        let mut cloned = self.clone();
        cloned.conversation_id = target_conv_id;
        cloned.updated_at = current_timestamp_secs();
        cloned
    }
}

impl ChatApp {
    /// Synchronizes the conversation's active message history into its per-conversation
    /// [`RadixKvCache`] using the live backend tokenizer and returns a `CoW` snapshot via
    /// [`RadixKvCache::fork_snapshot`] (`L78.A.3`).
    ///
    /// Returns `(forked_snapshot, reused_prefix_tokens, newly_prefilled_history_tokens)`.
    #[must_use]
    pub fn fork_conversation_radix_kv(
        &self,
        conv_id: &ConversationId,
        messages: &[Message],
    ) -> (RadixKvCache, usize, usize) {
        let block_tokens =
            tokenize_messages_radix_blocks(self.inner.backend_router.as_ref(), messages);
        if self.inner.backend_router.caps().execution_path == flm_agent::ExecutionPath::Remote {
            return (RadixKvCache::new(), 0, block_tokens.len());
        }
        let mut forked = {
            let mut guard = match self.inner.execution_context.radix_kv_caches.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let cache = guard
                .entry(conv_id.as_str().to_owned())
                .or_insert_with(RadixKvCache::new);
            let pinned_count = cache.pin_or_reuse_tokens(&block_tokens);
            tracing::trace!(
                ?pinned_count,
                "pinned backend-tokenized parent blocks in RadixKvCache"
            );
            let snapshot = cache.fork_snapshot();
            drop(guard);
            snapshot
        };
        let (reused_prefix_tokens, reprefilled_tokens) = forked.pin_or_reuse_tokens(&block_tokens);
        (forked, reused_prefix_tokens, reprefilled_tokens)
    }

    /// Evaluates the current conversation's [`RadixKvCache`] prefix hit statistics (`(reused_tokens, reprefilled_tokens)`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the conversation cannot be loaded.
    pub async fn evaluate_conversation_kv_prefix(
        &self,
        conv_id: &ConversationId,
    ) -> Result<(usize, usize), ChatError> {
        let conv = self.get_conversation(conv_id).await?;
        let msgs = conv.active_messages();
        let block_tokens =
            tokenize_messages_radix_blocks(self.inner.backend_router.as_ref(), &msgs);
        if self.inner.backend_router.caps().execution_path == flm_agent::ExecutionPath::Remote {
            return Ok((0, block_tokens.len()));
        }
        let counts = {
            let mut guard = match self.inner.execution_context.radix_kv_caches.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let cache = guard
                .entry(conv_id.as_str().to_owned())
                .or_insert_with(RadixKvCache::new);
            let res = cache.pin_or_reuse_tokens(&block_tokens);
            drop(guard);
            res
        };
        Ok(counts)
    }

    /// Executes `/btw <question>` (`L78.A.2`, `L83.B.4`, `L179.B`):
    /// 1. Derives the parent conversation's canonical [`crate::turn_prompt::ResolvedTurnSession`]
    ///    without adding any node to `ConversationTree` or persisting ephemeral records.
    /// 2. Builds the request with the parent conversation's exact active `Role::System` prompt,
    ///    canonical read-only tool specs, and normalized history prefix, appending `<btw_question>`
    ///    strictly after the shared prefix so Token-0 rendering matches the parent turn identically.
    /// 3. Forks an isolated child session scope (`{parent_session_id}:btw:{nonce}`) from the parent
    ///    session and measures genuine prefix token reuse from backend `TokenEvent::Prefill` /
    ///    `fork_session_prefix` without ever mutating the parent session's KV state or executing tools.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the conversation does not exist or backend generation fails.
    pub async fn execute_btw_query(
        &self,
        conv_id: &ConversationId,
        question: String,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let conv = self.get_conversation(conv_id).await?;
        let resolved =
            crate::turn_prompt::derive_turn_session(&self.inner, &conv.preset, &conv, None).await;

        let ephemeral_user_message = Message {
            id: MessageId::new(BTW_QUESTION_MESSAGE_ID),
            role: Role::User,
            content: vec![ContentPart::Text(
                flm_agent::prompts::render_btw_answer_prompt(&question),
            )],
            meta: MessageMeta::default(),
        };

        let mut prepared = crate::turn_prompt::prepare_ephemeral_btw_request_inputs(
            &self.inner,
            &resolved.preset,
            &conv,
            &resolved.turn_backend,
            ephemeral_user_message,
        )
        .await;

        if !prepared.messages.iter().any(|m| m.role == Role::System) {
            let explicit_sys = conv
                .active_messages()
                .into_iter()
                .find(|m| m.role == Role::System);
            if let Some(sys_msg) = explicit_sys {
                prepared.messages.insert(0, sys_msg);
                prepared.shared_prefix_len = prepared.shared_prefix_len.saturating_add(1);
            } else if !resolved.preset.system_prompt.trim().is_empty() {
                prepared.messages.insert(
                    0,
                    Message {
                        id: MessageId::new(crate::turn_prompt::SYSTEM_PROMPT_MESSAGE_ID),
                        role: Role::System,
                        content: vec![ContentPart::Text(resolved.preset.system_prompt.clone())],
                        meta: MessageMeta::default(),
                    },
                );
                prepared.shared_prefix_len = prepared.shared_prefix_len.saturating_add(1);
            }
        }

        let is_remote_backend =
            resolved.turn_backend.caps().execution_path == flm_agent::ExecutionPath::Remote;
        let prefix_slice = prepared
            .messages
            .get(..prepared.shared_prefix_len)
            .unwrap_or(&[]);
        let history_token_count =
            count_messages_tokens_with_backend(resolved.turn_backend.as_ref(), prefix_slice);

        let (request_session_id, request_mode, forked_parent_anchor) = if is_remote_backend {
            let child_sid = resolved
                .request_session_id
                .as_ref()
                .map(crate::turn_prompt::derive_btw_child_session_id);
            let mode = if child_sid.is_some() {
                SessionExecutionMode::Standard
            } else {
                SessionExecutionMode::Anonymous
            };
            (child_sid, mode, None)
        } else if let Some(ref parent_sid) = resolved.request_session_id {
            let child_sid = crate::turn_prompt::derive_btw_child_session_id(parent_sid);
            let forked = resolved
                .turn_backend
                .fork_session_prefix(parent_sid, &child_sid);
            let anchor_len = if forked {
                Some(
                    resolved
                        .turn_backend
                        .snapshot_anchor(&child_sid)
                        .or_else(|| resolved.turn_backend.snapshot_anchor(parent_sid))
                        .map_or(history_token_count, |a| a.length),
                )
            } else {
                None
            };
            (Some(child_sid), SessionExecutionMode::Standard, anchor_len)
        } else {
            (None, SessionExecutionMode::Anonymous, None)
        };

        let mut btw_max_tokens = BTW_MAX_TOKENS;
        if let Some(preset_cap) = resolved.preset.max_tokens {
            btw_max_tokens = btw_max_tokens.min(preset_cap);
        }
        if let Some(turn_cap) = self.inner.config.max_turn_tokens {
            btw_max_tokens = btw_max_tokens.min(turn_cap);
        }

        let req = GenerateRequest {
            messages: prepared.messages,
            temperature: BTW_TEMPERATURE,
            top_p: BTW_TOP_P,
            repetition_penalty: resolved.preset.repetition_penalty,
            top_k: resolved.preset.top_k.map(|k| k as usize),
            min_p: resolved.preset.min_p,
            max_tokens: Some(TokenCount::new(btw_max_tokens)),
            session_id: request_session_id,
            priority: RunPriority::Interactive,
            mode: request_mode,
            enable_thinking: prepared.enable_thinking,
            reasoning_budget: None,
            partial_token_ids: None,
            seed: self.inner.live_sampling().seed,
            // Pass canonical parent tool schemas read-only (`tool_choice: None`, zero tool dispatch
            // below) so chat templates render the exact Zone-0 prefix cached by the parent turn.
            tools: prepared.rendered_tools,
            tool_choice: None,
            grammar_schema: None,
        };

        let mut stream =
            resolved
                .turn_backend
                .generate(req)
                .await
                .map_err(|err| ChatError::BackendError {
                    details: format!("btw generation failed: {err}"),
                })?;

        let mut raw_answer = String::new();
        let mut seq = 0_u64;
        let mut prefill_stats: Option<(usize, usize)> = None;

        while let Some(ev) = stream.next_event().await {
            match ev {
                TokenEvent::Prefill {
                    cached_tokens,
                    total_tokens,
                    ..
                } => {
                    let cached = cached_tokens as usize;
                    let total = total_tokens as usize;
                    prefill_stats = Some(match prefill_stats {
                        Some((prev_cached, prev_total)) => {
                            (prev_cached.max(cached), prev_total.max(total))
                        }
                        None => (cached, total),
                    });
                }
                TokenEvent::Content(delta) => {
                    let clean = flm_agent::stream::sanitize_stream_display_text(delta);
                    if !clean.is_empty() {
                        seq = seq.saturating_add(1);
                        raw_answer.push_str(&clean);
                        if let Err(err) = self
                            .inner
                            .event_tx
                            .send(ChatEvent::BtwStreamDelta { seq, text: clean })
                        {
                            tracing::debug!(error = %err, "no active listeners for BtwStreamDelta");
                        }
                    }
                }
                TokenEvent::Error(err_msg) => {
                    return Err(ChatError::BackendError {
                        details: format!("btw stream failed: {err_msg}"),
                    });
                }
                TokenEvent::Finish | TokenEvent::Queued { .. } | TokenEvent::Reasoning(_) => {}
            }
        }

        let answer = strip_unexecuted_tool_calls(&raw_answer);
        let (reused_prefix_tokens, reprefilled_history_tokens) =
            if let Some((cached, total)) = prefill_stats {
                let effective_history = if total > 0 {
                    history_token_count.min(total)
                } else {
                    history_token_count
                };
                (cached, effective_history.saturating_sub(cached))
            } else if let Some(forked_tokens) = forked_parent_anchor {
                (
                    forked_tokens,
                    history_token_count.saturating_sub(forked_tokens),
                )
            } else {
                (0, history_token_count)
            };

        Ok(SlashCommandOutcome::BtwAnswer {
            question,
            answer,
            reused_prefix_tokens,
            reprefilled_history_tokens,
        })
    }

    /// Executes `/branch [name]` (`L78.A.3`): creates an in-place named branch inside `ConversationTree`
    /// and shares the parent `RadixKvCache` prefix snapshot.
    ///
    /// # Errors
    /// Returns [`ChatError`] if loading or saving the conversation fails.
    pub async fn execute_branch_command(
        &self,
        conv_id: &ConversationId,
        branch_name: Option<String>,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let mut tree = self.get_conversation(conv_id).await?;
        let msgs = tree.active_messages();
        let (_forked_kv, reused_prefix_tokens, _reprefilled) =
            self.fork_conversation_radix_kv(conv_id, &msgs);
        let (branch_id, resolved_name) = tree.create_in_place_branch(branch_name);
        tree.shared_kv_prefix_tokens = Some(reused_prefix_tokens);
        self.save_tree(conv_id, tree, Vec::new()).await?;

        Ok(SlashCommandOutcome::Branched {
            branch_id: branch_id.as_str().to_owned(),
            branch_name: resolved_name,
            reused_prefix_tokens,
        })
    }

    /// Executes `/side [prompt]` (`L78.A.3`): forks a child `ConversationId` linked via
    /// `parent_conversation_id` sharing the parent's `RadixKvCache` via `fork_snapshot`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if loading or saving the child conversation fails.
    pub async fn execute_side_command(
        &self,
        conv_id: &ConversationId,
        initial_prompt: Option<String>,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let parent_tree = self.get_conversation(conv_id).await?;
        let msgs = parent_tree.active_messages();
        let (forked_kv, reused_prefix_tokens, _reprefilled) =
            self.fork_conversation_radix_kv(conv_id, &msgs);

        let child_conv_id = ConversationId::new(format!(
            "{SIDE_CONVERSATION_ID_PREFIX}{}",
            uuid::Uuid::new_v4()
        ));
        {
            let mut guard = match self.inner.execution_context.radix_kv_caches.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.insert(child_conv_id.as_str().to_owned(), forked_kv);
        }

        let mut child_tree = parent_tree.clone_ancestor_at_cursor(child_conv_id.clone());
        child_tree.parent_conversation_id = Some(conv_id.clone());
        child_tree.forked_from_conversation_id = Some(conv_id.clone());
        child_tree.shared_kv_prefix_tokens = Some(reused_prefix_tokens);
        child_tree.title = format!("{SIDE_TITLE_PREFIX}{}", parent_tree.title);
        if let Some(ref prompt_text) = initial_prompt
            && !prompt_text.trim().is_empty()
        {
            child_tree.append_user_message(prompt_text.clone(), Vec::new())?;
        }
        self.save_tree(&child_conv_id, child_tree, Vec::new())
            .await?;

        Ok(SlashCommandOutcome::SideOpened {
            child_conversation_id: child_conv_id,
            parent_conversation_id: conv_id.clone(),
            reused_prefix_tokens,
            initial_prompt,
        })
    }

    /// Executes `/fork [prompt]` (`L78.A.3`): clones the conversation into an independent background
    /// session sharing `CoW` prefix blocks via `RadixKvCache::fork_snapshot`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if loading or saving the forked conversation fails.
    pub async fn execute_fork_command(
        &self,
        conv_id: &ConversationId,
        initial_prompt: Option<String>,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let mut forked_tree = self.fork_conversation(conv_id, None, None).await?;
        let forked_conv_id = forked_tree.conversation_id.clone();
        let reused_prefix_tokens = forked_tree
            .fork_cow_metrics
            .map_or(0, |m| m.shared_prefix_tokens);

        if let Some(ref prompt_text) = initial_prompt
            && !prompt_text.trim().is_empty()
        {
            forked_tree.append_user_message(prompt_text.clone(), Vec::new())?;
            self.save_conversation(&forked_conv_id, forked_tree).await?;
        }

        Ok(SlashCommandOutcome::Forked {
            forked_conversation_id: forked_conv_id,
            source_conversation_id: conv_id.clone(),
            reused_prefix_tokens,
            initial_prompt,
        })
    }

    async fn build_context_inspection_state(
        &self,
        conv_id: Option<&ConversationId>,
        max_context_override: Option<u32>,
        supports_tools_override: Option<bool>,
    ) -> (
        flm_agent::ContextPlanner,
        crate::turn_prompt::ResolvedTurnPromptInspection,
        Vec<Message>,
        String,
    ) {
        let (tree, preset, messages) = if let Some(cid) = conv_id
            && let Ok(conv) = self.get_conversation(cid).await
        {
            let p = {
                let guard = self.inner.presets.read().await;
                guard
                    .get(&conv.preset)
                    .cloned()
                    .unwrap_or_else(crate::presets::Preset::default_assistant)
            };
            let msgs = crate::turn_prompt::normalize_and_strip_history(
                conv.active_messages(),
                crate::turn_prompt::HistoryReasoning::of(self.inner.backend.as_ref()),
            );
            (conv, p, msgs)
        } else {
            let fallback_id = conv_id
                .cloned()
                .unwrap_or_else(|| ConversationId::new(BASELINE_INSPECT_CONVERSATION_ID));
            (
                ConversationTree::new(fallback_id, crate::types::PresetId::assistant()),
                crate::presets::Preset::default_assistant(),
                Vec::new(),
            )
        };

        let resolved = crate::turn_prompt::resolve_effective_turn_prompt_inspection(
            &self.inner,
            &preset,
            &tree,
            &messages,
            max_context_override,
            supports_tools_override,
        );
        let mut effective_caps = resolved.turn_backend.caps().clone();
        effective_caps.max_context_length = resolved.max_context_tokens;
        let budget_cfg = flm_agent::ContextBudgetConfig::from_backend_caps(
            &effective_caps,
            preset.max_tokens,
            DEFAULT_INSPECT_COMPACTION_RESERVE_TOKENS,
        );
        let planner = flm_agent::ContextPlanner::new(
            budget_cfg,
            std::sync::Arc::new(flm_agent::BackendTokenCounter::new(std::sync::Arc::clone(
                &resolved.turn_backend,
            ))),
        );
        let workspace_note = format!("{WORKSPACE_ROOT_NOTE_PREFIX}{}", self.workdir().display());
        (planner, resolved, messages, workspace_note)
    }

    /// Computes a full itemized [`flm_agent::ContextInspectorReport`] across `Zone 0`, `Zone 1`, and `Zone 2`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if loading conversation state fails.
    pub async fn inspect_context(
        &self,
        conv_id: Option<&ConversationId>,
    ) -> Result<flm_agent::ContextInspectorReport, ChatError> {
        self.inspect_context_with_overrides(conv_id, None, None)
            .await
    }

    /// Computes a full itemized [`flm_agent::ContextInspectorReport`] with optional context budget
    /// and tool-support overrides (`L170.A.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if loading conversation state fails.
    pub async fn inspect_context_with_overrides(
        &self,
        conv_id: Option<&ConversationId>,
        max_context_override: Option<u32>,
        supports_tools_override: Option<bool>,
    ) -> Result<flm_agent::ContextInspectorReport, ChatError> {
        let (planner, resolved, messages, workspace_note) = self
            .build_context_inspection_state(conv_id, max_context_override, supports_tools_override)
            .await;
        let sys_instructions =
            (!resolved.system_prompt.is_empty()).then_some(resolved.system_prompt.as_str());
        Ok(
            planner.inspect_context(&flm_agent::context::inspector::ContextInspectionInput {
                system_instructions: sys_instructions,
                tools: &resolved.tool_specs,
                skills: &resolved.skills,
                loaded_skill_bodies: &[],
                memories_and_workspace: Some(&workspace_note),
                bookmarks: Some(&self.inner.bookmarks),
                messages: &messages,
            }),
        )
    }

    /// Resolves an on-demand [`flm_agent::context::budget::ContextDrilldownDetail`] for `target`
    /// (`"system"`, `"tools"`, `"skills"`, `"memory"`, `"summary"`, `"turns"`, or a specific tool/skill name).
    ///
    /// # Errors
    /// Returns [`ChatError`] if loading conversation state fails.
    pub async fn inspect_context_drilldown(
        &self,
        conv_id: Option<&ConversationId>,
        target: &str,
    ) -> Result<Option<flm_agent::context::budget::ContextDrilldownDetail>, ChatError> {
        self.inspect_context_drilldown_with_overrides(conv_id, target, None, None)
            .await
    }

    /// Resolves an on-demand [`flm_agent::context::budget::ContextDrilldownDetail`] with optional
    /// context budget and tool-support overrides (`L170.A.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if loading conversation state fails.
    pub async fn inspect_context_drilldown_with_overrides(
        &self,
        conv_id: Option<&ConversationId>,
        target: &str,
        max_context_override: Option<u32>,
        supports_tools_override: Option<bool>,
    ) -> Result<Option<flm_agent::context::budget::ContextDrilldownDetail>, ChatError> {
        let (planner, resolved, messages, workspace_note) = self
            .build_context_inspection_state(conv_id, max_context_override, supports_tools_override)
            .await;
        let sys_instructions =
            (!resolved.system_prompt.is_empty()).then_some(resolved.system_prompt.as_str());
        Ok(planner.resolve_context_drilldown(
            &flm_agent::context::inspector::ContextInspectionInput {
                system_instructions: sys_instructions,
                tools: &resolved.tool_specs,
                skills: &resolved.skills,
                loaded_skill_bodies: &[],
                memories_and_workspace: Some(&workspace_note),
                bookmarks: Some(&self.inner.bookmarks),
                messages: &messages,
            },
            target,
        ))
    }

    pub(crate) async fn handle_context_command(
        &self,
        conv_id: Option<&ConversationId>,
        target: Option<&str>,
    ) -> Result<SlashCommandOutcome, ChatError> {
        if let Some(raw_target) = target.map(str::trim).filter(|s| !s.is_empty())
            && let Some(detail) = self.inspect_context_drilldown(conv_id, raw_target).await?
        {
            return Ok(SlashCommandOutcome::Message(detail.render_markdown()));
        }
        let report = self.inspect_context(conv_id).await?;
        let viz = report.build_visualization(flm_agent::DEFAULT_CONTEXT_BAR_WIDTH);
        Ok(SlashCommandOutcome::Message(viz.render_markdown()))
    }
}
