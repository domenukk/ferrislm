//! On-device conversation trajectory post-training curator (`SFT`, `ORPO`, and `DPO`).
//!
//! Operates over `trajectories.redb` and `MultiBranchDecodeGroup` ensemble split turns (`L119.B.3`,
//! `docs/design/training_and_quant.md` §9.2, §9.3, §9.5 Tier T3).

use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};

use flm_ops::kernels::{
    elementwise::{add_cpu, swiglu_cpu},
    norm::rmsnorm_cpu,
};
use serde::{Deserialize, Serialize};

use super::{
    JsonlChatTurn, JsonlSftExample, LoraAdapterGradients, SFT_IGNORE_INDEX, TinyCpuTrainer,
    TinyLayerWeights,
    trainer::{
        apply_rope_interleaved_token, rmsnorm_backward_token, rope_interleaved_backward_token,
        swiglu_backward_token,
    },
};

/// Default filename for the on-device conversation trajectory database (`docs/design/training_and_quant.md` §9.2).
pub const DEFAULT_TRAJECTORY_REDB_FILENAME: &str = "trajectories.redb";

/// Default `ORPO` odds-ratio preference weight $\lambda_{\text{orpo}}$.
pub const DEFAULT_ORPO_LAMBDA: f32 = 0.85;

/// Default `DPO` inverse-temperature scaling parameter $\beta_{\text{dpo}}$.
pub const DEFAULT_DPO_BETA: f32 = 0.25;

/// Default post-training optimization steps (`8`) for trajectory `SFT`/`ORPO`/`DPO` verification.
pub const DEFAULT_POST_TRAIN_STEPS: usize = 8;

/// Default learning rate for trajectory `SFT`/`ORPO`/`DPO` adapter updates.
pub const DEFAULT_POST_TRAIN_LR: f32 = 0.08;

/// Minimum number of branches required in a `MultiBranchDecodeGroup` split turn to form a preference pair.
pub const MIN_ENSEMBLE_BRANCH_CANDIDATES: usize = 2;

/// Numerical clamp floor for probabilities when evaluating $\log p$ and $\log \text{odds}(p)$.
const PROB_CLAMP_MIN: f32 = 1.0e-6;

/// Numerical clamp ceiling for probabilities when evaluating $\log(1 - p)$ in $\log \text{odds}(p)$.
const PROB_CLAMP_MAX: f32 = 1.0 - 1.0e-5;

/// Error returned when `--mode` is not one of `sft`, `orpo`, or `dpo`.
pub const ERR_INVALID_POST_TRAIN_MODE: &str =
    "invalid post-training --mode (expected 'sft', 'orpo', or 'dpo')";

/// Error returned when `--min-rating` is not recognized.
pub const ERR_INVALID_RATING_FILTER: &str = "invalid --min-rating filter (expected 'starred_or_accepted', 'passing_tool_runs', or 'all_high_signal')";

/// Error returned when no qualifying trajectories or preference pairs are found.
pub const ERR_EMPTY_CURATED_DATASET: &str =
    "TrajectoryDatasetCurator produced zero qualifying post-training examples";

/// Error returned when token, target, and `label_mask` slices have mismatched lengths.
pub const ERR_MASK_LENGTH_MISMATCH: &str =
    "input_ids, target_ids, and label_mask must be non-empty and have identical lengths";

/// Post-training objective mode for `flm finetune --from-conversations --mode <sft|orpo|dpo>` (`L119.B.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PostTrainMode {
    /// Supervised Fine-Tuning (`SFT`) with `label_mask = 1` strictly on assistant completions and passing tool calls.
    Sft,
    /// Reference-free Odds-Ratio Preference Optimization (`ORPO`) on `(prompt, y_win, y_lose)` pairs.
    Orpo,
    /// Direct Preference Optimization (`DPO`) anchored by the frozen 4-bit base model $\pi_{\text{ref}}$.
    Dpo,
}

impl PostTrainMode {
    /// Parse a CLI `--mode` flag value (`"sft"`, `"orpo"`, or `"dpo"`).
    ///
    /// # Errors
    /// Returns [`ERR_INVALID_POST_TRAIN_MODE`] if `spec` is unknown.
    pub fn parse_cli_str(spec: &str) -> Result<Self, String> {
        match spec.trim().to_ascii_lowercase().as_str() {
            "sft" => Ok(Self::Sft),
            "orpo" => Ok(Self::Orpo),
            "dpo" => Ok(Self::Dpo),
            other => Err(format!("{ERR_INVALID_POST_TRAIN_MODE}: got {other:?}")),
        }
    }

    /// Canonical CLI identifier for this mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sft => "sft",
            Self::Orpo => "orpo",
            Self::Dpo => "dpo",
        }
    }
}

/// Minimum quality filter for `flm finetune --from-conversations --min-rating ...` (`docs/design/training_and_quant.md` §9.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrajectoryRatingFilter {
    /// Require turns where the user starred the turn, accepted a diff, or tool execution passed (`exit_code == 0`).
    StarredOrAccepted,
    /// Require strictly passing tool execution (`exit_code == Some(0)` and `verification_passed`).
    PassingToolRunsOnly,
    /// Admit any high-signal turn whose tool call did not fail (`exit_code != Some(non_zero)`).
    AllHighSignal,
}

impl TrajectoryRatingFilter {
    /// Parse a CLI `--min-rating` flag value.
    ///
    /// # Errors
    /// Returns [`ERR_INVALID_RATING_FILTER`] if `spec` is unknown.
    pub fn parse_cli_str(spec: &str) -> Result<Self, String> {
        match spec.trim().to_ascii_lowercase().as_str() {
            "starred_or_accepted" | "starred-or-accepted" | "starred" | "accepted" => {
                Ok(Self::StarredOrAccepted)
            }
            "passing_tool_runs" | "passing-tool-runs" | "passing" => Ok(Self::PassingToolRunsOnly),
            "all_high_signal" | "all-high-signal" | "all" => Ok(Self::AllHighSignal),
            other => Err(format!("{ERR_INVALID_RATING_FILTER}: got {other:?}")),
        }
    }

    /// Canonical CLI string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StarredOrAccepted => "starred_or_accepted",
            Self::PassingToolRunsOnly => "passing_tool_runs",
            Self::AllHighSignal => "all_high_signal",
        }
    }

    /// Evaluate whether an assistant or tool-call turn satisfies this rating filter.
    #[must_use]
    pub const fn admits_turn(self, turn: &TrajectoryTurnRecord) -> bool {
        if let Some(code) = turn.tool_exit_code
            && code != 0
        {
            return false;
        }
        match self {
            Self::StarredOrAccepted => {
                turn.user_starred
                    || turn.diff_accepted
                    || (turn.verification_passed && matches!(turn.tool_exit_code, Some(0)))
            }
            Self::PassingToolRunsOnly => {
                turn.verification_passed && matches!(turn.tool_exit_code, Some(0))
            }
            Self::AllHighSignal => {
                turn.user_starred
                    || turn.diff_accepted
                    || turn.verification_passed
                    || matches!(turn.tool_exit_code, Some(0))
            }
        }
    }
}

/// Role of a turn inside a recorded conversation trajectory (`docs/design/training_and_quant.md` §9.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrajectoryTurnRole {
    /// System instructions (`label_mask = 0`).
    System,
    /// User prompt message (`label_mask = 0`).
    User,
    /// Assistant natural-language completion (`label_mask = 1` when high-signal).
    Assistant,
    /// Assistant-generated structured tool call invocation (`label_mask = 1` when run passed).
    ToolCall,
    /// Raw stdout/stderr returned by tool execution (`label_mask = 0` — never supervised).
    ToolStdout,
}

impl TrajectoryTurnRole {
    /// Returns `true` strictly for assistant completions and assistant tool-call invocations (`label_mask = 1`),
    /// and `false` (`label_mask = 0`) for `System`, `User`, and `ToolStdout`.
    #[must_use]
    pub const fn is_supervised_assistant_or_tool_call(self) -> bool {
        matches!(self, Self::Assistant | Self::ToolCall)
    }
}

/// Single turn record persisted in `trajectories.redb`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrajectoryTurnRecord {
    /// Unique turn identifier.
    pub turn_id: String,
    /// Turn role (`System`, `User`, `Assistant`, `ToolCall`, or `ToolStdout`).
    pub role: TrajectoryTurnRole,
    /// Text content of the turn.
    pub content: String,
    /// Tokenized representation (`[turn_len]`).
    pub token_ids: Vec<u32>,
    /// Optional exit code if a tool was executed (`Some(0)` indicates passing run).
    pub tool_exit_code: Option<i32>,
    /// Whether verification gates passed on this turn.
    pub verification_passed: bool,
    /// Whether the user accepted the proposed code diff in this turn.
    pub diff_accepted: bool,
    /// Whether the user explicitly starred/upvoted this turn.
    pub user_starred: bool,
}

/// Candidate branch completion inside a `MultiBranchDecodeGroup` ensemble split turn or user regeneration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnsembleSplitBranchRecord {
    /// Branch slot index ($0 \dots M-1$).
    pub branch_index: usize,
    /// Role or candidate label (e.g. `"Planner"`, `"Implementer"`, `"Verifier"`, `"Regenerated"`).
    pub role_label: String,
    /// Decoded assistant completion text.
    pub completion_text: String,
    /// Decoded assistant completion token IDs.
    pub completion_tokens: Vec<u32>,
    /// Whether the user or arbiter selected this branch as the winning response (`y_win`).
    pub selected_as_winner: bool,
    /// Optional tool execution exit code for this branch (`Some(0)` for passing tool call).
    pub tool_exit_code: Option<i32>,
}

/// Recorded `MultiBranchDecodeGroup` ($M \in \{2, 3\}$) ensemble split turn or user regeneration event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnsembleSplitTurnGroup {
    /// Unique split-turn group identifier.
    pub group_id: String,
    /// Shared user/system prompt text preceding the split branches.
    pub prompt_text: String,
    /// Shared prompt token IDs (`label_mask = 0`).
    pub prompt_tokens: Vec<u32>,
    /// Candidate branch completions (`>= 2` branches with one winner and one or more rejected branches).
    pub branches: Vec<EnsembleSplitBranchRecord>,
    /// `true` if produced by user regeneration/edit; `false` if produced by `MultiBranchDecodeGroup` ensemble decode.
    pub is_user_regeneration: bool,
}

/// Complete conversation trajectory record containing multi-turn interactions and ensemble split-turn groups.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationTrajectory {
    /// Conversation identifier.
    pub conversation_id: String,
    /// Ordered turns in the conversation.
    pub turns: Vec<TrajectoryTurnRecord>,
    /// Recorded `MultiBranchDecodeGroup` split turns and user regenerations for `ORPO`/`DPO`.
    pub ensemble_groups: Vec<EnsembleSplitTurnGroup>,
}

/// Loss-masked SFT sequence extracted by [`TrajectoryDatasetCurator`] (`docs/design/training_and_quant.md` §9.2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CuratedSftTrajectoryExample {
    /// Source conversation ID.
    pub conversation_id: String,
    /// Input token sequence (`[seq_len]`).
    pub input_ids: Vec<u32>,
    /// Next-token target token IDs (`[seq_len]`).
    pub target_ids: Vec<u32>,
    /// Next-token labels (`[seq_len]`) with [`SFT_IGNORE_INDEX`] (`-100`) where `label_mask == 0`.
    pub labels: Vec<i32>,
    /// Explicit loss mask (`[seq_len]`): `1` strictly on assistant completions and passing tool calls, `0` on system/user prompts and tool stdout.
    pub label_mask: Vec<u8>,
    /// Per-position target turn role (`[seq_len]`) for auditing mask hygiene.
    pub target_roles: Vec<TrajectoryTurnRole>,
    /// Count of supervised tokens (`label_mask[t] == 1`).
    pub supervised_token_count: usize,
    /// Count of masked prompt/system/stdout tokens (`label_mask[t] == 0`).
    pub masked_prompt_and_stdout_token_count: usize,
}

/// Preference pair `(prompt, y_win, y_lose)` extracted from a `MultiBranchDecodeGroup` split turn or user regeneration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreferencePairExample {
    /// Source ensemble group or regeneration turn ID.
    pub group_id: String,
    /// Shared prompt token IDs (`[prompt_len]`, `label_mask = 0`).
    pub prompt_tokens: Vec<u32>,
    /// Winning branch completion token IDs (`[win_len]`, `label_mask = 1`).
    pub y_win_tokens: Vec<u32>,
    /// Rejected branch completion token IDs (`[lose_len]`, `label_mask = 1`).
    pub y_lose_tokens: Vec<u32>,
    /// Explicit prompt mask (`all 0`, length `prompt_tokens.len()`).
    pub prompt_label_mask: Vec<u8>,
    /// Explicit winning completion mask (`all 1`, length `y_win_tokens.len()`).
    pub win_label_mask: Vec<u8>,
    /// Explicit losing completion mask (`all 1`, length `y_lose_tokens.len()`).
    pub lose_label_mask: Vec<u8>,
    /// `true` if harvested from a `MultiBranchDecodeGroup` ensemble split turn, `false` if from user regeneration.
    pub from_ensemble_split_group: bool,
}

impl PreferencePairExample {
    /// Construct the concatenated `(input_ids, target_ids, label_mask)` tuple for the winning branch `[prompt, y_win]`.
    #[must_use]
    pub fn build_winning_sequence(&self) -> (Vec<u32>, Vec<u32>, Vec<u8>) {
        build_prompt_completion_sequence(&self.prompt_tokens, &self.y_win_tokens)
    }

    /// Construct the concatenated `(input_ids, target_ids, label_mask)` tuple for the losing branch `[prompt, y_lose]`.
    #[must_use]
    pub fn build_losing_sequence(&self) -> (Vec<u32>, Vec<u32>, Vec<u8>) {
        build_prompt_completion_sequence(&self.prompt_tokens, &self.y_lose_tokens)
    }
}

fn build_prompt_completion_sequence(
    prompt_tokens: &[u32],
    completion_tokens: &[u32],
) -> (Vec<u32>, Vec<u32>, Vec<u8>) {
    let mut full_tokens = Vec::with_capacity(prompt_tokens.len() + completion_tokens.len());
    full_tokens.extend_from_slice(prompt_tokens);
    full_tokens.extend_from_slice(completion_tokens);

    let mut full_mask = Vec::with_capacity(full_tokens.len());
    full_mask.resize(prompt_tokens.len(), 0_u8);
    full_mask.resize(prompt_tokens.len() + completion_tokens.len(), 1_u8);

    if full_tokens.len() < 2 {
        return (full_tokens.clone(), full_tokens, full_mask);
    }
    let seq_len = full_tokens.len() - 1;
    let input_ids: Vec<u32> = full_tokens.iter().copied().take(seq_len).collect();
    let target_ids: Vec<u32> = full_tokens.iter().copied().skip(1).collect();
    let label_mask: Vec<u8> = full_mask.iter().copied().skip(1).collect();
    (input_ids, target_ids, label_mask)
}

/// Curator over local conversation trajectories (`trajectories.redb` / JSON snapshots) (`L119.B.3`).
#[derive(Debug, Clone)]
pub struct TrajectoryDatasetCurator {
    trajectories: Vec<ConversationTrajectory>,
    rating_filter: TrajectoryRatingFilter,
}

impl TrajectoryDatasetCurator {
    /// Create a [`TrajectoryDatasetCurator`] over `trajectories` with `rating_filter`.
    #[must_use]
    pub const fn new(
        trajectories: Vec<ConversationTrajectory>,
        rating_filter: TrajectoryRatingFilter,
    ) -> Self {
        Self {
            trajectories,
            rating_filter,
        }
    }

    /// Return the configured [`TrajectoryRatingFilter`].
    #[must_use]
    pub const fn rating_filter(&self) -> TrajectoryRatingFilter {
        self.rating_filter
    }

    /// Return a slice of loaded [`ConversationTrajectory`] records.
    #[must_use]
    pub fn trajectories(&self) -> &[ConversationTrajectory] {
        &self.trajectories
    }

    /// Load conversation trajectories from `store_path` (supporting binary `trajectories.redb` databases,
    /// `flm-chat` `ConversationTree` snapshots, JSON arrays, or JSONL files), falling back to
    /// [`Self::default_high_signal_trajectories`] when `store_path` does not yet exist or is empty.
    ///
    /// # Errors
    /// Returns an error string if `store_path` exists with malformed `redb` or JSON schema.
    pub fn load_or_default(
        store_path: &Path,
        rating_filter: TrajectoryRatingFilter,
    ) -> Result<Self, String> {
        if let Some(parsed) = redb_reader::try_load_trajectories_from_path(store_path)? {
            return Ok(Self::new(parsed, rating_filter));
        }
        Ok(Self::new(
            Self::default_high_signal_trajectories(),
            rating_filter,
        ))
    }

    /// Parse [`ConversationTrajectory`] records directly from a binary `trajectories.redb` image.
    ///
    /// # Errors
    /// Returns an error string if `raw_redb_bytes` does not begin with the 9-byte `redb` magic header or contains zero records.
    pub fn from_redb_bytes(
        raw_redb_bytes: &[u8],
        rating_filter: TrajectoryRatingFilter,
    ) -> Result<Self, String> {
        let parsed = redb_reader::parse_trajectories_from_redb_bytes(raw_redb_bytes)?;
        Ok(Self::new(parsed, rating_filter))
    }

    /// Persist the curator's [`ConversationTrajectory`] records as a binary `trajectories.redb` database file.
    ///
    /// # Errors
    /// Returns an error string if serialization or file writing fails.
    pub fn write_redb_file(&self, out_path: &Path) -> Result<usize, String> {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all '{}': {e}", parent.display()))?;
        }
        let encoded = redb_reader::encode_trajectories_to_redb_bytes(&self.trajectories)?;
        std::fs::write(out_path, &encoded)
            .map_err(|e| format!("write '{}': {e}", out_path.display()))?;
        let roundtrip = Self::from_redb_bytes(&encoded, self.rating_filter)?;
        Ok(roundtrip.trajectories().len())
    }

    /// Construct deterministic high-signal conversation trajectories covering:
    /// 1. System + User prompt + passing `ToolCall` (`exit_code == 0`) + `ToolStdout` (`label_mask = 0`) + accepted-diff `Assistant` completion (`label_mask = 1`).
    /// 2. A rejected/failing tool turn (`exit_code == 1`) that must be excluded by the curator.
    /// 3. A `MultiBranchDecodeGroup` ($M = 3$) ensemble split turn (`Planner`, `Implementer`, `Verifier`) with a selected winner and two rejected branches.
    /// 4. A user regeneration turn pairing the regenerated accepted reply (`y_win`) against the discarded reply (`y_lose`).
    #[must_use]
    pub fn default_high_signal_trajectories() -> Vec<ConversationTrajectory> {
        vec![ConversationTrajectory {
            conversation_id: "conv_rust_patch_accepted".to_owned(),
            turns: default_sample_turns(),
            ensemble_groups: default_sample_ensemble_groups(),
        }]
    }
}

fn default_sample_turns() -> Vec<TrajectoryTurnRecord> {
    vec![
        TrajectoryTurnRecord {
            turn_id: "t0_sys".to_owned(),
            role: TrajectoryTurnRole::System,
            content: "Offline Rust systems coding assistant.".to_owned(),
            token_ids: vec![1, 2, 3, 4],
            tool_exit_code: None,
            verification_passed: false,
            diff_accepted: false,
            user_starred: false,
        },
        TrajectoryTurnRecord {
            turn_id: "t1_user".to_owned(),
            role: TrajectoryTurnRole::User,
            content: "Fix the off-by-one slice bound in quantize_row.".to_owned(),
            token_ids: vec![5, 6, 7, 8],
            tool_exit_code: None,
            verification_passed: false,
            diff_accepted: false,
            user_starred: false,
        },
        TrajectoryTurnRecord {
            turn_id: "t2_tool_call_pass".to_owned(),
            role: TrajectoryTurnRole::ToolCall,
            content: "{\"tool\":\"cargo_test\",\"args\":{\"pkg\":\"flm-quant\"}}".to_owned(),
            token_ids: vec![11, 12, 13, 14],
            tool_exit_code: Some(0),
            verification_passed: true,
            diff_accepted: true,
            user_starred: false,
        },
        TrajectoryTurnRecord {
            turn_id: "t3_tool_stdout".to_owned(),
            role: TrajectoryTurnRole::ToolStdout,
            content: "test result: ok. 12 passed; 0 failed".to_owned(),
            token_ids: vec![15, 16, 17, 18],
            tool_exit_code: Some(0),
            verification_passed: true,
            diff_accepted: false,
            user_starred: false,
        },
        TrajectoryTurnRecord {
            turn_id: "t4_assistant_accepted".to_owned(),
            role: TrajectoryTurnRole::Assistant,
            content: "Updated the row slice bound to `row_start..row_end` and verified all 12 unit tests pass.".to_owned(),
            token_ids: vec![21, 22, 23, 24],
            tool_exit_code: Some(0),
            verification_passed: true,
            diff_accepted: true,
            user_starred: true,
        },
        TrajectoryTurnRecord {
            turn_id: "t5_tool_call_failed".to_owned(),
            role: TrajectoryTurnRole::ToolCall,
            content: "{\"tool\":\"cargo_test\",\"args\":{\"pkg\":\"broken\"}}".to_owned(),
            token_ids: vec![29, 30, 31],
            tool_exit_code: Some(1),
            verification_passed: false,
            diff_accepted: false,
            user_starred: false,
        },
    ]
}

fn default_sample_ensemble_groups() -> Vec<EnsembleSplitTurnGroup> {
    vec![
        EnsembleSplitTurnGroup {
            group_id: "mbg_ensemble_split_01".to_owned(),
            prompt_text: "Select the optimal bounded-memory cross-entropy reduction strategy.".to_owned(),
            prompt_tokens: vec![2, 4, 6, 8],
            branches: vec![
                EnsembleSplitBranchRecord {
                    branch_index: 0,
                    role_label: "Implementer".to_owned(),
                    completion_text: "Use chunked_cross_entropy_forward_backward to stream vocabulary tiles without materializing [seq, vocab] logits.".to_owned(),
                    completion_tokens: vec![19, 20, 21, 22],
                    selected_as_winner: true,
                    tool_exit_code: Some(0),
                },
                EnsembleSplitBranchRecord {
                    branch_index: 1,
                    role_label: "Planner".to_owned(),
                    completion_text: "Materialize full fp32 logits for all positions in host RAM before softmax.".to_owned(),
                    completion_tokens: vec![25, 26, 27, 28],
                    selected_as_winner: false,
                    tool_exit_code: Some(1),
                },
                EnsembleSplitBranchRecord {
                    branch_index: 2,
                    role_label: "Verifier".to_owned(),
                    completion_text: "Disable attention causal masking and skip normalization.".to_owned(),
                    completion_tokens: vec![27, 28, 29, 30],
                    selected_as_winner: false,
                    tool_exit_code: Some(1),
                },
            ],
            is_user_regeneration: false,
        },
        EnsembleSplitTurnGroup {
            group_id: "regen_user_turn_02".to_owned(),
            prompt_text: "Write a zero-copy safetensors header reader.".to_owned(),
            prompt_tokens: vec![3, 5, 7, 9],
            branches: vec![
                EnsembleSplitBranchRecord {
                    branch_index: 0,
                    role_label: "DiscardedDraft".to_owned(),
                    completion_text: "Read the entire file into Vec<u8> first.".to_owned(),
                    completion_tokens: vec![26, 27, 28, 30],
                    selected_as_winner: false,
                    tool_exit_code: None,
                },
                EnsembleSplitBranchRecord {
                    branch_index: 1,
                    role_label: "RegeneratedAccepted".to_owned(),
                    completion_text: "Parse the 8-byte little-endian header length and slice only the JSON metadata prefix.".to_owned(),
                    completion_tokens: vec![19, 20, 21, 22],
                    selected_as_winner: true,
                    tool_exit_code: Some(0),
                },
            ],
            is_user_regeneration: true,
        },
    ]
}

impl TrajectoryDatasetCurator {
    /// Extract loss-masked [`CuratedSftTrajectoryExample`] sequences (`label_mask = 1` strictly on assistant
    /// completions and passing tool calls; `label_mask = 0` on system/user prompts and raw tool stdout).
    #[must_use]
    pub fn curate_sft_examples(&self) -> Vec<CuratedSftTrajectoryExample> {
        let mut out = Vec::new();
        for conv in &self.trajectories {
            let mut full_tokens = Vec::new();
            let mut full_mask = Vec::new();
            let mut full_roles = Vec::new();

            for turn in &conv.turns {
                if turn.token_ids.is_empty() {
                    continue;
                }
                if turn.role.is_supervised_assistant_or_tool_call() {
                    if !self.rating_filter.admits_turn(turn) {
                        // Exclude failing tool calls or unaccepted drafts from SFT trajectory harvesting.
                        continue;
                    }
                    full_tokens.extend_from_slice(&turn.token_ids);
                    full_mask.resize(full_tokens.len(), 1_u8);
                    full_roles.resize(full_tokens.len(), turn.role);
                } else {
                    // System, User, and ToolStdout tokens always receive label_mask = 0.
                    full_tokens.extend_from_slice(&turn.token_ids);
                    full_mask.resize(full_tokens.len(), 0_u8);
                    full_roles.resize(full_tokens.len(), turn.role);
                }
            }

            if full_tokens.len() < 2 {
                continue;
            }
            let seq_len = full_tokens.len() - 1;
            let input_ids: Vec<u32> = full_tokens.iter().copied().take(seq_len).collect();
            let target_ids: Vec<u32> = full_tokens.iter().copied().skip(1).collect();
            let label_mask: Vec<u8> = full_mask.iter().copied().skip(1).collect();
            let target_roles: Vec<TrajectoryTurnRole> =
                full_roles.iter().copied().skip(1).collect();

            let mut labels = Vec::with_capacity(seq_len);
            let mut supervised_token_count = 0_usize;
            let mut masked_prompt_and_stdout_token_count = 0_usize;

            let mut has_oob_label = false;
            for (&tgt, &mask_bit) in target_ids.iter().zip(label_mask.iter()) {
                if mask_bit == 1 {
                    match u32_to_i32_label(tgt) {
                        Ok(lbl) => {
                            supervised_token_count += 1;
                            labels.push(lbl);
                        }
                        Err(err) => {
                            tracing::warn!(error = %err, "skipping trajectory with out-of-range i32 target token");
                            has_oob_label = true;
                            break;
                        }
                    }
                } else {
                    masked_prompt_and_stdout_token_count += 1;
                    labels.push(SFT_IGNORE_INDEX);
                }
            }
            if has_oob_label {
                continue;
            }

            if supervised_token_count > 0 {
                out.push(CuratedSftTrajectoryExample {
                    conversation_id: conv.conversation_id.clone(),
                    input_ids,
                    target_ids,
                    labels,
                    label_mask,
                    target_roles,
                    supervised_token_count,
                    masked_prompt_and_stdout_token_count,
                });
            }
        }
        out
    }

    /// Extract `(prompt, y_win, y_lose)` [`PreferencePairExample`] records from `MultiBranchDecodeGroup`
    /// ensemble split turns and user regenerations.
    #[must_use]
    pub fn curate_preference_pairs(&self) -> Vec<PreferencePairExample> {
        let mut pairs = Vec::new();
        for conv in &self.trajectories {
            for group in &conv.ensemble_groups {
                if group.branches.len() < MIN_ENSEMBLE_BRANCH_CANDIDATES
                    || group.prompt_tokens.is_empty()
                {
                    continue;
                }
                let Some(winner) = group
                    .branches
                    .iter()
                    .find(|b| b.selected_as_winner && !b.completion_tokens.is_empty())
                else {
                    continue;
                };
                for loser in &group.branches {
                    if loser.selected_as_winner || loser.completion_tokens.is_empty() {
                        continue;
                    }
                    pairs.push(PreferencePairExample {
                        group_id: format!(
                            "{}:b{}vs{}",
                            group.group_id, winner.branch_index, loser.branch_index
                        ),
                        prompt_tokens: group.prompt_tokens.clone(),
                        y_win_tokens: winner.completion_tokens.clone(),
                        y_lose_tokens: loser.completion_tokens.clone(),
                        prompt_label_mask: vec![0_u8; group.prompt_tokens.len()],
                        win_label_mask: vec![1_u8; winner.completion_tokens.len()],
                        lose_label_mask: vec![1_u8; loser.completion_tokens.len()],
                        from_ensemble_split_group: !group.is_user_regeneration,
                    });
                }
            }
        }
        pairs
    }

    /// Export curated high-signal conversations to a `.jsonl` SFT dataset file compatible with `flm finetune`.
    ///
    /// # Errors
    /// Returns an error string if zero qualifying conversations exist or file I/O fails.
    pub fn write_curated_sft_jsonl(&self, out_path: &Path) -> Result<usize, String> {
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all '{}': {e}", parent.display()))?;
        }
        let file =
            File::create(out_path).map_err(|e| format!("create '{}': {e}", out_path.display()))?;
        let mut writer = BufWriter::new(file);
        let mut written_lines = 0_usize;

        for conv in &self.trajectories {
            let mut messages = Vec::new();
            let mut has_assistant = false;
            for turn in &conv.turns {
                match turn.role {
                    TrajectoryTurnRole::System => {
                        messages.push(JsonlChatTurn {
                            role: "system".to_owned(),
                            content: turn.content.clone(),
                        });
                    }
                    TrajectoryTurnRole::User | TrajectoryTurnRole::ToolStdout => {
                        messages.push(JsonlChatTurn {
                            role: "user".to_owned(),
                            content: turn.content.clone(),
                        });
                    }
                    TrajectoryTurnRole::Assistant | TrajectoryTurnRole::ToolCall => {
                        if self.rating_filter.admits_turn(turn) {
                            has_assistant = true;
                            messages.push(JsonlChatTurn {
                                role: "assistant".to_owned(),
                                content: turn.content.clone(),
                            });
                        }
                    }
                }
            }
            if has_assistant && messages.len() >= 2 {
                let example = JsonlSftExample { messages };
                let line = serde_json::to_string(&example)
                    .map_err(|e| format!("serialize JsonlSftExample: {e}"))?;
                writeln!(writer, "{line}").map_err(|e| format!("write JSONL line: {e}"))?;
                written_lines += 1;
            }
        }
        writer
            .flush()
            .map_err(|e| format!("flush '{}': {e}", out_path.display()))?;
        if written_lines == 0 {
            return Err(ERR_EMPTY_CURATED_DATASET.to_owned());
        }
        Ok(written_lines)
    }

    /// Count lines in a written JSONL file to verify non-empty export.
    ///
    /// # Errors
    /// Returns an error string if reading the file fails.
    pub fn count_jsonl_records(path: &Path) -> Result<usize, String> {
        let file = File::open(path).map_err(|e| format!("open '{}': {e}", path.display()))?;
        let reader = BufReader::new(file);
        let mut count = 0_usize;
        for line in reader.lines() {
            let text = line.map_err(|e| format!("read line: {e}"))?;
            if !text.trim().is_empty() {
                count += 1;
            }
        }
        Ok(count)
    }
}

fn u32_to_i32_label(tgt: u32) -> Result<i32, String> {
    i32::try_from(tgt)
        .map_err(|err| format!("supervised target token {tgt} exceeds i32::MAX: {err}"))
}

pub(crate) fn u32_to_vocab_index(tok_id: u32, vocab_size: usize) -> Result<usize, String> {
    let idx = usize::try_from(tok_id)
        .map_err(|err| format!("token_id {tok_id} does not fit usize: {err}"))?;
    if idx >= vocab_size {
        return Err(format!("token_id {tok_id} >= vocab_size {vocab_size}"));
    }
    Ok(idx)
}

pub(crate) fn usize_to_f32_bounded(val: usize) -> f32 {
    let [b0, b1, b2, b3] = crate::usize_clamped_u32_le_bytes(val);
    f32::from(u16::from_le_bytes([b2, b3])) * 65_536.0_f32 + f32::from(u16::from_le_bytes([b0, b1]))
}

fn run_layer_forward_single_token(
    trainer: &TinyCpuTrainer,
    layer: &TinyLayerWeights,
    pos: usize,
    x_tok: &[f32],
    x_out: &mut [f32],
) {
    let h = trainer.config.hidden_size;
    let inter = trainer.config.intermediate_size;
    let eps = trainer.config.rms_norm_eps;
    let mut x_norm1 = vec![0.0_f32; h];
    let mut attn_vec = vec![0.0_f32; h];
    let mut h_mid = vec![0.0_f32; h];
    let mut x_norm2 = vec![0.0_f32; h];
    let mut gate = vec![0.0_f32; inter];
    let mut up = vec![0.0_f32; inter];
    let mut swiglu = vec![0.0_f32; inter];
    let mut mlp_out = vec![0.0_f32; h];

    rmsnorm_cpu(x_tok, &layer.input_layernorm, eps, &mut x_norm1);
    layer.attn_proj.forward_token(&x_norm1, &mut attn_vec);
    if let Some(attn_adapter) = trainer.adapters.get(layer.attn_lora_idx) {
        attn_adapter.forward_add_token(&x_norm1, &mut attn_vec);
    }
    apply_rope_interleaved_token(&mut attn_vec, pos);
    add_cpu(x_tok, &attn_vec, &mut h_mid);

    rmsnorm_cpu(&h_mid, &layer.post_attention_layernorm, eps, &mut x_norm2);
    layer.gate_proj.forward_token(&x_norm2, &mut gate);
    layer.up_proj.forward_token(&x_norm2, &mut up);
    swiglu_cpu(&gate, &up, &mut swiglu);

    layer.down_proj.forward_token(&swiglu, &mut mlp_out);
    if let Some(down_adapter) = trainer.adapters.get(layer.down_lora_idx) {
        down_adapter.forward_add_token(&swiglu, &mut mlp_out);
    }
    add_cpu(&h_mid, &mlp_out, x_out);
}

fn backward_layer_single_token(
    trainer: &TinyCpuTrainer,
    layer: &TinyLayerWeights,
    pos: usize,
    x_tok: &[f32],
    dy_tok: &[f32],
    grads: &mut [LoraAdapterGradients],
    dx_out: &mut [f32],
) {
    if dy_tok.iter().all(|&v| v == 0.0) {
        dx_out.fill(0.0);
        return;
    }
    let h = trainer.config.hidden_size;
    let inter = trainer.config.intermediate_size;
    let eps = trainer.config.rms_norm_eps;

    let mut x_norm1 = vec![0.0_f32; h];
    let mut attn_vec = vec![0.0_f32; h];
    let mut h_mid = vec![0.0_f32; h];
    let mut x_norm2 = vec![0.0_f32; h];
    let mut gate = vec![0.0_f32; inter];
    let mut up = vec![0.0_f32; inter];
    let mut swiglu = vec![0.0_f32; inter];

    rmsnorm_cpu(x_tok, &layer.input_layernorm, eps, &mut x_norm1);
    layer.attn_proj.forward_token(&x_norm1, &mut attn_vec);
    if let Some(attn_adapter) = trainer.adapters.get(layer.attn_lora_idx) {
        attn_adapter.forward_add_token(&x_norm1, &mut attn_vec);
    }
    apply_rope_interleaved_token(&mut attn_vec, pos);
    add_cpu(x_tok, &attn_vec, &mut h_mid);

    rmsnorm_cpu(&h_mid, &layer.post_attention_layernorm, eps, &mut x_norm2);
    layer.gate_proj.forward_token(&x_norm2, &mut gate);
    layer.up_proj.forward_token(&x_norm2, &mut up);
    swiglu_cpu(&gate, &up, &mut swiglu);

    let mut d_swiglu = vec![0.0_f32; inter];
    layer
        .down_proj
        .backward_input_accumulate(dy_tok, &mut d_swiglu);
    if let (Some(down_adapter), Some(down_grad)) = (
        trainer.adapters.get(layer.down_lora_idx),
        grads.get_mut(layer.down_lora_idx),
    ) {
        down_adapter.backward_accumulate_token(&swiglu, dy_tok, down_grad, &mut d_swiglu);
    }

    let mut d_gate = vec![0.0_f32; inter];
    let mut d_up = vec![0.0_f32; inter];
    swiglu_backward_token(&gate, &up, &d_swiglu, &mut d_gate, &mut d_up);

    let mut d_x_norm2 = vec![0.0_f32; h];
    layer
        .gate_proj
        .backward_input_accumulate(&d_gate, &mut d_x_norm2);
    layer
        .up_proj
        .backward_input_accumulate(&d_up, &mut d_x_norm2);

    let mut d_h_mid = dy_tok.to_vec();
    let mut d_norm2_in = vec![0.0_f32; h];
    rmsnorm_backward_token(
        &h_mid,
        &layer.post_attention_layernorm,
        &d_x_norm2,
        eps,
        &mut d_norm2_in,
    );
    for (dh_i, &dn_i) in d_h_mid.iter_mut().zip(d_norm2_in.iter()) {
        *dh_i += dn_i;
    }

    let mut d_attn_vec = d_h_mid.clone();
    rope_interleaved_backward_token(&mut d_attn_vec, pos);

    let mut d_x_norm1 = vec![0.0_f32; h];
    layer
        .attn_proj
        .backward_input_accumulate(&d_attn_vec, &mut d_x_norm1);
    if let (Some(attn_adapter), Some(attn_grad)) = (
        trainer.adapters.get(layer.attn_lora_idx),
        grads.get_mut(layer.attn_lora_idx),
    ) {
        attn_adapter.backward_accumulate_token(&x_norm1, &d_attn_vec, attn_grad, &mut d_x_norm1);
    }

    let mut d_norm1_in = vec![0.0_f32; h];
    rmsnorm_backward_token(
        x_tok,
        &layer.input_layernorm,
        &d_x_norm1,
        eps,
        &mut d_norm1_in,
    );
    for ((dx_i, &dh_i), &dn_i) in dx_out.iter_mut().zip(d_h_mid.iter()).zip(d_norm1_in.iter()) {
        *dx_i = dh_i + dn_i;
    }
}

fn evaluate_masked_head_loss_and_grad(
    trainer: &TinyCpuTrainer,
    current_h: &[f32],
    target_ids: &[u32],
    label_mask: &[u8],
    inv_supervised: f32,
) -> Result<(f32, Vec<f32>), String> {
    let seq_len = target_ids.len();
    let h = trainer.config.hidden_size;
    let v = trainer.config.vocab_size.max(1);
    let eps = trainer.config.rms_norm_eps;

    let mut d_final_normed = vec![0.0_f32; seq_len * h];
    let mut norm_tok = vec![0.0_f32; h];
    let mut logits = vec![0.0_f32; v];
    let mut d_logits = vec![0.0_f32; v];
    let mut total_supervised_loss = 0.0_f32;

    for (((x_tok, d_norm_tok), &tgt_id), &mask_bit) in current_h
        .chunks_exact(h)
        .zip(d_final_normed.chunks_exact_mut(h))
        .zip(target_ids.iter())
        .zip(label_mask.iter())
    {
        if mask_bit == 0 || inv_supervised == 0.0 {
            d_norm_tok.fill(0.0);
            continue;
        }
        let target = u32_to_vocab_index(tgt_id, v)?;
        rmsnorm_cpu(x_tok, &trainer.final_norm, eps, &mut norm_tok);
        trainer.lm_head.forward_token(&norm_tok, &mut logits);

        let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0_f32;
        for (dl, &lg) in d_logits.iter_mut().zip(logits.iter()) {
            let e = (lg - max_logit).exp();
            *dl = e;
            sum_exp += e;
        }
        let Some(&target_exp) = d_logits.get(target) else {
            return Err(format!("supervised target {target} outside vocab_size {v}"));
        };
        let prob_target = (target_exp / sum_exp).clamp(PROB_CLAMP_MIN, 1.0);
        total_supervised_loss += -prob_target.ln();

        for (idx, dl) in d_logits.iter_mut().enumerate() {
            let p = *dl / sum_exp;
            let indicator = if idx == target { 1.0 } else { 0.0 };
            *dl = (p - indicator) * inv_supervised;
        }
        trainer
            .lm_head
            .backward_input_accumulate(&d_logits, d_norm_tok);
    }
    Ok((total_supervised_loss, d_final_normed))
}

/// Execute a loss-masked SFT forward and backward pass over `input_ids`, `target_ids`, and `label_mask`.
///
/// Any position $t$ with `label_mask[t] == 0` contributes `0.0` to the cross-entropy loss and `0.0`
/// upstream gradient (`d_final_normed[t * h .. (t + 1) * h] == 0.0`), guaranteeing zero prompt-token
/// and tool-stdout gradient leakage (`L119.B.3`).
///
/// Returns `(mean_supervised_nll_loss, lora_gradients, d_final_normed)`.
///
/// # Errors
/// Returns [`ERR_MASK_LENGTH_MISMATCH`] if slice lengths do not match or are empty.
pub fn forward_and_backward_masked_sft(
    trainer: &TinyCpuTrainer,
    input_ids: &[u32],
    target_ids: &[u32],
    label_mask: &[u8],
) -> Result<(f32, Vec<LoraAdapterGradients>, Vec<f32>), String> {
    if input_ids.is_empty()
        || input_ids.len() != target_ids.len()
        || input_ids.len() != label_mask.len()
    {
        return Err(ERR_MASK_LENGTH_MISMATCH.to_owned());
    }

    let seq_len = input_ids.len();
    let h = trainer.config.hidden_size;
    let v = trainer.config.vocab_size.max(1);
    let eps = trainer.config.rms_norm_eps;

    let mut current_h = vec![0.0_f32; seq_len * h];
    for (tok_slice, &tok_id) in current_h.chunks_exact_mut(h).zip(input_ids.iter()) {
        let id = u32_to_vocab_index(tok_id, v)?;
        let Some(emb) = trainer.embeddings.get(id * h..(id + 1) * h) else {
            return Err(format!("embedding row {id} outside vocab_size {v}"));
        };
        tok_slice.copy_from_slice(emb);
    }

    let mut layer_boundaries = Vec::with_capacity(trainer.layers.len());
    let mut next_h = vec![0.0_f32; seq_len * h];
    for layer in &trainer.layers {
        layer_boundaries.push(current_h.clone());
        for (pos, (in_tok, out_tok)) in current_h
            .chunks_exact(h)
            .zip(next_h.chunks_exact_mut(h))
            .enumerate()
        {
            run_layer_forward_single_token(trainer, layer, pos, in_tok, out_tok);
        }
        current_h.copy_from_slice(&next_h);
    }

    let supervised_count: usize = label_mask.iter().map(|&m| usize::from(m == 1)).sum();
    let inv_supervised = if supervised_count > 0 {
        1.0 / usize_to_f32_bounded(supervised_count)
    } else {
        0.0
    };

    let (total_supervised_loss, d_final_normed) = evaluate_masked_head_loss_and_grad(
        trainer,
        &current_h,
        target_ids,
        label_mask,
        inv_supervised,
    )?;

    let mut d_h = vec![0.0_f32; seq_len * h];
    for ((x_tok, d_norm_tok), d_h_tok) in current_h
        .chunks_exact(h)
        .zip(d_final_normed.chunks_exact(h))
        .zip(d_h.chunks_exact_mut(h))
    {
        if d_norm_tok.iter().all(|&v_grad| v_grad == 0.0) {
            d_h_tok.fill(0.0);
        } else {
            rmsnorm_backward_token(x_tok, &trainer.final_norm, d_norm_tok, eps, d_h_tok);
        }
    }

    let mut grads: Vec<LoraAdapterGradients> = trainer
        .adapters
        .iter()
        .map(LoraAdapterGradients::zeros_like)
        .collect();

    let mut d_h_prev = vec![0.0_f32; seq_len * h];
    for (layer, x_boundary) in trainer.layers.iter().zip(layer_boundaries.iter()).rev() {
        for (pos, ((x_tok, dy_tok), dx_prev_tok)) in x_boundary
            .chunks_exact(h)
            .zip(d_h.chunks_exact(h))
            .zip(d_h_prev.chunks_exact_mut(h))
            .enumerate()
        {
            backward_layer_single_token(
                trainer,
                layer,
                pos,
                x_tok,
                dy_tok,
                &mut grads,
                dx_prev_tok,
            );
        }
        d_h.copy_from_slice(&d_h_prev);
    }

    Ok((
        total_supervised_loss * inv_supervised,
        grads,
        d_final_normed,
    ))
}

mod preference_eval;
mod redb_reader;

pub use preference_eval::{
    PreferenceStepMetrics, PreferenceTrainingReport, PromptGradientLeakageAudit,
    audit_prompt_token_zero_gradient_leakage, run_preference_training_steps,
};
pub use redb_reader::REDB_FILE_MAGIC;
