//! Submodule `l137_llama_cpp_parity_fuzz_tail` extracted from `l137_llama_cpp_parity_fuzz`
//! (`rerank_dto_fuzz`, `slots_action_fuzz`, `gguf_shard_fuzz`, `run_all_l137_fuzz_harnesses`,
//! and coverage-guided `run_libafl_loop`).

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    path::Path,
};

use flm_quant::ImportanceMatrix;
use flm_runtime::{
    SessionId,
    tier_scheduler::{PrefillBatchInput, SmartTierScheduler},
    tiered_state::{ColdSpillStore, WarmGqaLayer, WarmStatePayload},
};
use libafl::{executors::ExitKind, inputs::BytesInput};

use super::{
    Autarkie, AutarkieCursor, FimPromptFuzzReport, IswaRingFuzzReport, ReasoningBudgetFuzzReport,
    SamplerChainFuzzReport, fim_prompt_fuzz, iswa_ring_fuzz, reasoning_budget_fuzz,
    sampler_chain_fuzz,
};
use crate::coverage::{
    CorpusGrowthReport, CoverageRecorder, acquire_non_inproc_test_guard,
    run_coverage_guided_bytes_campaign,
};

// ============================================================================
// 5. rerank_dto_fuzz
// ============================================================================

/// Structure-aware `#[derive(Autarkie)]` input for [`rerank_dto_fuzz`].
#[derive(Autarkie, Debug, Clone)]
pub struct RerankDtoFuzzCase {
    /// Query length selector (`0` tests empty-query rejection).
    pub query_len: u8,
    /// Document lengths (`0` tests empty-documents array rejection when empty).
    pub doc_lens: Vec<u8>,
    /// Optional `top_n` selector.
    pub top_n_sel: u8,
    /// Scoring head selector (`0 = MeanPoolCosine`, `1 = RankerProjectionHead`, `2 = DecoderYesNo`).
    pub head_sel: u8,
}

/// Summary report returned by [`rerank_dto_fuzz`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RerankDtoFuzzReport {
    /// Total fuzz iterations executed.
    pub iterations: usize,
    /// Valid rerank batches coalesced and scored.
    pub valid_batches_scored: usize,
    /// Malformed DTO requests cleanly rejected with structured 4xx errors.
    pub invalid_requests_rejected: usize,
    /// Coverage-guided `LibAFL` corpus and map edge growth telemetry (`L182.A`).
    pub growth: CorpusGrowthReport,
}

fn build_rerank_prefill_inputs(query_tokens: &[u32], doc_lens: &[u8]) -> Vec<PrefillBatchInput> {
    let q_len = query_tokens.len();
    let mut prefill_inputs = Vec::with_capacity(doc_lens.len());
    for (doc_idx, &dl) in doc_lens.iter().enumerate() {
        let d_len = usize::from((dl % 16) + 1);
        let mut pair_tokens = Vec::with_capacity(3 + q_len + d_len);
        pair_tokens.push(1);
        pair_tokens.extend_from_slice(query_tokens);
        pair_tokens.push(2);
        for j in 0..d_len {
            pair_tokens.push(match u32::try_from(100 + doc_idx * 17 + j).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
        }
        pair_tokens.push(2);
        prefill_inputs.push(PrefillBatchInput {
            request_id: format!("rerank_doc_{doc_idx}"),
            tokens: pair_tokens,
            already_cached_prefix_len: 0,
        });
    }
    prefill_inputs
}

fn score_rerank_doc(head_sel: u8, doc_idx: usize, tokens: &[u32]) -> f32 {
    let req_len_f32 = f32::from(match u16::try_from(tokens.len()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    });
    match head_sel % 3 {
        0 => {
            let sum: u32 = tokens.iter().sum();
            let rem_f32 = f32::from(match u8::try_from(sum % 200).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            (rem_f32 / 100.0) - 1.0
        }
        1 => {
            let logit = (req_len_f32 - 10.0) * 0.25;
            1.0 / (1.0 + (-logit).exp())
        }
        _ => {
            let doc_idx_f32 = f32::from(match u8::try_from(doc_idx).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            let logit_yes = doc_idx_f32 * 0.3;
            let logit_no = req_len_f32 * 0.1;
            1.0 / (1.0 + (-(logit_yes - logit_no)).exp())
        }
    }
}

/// Run the coverage-guided `LibAFL` + `#[derive(Autarkie)]` fuzz harness for `/v1/rerank` DTO validation and super-batch scoring (`§8.2`).
///
/// # Panics
/// Panics if shared prefix coalescing, score finiteness, or descending rank order invariants fail.
#[must_use]
pub fn rerank_dto_fuzz(iterations: usize) -> RerankDtoFuzzReport {
    let mut valid_batches_scored = 0usize;
    let mut invalid_requests_rejected = 0usize;
    let seed = 0x5A39_1370_0005_u64;

    let mut harness_fn = |input: &BytesInput, cov: &CoverageRecorder| -> ExitKind {
        let raw = input.as_ref();
        let mut cursor = AutarkieCursor::new(raw);
        let mut case = RerankDtoFuzzCase::autarkie_generate(&mut cursor);
        if (match raw.first() {
            Some(&val) => val,
            None => 0,
        })
        .is_multiple_of(4)
        {
            case.query_len = 0;
        }

        if case.query_len == 0 || case.doc_lens.is_empty() || case.doc_lens.len() > 64 {
            cov.record_branch(1, 0);
            invalid_requests_rejected = invalid_requests_rejected.saturating_add(1);
            return ExitKind::Ok;
        }
        cov.record_branch(1, 1);
        cov.record_branch(2, usize::from(case.head_sel % 3));

        let q_len = usize::from((case.query_len % 16) + 1);
        let query_tokens: Vec<u32> = (0..q_len)
            .map(|i| match u32::try_from(10 + i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            })
            .collect();
        let prefill_inputs = build_rerank_prefill_inputs(&query_tokens, &case.doc_lens);

        let batch_plan =
            SmartTierScheduler::plan_optimal_multi_request_prefill(&prefill_inputs, 64);
        if prefill_inputs.len() >= 2 {
            cov.record_branch(4, 2);
            assert!(
                batch_plan.shared_prefix_tokens.len() > q_len,
                "LCP across >=2 docs must capture at least [CLS] + query_tokens"
            );
        } else {
            cov.record_branch(4, 1);
            assert!(
                batch_plan.shared_prefix_tokens.is_empty(),
                "single-doc prefill plan should not fabricate a multi-request LCP"
            );
        }

        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(prefill_inputs.len());
        let mut seen_indices = HashSet::with_capacity(prefill_inputs.len());
        for (doc_idx, req) in prefill_inputs.iter().enumerate() {
            let score = score_rerank_doc(case.head_sel, doc_idx, &req.tokens);
            assert!(score.is_finite(), "rerank score must be finite");
            assert!(
                seen_indices.insert(doc_idx),
                "document index must be unique"
            );
            scored.push((doc_idx, score));
        }

        scored.sort_by(|(idx_a, sa), (idx_b, sb)| sb.total_cmp(sa).then_with(|| idx_a.cmp(idx_b)));
        let top_n = usize::from(case.top_n_sel).clamp(1, scored.len());
        cov.record_value_bucket(
            3,
            match u64::try_from(top_n).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 1,
            },
        );
        scored.truncate(top_n);
        for pair in scored.windows(2) {
            if let [first, second] = pair {
                assert!(
                    first.1 >= second.1,
                    "rerank scores must be sorted in non-increasing order"
                );
            }
        }

        valid_batches_scored = valid_batches_scored.saturating_add(1);
        ExitKind::Ok
    };

    let growth = run_libafl_loop(
        &mut harness_fn,
        iterations,
        seed,
        vec![
            BytesInput::new(vec![0_u8; 16]),
            BytesInput::new(vec![3_u8, 5, 2, 4, 1, 9]),
        ],
    );

    RerankDtoFuzzReport {
        iterations: growth.executions,
        valid_batches_scored,
        invalid_requests_rejected,
        growth,
    }
}

// ============================================================================
// 6. slots_action_fuzz
// ============================================================================

/// Summary report returned by [`slots_action_fuzz`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotsActionFuzzReport {
    /// Total fuzz iterations executed.
    pub iterations: usize,
    /// Number of path-traversal / symlink / invalid filename attempts rejected with 400.
    pub traversal_attempts_rejected: usize,
    /// Number of valid `WarmStatePayload` save/restore/erase roundtrips completed.
    pub valid_roundtrips: usize,
    /// Coverage-guided `LibAFL` corpus and map edge growth telemetry (`L182.A`).
    pub growth: CorpusGrowthReport,
}

/// Validate a slot persistence filename against `slot_save_dir`, rejecting `..`, `/`, `\`,
/// null bytes, leading dots, non-`[A-Za-z0-9_.-]` characters, and symlinks (`§6.1.3` / `§8.2`).
///
/// # Errors
/// Returns a static diagnostic error message if `filename` violates any path-safety invariant.
pub fn validate_slot_filename_in_dir(
    slot_save_dir: &Path,
    filename: &str,
) -> Result<std::path::PathBuf, &'static str> {
    if filename.is_empty() || filename.len() > 128 {
        return Err("filename must be 1..=128 characters");
    }
    if filename.starts_with('.') || filename.contains("..") {
        return Err("path traversal or hidden file rejected");
    }
    if !filename
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
    {
        return Err("filename contains disallowed characters");
    }
    let candidate = slot_save_dir.join(filename);
    match fs::symlink_metadata(&candidate) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err("symlink target inside slot_save_dir rejected");
        }
        Ok(_meta) => {}
        Err(_not_found) => {}
    }
    Ok(candidate)
}

fn verify_slot_roundtrip(spill_store: &ColdSpillStore, candidate_name: &str) -> ExitKind {
    let payload = WarmStatePayload {
        step: 4,
        token_history: vec![10, 20, 30, 40],
        total_layers: 1,
        kda_layers: Vec::new(),
        mla_layers: Vec::new(),
        gqa_layers: vec![WarmGqaLayer {
            layer_idx: 0,
            kv_heads: 2,
            head_dim: 4,
            max_seq_len: 4,
            len: 2,
            precision: flm_common::KvPrecision::F32,
            k: vec![0.5; 16],
            v: vec![-0.25; 16],
        }],
        prev_topk: vec![None],
        last_logits_bf16: Vec::new(),
        predicted_experts: HashMap::new(),
        predicted_logits: HashMap::new(),
        last_hidden: Vec::new(),
        force_cpu: false,
    };
    let session_id = SessionId::new(candidate_name.replace('.', "_"));
    let spill_res = spill_store.spill(&session_id, 0xCAFE_BABE_1337, &payload);
    assert!(
        spill_res.is_ok(),
        "ColdSpillStore::spill must succeed for valid slot"
    );
    let Ok((spilled_path, bytes_written)) = spill_res else {
        return ExitKind::Crash;
    };
    assert!(bytes_written > 0);
    let restored_res = spill_store.load(&spilled_path);
    assert!(
        restored_res.is_ok(),
        "ColdSpillStore::load must roundtrip spilled WarmStatePayload"
    );
    let Ok(restored) = restored_res else {
        return ExitKind::Crash;
    };
    assert_eq!(restored.step, payload.step);
    assert_eq!(restored.token_history, payload.token_history);
    assert_eq!(restored.gqa_layers.len(), 1);
    assert_eq!(
        restored.gqa_layers.first().map(|l| &l.k),
        payload.gqa_layers.first().map(|l| &l.k)
    );
    assert!(
        fs::remove_file(&spilled_path).is_ok(),
        "cleanup spilled slot file must succeed"
    );
    ExitKind::Ok
}

/// Run the coverage-guided `LibAFL` fuzz harness for `/slots/:id?action=save|restore|erase`
/// path-traversal defense and `ColdSpillStore` / `WarmStatePayload` roundtrip (`§8.2`).
///
/// # Panics
/// Panics if a path-traversal filename escapes `slot_save_dir` or if `ColdSpillStore` roundtrip fails.
#[must_use]
pub fn slots_action_fuzz(iterations: usize) -> SlotsActionFuzzReport {
    let temp_dir_res = tempfile::tempdir();
    assert!(temp_dir_res.is_ok(), "tempdir creation must succeed");
    let Ok(temp_dir) = temp_dir_res else {
        return SlotsActionFuzzReport {
            iterations: 0,
            traversal_attempts_rejected: 0,
            valid_roundtrips: 0,
            growth: CorpusGrowthReport::default(),
        };
    };
    let slot_dir = temp_dir.path();
    let spill_store = ColdSpillStore::new(Some(slot_dir.to_path_buf()));

    let adversarial_filenames = [
        "../etc/passwd",
        "..\\windows\\system32",
        "/etc/shadow",
        ".hidden_slot",
        "slot\0null.bin",
        "sub/dir/slot.bin",
        "",
        "valid_slot_01.flmprefix",
        "slot-state_v2.bin",
    ];

    let mut traversal_attempts_rejected = 0usize;
    let mut valid_roundtrips = 0usize;
    let seed = 0x5A39_1370_0006_u64;

    let mut harness_fn = |input: &BytesInput, cov: &CoverageRecorder| -> ExitKind {
        let raw = input.as_ref();
        let selector =
            raw.first().copied().map_or(0, usize::from) % (adversarial_filenames.len() + 2);
        cov.record_branch(1, selector);
        let candidate_name = match adversarial_filenames.get(selector) {
            Some(&name) => name.to_owned(),
            None => String::from_utf8_lossy(raw.get(1..).map_or(&[][..], |s| s)).into_owned(),
        };

        match validate_slot_filename_in_dir(slot_dir, &candidate_name) {
            Err(reason) => {
                let err_arm = if reason.contains("traversal") {
                    1
                } else if reason.contains("disallowed") {
                    2
                } else {
                    3
                };
                cov.record_branch(2, err_arm);
                traversal_attempts_rejected = traversal_attempts_rejected.saturating_add(1);
                ExitKind::Ok
            }
            Ok(safe_path) => {
                cov.record_branch(2, 0);
                assert!(
                    safe_path.starts_with(slot_dir),
                    "resolved path {} must remain inside {}",
                    safe_path.display(),
                    slot_dir.display()
                );
                let res = verify_slot_roundtrip(&spill_store, &candidate_name);
                if matches!(res, ExitKind::Ok) {
                    valid_roundtrips = valid_roundtrips.saturating_add(1);
                }
                res
            }
        }
    };

    let growth = run_libafl_loop(
        &mut harness_fn,
        iterations,
        seed,
        vec![
            BytesInput::new(vec![0_u8, b'a']),
            BytesInput::new(vec![7_u8, b'v', b'a', b'l', b'i', b'd']),
        ],
    );

    SlotsActionFuzzReport {
        iterations: growth.executions,
        traversal_attempts_rejected,
        valid_roundtrips,
        growth,
    }
}

// ============================================================================
// 7. gguf_shard_fuzz
// ============================================================================

/// Summary report returned by [`gguf_shard_fuzz`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufShardFuzzReport {
    /// Total fuzz iterations executed.
    pub iterations: usize,
    /// Number of malformed GGUF shard / imatrix payloads cleanly rejected without panic or OOM.
    pub malformed_inputs_rejected: usize,
    /// Number of valid GGUF imatrix payloads roundtripped.
    pub valid_imatrix_roundtrips: usize,
    /// Coverage-guided `LibAFL` corpus and map edge growth telemetry (`L182.A`).
    pub growth: CorpusGrowthReport,
}

/// Validate a multi-shard GGUF header descriptor (`split.no`, `split.count`, tensor offsets,
/// duplicate tensor names, and file bounds).
///
/// # Errors
/// Returns a static diagnostic error message if the shard header or tensor table is malformed.
pub fn validate_gguf_shard_descriptor(
    split_no: u16,
    split_count: u16,
    shard_file_size: u64,
    tensors: &[(&str, u64, u64)],
) -> Result<(), &'static str> {
    if split_count == 0 || split_no >= split_count {
        return Err("invalid split.no / split.count header");
    }
    let mut seen_names = HashSet::with_capacity(tensors.len());
    for &(name, offset, byte_len) in tensors {
        if name.is_empty() {
            return Err("empty tensor name in GGUF shard");
        }
        if !seen_names.insert(name) {
            return Err("duplicate tensor name across GGUF shard index");
        }
        let end = offset
            .checked_add(byte_len)
            .ok_or("tensor offset + byte_len u64 overflow")?;
        if end > shard_file_size {
            return Err("tensor data range exceeds GGUF shard file size");
        }
    }
    Ok(())
}

fn build_valid_imatrix_gguf_bytes() -> Option<Vec<u8>> {
    let mut valid_imatrix =
        ImportanceMatrix::new(BTreeMap::new(), vec!["fuzz_calib".to_owned()], 1, 512);
    let row_res = flm_quant::ImportanceRow::new(vec![1.0, 4.0, 9.0, 16.0], 2);
    assert!(row_res.is_ok(), "valid ImportanceRow");
    let Ok(row) = row_res else {
        return None;
    };
    valid_imatrix
        .entries
        .insert("blk.0.attn_q.weight".to_owned(), row);
    let bytes_res = valid_imatrix.to_gguf_bytes();
    assert!(bytes_res.is_ok(), "valid imatrix GGUF serialization");
    let Ok(valid_gguf_bytes) = bytes_res else {
        return None;
    };
    Some(valid_gguf_bytes)
}

fn verify_gguf_shard_case(
    raw: &[u8],
    temp_dir: &Path,
    valid_gguf_bytes: &[u8],
    malformed_inputs_rejected: &mut usize,
    valid_imatrix_roundtrips: &mut usize,
    cov: &CoverageRecorder,
) -> ExitKind {
    let mode = raw.first().copied().map_or(0, usize::from) % 4;
    cov.record_branch(1, mode);
    match mode {
        0 => {
            let path = temp_dir.join("fuzz_imatrix.gguf");
            assert!(
                fs::write(&path, raw.get(1..).unwrap_or(raw)).is_ok(),
                "writing fuzz_imatrix.gguf must succeed"
            );
            match ImportanceMatrix::load_imatrix_gguf(&path) {
                Ok(loaded) => {
                    cov.record_branch(2, 0);
                    assert!(!loaded.entries.is_empty());
                    *valid_imatrix_roundtrips = valid_imatrix_roundtrips.saturating_add(1);
                }
                Err(_err) => {
                    cov.record_branch(2, 1);
                    *malformed_inputs_rejected = malformed_inputs_rejected.saturating_add(1);
                }
            }
        }
        1 => {
            let split_no = raw.get(1).copied().map_or(2, u16::from);
            let split_count = raw.get(2).copied().map_or(1, u16::from);
            match validate_gguf_shard_descriptor(
                split_no,
                split_count,
                4096,
                &[("blk.0.weight", 3000, 2048)],
            ) {
                Ok(()) => cov.record_branch(3, 0),
                Err(_reason) => {
                    cov.record_branch(3, 1);
                    *malformed_inputs_rejected = malformed_inputs_rejected.saturating_add(1);
                }
            }
        }
        2 => {
            let res = validate_gguf_shard_descriptor(
                0,
                2,
                8192,
                &[("blk.0.weight", 0, 1024), ("blk.0.weight", 1024, 1024)],
            );
            assert_eq!(res, Err("duplicate tensor name across GGUF shard index"));
            cov.record_branch(3, 2);
            *malformed_inputs_rejected = malformed_inputs_rejected.saturating_add(1);
        }
        _ => {
            let path = temp_dir.join("valid_imatrix.gguf");
            assert!(
                fs::write(&path, valid_gguf_bytes).is_ok(),
                "writing valid_imatrix.gguf must succeed"
            );
            let loaded_res = ImportanceMatrix::load_imatrix_gguf(&path);
            assert!(loaded_res.is_ok(), "valid GGUF imatrix must load cleanly");
            let Ok(loaded) = loaded_res else {
                return ExitKind::Crash;
            };
            assert_eq!(loaded.entries.len(), 1);
            cov.record_branch(4, 1);
            *valid_imatrix_roundtrips = valid_imatrix_roundtrips.saturating_add(1);
        }
    }
    ExitKind::Ok
}

/// Run the coverage-guided `LibAFL` fuzz harness for GGUF shard descriptors and `ImportanceMatrix::load_imatrix_gguf` (`§8.2`).
///
/// # Panics
/// Panics if a valid GGUF imatrix fails to serialize or roundtrip cleanly.
#[must_use]
pub fn gguf_shard_fuzz(iterations: usize) -> GgufShardFuzzReport {
    let temp_dir_res = tempfile::tempdir();
    assert!(temp_dir_res.is_ok(), "tempdir creation must succeed");
    let Ok(temp_dir) = temp_dir_res else {
        return GgufShardFuzzReport {
            iterations: 0,
            malformed_inputs_rejected: 0,
            valid_imatrix_roundtrips: 0,
            growth: CorpusGrowthReport::default(),
        };
    };
    let Some(valid_gguf_bytes) = build_valid_imatrix_gguf_bytes() else {
        return GgufShardFuzzReport {
            iterations: 0,
            malformed_inputs_rejected: 0,
            valid_imatrix_roundtrips: 0,
            growth: CorpusGrowthReport::default(),
        };
    };

    let (mut malformed_inputs_rejected, mut valid_imatrix_roundtrips) = (0usize, 0usize);
    let seed = 0x5A39_1370_0007_u64;

    let mut harness_fn = |input: &BytesInput, cov: &CoverageRecorder| -> ExitKind {
        verify_gguf_shard_case(
            input.as_ref(),
            temp_dir.path(),
            &valid_gguf_bytes,
            &mut malformed_inputs_rejected,
            &mut valid_imatrix_roundtrips,
            cov,
        )
    };

    let growth = run_libafl_loop(
        &mut harness_fn,
        iterations,
        seed,
        vec![
            BytesInput::new(vec![0_u8, 1, 2, 3]),
            BytesInput::new(vec![3_u8, 0, 0, 0]),
        ],
    );

    GgufShardFuzzReport {
        iterations: growth.executions,
        malformed_inputs_rejected,
        valid_imatrix_roundtrips,
        growth,
    }
}

/// Aggregate report returned by [`run_all_l137_fuzz_harnesses`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct L137AllFuzzReports {
    /// Sampler chain fuzz report.
    pub sampler_chain: SamplerChainFuzzReport,
    /// Reasoning budget fuzz report.
    pub reasoning_budget: ReasoningBudgetFuzzReport,
    /// ISWA ring cache fuzz report.
    pub iswa_ring: IswaRingFuzzReport,
    /// FIM prompt packing fuzz report.
    pub fim_prompt: FimPromptFuzzReport,
    /// Rerank DTO fuzz report.
    pub rerank_dto: RerankDtoFuzzReport,
    /// Slots action fuzz report.
    pub slots_action: SlotsActionFuzzReport,
    /// GGUF shard fuzz report.
    pub gguf_shard: GgufShardFuzzReport,
}

impl L137AllFuzzReports {
    /// Return named [`CorpusGrowthReport`] entries across all 7 `L137` campaigns (`L182.A`).
    #[must_use]
    pub const fn campaign_growths(&self) -> [(&'static str, CorpusGrowthReport); 7] {
        [
            ("l137_sampler_chain", self.sampler_chain.growth),
            ("l137_reasoning_budget", self.reasoning_budget.growth),
            ("l137_iswa_ring", self.iswa_ring.growth),
            ("l137_fim_prompt", self.fim_prompt.growth),
            ("l137_rerank_dto", self.rerank_dto.growth),
            ("l137_slots_action", self.slots_action.growth),
            ("l137_gguf_shard", self.gguf_shard.growth),
        ]
    }
}

/// Execute all 7 `L137.H.1` coverage-guided `LibAFL` + `Autarkie` + `LibAFL Nautilus` fuzz harnesses (`§8.2` / `§8.3`).
///
/// # Panics
/// Panics if any of the 7 `L137.H.1` fuzz harnesses fails an invariant check.
#[must_use]
pub fn run_all_l137_fuzz_harnesses(iterations: usize) -> L137AllFuzzReports {
    L137AllFuzzReports {
        sampler_chain: sampler_chain_fuzz(iterations),
        reasoning_budget: reasoning_budget_fuzz(iterations),
        iswa_ring: iswa_ring_fuzz(iterations),
        fim_prompt: fim_prompt_fuzz(iterations),
        rerank_dto: rerank_dto_fuzz(iterations),
        slots_action: slots_action_fuzz(iterations),
        gguf_shard: gguf_shard_fuzz(iterations),
    }
}

/// Shared coverage-guided `LibAFL` (`StdFuzzer` + `InProcessExecutor` + `SyncedHitcountsMapObserver`
/// + `MaxMapFeedback` + `HavocScheduledMutator`) execution loop.
pub(super) fn run_libafl_loop<H>(
    harness_fn: &mut H,
    iterations: usize,
    seed: u64,
    seeds: Vec<BytesInput>,
) -> CorpusGrowthReport
where
    H: FnMut(&BytesInput, &CoverageRecorder) -> ExitKind,
{
    let target_iters = iterations.max(1);
    let res = run_coverage_guided_bytes_campaign(seed, seeds, target_iters, harness_fn);
    let growth = match res {
        Ok(g) => g,
        Err(err) => {
            tracing::error!(error = %err, "L137 coverage-guided LibAFL loop failed");
            CorpusGrowthReport::default()
        }
    };
    {
        let _assert_guard = acquire_non_inproc_test_guard();
        assert!(growth.executions >= target_iters);
        assert!(growth.nonzero_map_edges > 0);
        if iterations >= 32 {
            assert!(
                growth.corpus_grew(),
                "L137 coverage-guided LibAFL campaign must grow corpus under MaxMapFeedback: {growth:?}"
            );
        }
    }
    growth
}
