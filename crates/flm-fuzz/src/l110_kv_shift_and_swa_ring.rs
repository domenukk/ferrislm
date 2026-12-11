#![forbid(unsafe_code)]
//! Harness 3 — `fuzz_l110_kv_shift_and_swa_ring` (`LibAFL` + `#[derive(Autarkie)]` +
//! `HitcountsMapObserver<StdMapObserver>` + `MaxMapFeedback`, `L110.O.2`, `L182.A`).

use flm_engine::{
    SameBatchSpan, TwoHorizonSwaCache, compute_discard_span,
    context_shift::{GqaShiftLayer, MlaShiftLayer},
    shift_context_window,
};
use flm_model::{
    constants::{MLA_KV_LORA_RANK, MLA_QK_ROPE_HEAD_DIM},
    modules::{
        gqa::{GqaKvCache, cache::KeyRope},
        mla::{MlaKvCache, MlaKvEntry, MlaTokenDims},
    },
};
use flm_ops::kernels::rope::{
    ROPE_THETA, ROTARY_DIM, RopeLayout, compute_inv_freq_standard, rope_interleaved_cpu,
};
use libafl::executors::ExitKind;
use serde::{Deserialize, Serialize};

use crate::{
    autarkie::{Autarkie, run_autarkie_campaign},
    coverage::{CorpusGrowthReport, CoverageRecorder, acquire_non_inproc_test_guard},
};

/// Token layout of the MLA cache filled by this harness.
const MLA_TOKEN_DIMS: MlaTokenDims = MlaTokenDims {
    latent: MLA_KV_LORA_RANK,
    rope: MLA_QK_ROPE_HEAD_DIM,
};
const KV_HEADS: usize = 2;
const KV_HEAD_DIM: usize = 128;
const SWA_SHORT_WINDOW: usize = 64;
const SWA_LONG_WINDOW: usize = 128;
const INITIAL_PREFIX_TOKENS: usize = 24;
const MAX_OPS_PER_TRACE: usize = 8;

/// Sequence operation for differential KV cache & SWA ring fuzzing (`L110.O.2`, `L182.A`).
#[derive(Autarkie, Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvCacheOp {
    /// Prefill a text span of `len` tokens.
    PrefillText {
        /// Number of text tokens.
        len: u16,
    },
    /// Prefill an atomic multimodal image token grid (`SameBatch`).
    PrefillImageSameBatch {
        /// Number of image grid tokens.
        grid_tokens: u16,
    },
    /// Execute `count` single-token decode steps.
    DecodeStep {
        /// Number of decode tokens.
        count: u8,
    },
    /// Trigger in-place context window shifting retaining `n_keep` sinks and discarding `target_discard`.
    ContextShift {
        /// Number of sink tokens retained at `0..n_keep`.
        n_keep: u8,
        /// Target number of tokens to discard.
        target_discard: u16,
    },
    /// Fork/resume SWA ring buffer at `branch_offset`.
    ForkAndResume {
        /// Target rollback offset.
        branch_offset: u16,
    },
}

fn usize_to_f32(val: usize) -> f32 {
    f32::from(
        match u16::try_from(val.min(usize::from(u16::MAX))).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u16::MAX,
        },
    )
}

fn make_token_gqa_mla(
    token_id: usize,
    heads: usize,
    head_dim: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let k: Vec<f32> = (0..heads * head_dim)
        .map(|i| (usize_to_f32(token_id * 17 + i * 5) * 0.013).sin())
        .collect();
    let v: Vec<f32> = (0..heads * head_dim)
        .map(|i| (usize_to_f32(token_id * 19 + i * 3) * 0.011).cos())
        .collect();
    let latent: Vec<f32> = (0..MLA_KV_LORA_RANK)
        .map(|i| (usize_to_f32(token_id * 13 + i) * 0.009).cos())
        .collect();
    let k_pe: Vec<f32> = (0..MLA_QK_ROPE_HEAD_DIM)
        .map(|i| (usize_to_f32(token_id * 23 + i) * 0.017).sin())
        .collect();
    (k, v, latent, k_pe)
}

struct KvShiftHarnessState {
    heads: usize,
    head_dim: usize,
    gqa: GqaKvCache,
    mla: MlaKvCache,
    swa: TwoHorizonSwaCache,
    active_tokens: Vec<usize>,
    image_spans: Vec<SameBatchSpan>,
    next_tok_id: usize,
}

impl KvShiftHarnessState {
    fn new() -> Self {
        Self {
            heads: KV_HEADS,
            head_dim: KV_HEAD_DIM,
            gqa: GqaKvCache::new(KV_HEADS, KV_HEAD_DIM),
            mla: MlaKvCache::new(),
            swa: TwoHorizonSwaCache::new(SWA_SHORT_WINDOW, SWA_LONG_WINDOW, KV_HEAD_DIM),
            active_tokens: Vec::new(),
            image_spans: Vec::new(),
            next_tok_id: 1,
        }
    }

    fn append_tokens(&mut self, count: usize, is_image: bool) {
        let start_pos = self.active_tokens.len();
        if is_image && count > 0 {
            self.image_spans.push(SameBatchSpan {
                start_pos,
                end_pos: start_pos + count,
            });
        }
        for _ in 0..count {
            let pos = self.active_tokens.len();
            let tid = self.next_tok_id;
            self.next_tok_id += 1;
            let (mut k, v, latent, mut k_pe) = make_token_gqa_mla(tid, self.heads, self.head_dim);
            rope_interleaved_cpu(&mut k, 1, self.heads, self.head_dim, pos);
            rope_interleaved_cpu(&mut k_pe, 1, 1, MLA_QK_ROPE_HEAD_DIM, pos);
            if let (Some(k_head), Some(v_head)) = (k.get(..self.head_dim), v.get(..self.head_dim)) {
                self.swa.write_decode_token(pos, k_head, v_head);
            }
            self.gqa.push(&k, &v);
            self.mla.entries.push(MlaKvEntry { latent, k_pe });
            self.active_tokens.push(tid);
        }
        self.mla.ensure_cow_pages_synced();
    }

    fn apply_context_shift(
        &mut self,
        n_keep: u8,
        target_discard: u16,
        key_rope: KeyRope<'_>,
        cov: Option<&CoverageRecorder>,
    ) {
        let min_img_start = match self.image_spans.iter().map(|s| s.start_pos).min() {
            Some(val) => val,
            None => self.active_tokens.len(),
        };
        if self.active_tokens.len() <= 8 || min_img_start < 6 {
            if let Some(rec) = cov {
                rec.record_branch(20, 0);
            }
            return;
        }
        let keep = (usize::from(n_keep) % 4) + 2;
        let req_discard = ((usize::from(target_discard) % 6) + 1)
            .min(self.active_tokens.len().saturating_sub(keep + 1));
        if req_discard == 0 {
            return;
        }
        let actual_discard = compute_discard_span(keep, req_discard, &self.image_spans);
        if let Some(rec) = cov {
            rec.record_branch(20, usize::from(actual_discard != req_discard) + 1);
            rec.record_value_bucket(
                21,
                match u64::try_from(actual_discard).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                },
            );
        }
        let discard_end = keep + actual_discard;
        for span in &self.image_spans {
            let split = span.start_pos < discard_end && discard_end < span.end_pos;
            assert!(
                !split,
                "SameBatch image span {span:?} must never be split by discard_end={discard_end}"
            );
        }
        if actual_discard > 0 && keep + actual_discard < self.active_tokens.len() {
            let shift_res = shift_context_window(
                None,
                &mut [GqaShiftLayer {
                    cache: &mut self.gqa,
                    rope: key_rope,
                }],
                &mut [MlaShiftLayer {
                    cache: &mut self.mla,
                    dims: MLA_TOKEN_DIMS,
                    rope: key_rope,
                }],
                keep,
                req_discard,
                &self.image_spans,
            );
            assert!(shift_res.is_ok(), "shift_context_window must succeed");
            let Ok(report) = shift_res else {
                return;
            };
            self.active_tokens.drain(keep..keep + report.actual_discard);
            self.image_spans.retain_mut(|s| {
                if s.end_pos <= keep + report.actual_discard {
                    false
                } else {
                    if s.start_pos >= keep + report.actual_discard {
                        s.start_pos -= report.actual_discard;
                        s.end_pos -= report.actual_discard;
                    }
                    true
                }
            });
        }
    }

    fn verify_oracle(&self) {
        let mut oracle_gqa = GqaKvCache::new(self.heads, self.head_dim);
        for (new_pos, &tid) in self.active_tokens.iter().enumerate() {
            let (mut k, v, _, _) = make_token_gqa_mla(tid, self.heads, self.head_dim);
            rope_interleaved_cpu(&mut k, 1, self.heads, self.head_dim, new_pos);
            oracle_gqa.push(&k, &v);
        }
        assert_eq!(self.gqa.k.len(), oracle_gqa.k.len());
        for (&a, &b) in self.gqa.k.iter().zip(oracle_gqa.k.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "rope_shift_inplace key {a} diverged from brute-force oracle {b}"
            );
        }
    }
}

fn verify_kv_cache_ops_with_coverage(ops: &[KvCacheOp], cov: Option<&CoverageRecorder>) {
    let mut state = KvShiftHarnessState::new();
    let inv_freqs = compute_inv_freq_standard(ROTARY_DIM, ROPE_THETA);
    let key_rope = KeyRope {
        inv_freqs: &inv_freqs,
        layout: RopeLayout::Interleaved,
    };

    state.append_tokens(INITIAL_PREFIX_TOKENS, false);

    let mut prev_op_loc = 0usize;
    for op in ops.iter().take(MAX_OPS_PER_TRACE) {
        let cur_op_loc = match *op {
            KvCacheOp::PrefillText { .. } => 1,
            KvCacheOp::PrefillImageSameBatch { .. } => 2,
            KvCacheOp::DecodeStep { .. } => 3,
            KvCacheOp::ContextShift { .. } => 4,
            KvCacheOp::ForkAndResume { .. } => 5,
        };
        if let Some(rec) = cov {
            rec.record_edge(prev_op_loc, cur_op_loc);
        }
        prev_op_loc = cur_op_loc;
        match *op {
            KvCacheOp::PrefillText { len } => {
                if let Some(rec) = cov {
                    rec.record_branch(1, 0);
                }
                let n = (usize::from(len) % 8) + 1;
                state.append_tokens(n, false);
            }
            KvCacheOp::PrefillImageSameBatch { grid_tokens } => {
                if let Some(rec) = cov {
                    rec.record_branch(1, 1);
                }
                let n = (usize::from(grid_tokens) % 6) + 2;
                state.append_tokens(n, true);
            }
            KvCacheOp::DecodeStep { count } => {
                if let Some(rec) = cov {
                    rec.record_branch(1, 2);
                }
                let n = (usize::from(count) % 4) + 1;
                state.append_tokens(n, false);
            }
            KvCacheOp::ContextShift {
                n_keep,
                target_discard,
            } => {
                if let Some(rec) = cov {
                    rec.record_branch(1, 3);
                }
                state.apply_context_shift(n_keep, target_discard, key_rope, cov);
            }
            KvCacheOp::ForkAndResume { branch_offset } => {
                if let Some(rec) = cov {
                    rec.record_branch(1, 4);
                }
                let cur = state.swa.max_pos;
                let delta = usize::from(branch_offset) % 32;
                let target = cur.saturating_sub(delta);
                let resumable = state.swa.can_resume(target);
                if let Some(rec) = cov {
                    rec.record_branch(30, usize::from(resumable));
                }
                if resumable {
                    let cols = state.swa.gather_ring_cols(target);
                    assert_eq!(cols.len(), (target + 1).min(SWA_SHORT_WINDOW));
                }
            }
        }
    }

    if let Some(rec) = cov {
        rec.record_value_bucket(
            40,
            match u64::try_from(state.active_tokens.len()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
        );
    }
    state.verify_oracle();
}

/// Execute a sequence of `KvCacheOp` transitions and verify against a brute-force full-re-prefill oracle.
///
/// # Panics
/// Panics if `SameBatch` image spans are split or if `GqaKvCache` keys diverge from the full-re-prefill oracle.
pub fn verify_kv_cache_ops_differential(ops: &[KvCacheOp]) {
    verify_kv_cache_ops_with_coverage(ops, None);
}

/// Run a coverage-guided `LibAFL` + `#[derive(Autarkie)]` KV shift & SWA ring campaign and return
/// [`CorpusGrowthReport`] (`L182.A`).
///
/// # Errors
/// Returns an error if the `LibAFL` executor fails to initialize.
///
/// # Panics
/// Panics if differential invariants or coverage map growth assertions fail.
pub fn run_fuzz_l110_kv_shift_and_swa_ring_with_growth(
    seed: u64,
    iterations: usize,
) -> Result<CorpusGrowthReport, Box<dyn std::error::Error>> {
    let growth = run_autarkie_campaign::<Vec<KvCacheOp>, _>(
        seed,
        iterations.max(1),
        |ops: &Vec<KvCacheOp>, cov: &CoverageRecorder| {
            verify_kv_cache_ops_with_coverage(ops, Some(cov));
            ExitKind::Ok
        },
    )?;
    {
        let _assert_guard = acquire_non_inproc_test_guard();
        assert!(growth.nonzero_map_edges > 0);
        if iterations >= 16 {
            assert!(
                growth.corpus_grew(),
                "kv_shift_and_swa_ring must grow corpus under MaxMapFeedback: {growth:?}"
            );
        }
    }
    Ok(growth)
}

/// Run a deterministic coverage-guided `LibAFL` + `#[derive(Autarkie)]` campaign (`L110.O.2`, `L182.A`).
///
/// # Errors
/// Returns an error if the `LibAFL` executor fails to initialize.
///
/// # Panics
/// Panics if KV shift invariants fail or `MaxMapFeedback` corpus fails to grow.
pub fn run_fuzz_l110_kv_shift_and_swa_ring(
    seed: u64,
    iterations: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    let growth = run_fuzz_l110_kv_shift_and_swa_ring_with_growth(seed, iterations)?;
    Ok(growth.executions)
}
