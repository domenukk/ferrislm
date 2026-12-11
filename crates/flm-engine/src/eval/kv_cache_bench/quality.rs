//! Heavy-tailed quality metrics, 1,024-page needle retrieval, and cold-page / `FLMIKV1` benchmarks.

#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::{
    ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DType, Error, GqaRopeMode, HeadCount,
    Instant, LayerIdx, LayerPlan, MlpKind, ModelSpec, QuantScheme, ResidencyPolicy, Result,
    SparseCentroidMode, SparseKvMode, SparseKvPolicy,
    spec::{
        ActKind, DenseMlpSpec, Dims, GqaSpec, KdaSpec, MlpSpec, NormKind, NormSpec, RopeScaling,
        RopeSpec, RopeStyle,
    },
    wht_kv4_words_for_elements, wht_sketch_2bit_words_for_elements,
};
use flm_model::modules::sparse_kv::{
    CartridgeEligibilityError, CartridgeGlobalLayer, FINGERPRINT_BYTES, FlmKvCartridge,
    KvColdPageStore, SealedWhtKv4Page, SparseKvPageIndex, check_cartridge_eligibility,
};
use flm_ops::kernels::kv_precision::{pack_kv_q4_0_words, unpack_kv_q4_0_words};
use flm_quant::wht_kv::{
    WhtKeyDcMean, pack_wht_2bit_sketch_row, pack_wht_kv4_row, score_far_page_max,
    unpack_wht_kv4_row, wht_rotate_row_inplace,
};
use serde::{Deserialize, Serialize};

use super::{u64_to_f64, usize_to_f64};

const QUALITY_TOKENS: usize = 256;
const QUALITY_HEAD_DIM: usize = 128;
const QUALITY_QUERIES: usize = 16;
const QUALITY_WHT_BLOCK: usize = 128;
const QUALITY_PRNG_SEED: u64 = 0x5748_544B_5634_2026;
const OUTLIER_CHANNELS: [(usize, f32); 4] = [(0, 26.0), (17, 22.0), (64, 19.0), (99, 24.0)];
const KL_EPSILON: f64 = 1.0e-12;
const RATIO_FLOOR: f64 = 1.0e-15;

const NEEDLE_FAR_PAGES: usize = 1_024;
const NEEDLE_PAGE_TOKENS: usize = 64;
const NEEDLE_HEAD_DIM: usize = 128;
const NEEDLE_TEMPLATE_PAGES: usize = 16;
const NEEDLE_TARGET_PAGES: [usize; 3] = [102, 512, 921];
const NEEDLE_SALIENCE: f32 = 3.5;

const COLD_BENCH_KV_HEADS: usize = 2;
const COLD_BENCH_HEAD_DIM: usize = 128;
const COLD_BENCH_PAGE_TOKENS: usize = 64;
const COLD_BENCH_TOTAL_PAGES: usize = 8;
const COLD_BENCH_TOTAL_TOKENS: usize = COLD_BENCH_PAGE_TOKENS * COLD_BENCH_TOTAL_PAGES;
const BYTES_PER_MB_F64: f64 = 1_000_000.0;
const MICROS_PER_SEC_F64: f64 = 1_000_000.0;

/// Heavy-tailed + DC-biased quantization accuracy and 1,024-page needle retrieval metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvQualityReport {
    /// Mean softmax attention KL divergence of standard unrotated `Q4_0` vs `F32`.
    pub kl_q4_0: f64,
    /// Mean softmax attention KL divergence of `WHT-KV4` without DC-mean removal.
    pub kl_wht_no_dc: f64,
    /// Mean softmax attention KL divergence of `WHT-KV4` with DC-mean removal + 1-step LSQ.
    pub kl_wht_dc_lsq: f64,
    /// Improvement ratio `kl_q4_0 / kl_wht_dc_lsq`.
    pub kl_ratio_q4_over_wht_dc: f64,
    /// Reconstruction MSE of `Q4_0` keys vs `F32`.
    pub mse_q4_0: f64,
    /// Reconstruction MSE of `WHT-KV4` (DC + LSQ) keys vs `F32`.
    pub mse_wht_dc_lsq: f64,
    /// Improvement ratio `mse_q4_0 / mse_wht_dc_lsq`.
    pub mse_ratio_q4_over_wht_dc: f64,
    /// Attention KL divergence when double-quantizing `WHT-KV4` through `K3/V2` (motivating zero-double-quantization).
    pub kl_k3v2_double_quant: f64,
    /// 1-based retrieval ranks for planted needles at `10%`, `50%`, and `90%` depth across `1,024` far pages (`65,536` tokens).
    pub needle_ranks: [usize; 3],
}

/// Real cold-page tiering (`KvColdPageStore`) and `FLMIKV1` cartridge round-trip metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColdAndCartridgeReport {
    /// Whether OS page-cache bypass (`O_DIRECT` / `FILE_FLAG_NO_BUFFERING`) was active on the backing store.
    pub direct_io_active: bool,
    /// Measured cold-page write throughput in MB/s (`10^6 B/s`).
    pub write_mb_s: f64,
    /// Measured cold-page read throughput in MB/s (`10^6 B/s`).
    pub read_mb_s: f64,
    /// Number of cold-page reads serviced during verification.
    pub cold_fetches: u64,
    /// Final hot `WHT-KV4` bytes resident in RAM under tight `hot_budget_bytes`.
    pub hot_kv4_bytes: u64,
    /// Cumulative 4 KiB-aligned bytes spilled to cold storage.
    pub cold_spilled_bytes: u64,
    /// Serialized 4 KiB-aligned `FLMIKV1` cartridge size in bytes.
    pub cartridge_bytes: usize,
    /// `FlmKvCartridge::to_aligned_bytes` latency in microseconds.
    pub cartridge_encode_us: f64,
    /// `FlmKvCartridge::from_aligned_bytes` + `mount_into_sparse_indices` latency in microseconds.
    pub cartridge_mount_us: f64,
    /// Whether mounted `k_kv4_words`, `v_kv4_words`, and `sketches` matched bit-for-bit with zero double quantization.
    pub bit_exact_mount: bool,
    /// Whether `check_cartridge_eligibility` rejected a KDA hybrid `ModelSpec` loudly.
    pub kda_rejected_loudly: bool,
}

/// Deterministic `FLMIKV1` cartridge + 4 KiB cold-page slot payload used by browser OPFS verification.
#[derive(Debug, Clone)]
pub struct SampleCartridgeBundle {
    /// 4 KiB-aligned `FLMIKV1` binary cartridge bytes.
    pub cartridge_bytes: Vec<u8>,
    /// 4 KiB-aligned `FLMKVP01` cold-page slot bytes.
    pub cold_slot_bytes: Vec<u8>,
    /// Expected 64-bit FNV-1a checksum of the cold-page slot payload.
    pub cold_slot_checksum: u64,
}

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generates an approximately standard normal sample (`mean = 0, std ~= 1`) via Irwin-Hall (`sum_12 - 6`).
    fn next_normal_f32(&mut self) -> f32 {
        const INV_U24: f32 = 1.0 / 16_777_216.0;
        const TWO_POW_16: f32 = 65_536.0;
        let mut sum = 0.0_f32;
        for _ in 0..12 {
            // Top 24 bits of the draw, split into exactly representable 8-bit and 16-bit halves.
            let [hi, mid, lo, ..] = self.next_u64().to_be_bytes();
            let bits = f32::from(hi) * TWO_POW_16 + f32::from(u16::from_be_bytes([mid, lo]));
            sum += bits * INV_U24;
        }
        sum - 6.0
    }
}

const fn channel_dc_bias(dim_idx: usize) -> f32 {
    match dim_idx % 8 {
        0 => 3.6,
        1 => -2.9,
        2 => 2.1,
        3 => -1.7,
        4 => 1.4,
        5 => -0.9,
        6 => 0.7,
        _ => -0.5,
    }
}

fn channel_scale(dim_idx: usize) -> f32 {
    for (idx, mult) in OUTLIER_CHANNELS {
        if idx == dim_idx {
            return mult;
        }
    }
    1.0
}

fn compute_mse(reference: &[f32], approx: &[f32]) -> Result<f64> {
    if reference.len() != approx.len() || reference.is_empty() {
        return Err(Error::InvalidShape(
            "compute_mse requires equal non-empty slices".to_owned(),
        ));
    }
    let mut sum_sq = 0.0_f64;
    for (&r, &a) in reference.iter().zip(approx.iter()) {
        let diff = f64::from(r) - f64::from(a);
        sum_sq += diff * diff;
    }
    Ok(sum_sq / usize_to_f64(reference.len()))
}

fn softmax_probs(logits: &[f64]) -> Vec<f64> {
    let mut max_l = f64::NEG_INFINITY;
    for &x in logits {
        if x > max_l {
            max_l = x;
        }
    }
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0_f64;
    for &x in logits {
        let e = (x - max_l).exp();
        exps.push(e);
        sum += e;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for e in &mut exps {
        *e *= inv;
    }
    exps
}

fn mean_attention_kl(
    queries: &[f32],
    keys_ref: &[f32],
    keys_approx: &[f32],
    head_dim: usize,
) -> Result<f64> {
    if head_dim == 0 {
        return Err(Error::InvalidShape(
            "mean_attention_kl requires head_dim >= 1".to_owned(),
        ));
    }
    let num_tokens = keys_ref.len().div_euclid(head_dim);
    let num_queries = queries.len().div_euclid(head_dim);
    if num_tokens == 0 || num_queries == 0 {
        return Err(Error::InvalidShape(
            "mean_attention_kl requires non-empty queries and keys".to_owned(),
        ));
    }
    let scale = 1.0 / usize_to_f64(head_dim).sqrt();
    let mut logits_ref = vec![0.0_f64; num_tokens];
    let mut logits_approx = vec![0.0_f64; num_tokens];
    let mut total_kl = 0.0_f64;
    for q_row in queries.chunks_exact(head_dim) {
        for t in 0..num_tokens {
            let start = t * head_dim;
            let end = start + head_dim;
            let kr = keys_ref
                .get(start..end)
                .ok_or_else(|| Error::InvalidShape("keys_ref slice OOB".to_owned()))?;
            let ka = keys_approx
                .get(start..end)
                .ok_or_else(|| Error::InvalidShape("keys_approx slice OOB".to_owned()))?;
            let mut dot_r = 0.0_f64;
            let mut dot_a = 0.0_f64;
            for ((&qv, &rv), &av) in q_row.iter().zip(kr.iter()).zip(ka.iter()) {
                let qd = f64::from(qv);
                dot_r += qd * f64::from(rv);
                dot_a += qd * f64::from(av);
            }
            if let Some(slot) = logits_ref.get_mut(t) {
                *slot = dot_r * scale;
            }
            if let Some(slot) = logits_approx.get_mut(t) {
                *slot = dot_a * scale;
            }
        }
        let p_ref = softmax_probs(&logits_ref);
        let p_app = softmax_probs(&logits_approx);
        let mut kl = 0.0_f64;
        for (&pr, &pa) in p_ref.iter().zip(p_app.iter()) {
            let p_safe = pr.max(KL_EPSILON);
            let q_safe = pa.max(KL_EPSILON);
            kl += p_safe * (p_safe / q_safe).ln();
        }
        total_kl += kl.max(0.0);
    }
    Ok(total_kl / usize_to_f64(num_queries))
}

/// Simulates a uniform symmetric 3-bit (`[-4, 3]`) group-32 re-quantization pass (`K3` double-quant).
fn quantize_k3_block32(values: &[f32]) -> Vec<f32> {
    const BLOCK: usize = 32;
    const K3_MAX: f32 = 3.0;
    const K3_MIN: f32 = -4.0;
    let mut out = Vec::with_capacity(values.len());
    for block in values.chunks(BLOCK) {
        let mut max_abs = 0.0_f32;
        for &v in block {
            max_abs = max_abs.max(v.abs());
        }
        let scale = if max_abs > 0.0 { max_abs / K3_MAX } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for &v in block {
            let q = (v * inv).round().clamp(K3_MIN, K3_MAX);
            out.push(q * scale);
        }
    }
    out
}

fn run_needle_retrieval_1024_pages(rng: &mut SplitMix64) -> Result<[usize; 3]> {
    let sketch_words_per_tok = wht_sketch_2bit_words_for_elements(NEEDLE_HEAD_DIM);
    let page_sketch_words = NEEDLE_PAGE_TOKENS * sketch_words_per_tok;
    let mut templates = Vec::with_capacity(NEEDLE_TEMPLATE_PAGES);
    let mut row = vec![0.0_f32; NEEDLE_HEAD_DIM];
    for _ in 0..NEEDLE_TEMPLATE_PAGES {
        let mut page_words = vec![0_u32; page_sketch_words];
        for tok in 0..NEEDLE_PAGE_TOKENS {
            for slot in &mut row {
                *slot = rng.next_normal_f32() * 0.25;
            }
            let dst = page_words
                .get_mut(tok * sketch_words_per_tok..(tok + 1) * sketch_words_per_tok)
                .ok_or_else(|| Error::InvalidShape("needle template sketch OOB".to_owned()))?;
            pack_wht_2bit_sketch_row(&row, None, QUALITY_WHT_BLOCK, dst)
                .map_err(|err| Error::Compute(format!("needle template pack failed: {err}")))?;
        }
        templates.push(page_words);
    }

    let mut pages = Vec::with_capacity(NEEDLE_FAR_PAGES);
    for p in 0..NEEDLE_FAR_PAGES {
        let tmpl = templates
            .get(p % NEEDLE_TEMPLATE_PAGES)
            .ok_or_else(|| Error::InvalidShape("needle template index OOB".to_owned()))?;
        pages.push(tmpl.clone());
    }

    let mut needle_queries_rot = Vec::with_capacity(NEEDLE_TARGET_PAGES.len());
    for (idx, &target_page) in NEEDLE_TARGET_PAGES.iter().enumerate() {
        let mut needle = vec![0.0_f32; NEEDLE_HEAD_DIM];
        let mut norm_sq = 0.0_f32;
        for slot in &mut needle {
            let v = rng.next_normal_f32();
            *slot = v;
            norm_sq += v * v;
        }
        let inv_norm = NEEDLE_SALIENCE / norm_sq.sqrt().max(1.0e-6);
        for slot in &mut needle {
            *slot *= inv_norm;
        }
        let tok_slot = (idx * 17 + 9) % NEEDLE_PAGE_TOKENS;
        let page_buf = pages
            .get_mut(target_page)
            .ok_or_else(|| Error::InvalidShape("target needle page OOB".to_owned()))?;
        let dst = page_buf
            .get_mut(tok_slot * sketch_words_per_tok..(tok_slot + 1) * sketch_words_per_tok)
            .ok_or_else(|| Error::InvalidShape("target needle token OOB".to_owned()))?;
        pack_wht_2bit_sketch_row(&needle, None, QUALITY_WHT_BLOCK, dst)
            .map_err(|err| Error::Compute(format!("needle pack failed: {err}")))?;

        let mut q_rot = needle;
        wht_rotate_row_inplace(&mut q_rot, QUALITY_WHT_BLOCK)
            .map_err(|err| Error::Compute(format!("needle query WHT rotate failed: {err}")))?;
        needle_queries_rot.push(q_rot);
    }

    let mut ranks = [0usize; 3];
    for ((&target_page, q_rot), rank_slot) in NEEDLE_TARGET_PAGES
        .iter()
        .zip(needle_queries_rot.iter())
        .zip(ranks.iter_mut())
    {
        let mut scores = Vec::with_capacity(NEEDLE_FAR_PAGES);
        for page_words in &pages {
            let q_slice: &[f32] = q_rot.as_slice();
            let score = score_far_page_max(
                &[q_slice],
                page_words,
                sketch_words_per_tok,
                NEEDLE_PAGE_TOKENS,
            );
            scores.push(score);
        }
        let target_score = *scores
            .get(target_page)
            .ok_or_else(|| Error::InvalidShape("target score index OOB".to_owned()))?;
        let strictly_higher = scores.iter().filter(|&&s| s > target_score).count();
        *rank_slot = strictly_higher + 1;
    }
    Ok(ranks)
}

/// Evaluates heavy-tailed + DC-biased KL/MSE metrics and 1,024-page needle retrieval.
///
/// # Errors
///
/// Returns [`Error`] if quantization or scoring fails.
pub(crate) fn run_quality_suite() -> Result<KvQualityReport> {
    let mut rng = SplitMix64::new(QUALITY_PRNG_SEED);
    let mut keys = vec![0.0_f32; QUALITY_TOKENS * QUALITY_HEAD_DIM];
    for row in keys.as_chunks_mut::<QUALITY_HEAD_DIM>().0 {
        for (d, slot) in row.iter_mut().enumerate() {
            *slot = channel_dc_bias(d) + rng.next_normal_f32() * channel_scale(d);
        }
    }
    let mut queries = vec![0.0_f32; QUALITY_QUERIES * QUALITY_HEAD_DIM];
    for slot in &mut queries {
        *slot = rng.next_normal_f32() * 0.25;
    }

    let q4_words = pack_kv_q4_0_words(&keys);
    let keys_q4 = unpack_kv_q4_0_words(&q4_words, keys.len());

    let words_per_row = wht_kv4_words_for_elements(QUALITY_HEAD_DIM);
    let mut packed_row = vec![0_u32; words_per_row];
    let mut keys_wht_no_dc = vec![0.0_f32; keys.len()];
    for (src, dst) in keys
        .as_chunks::<QUALITY_HEAD_DIM>()
        .0
        .iter()
        .zip(keys_wht_no_dc.as_chunks_mut::<QUALITY_HEAD_DIM>().0)
    {
        pack_wht_kv4_row(src, None, QUALITY_WHT_BLOCK, &mut packed_row)
            .map_err(|err| Error::Compute(format!("quality WHT pack (no DC) failed: {err}")))?;
        unpack_wht_kv4_row(&packed_row, None, QUALITY_HEAD_DIM, QUALITY_WHT_BLOCK, dst)
            .map_err(|err| Error::Compute(format!("quality WHT unpack (no DC) failed: {err}")))?;
    }

    let dc_mean = WhtKeyDcMean::from_keys(&keys, QUALITY_HEAD_DIM)
        .map_err(|err| Error::Compute(format!("quality WhtKeyDcMean failed: {err}")))?;
    let mut keys_wht_dc = vec![0.0_f32; keys.len()];
    for (src, dst) in keys
        .as_chunks::<QUALITY_HEAD_DIM>()
        .0
        .iter()
        .zip(keys_wht_dc.as_chunks_mut::<QUALITY_HEAD_DIM>().0)
    {
        pack_wht_kv4_row(
            src,
            Some(dc_mean.as_slice()),
            QUALITY_WHT_BLOCK,
            &mut packed_row,
        )
        .map_err(|err| Error::Compute(format!("quality WHT pack (DC) failed: {err}")))?;
        unpack_wht_kv4_row(
            &packed_row,
            Some(dc_mean.as_slice()),
            QUALITY_HEAD_DIM,
            QUALITY_WHT_BLOCK,
            dst,
        )
        .map_err(|err| Error::Compute(format!("quality WHT unpack (DC) failed: {err}")))?;
    }

    let keys_k3_double_quant = quantize_k3_block32(&keys_wht_dc);

    let kl_q4_0 = mean_attention_kl(&queries, &keys, &keys_q4, QUALITY_HEAD_DIM)?;
    let kl_wht_no_dc = mean_attention_kl(&queries, &keys, &keys_wht_no_dc, QUALITY_HEAD_DIM)?;
    let kl_wht_dc_lsq = mean_attention_kl(&queries, &keys, &keys_wht_dc, QUALITY_HEAD_DIM)?;
    let kl_k3v2_double_quant =
        mean_attention_kl(&queries, &keys, &keys_k3_double_quant, QUALITY_HEAD_DIM)?;
    let mse_q4_0 = compute_mse(&keys, &keys_q4)?;
    let mse_wht_dc_lsq = compute_mse(&keys, &keys_wht_dc)?;

    let needle_ranks = run_needle_retrieval_1024_pages(&mut rng)?;

    Ok(KvQualityReport {
        kl_q4_0,
        kl_wht_no_dc,
        kl_wht_dc_lsq,
        kl_ratio_q4_over_wht_dc: kl_q4_0 / kl_wht_dc_lsq.max(RATIO_FLOOR),
        mse_q4_0,
        mse_wht_dc_lsq,
        mse_ratio_q4_over_wht_dc: mse_q4_0 / mse_wht_dc_lsq.max(RATIO_FLOOR),
        kl_k3v2_double_quant,
        needle_ranks,
    })
}

fn build_kda_hybrid_spec() -> ModelSpec {
    let attn_cfgs = vec![
        AttentionSpec::Kda(KdaSpec {
            num_heads: HeadCount::new(4),
            head_dim: 64,
            conv_kernel_size: 4,
            conv_dim: 256,
        }),
        AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(4),
            kv_heads: HeadCount::new(2),
            head_dim: 64,
            qkv_bias: false,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: GqaRopeMode::NoPositionalEncoding,
        }),
    ];
    let layers = vec![
        LayerPlan {
            layer_idx: LayerIdx::new(0),
            attention: AttentionKind::Kda,
            mlp: MlpKind::Dense,
            attn_cfg: CfgIdx::new(0),
            mlp_cfg: CfgIdx::new(0),
        },
        LayerPlan {
            layer_idx: LayerIdx::new(1),
            attention: AttentionKind::Gqa,
            mlp: MlpKind::Dense,
            attn_cfg: CfgIdx::new(1),
            mlp_cfg: CfgIdx::new(0),
        },
    ];
    ModelSpec {
        arch: ArchId::LLAMA4,
        dims: Dims {
            hidden_size: 256,
            vocab_size: 1_024,
            num_hidden_layers: layers.len(),
            max_position_embeddings: 8_192,
            tie_word_embeddings: false,
        },
        layers,
        attn_cfgs,
        mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
            intermediate: 512,
            act: ActKind::Swiglu,
        })],
        rope: RopeSpec {
            theta: 500_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            eps: 1.0e-5,
            kind: NormKind::RmsNorm,
        },
        quant: QuantScheme::Plain { dtype: DType::BF16 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::default(),
    }
}

fn build_populated_sparse_index(
    store: Arc<KvColdPageStore>,
    hot_budget_bytes: Option<u64>,
) -> Result<SparseKvPageIndex> {
    let policy = SparseKvPolicy {
        mode: SparseKvMode::WhtSketchTopK,
        page_tokens: Some(COLD_BENCH_PAGE_TOKENS),
        top_k_pages: Some(4),
        recent_window: COLD_BENCH_PAGE_TOKENS,
        anchor_tokens: COLD_BENCH_PAGE_TOKENS,
        centroids: SparseCentroidMode::Enabled,
        hot_budget_bytes,
    };
    let mut index = SparseKvPageIndex::new_gqa(
        0,
        policy,
        COLD_BENCH_KV_HEADS,
        COLD_BENCH_HEAD_DIM,
        None,
        Some(store),
    )?;
    let row_dim = COLD_BENCH_KV_HEADS * COLD_BENCH_HEAD_DIM;
    let mut rng = SplitMix64::new(QUALITY_PRNG_SEED ^ 0xA5A5_5A5A_1234_5678);
    let mut k_row = vec![0.0_f32; row_dim];
    let mut v_row = vec![0.0_f32; row_dim];
    for _ in 0..COLD_BENCH_TOTAL_TOKENS {
        for (ks, vs) in k_row.iter_mut().zip(v_row.iter_mut()) {
            *ks = rng.next_normal_f32() * 0.5;
            *vs = rng.next_normal_f32() * 0.5;
        }
        let sealed = index.append_gqa_token(&k_row, &v_row)?;
        tracing::trace!(?sealed, "cold bench token appended");
    }
    Ok(index)
}

/// Builds a deterministic 4 KiB-aligned `FLMIKV1` cartridge + `FLMKVP01` cold-page slot payload.
///
/// # Errors
///
/// Returns [`Error`] if index creation or cartridge/slot serialization fails.
pub fn build_sample_cartridge_bundle() -> Result<SampleCartridgeBundle> {
    let store = Arc::new(KvColdPageStore::in_memory());
    let index = build_populated_sparse_index(store, None)?;
    let global_layer = CartridgeGlobalLayer::from_sparse_index(&index)?;
    let first_page = global_layer
        .pages
        .first()
        .ok_or_else(|| Error::InvalidShape("sample cartridge missing page 0".to_owned()))?;
    let sealed_page = SealedWhtKv4Page {
        page_idx: first_page.page_idx,
        layer_idx: global_layer.layer_idx,
        token_count: first_page.token_count,
        k_kv4_words: first_page.k_kv4_words.clone(),
        v_kv4_words: first_page.v_kv4_words.clone(),
    };
    let (cold_slot_bytes, cold_slot_checksum) = KvColdPageStore::encode_slot(&sealed_page)?;
    let cartridge = FlmKvCartridge {
        model_fingerprint: [0x11; FINGERPRINT_BYTES],
        tokenizer_fingerprint: [0x22; FINGERPRINT_BYTES],
        content_hash: [0x33; FINGERPRINT_BYTES],
        total_tokens: u32::try_from(COLD_BENCH_TOTAL_TOKENS)
            .map_err(|err| Error::InvalidShape(format!("total_tokens overflow: {err}")))?,
        page_tokens: u32::try_from(COLD_BENCH_PAGE_TOKENS)
            .map_err(|err| Error::InvalidShape(format!("page_tokens overflow: {err}")))?,
        swa_window: 0,
        bos_stripped_tokens: 0,
        global_layers: vec![global_layer],
        swa_layers: Vec::new(),
    };
    let cartridge_bytes = cartridge.to_aligned_bytes()?;
    Ok(SampleCartridgeBundle {
        cartridge_bytes,
        cold_slot_bytes,
        cold_slot_checksum,
    })
}

/// Executes real cold-page tiering (`KvColdPageStore`) and `FLMIKV1` cartridge round-trip checks.
///
/// # Errors
///
/// Returns [`Error`] on store creation, spill/readback, or cartridge mount failure.
pub(crate) fn run_cold_and_cartridge_suite(
    cold_dir: Option<&str>,
) -> Result<ColdAndCartridgeReport> {
    #[cfg(not(target_arch = "wasm32"))]
    let (store, cleanup_path): (Arc<KvColdPageStore>, Option<std::path::PathBuf>) =
        if let Some(dir) = cold_dir {
            let dir_path = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&dir_path).map_err(|err| {
                Error::Compute(format!(
                    "failed to create cold_dir '{}': {err}",
                    dir_path.display()
                ))
            })?;
            let file_path = dir_path.join(format!(
                "l197_kv_cold_bench_{}.kvp",
                flm_common::Clock::now_epoch_ms()
            ));
            let s = Arc::new(KvColdPageStore::create_file(&file_path)?);
            (s, Some(file_path))
        } else {
            (Arc::new(KvColdPageStore::in_memory()), None)
        };
    #[cfg(target_arch = "wasm32")]
    let store: Arc<KvColdPageStore> = {
        if let Some(dir) = cold_dir {
            tracing::debug!(
                cold_dir = dir,
                "ignoring cold_dir on wasm32; using in-memory store"
            );
        }
        Arc::new(KvColdPageStore::in_memory())
    };

    let single_page_bytes = (COLD_BENCH_PAGE_TOKENS
        * wht_kv4_words_for_elements(COLD_BENCH_KV_HEADS * COLD_BENCH_HEAD_DIM)
        * 2
        * size_of::<u32>()) as u64;
    let tight_hot_budget = single_page_bytes.saturating_mul(2);

    let t_write = Instant::now();
    let index = build_populated_sparse_index(Arc::clone(&store), Some(tight_hot_budget))?;
    let write_secs = t_write.elapsed().as_secs_f64().max(1.0e-9);
    let write_stats = store.stats();
    let write_mb_s = (u64_to_f64(write_stats.bytes_written) / BYTES_PER_MB_F64) / write_secs;

    let t_read = Instant::now();
    let mut cold_slots = Vec::new();
    for page in index.sealed_pages() {
        if let Some(slot) = page.residency.cold_slot() {
            cold_slots.push(slot);
        }
    }
    for slot in &cold_slots {
        let fetched = store.read_page(*slot)?;
        if fetched.page_idx != slot.page_idx {
            return Err(Error::Compute(format!(
                "cold page_idx mismatch: got {}, expected {}",
                fetched.page_idx, slot.page_idx
            )));
        }
    }
    let read_secs = t_read.elapsed().as_secs_f64().max(1.0e-9);
    let read_stats = store.stats();
    let read_mb_s = (u64_to_f64(read_stats.bytes_read) / BYTES_PER_MB_F64) / read_secs;

    let model_fp = [0xA1; FINGERPRINT_BYTES];
    let tok_fp = [0xB2; FINGERPRINT_BYTES];
    let content_hash = [0xC3; FINGERPRINT_BYTES];
    let t_enc = Instant::now();
    let global_layer = CartridgeGlobalLayer::from_sparse_index(&index)?;
    let cartridge = FlmKvCartridge {
        model_fingerprint: model_fp,
        tokenizer_fingerprint: tok_fp,
        content_hash,
        total_tokens: u32::try_from(COLD_BENCH_TOTAL_TOKENS)
            .map_err(|err| Error::InvalidShape(format!("total_tokens overflow: {err}")))?,
        page_tokens: u32::try_from(COLD_BENCH_PAGE_TOKENS)
            .map_err(|err| Error::InvalidShape(format!("page_tokens overflow: {err}")))?,
        swa_window: 0,
        bos_stripped_tokens: 0,
        global_layers: vec![global_layer.clone()],
        swa_layers: Vec::new(),
    };
    let encoded = cartridge.to_aligned_bytes()?;
    let cartridge_encode_us = t_enc.elapsed().as_secs_f64() * MICROS_PER_SEC_F64;

    let mount_policy = SparseKvPolicy {
        mode: SparseKvMode::WhtSketchTopK,
        page_tokens: Some(COLD_BENCH_PAGE_TOKENS),
        top_k_pages: Some(4),
        recent_window: COLD_BENCH_PAGE_TOKENS,
        anchor_tokens: COLD_BENCH_PAGE_TOKENS,
        centroids: SparseCentroidMode::Enabled,
        hot_budget_bytes: None,
    };
    let mut targets = vec![SparseKvPageIndex::new_gqa(
        0,
        mount_policy,
        COLD_BENCH_KV_HEADS,
        COLD_BENCH_HEAD_DIM,
        None,
        None,
    )?];
    let t_mount = Instant::now();
    let decoded = FlmKvCartridge::from_aligned_bytes(&encoded)?;
    let receipt = decoded.mount_into_sparse_indices(&model_fp, &tok_fp, &mut targets)?;
    let cartridge_mount_us = t_mount.elapsed().as_secs_f64() * MICROS_PER_SEC_F64;

    let mounted_layer = targets
        .first()
        .ok_or_else(|| Error::InvalidShape("missing mounted sparse target".to_owned()))?;
    let rematerialized = CartridgeGlobalLayer::from_sparse_index(mounted_layer)?;
    let bit_exact_mount = receipt.mounted_pages == COLD_BENCH_TOTAL_PAGES
        && receipt.mounted_tokens == COLD_BENCH_TOTAL_TOKENS
        && rematerialized == global_layer;

    let kda_spec = build_kda_hybrid_spec();
    let kda_rejected_loudly = matches!(
        check_cartridge_eligibility(&kda_spec),
        Err(CartridgeEligibilityError::RecurrentLayerPresent {
            layer_idx: 0,
            kind: AttentionKind::Kda,
        })
    );

    let telemetry = index.telemetry();
    let final_stats = store.stats();

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(path) = cleanup_path
        && let Err(err) = std::fs::remove_file(&path)
    {
        tracing::warn!(path = %path.display(), error = %err, "failed to remove temporary cold bench file");
    }

    Ok(ColdAndCartridgeReport {
        direct_io_active: final_stats.direct_io_active,
        write_mb_s,
        read_mb_s,
        cold_fetches: final_stats.pages_read,
        hot_kv4_bytes: telemetry.hot_kv4_bytes,
        cold_spilled_bytes: telemetry.cold_spilled_bytes,
        cartridge_bytes: encoded.len(),
        cartridge_encode_us,
        cartridge_mount_us,
        bit_exact_mount,
        kda_rejected_loudly,
    })
}
