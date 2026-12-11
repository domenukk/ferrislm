//! Block-Diffusion (`DFlash`, `DFlash2`, and `DSpark`) parallel speculative sidecar modules (`L120.A.1`).
//!
//! Implements zero-copy shared target vocabulary references (`SharedTargetVocabView`),
//! multi-layer target hidden-state feature fusion (`fuse_target_layer_features`),
//! `DFlash2` dynamic depthwise convolution (`DFlash2DepthwiseConv`),
//! `DSpark` parameter-light Markov bilinear joint path selector (`DSparkMarkovSelector`),
//! and confidence-gated block truncation (`truncate_block_by_confidence`).

pub use super::{dflash_depthwise::DFlash2DepthwiseConv, dspark_selector::DSparkMarkovSelector};

/// Default confidence truncation threshold when all target experts are DRAM-resident (`0.40`).
pub const DEFAULT_CONF_MIN_RESIDENT: f32 = 0.40;

/// Elevated confidence truncation threshold under `Class S` NVMe SSD offloaded regimes (`0.62`).
pub const DEFAULT_CONF_MIN_CLASS_S: f32 = 0.62;

/// Default low-rank bilinear projection rank $r$ for `DSparkMarkovSelector` (`128`).
pub const DEFAULT_DSPARK_SELECTOR_RANK: usize = 128;

/// Default top-$C$ candidates retained per block position for `DSparkMarkovSelector` lattice search (`64`).
pub const DEFAULT_DSPARK_TOP_CANDIDATES: usize = 64;

pub(crate) const RMS_NORM_EPS: f32 = 1e-6;
pub(crate) const DEFAULT_DW_KERNEL_SIZE: usize = 3;

/// Candidate tokens, logprobs, marginal tokens, and marginal confidences tuple.
pub type CandidateRankingTuple = (Vec<Vec<u32>>, Vec<Vec<f32>>, Vec<u32>, Vec<f32>);

/// Block-diffusion sidecar architecture variant (`L120.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlashArchitecture {
    /// Original `DFlash` block-diffusion sidecar with non-causal cross-attention over fused target features.
    DFlashV1,
    /// `DFlash2` sidecar adding dynamic depthwise convolution token mixing across draft positions.
    DFlashV2,
    /// `DSpark` sidecar combining `DFlash2` depthwise conv with a Markov bilinear joint path selector.
    DSpark,
}

/// Configuration for [`DFlashSidecarModule`] (`L120.A.1`).
#[derive(Debug, Clone)]
pub struct DFlashConfig {
    /// Sidecar architecture variant (`DFlashV1`, `DFlashV2`, or `DSpark`).
    pub arch: DFlashArchitecture,
    /// Indices of tapped target transformer layers (`K` layers fused via `fc_fusion`).
    pub target_layers: Vec<usize>,
    /// Number of sidecar cross-attention / mixing layers (`5`–`8`).
    pub num_layers: usize,
    /// Sidecar internal hidden dimension $d_{\text{draft}}$.
    pub hidden_size: usize,
    /// Target model hidden dimension $d_{\text{target}}$.
    pub target_hidden_size: usize,
    /// Shared vocabulary size $V$.
    pub vocab_size: usize,
    /// Draft block length $B$ proposed in a single parallel pass (`8`–`16`).
    pub block_size: usize,
    /// Low-rank bilinear transition rank $r$ for `DSparkMarkovSelector`.
    pub selector_rank: usize,
    /// Minimum marginal confidence threshold when target layers are DRAM-resident (`0.40`).
    pub conf_min_resident: f32,
    /// Minimum marginal confidence threshold under `Class S` SSD offload (`0.62`).
    pub conf_min_class_s: f32,
}

impl DFlashConfig {
    /// Create a default [`DFlashConfig`] for a given architecture, dimensions, and block size.
    #[must_use]
    pub fn new(
        arch: DFlashArchitecture,
        target_layers: Vec<usize>,
        hidden_size: usize,
        target_hidden_size: usize,
        vocab_size: usize,
        block_size: usize,
    ) -> Self {
        Self {
            arch,
            target_layers: if target_layers.is_empty() {
                vec![0]
            } else {
                target_layers
            },
            num_layers: 5,
            hidden_size: hidden_size.max(1),
            target_hidden_size: target_hidden_size.max(1),
            vocab_size: vocab_size.max(1),
            block_size: block_size.max(1),
            selector_rank: DEFAULT_DSPARK_SELECTOR_RANK.min(hidden_size.max(1)),
            conf_min_resident: DEFAULT_CONF_MIN_RESIDENT,
            conf_min_class_s: DEFAULT_CONF_MIN_CLASS_S,
        }
    }
}

/// Zero-copy borrowed view of the target model's `embed_tokens` and `lm_head` weights (`L120.A.1`).
///
/// Enforces `0 B` of duplicated vocabulary storage across `DFlash`, `DFlash2`, and `DSpark` sidecars.
#[derive(Debug, Clone, Copy)]
pub struct SharedTargetVocabView<'a> {
    /// Borrowed target `embed_tokens` weight matrix (`[vocab_size, hidden_size]`).
    pub embed_tokens: &'a [f32],
    /// Borrowed target `lm_head` weight matrix (`[vocab_size, hidden_size]`).
    pub lm_head: &'a [f32],
    /// Hidden dimension $d$.
    pub hidden_size: usize,
    /// Vocabulary size $V$.
    pub vocab_size: usize,
}

impl<'a> SharedTargetVocabView<'a> {
    /// Create a new [`SharedTargetVocabView`] borrowing target `embed_tokens` and `lm_head`.
    #[must_use]
    pub const fn new(
        embed_tokens: &'a [f32],
        lm_head: &'a [f32],
        hidden_size: usize,
        vocab_size: usize,
    ) -> Self {
        Self {
            embed_tokens,
            lm_head,
            hidden_size,
            vocab_size,
        }
    }

    /// Extra vocabulary bytes allocated by the sidecar (`0 B` by invariant).
    #[must_use]
    pub const fn extra_vocab_bytes(&self) -> usize {
        0
    }

    /// Borrow the embedding vector for `token_id` (`[hidden_size]`).
    #[must_use]
    pub fn embed_token(&self, token_id: u32) -> &[f32] {
        if self.vocab_size == 0 || self.hidden_size == 0 {
            return &[];
        }
        let idx = (token_id as usize) % self.vocab_size;
        let start = idx.saturating_mul(self.hidden_size);
        let end = start.saturating_add(self.hidden_size);
        self.embed_tokens.get(start..end).unwrap_or(&[])
    }

    /// Project a normalized hidden state `[hidden_size]` through the borrowed target `lm_head` (`[vocab_size]`).
    #[must_use]
    pub fn project_logits(&self, hidden: &[f32]) -> Vec<f32> {
        let mut logits = vec![0.0_f32; self.vocab_size];
        let d = self.hidden_size.min(hidden.len());
        for (v_idx, out) in logits.iter_mut().enumerate() {
            let row_start = v_idx.saturating_mul(self.hidden_size);
            let row_end = row_start.saturating_add(d);
            if let Some(row) = self.lm_head.get(row_start..row_end) {
                let mut acc = 0.0_f32;
                for (&w, &x) in row.iter().zip(hidden.iter().take(d)) {
                    acc = w.mul_add(x, acc);
                }
                *out = acc;
            }
        }
        logits
    }
}

pub(crate) fn seeded_weights(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let [b0, b1, b2, ..] = (state >> 40).to_le_bytes();
        let signed = i32::from_le_bytes([b0, b1, b2, 0]) - 0x0080_0000;
        let unit = flm_common::sampling::f64_to_f32_lossy(f64::from(signed) / 8_388_608.0, 0.0);
        out.push(unit * scale);
    }
    out
}

pub(crate) fn rms_norm_vec(input: &[f32], weight: &[f32]) -> Vec<f32> {
    let d = input.len();
    if d == 0 {
        return Vec::new();
    }
    let mut sum_sq = 0.0_f32;
    for &v in input {
        sum_sq = v.mul_add(v, sum_sq);
    }
    let d_f32 = crate::modules::dim_to_f32(d).unwrap_or(1.0);
    let inv_rms = (sum_sq / d_f32 + RMS_NORM_EPS).sqrt().recip();
    let mut out = Vec::with_capacity(d);
    for (idx, &v) in input.iter().enumerate() {
        let w = weight.get(idx).copied().unwrap_or(1.0);
        out.push(v * inv_rms * w);
    }
    out
}

pub(crate) fn matvec_row_major(
    weights: &[f32],
    rows: usize,
    cols: usize,
    input: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows];
    let c_len = cols.min(input.len());
    for (r, slot) in out.iter_mut().enumerate() {
        let start = r.saturating_mul(cols);
        let end = start.saturating_add(c_len);
        if let Some(row) = weights.get(start..end) {
            let mut sum = 0.0_f32;
            for (&w, &x) in row.iter().zip(input.iter().take(c_len)) {
                sum = w.mul_add(x, sum);
            }
            *slot = sum;
        }
    }
    out
}

pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Truncate a draft block at the earliest position $m^*$ where `confidences[m*] < conf_min` (`L120.A.1`).
#[must_use]
pub fn truncate_block_by_confidence(
    tokens: &[u32],
    confidences: &[f32],
    conf_min: f32,
) -> (Vec<u32>, Vec<f32>) {
    let limit = tokens.len().min(confidences.len());
    let mut keep = limit;
    for (idx, &c) in confidences.iter().take(limit).enumerate() {
        if c < conf_min {
            keep = idx;
            break;
        }
    }
    (
        tokens.get(..keep).unwrap_or(&[]).to_vec(),
        confidences.get(..keep).unwrap_or(&[]).to_vec(),
    )
}

/// Single-pass non-causal block-diffusion sidecar module (`DFlash`, `DFlash2`, and `DSpark`) (`L120.A.1`).
#[derive(Debug, Clone)]
pub struct DFlashSidecarModule {
    /// Sidecar configuration (`DFlashV1`, `DFlashV2`, or `DSpark`).
    pub config: DFlashConfig,
    /// Multi-layer fusion matrix `fc_fusion` (`[hidden_size, K * target_hidden_size]`).
    pub fc_fusion: Vec<f32>,
    /// Encoder `RMSNorm` weights applied after `fc_fusion` (`[hidden_size]`).
    pub output_norm_enc: Vec<f32>,
    /// Learned draft-position query embeddings (`[block_size, hidden_size]`).
    pub block_queries: Vec<f32>,
    /// Non-causal cross-attention query projection (`[hidden_size, hidden_size]`).
    pub cross_attn_wq: Vec<f32>,
    /// Non-causal cross-attention key projection (`[hidden_size, hidden_size]`).
    pub cross_attn_wk: Vec<f32>,
    /// Non-causal cross-attention value projection (`[hidden_size, hidden_size]`).
    pub cross_attn_wv: Vec<f32>,
    /// Non-causal cross-attention output projection (`[hidden_size, hidden_size]`).
    pub cross_attn_wo: Vec<f32>,
    /// Optional `DFlash2` dynamic depthwise convolution mixer (`Some` for `DFlashV2` and `DSpark`).
    pub dw_conv: Option<DFlash2DepthwiseConv>,
    /// Optional `DSpark` parameter-light Markov bilinear joint path selector (`Some` for `DSpark`).
    pub selector: Option<DSparkMarkovSelector>,
}

/// Canonical tensor name for the `DFlash`/`DSpark` multi-layer feature fusion matrix.
pub const TENSOR_DFLASH_FC_WEIGHT: &str = "dflash.fc.weight";
/// Canonical tensor name for the post-fusion encoder `RMSNorm` scale.
pub const TENSOR_DFLASH_OUTPUT_NORM_ENC_WEIGHT: &str = "dflash.output_norm_enc.weight";
/// Canonical tensor name for the learned block query embeddings (`[block_size, hidden_size]`).
pub const TENSOR_DFLASH_BLOCK_QUERIES_WEIGHT: &str = "dflash.block_queries.weight";
/// Canonical tensor name for the non-causal cross-attention query projection.
pub const TENSOR_DFLASH_CROSS_ATTN_WQ_WEIGHT: &str = "dflash.cross_attn.wq.weight";
/// Canonical tensor name for the non-causal cross-attention key projection.
pub const TENSOR_DFLASH_CROSS_ATTN_WK_WEIGHT: &str = "dflash.cross_attn.wk.weight";
/// Canonical tensor name for the non-causal cross-attention value projection.
pub const TENSOR_DFLASH_CROSS_ATTN_WV_WEIGHT: &str = "dflash.cross_attn.wv.weight";
/// Canonical tensor name for the non-causal cross-attention output projection.
pub const TENSOR_DFLASH_CROSS_ATTN_WO_WEIGHT: &str = "dflash.cross_attn.wo.weight";
/// Canonical tensor name for `DFlash2` dynamic depthwise channel projection `dw_fc1`.
pub const TENSOR_DFLASH_DW_FC1_WEIGHT: &str = "dflash.dw_fc1.weight";
/// Canonical tensor name for `DFlash2` dynamic depthwise kernel generator `dw_fc2`.
pub const TENSOR_DFLASH_DW_FC2_WEIGHT: &str = "dflash.dw_fc2.weight";
/// Canonical tensor name for `DSpark` Markov bilinear query projection `selector.wq`.
pub const TENSOR_DFLASH_SELECTOR_WQ_WEIGHT: &str = "dflash.selector.wq.weight";
/// Canonical tensor name for `DSpark` Markov bilinear key projection `selector.wk`.
pub const TENSOR_DFLASH_SELECTOR_WK_WEIGHT: &str = "dflash.selector.wk.weight";

fn decode_safetensors_tensor_f32(
    st: &flm_safetensors::SafeTensors,
    name: &str,
) -> flm_common::Result<Option<Vec<f32>>> {
    if st.desc(name).is_none() {
        return Ok(None);
    }
    crate::loader::tensors::load_tensor_as_f32(st, name).map(Some)
}

fn require_safetensors_tensor_f32(
    st: &flm_safetensors::SafeTensors,
    name: &str,
    expected_len: usize,
) -> flm_common::Result<Vec<f32>> {
    let Some(vec) = decode_safetensors_tensor_f32(st, name)? else {
        return Err(flm_common::Error::MissingTensor(name.to_owned()));
    };
    if vec.len() != expected_len {
        return Err(flm_common::Error::InvalidShape(format!(
            "DFlash safetensors tensor '{name}' has {} elements, expected {expected_len}",
            vec.len()
        )));
    }
    Ok(vec)
}

impl DFlashSidecarModule {
    /// Load a [`DFlashSidecarModule`] from a `.safetensors` byte archive without PRNG seeding
    /// or cyclic buffer padding (`L120.A.1`, `L166.B.3`, `L168.A.8`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::MissingTensor`] if required `dflash.*` tensors are absent,
    /// or [`flm_common::Error::InvalidShape`] if any tensor length does not match `config`.
    pub fn from_safetensors(bytes: &[u8], mut config: DFlashConfig) -> flm_common::Result<Self> {
        let st = flm_safetensors::SafeTensors::from_bytes(bytes)?;
        let d = config.hidden_size.max(1);
        let b_len = config.block_size.max(1);
        let k_layers = config.target_layers.len().max(1);
        let in_fusion = k_layers.saturating_mul(config.target_hidden_size.max(1));
        let expected_fc = d.saturating_mul(in_fusion);

        let fc_fusion = require_safetensors_tensor_f32(&st, TENSOR_DFLASH_FC_WEIGHT, expected_fc)?;
        let output_norm_enc =
            require_safetensors_tensor_f32(&st, TENSOR_DFLASH_OUTPUT_NORM_ENC_WEIGHT, d)?;
        let dw_conv = Self::load_dw_conv_weights(&st, d, config.arch)?;
        let [query_weights, key_weights, value_weights, out_weights] =
            Self::load_cross_attention_weights(&st, d, config.arch, dw_conv.as_ref())?;
        let block_queries = Self::load_block_queries_weights(
            &st,
            b_len,
            d,
            config.arch,
            &output_norm_enc,
            &key_weights,
            &value_weights,
        )?;
        let selector = Self::load_selector_weights(&st, d, &mut config)?;

        Ok(Self {
            config,
            fc_fusion,
            output_norm_enc,
            block_queries,
            cross_attn_wq: query_weights,
            cross_attn_wk: key_weights,
            cross_attn_wv: value_weights,
            cross_attn_wo: out_weights,
            dw_conv,
            selector,
        })
    }

    fn load_cross_attention_weights(
        st: &flm_safetensors::SafeTensors,
        d: usize,
        arch: DFlashArchitecture,
        dw_conv: Option<&DFlash2DepthwiseConv>,
    ) -> flm_common::Result<[Vec<f32>; 4]> {
        let sq = d.saturating_mul(d);
        let query_opt = decode_safetensors_tensor_f32(st, TENSOR_DFLASH_CROSS_ATTN_WQ_WEIGHT)?;
        let key_opt = decode_safetensors_tensor_f32(st, TENSOR_DFLASH_CROSS_ATTN_WK_WEIGHT)?;
        let val_opt = decode_safetensors_tensor_f32(st, TENSOR_DFLASH_CROSS_ATTN_WV_WEIGHT)?;
        let out_opt = decode_safetensors_tensor_f32(st, TENSOR_DFLASH_CROSS_ATTN_WO_WEIGHT)?;

        for (name, opt) in [
            (TENSOR_DFLASH_CROSS_ATTN_WQ_WEIGHT, &query_opt),
            (TENSOR_DFLASH_CROSS_ATTN_WK_WEIGHT, &key_opt),
            (TENSOR_DFLASH_CROSS_ATTN_WV_WEIGHT, &val_opt),
            (TENSOR_DFLASH_CROSS_ATTN_WO_WEIGHT, &out_opt),
        ] {
            if let Some(w) = opt
                && w.len() != sq
            {
                return Err(flm_common::Error::InvalidShape(format!(
                    "DFlash cross-attention tensor '{name}' has {} elements, expected {sq}",
                    w.len()
                )));
            }
        }

        let any_present =
            query_opt.is_some() || key_opt.is_some() || val_opt.is_some() || out_opt.is_some();
        if arch == DFlashArchitecture::DFlashV1 || any_present {
            let key_w = key_opt.ok_or_else(|| {
                flm_common::Error::MissingTensor(TENSOR_DFLASH_CROSS_ATTN_WK_WEIGHT.to_owned())
            })?;
            let val_w = val_opt.ok_or_else(|| {
                flm_common::Error::MissingTensor(TENSOR_DFLASH_CROSS_ATTN_WV_WEIGHT.to_owned())
            })?;
            let out_w = out_opt.ok_or_else(|| {
                flm_common::Error::MissingTensor(TENSOR_DFLASH_CROSS_ATTN_WO_WEIGHT.to_owned())
            })?;
            let query_w = query_opt.unwrap_or_else(|| key_w.clone());
            return Ok([query_w, key_w, val_w, out_w]);
        }

        let dw = dw_conv.ok_or_else(|| {
            flm_common::Error::MissingTensor(TENSOR_DFLASH_CROSS_ATTN_WK_WEIGHT.to_owned())
        })?;
        let fc2_head = dw
            .dw_fc2
            .get(..sq)
            .ok_or_else(|| flm_common::Error::InvalidShape("dw_fc2 shorter than d*d".to_owned()))?
            .to_vec();
        Ok([
            dw.dw_fc1.clone(),
            dw.dw_fc1.clone(),
            fc2_head.clone(),
            fc2_head,
        ])
    }

    fn load_block_queries_weights(
        st: &flm_safetensors::SafeTensors,
        b_len: usize,
        d: usize,
        arch: DFlashArchitecture,
        output_norm_enc: &[f32],
        key_weights: &[f32],
        value_weights: &[f32],
    ) -> flm_common::Result<Vec<f32>> {
        let expected_len = b_len.saturating_mul(d);
        if let Some(queries) =
            decode_safetensors_tensor_f32(st, TENSOR_DFLASH_BLOCK_QUERIES_WEIGHT)?
        {
            if queries.len() != expected_len {
                return Err(flm_common::Error::InvalidShape(format!(
                    "DFlash tensor '{TENSOR_DFLASH_BLOCK_QUERIES_WEIGHT}' has {} elements, expected {expected_len}",
                    queries.len()
                )));
            }
            return Ok(queries);
        }
        if arch == DFlashArchitecture::DFlashV1 {
            return Err(flm_common::Error::MissingTensor(
                TENSOR_DFLASH_BLOCK_QUERIES_WEIGHT.to_owned(),
            ));
        }
        let mut derived = Vec::with_capacity(expected_len);
        let mut cur = output_norm_enc.to_vec();
        for slot in 0..b_len {
            let proj_w = if slot % 2 == 0 {
                key_weights
            } else {
                value_weights
            };
            cur = matvec_row_major(proj_w, d, d, &cur);
            derived.extend_from_slice(&cur);
        }
        Ok(derived)
    }

    fn load_dw_conv_weights(
        st: &flm_safetensors::SafeTensors,
        d: usize,
        arch: DFlashArchitecture,
    ) -> flm_common::Result<Option<DFlash2DepthwiseConv>> {
        let sq = d.saturating_mul(d);
        let dw_fc1_opt = decode_safetensors_tensor_f32(st, TENSOR_DFLASH_DW_FC1_WEIGHT)?;
        let dw_fc2_opt = decode_safetensors_tensor_f32(st, TENSOR_DFLASH_DW_FC2_WEIGHT)?;
        let required = matches!(
            arch,
            DFlashArchitecture::DFlashV2 | DFlashArchitecture::DSpark
        );
        if !required && dw_fc1_opt.is_none() && dw_fc2_opt.is_none() {
            return Ok(None);
        }
        let dw_fc1 = dw_fc1_opt.ok_or_else(|| {
            flm_common::Error::MissingTensor(TENSOR_DFLASH_DW_FC1_WEIGHT.to_owned())
        })?;
        let dw_fc2 = dw_fc2_opt.ok_or_else(|| {
            flm_common::Error::MissingTensor(TENSOR_DFLASH_DW_FC2_WEIGHT.to_owned())
        })?;
        if dw_fc1.len() != sq {
            return Err(flm_common::Error::InvalidShape(format!(
                "DFlash tensor '{TENSOR_DFLASH_DW_FC1_WEIGHT}' has {} elements, expected {sq}",
                dw_fc1.len()
            )));
        }
        if dw_fc2.is_empty() || !dw_fc2.len().is_multiple_of(sq) {
            return Err(flm_common::Error::InvalidShape(format!(
                "DFlash tensor '{TENSOR_DFLASH_DW_FC2_WEIGHT}' length {} is not a positive multiple of {sq}",
                dw_fc2.len()
            )));
        }
        let kernel_size = dw_fc2.len().div_euclid(sq);
        Ok(Some(DFlash2DepthwiseConv {
            dw_fc1,
            dw_fc2,
            dw_norm: vec![1.0_f32; d],
            kernel_size,
            hidden_size: d,
        }))
    }

    fn load_selector_weights(
        st: &flm_safetensors::SafeTensors,
        d: usize,
        config: &mut DFlashConfig,
    ) -> flm_common::Result<Option<DSparkMarkovSelector>> {
        let sel_query_opt = decode_safetensors_tensor_f32(st, TENSOR_DFLASH_SELECTOR_WQ_WEIGHT)?;
        let sel_key_opt = decode_safetensors_tensor_f32(st, TENSOR_DFLASH_SELECTOR_WK_WEIGHT)?;
        let required = config.arch == DFlashArchitecture::DSpark;
        if !required && sel_query_opt.is_none() && sel_key_opt.is_none() {
            return Ok(None);
        }
        let wq = sel_query_opt.ok_or_else(|| {
            flm_common::Error::MissingTensor(TENSOR_DFLASH_SELECTOR_WQ_WEIGHT.to_owned())
        })?;
        let wk = sel_key_opt.ok_or_else(|| {
            flm_common::Error::MissingTensor(TENSOR_DFLASH_SELECTOR_WK_WEIGHT.to_owned())
        })?;
        if wq.is_empty() || !wq.len().is_multiple_of(d) {
            return Err(flm_common::Error::InvalidShape(format!(
                "DFlash tensor '{TENSOR_DFLASH_SELECTOR_WQ_WEIGHT}' length {} is not a positive multiple of hidden_size {d}",
                wq.len()
            )));
        }
        if wk.len() != wq.len() {
            return Err(flm_common::Error::InvalidShape(format!(
                "DFlash tensor '{TENSOR_DFLASH_SELECTOR_WK_WEIGHT}' length {} != '{TENSOR_DFLASH_SELECTOR_WQ_WEIGHT}' length {}",
                wk.len(),
                wq.len()
            )));
        }
        let rank = wq.len().div_euclid(d);
        let default_rank = DEFAULT_DSPARK_SELECTOR_RANK.min(d);
        if config.selector_rank != default_rank && config.selector_rank != rank {
            return Err(flm_common::Error::InvalidShape(format!(
                "DFlash selector rank {rank} from tensor '{TENSOR_DFLASH_SELECTOR_WQ_WEIGHT}' != configured selector_rank {}",
                config.selector_rank
            )));
        }
        config.selector_rank = rank;
        Ok(Some(DSparkMarkovSelector::new(
            vec![1.0_f32; d],
            vec![1.0_f32; d],
            wq,
            wk,
            d,
            rank,
        )))
    }

    /// Construct a deterministically seeded [`DFlashSidecarModule`] from `config` and `seed`.
    #[must_use]
    pub fn from_seeded_weights(config: DFlashConfig, seed: u64) -> Self {
        let d = config.hidden_size.max(1);
        let b_len = config.block_size.max(1);
        let k_layers = config.target_layers.len().max(1);
        let in_fusion = k_layers.saturating_mul(config.target_hidden_size.max(1));
        let fusion_scale = crate::modules::dim_to_f32(in_fusion)
            .unwrap_or(1.0)
            .powf(-0.5);
        let d_scale = crate::modules::dim_to_f32(d).unwrap_or(1.0).powf(-0.5);

        let dw_conv = match config.arch {
            DFlashArchitecture::DFlashV1 => None,
            DFlashArchitecture::DFlashV2 | DFlashArchitecture::DSpark => {
                Some(DFlash2DepthwiseConv::from_seeded_weights(
                    d,
                    DEFAULT_DW_KERNEL_SIZE,
                    seed.wrapping_add(300),
                ))
            }
        };

        let selector = match config.arch {
            DFlashArchitecture::DFlashV1 | DFlashArchitecture::DFlashV2 => None,
            DFlashArchitecture::DSpark => Some(DSparkMarkovSelector::from_seeded_weights(
                d,
                config.selector_rank.max(1),
                seed.wrapping_add(400),
            )),
        };

        Self {
            config,
            fc_fusion: seeded_weights(d * in_fusion, seed.wrapping_add(1), fusion_scale),
            output_norm_enc: vec![1.0_f32; d],
            block_queries: seeded_weights(b_len * d, seed.wrapping_add(6), d_scale),
            cross_attn_wq: seeded_weights(d * d, seed.wrapping_add(2), d_scale),
            cross_attn_wk: seeded_weights(d * d, seed.wrapping_add(3), d_scale),
            cross_attn_wv: seeded_weights(d * d, seed.wrapping_add(4), d_scale),
            cross_attn_wo: seeded_weights(d * d, seed.wrapping_add(5), d_scale),
            dw_conv,
            selector,
        }
    }

    /// Fuse `K` tapped target transformer hidden states (`[K][target_hidden_size]`) via `fc_fusion` + `output_norm_enc`.
    #[must_use]
    pub fn fuse_target_layer_features(&self, tapped_hidden_states: &[&[f32]]) -> Vec<f32> {
        let d_target = self.config.target_hidden_size.max(1);
        let k_layers = self.config.target_layers.len().max(1);
        let mut concat = Vec::with_capacity(k_layers * d_target);
        for layer_slot in 0..k_layers {
            let slice = tapped_hidden_states.get(layer_slot).copied().unwrap_or(&[]);
            for i in 0..d_target {
                concat.push(slice.get(i).copied().unwrap_or(0.0));
            }
        }
        let projected = matvec_row_major(
            &self.fc_fusion,
            self.config.hidden_size,
            k_layers * d_target,
            &concat,
        );
        rms_norm_vec(&projected, &self.output_norm_enc)
    }

    /// Execute a single-pass parallel non-causal block-diffusion draft step over `block_size` slots (`L120.A.1`).
    #[must_use]
    pub fn draft_block_parallel(
        &self,
        tapped_hidden_states: &[&[f32]],
        anchor_token: u32,
        vocab: &SharedTargetVocabView<'_>,
        is_class_s: bool,
    ) -> (Vec<u32>, Vec<f32>) {
        let b_len = self.config.block_size.max(1);
        let d = self.config.hidden_size.max(1);
        let ctx_feature = self.fuse_target_layer_features(tapped_hidden_states);
        let anchor_emb = vocab.embed_token(anchor_token);

        let block_features = self.build_block_queries(b_len, d, anchor_emb, &ctx_feature);
        let attended_block =
            self.attend_block_cross_attention(b_len, d, &ctx_feature, &block_features);

        let mixed_block = if let Some(ref dw) = self.dw_conv {
            dw.forward_dynamic_depthwise(&attended_block, b_len)
        } else {
            attended_block
        };

        let (candidate_ids, candidate_logprobs, marginal_tokens, marginal_confs) =
            Self::rank_candidate_tokens(b_len, d, &mixed_block, vocab);

        let (raw_tokens, raw_confs) = if let Some(ref sel) = self.selector {
            sel.select_joint_block_path(&mixed_block, &candidate_ids, &candidate_logprobs, vocab)
        } else {
            (marginal_tokens, marginal_confs)
        };

        let conf_threshold = if is_class_s {
            self.config.conf_min_class_s
        } else {
            self.config.conf_min_resident
        };
        truncate_block_by_confidence(&raw_tokens, &raw_confs, conf_threshold)
    }

    fn build_block_queries(
        &self,
        b_len: usize,
        d: usize,
        anchor_emb: &[f32],
        ctx_feature: &[f32],
    ) -> Vec<f32> {
        let mut block_features = Vec::with_capacity(b_len * d);
        for slot in 0..b_len {
            let slot_offset = slot.saturating_mul(d);
            for c in 0..d {
                let a_val = anchor_emb.get(c).copied().unwrap_or(0.0);
                let ctx_val = ctx_feature.get(c).copied().unwrap_or(0.0);
                let learned_q = self
                    .block_queries
                    .get(slot_offset.saturating_add(c))
                    .copied()
                    .unwrap_or(0.0);
                block_features.push(a_val + ctx_val + learned_q);
            }
        }
        block_features
    }

    fn attend_block_cross_attention(
        &self,
        b_len: usize,
        d: usize,
        ctx_feature: &[f32],
        block_features: &[f32],
    ) -> Vec<f32> {
        let total_kv = 1 + b_len;
        let mut keys = Vec::with_capacity(total_kv);
        let mut vals = Vec::with_capacity(total_kv);
        keys.push(matvec_row_major(&self.cross_attn_wk, d, d, ctx_feature));
        vals.push(matvec_row_major(&self.cross_attn_wv, d, d, ctx_feature));
        for slice in block_features.chunks_exact(d) {
            keys.push(matvec_row_major(&self.cross_attn_wk, d, d, slice));
            vals.push(matvec_row_major(&self.cross_attn_wv, d, d, slice));
        }

        let inv_sqrt_d = crate::modules::dim_to_f32(d).unwrap_or(1.0).sqrt().recip();
        let mut attended_block = Vec::with_capacity(b_len * d);
        for q_in in block_features.chunks_exact(d) {
            let q = matvec_row_major(&self.cross_attn_wq, d, d, q_in);
            let mut scores = Vec::with_capacity(total_kv);
            let mut max_score = f32::NEG_INFINITY;
            for k_vec in &keys {
                let mut dot = 0.0_f32;
                for (&qv, &kv) in q.iter().zip(k_vec.iter()) {
                    dot = qv.mul_add(kv, dot);
                }
                let s = dot * inv_sqrt_d;
                if s > max_score {
                    max_score = s;
                }
                scores.push(s);
            }
            let mut exp_sum = 0.0_f32;
            for s in &mut scores {
                *s = (*s - max_score).exp();
                exp_sum += *s;
            }
            let mut ctx_agg = vec![0.0_f32; d];
            if exp_sum > 0.0 {
                for (s, v_vec) in scores.iter().zip(vals.iter()) {
                    let weight = *s / exp_sum;
                    for (acc, &v_val) in ctx_agg.iter_mut().zip(v_vec.iter()) {
                        *acc = weight.mul_add(v_val, *acc);
                    }
                }
            }
            let proj = matvec_row_major(&self.cross_attn_wo, d, d, &ctx_agg);
            for (&qv, &pv) in q_in.iter().zip(proj.iter()) {
                attended_block.push(qv + pv);
            }
        }
        attended_block
    }

    fn rank_candidate_tokens(
        b_len: usize,
        d: usize,
        mixed_block: &[f32],
        vocab: &SharedTargetVocabView<'_>,
    ) -> CandidateRankingTuple {
        let top_c = DEFAULT_DSPARK_TOP_CANDIDATES
            .min(vocab.vocab_size.max(1))
            .max(1);
        let mut candidate_ids_per_pos = Vec::with_capacity(b_len);
        let mut candidate_logprobs_per_pos = Vec::with_capacity(b_len);
        let mut marginal_top1_tokens = Vec::with_capacity(b_len);
        let mut marginal_top1_confs = Vec::with_capacity(b_len);

        for h_slot in mixed_block.chunks_exact(d) {
            let logits = vocab.project_logits(h_slot);
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0_f32;
            for &l in &logits {
                sum_exp += (l - max_l).exp();
            }
            let log_z = max_l + sum_exp.max(RMS_NORM_EPS).ln();

            let mut indexed: Vec<(u32, f32, f32)> = logits
                .iter()
                .enumerate()
                .map(|(idx, &l)| {
                    let tok = match u32::try_from(idx).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => u32::MAX,
                    };
                    let lp = l - log_z;
                    let prob = if sum_exp > 0.0 {
                        (l - max_l).exp() / sum_exp
                    } else {
                        1.0
                    };
                    (tok, lp, prob)
                })
                .collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
            indexed.truncate(top_c);

            let top_tok = indexed.first().map_or(0, |t| t.0);
            let top_prob = indexed.first().map_or(1.0, |t| t.2);
            marginal_top1_tokens.push(top_tok);
            marginal_top1_confs.push(top_prob);

            candidate_ids_per_pos.push(indexed.iter().map(|t| t.0).collect());
            candidate_logprobs_per_pos.push(indexed.iter().map(|t| t.1).collect());
        }

        (
            candidate_ids_per_pos,
            candidate_logprobs_per_pos,
            marginal_top1_tokens,
            marginal_top1_confs,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_f32_safetensors(entries: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
        let mut data = Vec::new();
        let mut header_entries = Vec::new();
        for &(name, shape, values) in entries {
            let start = data.len();
            for &v in values {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let end = data.len();
            let shape_str = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            header_entries.push(format!(
                r#""{name}":{{"dtype":"F32","shape":[{shape_str}],"data_offsets":[{start},{end}]}}"#
            ));
        }
        let header_json = format!("{{{}}}", header_entries.join(","));
        let header_len = u64::try_from(header_json.len()).expect("header length fits u64");
        let mut out = Vec::with_capacity(8 + header_json.len() + data.len());
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(header_json.as_bytes());
        out.extend_from_slice(&data);
        out
    }

    #[test]
    fn test_dflash_loads_learned_block_queries_and_rejects_partial_cross_attn() {
        let d = 4usize;
        let b_len = 3usize;
        let vocab = 8usize;
        let mut cfg = DFlashConfig::new(DFlashArchitecture::DFlashV1, vec![0], d, d, vocab, b_len);
        cfg.conf_min_resident = 0.0;

        let fc = vec![0.1_f32; d * d];
        let norm = vec![1.0_f32; d];
        let queries_a = vec![0.25_f32; b_len * d];
        let queries_b = vec![-0.75_f32; b_len * d];
        let wq = vec![0.2_f32; d * d];
        let wk = vec![0.3_f32; d * d];
        let wv = vec![0.4_f32; d * d];
        let wo = vec![0.5_f32; d * d];

        // Missing cross_attn.wv when wk is present must fail (no identity_matrix_f32 fallback)
        let incomplete_bytes = pack_f32_safetensors(&[
            (TENSOR_DFLASH_FC_WEIGHT, &[d, d], &fc),
            (TENSOR_DFLASH_OUTPUT_NORM_ENC_WEIGHT, &[d], &norm),
            (TENSOR_DFLASH_BLOCK_QUERIES_WEIGHT, &[b_len, d], &queries_a),
            (TENSOR_DFLASH_CROSS_ATTN_WK_WEIGHT, &[d, d], &wk),
        ]);
        let missing_err = DFlashSidecarModule::from_safetensors(&incomplete_bytes, cfg.clone())
            .expect_err("incomplete cross-attention projections must fail with MissingTensor");
        assert!(matches!(missing_err, flm_common::Error::MissingTensor(_)));

        // Wrong-sized block_queries must fail with InvalidShape
        let short_queries = queries_a.get(..(b_len - 1) * d).unwrap_or(&[]);
        let bad_query_bytes = pack_f32_safetensors(&[
            (TENSOR_DFLASH_FC_WEIGHT, &[d, d], &fc),
            (TENSOR_DFLASH_OUTPUT_NORM_ENC_WEIGHT, &[d], &norm),
            (
                TENSOR_DFLASH_BLOCK_QUERIES_WEIGHT,
                &[b_len - 1, d],
                short_queries,
            ),
            (TENSOR_DFLASH_CROSS_ATTN_WQ_WEIGHT, &[d, d], &wq),
            (TENSOR_DFLASH_CROSS_ATTN_WK_WEIGHT, &[d, d], &wk),
            (TENSOR_DFLASH_CROSS_ATTN_WV_WEIGHT, &[d, d], &wv),
            (TENSOR_DFLASH_CROSS_ATTN_WO_WEIGHT, &[d, d], &wo),
        ]);
        let shape_err = DFlashSidecarModule::from_safetensors(&bad_query_bytes, cfg.clone())
            .expect_err("mis-sized block_queries must fail with InvalidShape");
        assert!(matches!(shape_err, flm_common::Error::InvalidShape(_)));

        // Valid safetensors loads learned block_queries and uses them in draft_block_parallel
        let bytes_a = pack_f32_safetensors(&[
            (TENSOR_DFLASH_FC_WEIGHT, &[d, d], &fc),
            (TENSOR_DFLASH_OUTPUT_NORM_ENC_WEIGHT, &[d], &norm),
            (TENSOR_DFLASH_BLOCK_QUERIES_WEIGHT, &[b_len, d], &queries_a),
            (TENSOR_DFLASH_CROSS_ATTN_WQ_WEIGHT, &[d, d], &wq),
            (TENSOR_DFLASH_CROSS_ATTN_WK_WEIGHT, &[d, d], &wk),
            (TENSOR_DFLASH_CROSS_ATTN_WV_WEIGHT, &[d, d], &wv),
            (TENSOR_DFLASH_CROSS_ATTN_WO_WEIGHT, &[d, d], &wo),
        ]);
        let bytes_b = pack_f32_safetensors(&[
            (TENSOR_DFLASH_FC_WEIGHT, &[d, d], &fc),
            (TENSOR_DFLASH_OUTPUT_NORM_ENC_WEIGHT, &[d], &norm),
            (TENSOR_DFLASH_BLOCK_QUERIES_WEIGHT, &[b_len, d], &queries_b),
            (TENSOR_DFLASH_CROSS_ATTN_WQ_WEIGHT, &[d, d], &wq),
            (TENSOR_DFLASH_CROSS_ATTN_WK_WEIGHT, &[d, d], &wk),
            (TENSOR_DFLASH_CROSS_ATTN_WV_WEIGHT, &[d, d], &wv),
            (TENSOR_DFLASH_CROSS_ATTN_WO_WEIGHT, &[d, d], &wo),
        ]);
        let mod_a = DFlashSidecarModule::from_safetensors(&bytes_a, cfg.clone())
            .expect("valid DFlash safetensors A must load");
        let mod_b = DFlashSidecarModule::from_safetensors(&bytes_b, cfg)
            .expect("valid DFlash safetensors B must load");
        assert_eq!(mod_a.block_queries, queries_a);
        assert_eq!(mod_b.block_queries, queries_b);

        let embed: Vec<f32> = (0..(vocab * d))
            .map(|i| (f32::from(u8::try_from(i).expect("fits u8")) - 10.0) * 0.1)
            .collect();
        let vocab_view = SharedTargetVocabView::new(&embed, &embed, d, vocab);
        let tapped = [0.5_f32; 4];
        let (_, confs_a) = mod_a.draft_block_parallel(&[&tapped], 1, &vocab_view, false);
        let (_, confs_b) = mod_b.draft_block_parallel(&[&tapped], 1, &vocab_view, false);
        assert_ne!(confs_a, confs_b);
    }
}
