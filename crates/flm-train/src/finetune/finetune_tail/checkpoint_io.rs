//! Checkpoint tensor decoding and SFT / pre-tokenized JSONL dataset loading for `finetune_tail`.

use std::sync::Arc;

use flm_tokenizer::{ChatTemplate, Tokenizer};
use serde::Deserialize;

use super::{
    ALL_LORA_PROJECTION_TARGETS, DType, ERR_MISSING_DATASET_PATH, FinetuneJobRequest,
    FrozenLinear4Bit, GpuLoraTrainer, HF_CONFIG_JSON_FILENAME, JobError, LAYER_PREFIX,
    LEGACY_ATTN_PROJ, LoraProjectionTarget, NORM_INPUT, NORM_POST_ATTN, Path, SFX_BIASES,
    SFX_QWEIGHT, SFX_SCALES, SFX_WEIGHT, SafeTensors, TENSOR_EMBED_TOKENS, TENSOR_FINAL_NORM,
    TENSOR_LM_HEAD, TinyCpuTrainer, parent_or_dir,
};
use crate::{
    dataset::{JsonlChatTurn, JsonlSftConfig, JsonlSftDataset, SFT_IGNORE_INDEX},
    forward::SequenceMaskPlan,
    student::default_bpe_tokenizer,
};

const DEFAULT_SFT_WINDOW_BYTES: usize = 8 * 1024 * 1024;
const PACKED_U4_PER_U32: usize = 8;
const DEFAULT_PAD_TOKEN_ID: u32 = 0;
const SPM_TOKENIZER_MODEL_FILENAME: &str = "tokenizer.model";
const PREFERRED_HEAD_DIMS: [usize; 6] = [64, 32, 16, 8, 4, 2];
const KDA_TENSOR_LINEAR_ATTN: &str = "linear_attn";
const KDA_TENSOR_A_LOG_SUFFIX: &str = ".a_log";
const KDA_TENSOR_CONV1D: &str = "conv1d";

#[derive(Debug, Default, Deserialize)]
pub(super) struct RawRopeScalingConfig {
    pub mrope_section: Option<Vec<u32>>,
    pub spatial_grid_width: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
pub(super) struct RawBaseModelConfig {
    pub model_type: Option<String>,
    pub hidden_size: Option<usize>,
    pub intermediate_size: Option<usize>,
    pub vocab_size: Option<usize>,
    pub num_hidden_layers: Option<usize>,
    pub num_attention_heads: Option<usize>,
    pub num_key_value_heads: Option<usize>,
    pub tie_word_embeddings: Option<bool>,
    #[serde(alias = "hidden_activation")]
    pub hidden_act: Option<String>,
    pub layer_types: Option<Vec<String>>,
    pub kv_lora_rank: Option<usize>,
    pub qk_rope_head_dim: Option<usize>,
    pub v_head_dim: Option<usize>,
    pub attn_output_gate: Option<bool>,
    pub q_gate: Option<bool>,
    pub gate_rank: Option<usize>,
    pub time_step_rank: Option<usize>,
    pub kda_decay_lower_bound: Option<f32>,
    pub kda_norm_gate: Option<String>,
    #[serde(alias = "n_routed_experts", alias = "num_local_experts")]
    pub num_experts: Option<usize>,
    pub num_experts_per_tok: Option<usize>,
    pub routed_scaling_factor: Option<f32>,
    pub scoring_func: Option<String>,
    pub first_k_dense_replace: Option<usize>,
    pub moe_layer_freq: Option<usize>,
    #[serde(alias = "rope_parameters")]
    pub rope_scaling: Option<RawRopeScalingConfig>,
    pub mrope_section: Option<Vec<u32>>,
    pub mrope_grid_width: Option<u32>,
}

impl RawBaseModelConfig {
    pub(super) fn effective_mrope_section(&self) -> Option<&[u32]> {
        self.mrope_section.as_deref().or_else(|| {
            self.rope_scaling
                .as_ref()
                .and_then(|r| r.mrope_section.as_deref())
        })
    }

    pub(super) fn effective_mrope_grid_width(&self) -> Option<u32> {
        self.mrope_grid_width.or_else(|| {
            self.rope_scaling
                .as_ref()
                .and_then(|r| r.spatial_grid_width)
        })
    }
}

#[derive(Debug, Clone)]
pub(super) struct BaseCheckpointTopology {
    pub(super) num_layers: usize,
    pub(super) hidden_size: usize,
    pub(super) intermediate_size: usize,
    pub(super) vocab_size: usize,
    pub(super) kv_dim: Option<usize>,
    pub(super) cfg_q_heads: Option<usize>,
    pub(super) cfg_kv_heads: Option<usize>,
    pub(super) has_nonzero_weights: bool,
    pub(super) tie_word_embeddings: bool,
    pub(super) raw_cfg: Arc<RawBaseModelConfig>,
}

pub(super) fn read_raw_model_config(base_path: &Path) -> Result<RawBaseModelConfig, JobError> {
    let Some(dir) = parent_or_dir(base_path) else {
        return Ok(RawBaseModelConfig::default());
    };
    let cfg_path = dir.join(HF_CONFIG_JSON_FILENAME);
    let raw_str = match std::fs::read_to_string(&cfg_path) {
        Ok(s) => s,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(RawBaseModelConfig::default());
        }
        Err(err) => {
            return Err(JobError::Checkpoint(format!(
                "failed reading '{}': {err}",
                cfg_path.display()
            )));
        }
    };
    serde_json::from_str(&raw_str)
        .map_err(|err| JobError::Checkpoint(format!("malformed '{}': {err}", cfg_path.display())))
}

pub(super) fn probe_base_checkpoint_topology(
    base: &Path,
    base_st: Option<&SafeTensors>,
) -> Result<BaseCheckpointTopology, JobError> {
    let (mut st_h, mut emb_h, mut st_inter, mut st_vocab, mut st_kv_dim) =
        (None, None, None, None, None);
    let (mut st_layers, mut has_nonzero_weights) = (0_usize, false);
    if let Some(st) = base_st {
        for (name, info) in &st.header().tensors {
            has_nonzero_weights = has_nonzero_weights || decode_st_tensor_f32(st, name).is_some();
            let &[r, c] = info.shape.as_slice() else {
                continue;
            };
            if r == 0 || c == 0 {
                continue;
            }
            let unp_c = c.saturating_mul(if info.dtype == DType::U32 { 8 } else { 1 });
            if name == TENSOR_EMBED_TOKENS || name == TENSOR_LM_HEAD {
                if name == TENSOR_EMBED_TOKENS || st_vocab.is_none() {
                    (st_vocab, emb_h) = (Some(r), Some(unp_c));
                }
                continue;
            }
            let Some((ls, tail)) = name
                .strip_prefix(LAYER_PREFIX)
                .and_then(|s| s.split_once('.'))
            else {
                continue;
            };
            let Ok(li) = ls.parse::<usize>() else {
                continue;
            };
            st_layers = st_layers.max(li + 1);
            if let Some(stem) = tail.strip_suffix(SFX_WEIGHT) {
                use LoraProjectionTarget::{GateProj, KProj, QProj, UpProj};
                match LoraProjectionTarget::from_name(stem) {
                    Some(QProj) => st_h = Some(unp_c),
                    Some(KProj) => st_kv_dim = Some(r),
                    Some(GateProj | UpProj) => st_inter = Some(r),
                    None if stem.ends_with(LEGACY_ATTN_PROJ) => st_h = Some(unp_c),
                    Some(_) | None => {}
                }
            }
        }
    }
    let rc = read_raw_model_config(base)?;
    let nz = |v: Option<usize>| v.filter(|&n| n > 0);
    let hidden_size = nz(rc.hidden_size).or(st_h).or(emb_h).unwrap_or(64).max(1);
    let inter = nz(rc.intermediate_size).or(st_inter).unwrap_or(hidden_size);
    let cfg_q_heads = nz(rc.num_attention_heads);
    let cfg_kv_heads = nz(rc.num_key_value_heads);
    let cfg_kv_dim = cfg_q_heads.and_then(|qh| {
        let kvh = cfg_kv_heads.unwrap_or(qh);
        (hidden_size.is_multiple_of(qh)).then(|| hidden_size.div_euclid(qh).saturating_mul(kvh))
    });
    let tie_word_embeddings = rc.tie_word_embeddings != Some(false);
    Ok(BaseCheckpointTopology {
        num_layers: nz(rc.num_hidden_layers)
            .or_else(|| (st_layers > 0).then_some(st_layers))
            .unwrap_or(2)
            .max(1),
        hidden_size,
        intermediate_size: inter.max(1),
        vocab_size: nz(rc.vocab_size).or(st_vocab).unwrap_or(64).max(1),
        kv_dim: cfg_kv_dim.or(st_kv_dim),
        cfg_q_heads,
        cfg_kv_heads,
        has_nonzero_weights,
        tie_word_embeddings,
        raw_cfg: Arc::new(rc),
    })
}

pub(super) fn resolve_gqa_heads(
    topo: &BaseCheckpointTopology,
    trainer_h: usize,
    real_kv: usize,
) -> (usize, usize) {
    if let Some(qh) = topo.cfg_q_heads {
        let kvh = topo.cfg_kv_heads.unwrap_or(qh);
        let div_ok = qh > 0 && kvh > 0 && qh.is_multiple_of(kvh) && trainer_h.is_multiple_of(qh);
        let hd = trainer_h.checked_div(qh).unwrap_or(0);
        if div_ok && hd.is_multiple_of(2) && kvh.saturating_mul(hd) >= real_kv {
            return (qh, kvh);
        }
    }
    for kv in [topo.kv_dim, Some(trainer_h)].into_iter().flatten() {
        if kv >= real_kv && kv > 0 && kv <= trainer_h && trainer_h.is_multiple_of(kv) {
            let group = trainer_h.div_euclid(kv);
            let ok = |&d: &usize| kv >= d && kv.is_multiple_of(d);
            if let Some(hd) = PREFERRED_HEAD_DIMS.into_iter().find(ok) {
                let kvh = kv.div_euclid(hd);
                return (kvh * group, kvh);
            }
        }
    }
    (1, 1)
}

/// Validated fine-tuning micro-batch pairing `input_ids`, masked `labels` (`SFT_IGNORE_INDEX`),
/// and per-token RoPE/attention [`SequenceMaskPlan`].
#[derive(Debug, Clone)]
pub(in crate::finetune) struct FinetuneDatasetBatch {
    pub input_ids: Vec<u32>,
    pub labels: Vec<i32>,
    pub mask_plan: SequenceMaskPlan,
}

impl FinetuneDatasetBatch {
    pub(super) const fn byte_footprint(&self) -> u64 {
        let u32_cap = (self.input_ids.capacity() as u64)
            .saturating_add(self.mask_plan.segment_ids.capacity() as u64)
            .saturating_add(self.mask_plan.position_ids.capacity() as u64);
        let u32_bytes = u32_cap.saturating_mul(size_of::<u32>() as u64);
        let i32_bytes = (self.labels.capacity() as u64).saturating_mul(size_of::<i32>() as u64);
        u32_bytes.saturating_add(i32_bytes)
    }
}

#[derive(Deserialize)]
struct ParsedFinetuneJsonlLine {
    input_ids: Option<Vec<u32>>,
    #[serde(alias = "targets")]
    labels: Option<Vec<i32>>,
    #[serde(alias = "token_ids")]
    tokens: Option<Vec<u32>>,
    messages: Option<Vec<JsonlChatTurn>>,
}

fn decode_plain_bytes(raw: &[u8], dtype: DType) -> Option<Vec<f32>> {
    match dtype {
        DType::F32 => Some(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect(),
        ),
        DType::F16 => Some(
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|&c| half::f16::from_le_bytes(c).to_f32())
                .collect(),
        ),
        DType::BF16 => Some(
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|&c| half::bf16::from_le_bytes(c).to_f32())
                .collect(),
        ),
        _ => None,
    }
}

pub(super) fn decode_st_tensor_f32(st: &SafeTensors, name: &str) -> Option<Vec<f32>> {
    let has_nz = |v: &[f32]| v.iter().any(|&x| x.is_finite() && x.abs() > 1.0e-8);
    let hdr = &st.header().tensors;
    if let Some(info) = hdr.get(name)
        && let Ok(raw) = st.bytes(name)
        && let Some(v) = decode_plain_bytes(raw, info.dtype)
        && has_nz(&v)
    {
        return Some(v);
    }
    let stem = name.strip_suffix(SFX_WEIGHT).unwrap_or(name);
    let q_name = format!("{stem}{SFX_QWEIGHT}");
    let rq_name = if hdr.contains_key(&q_name) {
        q_name.as_str()
    } else {
        name
    };
    let &[out_f, packed_in] = hdr
        .get(rq_name)
        .filter(|i| i.dtype == DType::U32)?
        .shape
        .as_slice()
    else {
        return None;
    };
    let (gs, in_f) = (
        flm_quant::GROUP_SIZE,
        packed_in.saturating_mul(PACKED_U4_PER_U32),
    );
    if in_f == 0 || !in_f.is_multiple_of(gs) {
        return None;
    }
    let q_bytes = match st.bytes(rq_name) {
        Ok(b) => b,
        Err(err) => {
            tracing::debug!(%err, "qweight read failed");
            return None;
        }
    };
    let w_q: Vec<u32> = q_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    let scales = decode_st_tensor_f32(st, &format!("{stem}{SFX_SCALES}"))?;
    let biases = decode_st_tensor_f32(st, &format!("{stem}{SFX_BIASES}"))?;
    let (wpr, gpr, mut deq) = (
        in_f.div_euclid(PACKED_U4_PER_U32),
        in_f.div_euclid(gs),
        vec![0.0_f32; out_f * in_f],
    );
    for (row, out_row) in deq.chunks_exact_mut(in_f).enumerate() {
        let (ws, ss) = (
            w_q.get(row * wpr..(row + 1) * wpr)?,
            scales.get(row * gpr..(row + 1) * gpr)?,
        );
        flm_quant::dequant_affine_row(
            ws,
            ss,
            biases.get(row * gpr..(row + 1) * gpr)?,
            in_f,
            gs,
            out_row,
        );
    }
    has_nz(&deq).then_some(deq)
}

pub(super) fn read_validated_f32(
    st: &SafeTensors,
    k: &str,
    exp: &[usize],
    dst: &mut [f32],
) -> Result<bool, JobError> {
    if let Some(info) = st.header().tensors.get(k) {
        let actual = info.shape.as_slice();
        let packed = info.dtype == DType::U32
            && matches!(
                exp,
                &[r, c]
                    if c.is_multiple_of(PACKED_U4_PER_U32)
                        && actual == [r, c.div_euclid(PACKED_U4_PER_U32)]
            );
        if actual != exp && !packed {
            return Err(JobError::Checkpoint(format!(
                "tensor '{k}' shape {actual:?} != {exp:?}"
            )));
        }
    }
    let Some(src) = decode_st_tensor_f32(st, k) else {
        return Ok(false);
    };
    if src.len() != dst.len() {
        return Err(JobError::Checkpoint(format!(
            "tensor '{k}' len {} != {}",
            src.len(),
            dst.len()
        )));
    }
    for (&v, slot) in src.iter().zip(dst.iter_mut()) {
        if v.is_finite() {
            *slot = v;
        }
    }
    Ok(true)
}

fn load_st_norm_padded(
    st: &SafeTensors,
    k: &str,
    exp_h: usize,
    dst: &mut [f32],
) -> Result<(), JobError> {
    let mut raw = vec![0.0_f32; exp_h];
    if !read_validated_f32(st, k, &[exp_h], &mut raw)? {
        tracing::trace!(tensor = k, "optional norm tensor absent");
        return Ok(());
    }
    dst.fill(0.0);
    let copy_len = exp_h.min(dst.len());
    if let (Some(src_s), Some(dst_s)) = (raw.get(..copy_len), dst.get_mut(..copy_len)) {
        dst_s.copy_from_slice(src_s);
    }
    Ok(())
}

fn load_st_embed_padded(
    st: &SafeTensors,
    k: &str,
    (v, exp_h): (usize, usize),
    trainer_h: usize,
    dst: &mut [f32],
) -> Result<(), JobError> {
    let mut raw = vec![0.0_f32; v * exp_h];
    if !read_validated_f32(st, k, &[v, exp_h], &mut raw)? {
        tracing::trace!(tensor = k, "optional embedding tensor absent");
        return Ok(());
    }
    if exp_h == trainer_h && raw.len() == dst.len() {
        dst.copy_from_slice(&raw);
        return Ok(());
    }
    dst.fill(0.0);
    let copy_w = exp_h.min(trainer_h);
    for (src_r, dst_r) in raw.chunks_exact(exp_h).zip(dst.chunks_exact_mut(trainer_h)) {
        if let (Some(s), Some(d)) = (src_r.get(..copy_w), dst_r.get_mut(..copy_w)) {
            d.copy_from_slice(s);
        }
    }
    Ok(())
}

fn load_linear_st(
    st: &SafeTensors,
    k: &str,
    (exp_o, exp_i): (usize, usize),
    d: &mut FrozenLinear4Bit,
) -> Result<bool, JobError> {
    let mut buf = vec![0.0_f32; exp_o * exp_i];
    if !read_validated_f32(st, k, &[exp_o, exp_i], &mut buf)? {
        return Ok(false);
    }
    let (tr_o, tr_i) = (d.out_features, d.in_features);
    if exp_o == tr_o && exp_i == tr_i {
        *d = FrozenLinear4Bit::from_f32_weights(&buf, tr_o, tr_i);
        return Ok(true);
    }
    let mut padded = vec![0.0_f32; tr_o * tr_i];
    let copy_cols = exp_i.min(tr_i);
    for (src_r, dst_r) in buf
        .chunks_exact(exp_i)
        .take(tr_o)
        .zip(padded.chunks_exact_mut(tr_i))
    {
        if let (Some(s), Some(dst_s)) = (src_r.get(..copy_cols), dst_r.get_mut(..copy_cols)) {
            dst_s.copy_from_slice(s);
        }
    }
    *d = FrozenLinear4Bit::from_f32_weights(&padded, tr_o, tr_i);
    Ok(true)
}

type LayerTargetSlot<'a> = (LoraProjectionTarget, &'a mut FrozenLinear4Bit);

fn load_st_model<'a, F>(
    st: &SafeTensors,
    ([exp_h, exp_kv, exp_inter, v, num_layers], trainer_h, num_q_heads): ([usize; 5], usize, usize),
    tie_word_embeddings: bool,
    layer_archs: &[crate::trainer::LoraLayerArch],
    (emb, fnorm): (&mut [f32], &mut [f32]),
    lm_head: &mut FrozenLinear4Bit,
    mut next_layer: F,
) -> Result<(), JobError>
where
    F: FnMut() -> Option<(&'a mut [f32], &'a mut [f32], Vec<LayerTargetSlot<'a>>)>,
{
    load_st_embed_padded(st, TENSOR_EMBED_TOKENS, (v, exp_h), trainer_h, emb)?;
    load_st_norm_padded(st, TENSOR_FINAL_NORM, exp_h, fnorm)?;
    let loaded_lm_head = load_linear_st(st, TENSOR_LM_HEAD, (v, exp_h), lm_head)?;
    if !loaded_lm_head && tie_word_embeddings {
        let _tied = load_linear_st(st, TENSOR_EMBED_TOKENS, (v, exp_h), lm_head)?;
    }
    for l_i in 0..num_layers {
        let Some((in_ln, post_ln, targets)) = next_layer() else {
            continue;
        };
        for (sfx, dst) in [(NORM_INPUT, in_ln), (NORM_POST_ATTN, post_ln)] {
            let k = format!("{LAYER_PREFIX}{l_i}.{sfx}{SFX_WEIGHT}");
            load_st_norm_padded(st, &k, exp_h, dst)?;
        }
        let layer_arch = layer_archs
            .get(l_i)
            .copied()
            .unwrap_or_else(crate::trainer::LoraLayerArch::default);
        for (t, dst) in targets {
            let (in_f, out_f) =
                layer_arch.projection_io_dims(t, exp_h, exp_kv, exp_inter, num_q_heads);
            let pfx = format!("{LAYER_PREFIX}{l_i}.{}", t.submodule_str());
            let key = format!("{pfx}.{}{SFX_WEIGHT}", t.as_str());
            let loaded_proj = load_linear_st(st, &key, (out_f, in_f), dst)?;
            if !loaded_proj && t == LoraProjectionTarget::QProj {
                let leg = format!("{pfx}.{LEGACY_ATTN_PROJ}{SFX_WEIGHT}");
                let _loaded_legacy = load_linear_st(st, &leg, (out_f, in_f), dst)?;
            }
        }
    }
    Ok(())
}

pub(super) fn load_st_into_tiny(
    st: &SafeTensors,
    real_dims: [usize; 5],
    tie_word_embeddings: bool,
    tr: &mut TinyCpuTrainer,
) -> Result<(), JobError> {
    use LoraProjectionTarget::{DownProj, GateProj, QProj, UpProj};
    let trainer_h = tr.config.hidden_size;
    let ef = (&mut tr.embeddings[..], &mut tr.final_norm[..]);
    let mut ls = tr.layers.iter_mut();
    load_st_model(
        st,
        (real_dims, trainer_h, 1),
        tie_word_embeddings,
        &[],
        ef,
        &mut tr.lm_head,
        || {
            let l = ls.next()?;
            let ps = Vec::from([
                (QProj, &mut l.attn_proj),
                (GateProj, &mut l.gate_proj),
                (UpProj, &mut l.up_proj),
                (DownProj, &mut l.down_proj),
            ]);
            Some((&mut l.input_layernorm, &mut l.post_attention_layernorm, ps))
        },
    )
}

pub(super) fn load_st_into_gpu(
    st: &SafeTensors,
    real_dims: [usize; 5],
    tie_word_embeddings: bool,
    tr: &mut GpuLoraTrainer,
) -> Result<(), JobError> {
    let trainer_h = tr.config.hidden_size;
    let qh = tr.config.num_q_heads.max(1);
    let layer_archs = tr.config.layer_archs.clone();
    let ef = (&mut tr.embeddings[..], &mut tr.final_norm[..]);
    let mut ls = tr.layers.iter_mut();
    load_st_model(
        st,
        (real_dims, trainer_h, qh),
        tie_word_embeddings,
        &layer_archs,
        ef,
        &mut tr.lm_head,
        || {
            let l = ls.next()?;
            let ps = ALL_LORA_PROJECTION_TARGETS
                .into_iter()
                .zip(&mut l.projections)
                .collect();
            Some((&mut l.input_layernorm, &mut l.post_attention_layernorm, ps))
        },
    )?;
    tr.invalidate_device_state();
    Ok(())
}

#[derive(Deserialize)]
struct ShardedSafetensorsIndex {
    #[serde(default)]
    weight_map: super::BTreeMap<String, String>,
}

pub(super) fn hash_referenced_safetensors_shards(
    base_dir: &Path,
    index_path: &Path,
    hasher: &mut super::Sha256,
) -> Result<bool, JobError> {
    if !index_path.is_file() {
        return Ok(false);
    }
    let raw = std::fs::read_to_string(index_path)
        .map_err(|e| JobError::Io(format!("read '{}': {e}", index_path.display())))?;
    let parsed: ShardedSafetensorsIndex = serde_json::from_str(&raw)
        .map_err(|e| JobError::Checkpoint(format!("malformed '{}': {e}", index_path.display())))?;
    let mut unique_shards = std::collections::BTreeSet::new();
    for shard_rel in parsed.weight_map.values() {
        let trimmed = shard_rel.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('/')
            || trimmed.starts_with('.')
            || trimmed.contains("..")
            || trimmed.contains('\\')
        {
            return Err(JobError::Checkpoint(format!(
                "unsafe shard path '{shard_rel}' in '{}'",
                index_path.display()
            )));
        }
        unique_shards.insert(trimmed.to_owned());
    }
    let mut hashed_any = false;
    for shard_rel in unique_shards {
        let shard_path = base_dir.join(&shard_rel);
        if !super::hash_file_into(&shard_path, hasher)? {
            return Err(JobError::Checkpoint(format!(
                "missing referenced safetensors shard '{}'",
                shard_path.display()
            )));
        }
        hashed_any = true;
    }
    Ok(hashed_any)
}

fn build_mrope_section_for_rotary_dim(
    raw_section: Option<&[u32]>,
    active_rotary_dim: usize,
    grid_width: Option<u32>,
) -> crate::trainer::LoraRotaryMode {
    let Some(sec) = raw_section else {
        return crate::trainer::LoraRotaryMode::Standard1D;
    };
    if sec.len() < 3 || active_rotary_dim < 2 || !active_rotary_dim.is_multiple_of(2) {
        return crate::trainer::LoraRotaryMode::Standard1D;
    }
    let [r0, r1, r2, ..] = *sec else {
        return crate::trainer::LoraRotaryMode::Standard1D;
    };
    let raw_sum = (r0 as usize)
        .saturating_add(r1 as usize)
        .saturating_add(r2 as usize);
    if raw_sum == 0 {
        return crate::trainer::LoraRotaryMode::Standard1D;
    }
    let target_pairs = active_rotary_dim.div_euclid(2);
    let section = if raw_sum == target_pairs {
        [r0, r1, r2]
    } else {
        let p0 = (r0 as usize)
            .saturating_mul(target_pairs)
            .div_euclid(raw_sum)
            .min(target_pairs);
        let rem = target_pairs.saturating_sub(p0);
        let r12 = (r1 as usize).saturating_add(r2 as usize).max(1);
        let p1 = (r1 as usize).saturating_mul(rem).div_euclid(r12).min(rem);
        let p2 = rem.saturating_sub(p1);
        let Ok(s0) = u32::try_from(p0) else {
            return crate::trainer::LoraRotaryMode::Standard1D;
        };
        let Ok(s1) = u32::try_from(p1) else {
            return crate::trainer::LoraRotaryMode::Standard1D;
        };
        let Ok(s2) = u32::try_from(p2) else {
            return crate::trainer::LoraRotaryMode::Standard1D;
        };
        [s0, s1, s2]
    };
    crate::trainer::LoraRotaryMode::Multimodal3D {
        section,
        spatial_grid_width: grid_width.unwrap_or(4).max(1),
    }
}

pub(super) fn resolve_checkpoint_layer_archs(
    raw_cfg: &RawBaseModelConfig,
    base_st: Option<&SafeTensors>,
    (num_layers, exp_h, trainer_h, qh): (usize, usize, usize, usize),
) -> Vec<crate::trainer::LoraLayerArch> {
    use crate::trainer::{
        GqaQueryMode, KdaDecayMode, LoraAttentionVariant, LoraFfnVariant, LoraLayerArch,
        NormGateActivation,
    };

    let head_dim = trainer_h.checked_div(qh.max(1)).unwrap_or(16).max(2);
    let default_rotary_dim = flm_ops::kernels::rope::ROTARY_DIM.min(head_dim) & !1;
    let mrope_sec = raw_cfg.effective_mrope_section();
    let grid_w = raw_cfg.effective_mrope_grid_width();
    let mt_lower = raw_cfg
        .model_type
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();

    let mut archs = Vec::with_capacity(num_layers);
    for l_idx in 0..num_layers {
        let layer_tag = raw_cfg
            .layer_types
            .as_ref()
            .and_then(|v| v.get(l_idx))
            .map(|s| s.trim().to_ascii_lowercase());
        let layer_pfx = format!("{LAYER_PREFIX}{l_idx}.");

        let st_has_kda = base_st.is_some_and(|st| {
            st.header().tensors.keys().any(|k| {
                if !k.starts_with(&layer_pfx) {
                    return false;
                }
                let lower = k.to_ascii_lowercase();
                lower.contains(KDA_TENSOR_LINEAR_ATTN)
                    || lower.ends_with(KDA_TENSOR_A_LOG_SUFFIX)
                    || lower.contains(KDA_TENSOR_CONV1D)
            })
        });
        let st_has_mla = base_st.is_some_and(|st| {
            st.header().tensors.keys().any(|k| {
                k.starts_with(&layer_pfx)
                    && (k.contains("kv_a_proj_with_mqa") || k.contains("kv_b_proj"))
            })
        });
        let st_has_q_gate = base_st.is_some_and(|st| {
            st.header()
                .tensors
                .get(&format!("{layer_pfx}self_attn.q_proj{SFX_WEIGHT}"))
                .is_some_and(|info| {
                    matches!(info.shape.as_slice(), &[rows, _] if rows == exp_h.saturating_mul(2))
                })
        });
        let st_moe_experts = base_st.map_or(0_usize, |st| {
            let exp_pfx = format!("{layer_pfx}mlp.experts.");
            st.header()
                .tensors
                .keys()
                .filter_map(|k| {
                    k.strip_prefix(&exp_pfx)
                        .and_then(|tail| tail.split('.').next())
                        .and_then(|idx_s| idx_s.parse::<usize>().map_or(None, |i| Some(i + 1)))
                })
                .fold(0_usize, usize::max)
        });

        let is_kda_tag = matches!(
            layer_tag.as_deref(),
            Some("linear_attention" | "kda" | "gated_deltanet" | "deltanet")
        ) || (layer_tag.is_none() && (st_has_kda || mt_lower == "kda"));
        let is_mla_tag = matches!(layer_tag.as_deref(), Some("mla" | "mla_attention"))
            || (layer_tag.is_none()
                && !is_kda_tag
                && (st_has_mla || raw_cfg.kv_lora_rank.is_some_and(|r| r > 0)));

        let (attention, active_rotary_dim) = if is_kda_tag && head_dim <= 128 {
            let gate_rank = raw_cfg
                .gate_rank
                .or(raw_cfg.time_step_rank)
                .unwrap_or(16)
                .max(1);
            let decay_mode = match raw_cfg
                .kda_decay_lower_bound
                .filter(|b| b.is_finite() && *b < 0.0)
            {
                Some(lower_bound) => KdaDecayMode::BoundedSigmoid { lower_bound },
                None => KdaDecayMode::Softplus,
            };
            let norm_gate = if raw_cfg
                .kda_norm_gate
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("sigmoid"))
            {
                NormGateActivation::Sigmoid
            } else {
                NormGateActivation::Silu
            };
            (
                LoraAttentionVariant::Kda {
                    gate_rank,
                    decay_mode,
                    norm_gate,
                },
                default_rotary_dim,
            )
        } else if is_mla_tag {
            let qh_nz = qh.max(1);
            let min_mult = flm_quant::GROUP_SIZE.div_ceil(qh_nz).max(1);
            let kv_lora_rank = raw_cfg
                .kv_lora_rank
                .unwrap_or(64)
                .max(min_mult)
                .next_multiple_of(min_mult);
            let raw_rope = raw_cfg.qk_rope_head_dim.unwrap_or(16).max(2);
            let rope_dim = if raw_rope.is_multiple_of(2) {
                raw_rope
            } else {
                raw_rope + 1
            };
            let uncompressed_head_dim = raw_cfg.v_head_dim.unwrap_or(head_dim).max(1);
            (
                LoraAttentionVariant::Mla {
                    kv_lora_rank,
                    rope_dim,
                    uncompressed_head_dim,
                },
                rope_dim,
            )
        } else {
            let use_q_gate = raw_cfg.attn_output_gate == Some(true)
                || raw_cfg.q_gate == Some(true)
                || st_has_q_gate;
            let query_mode = if use_q_gate {
                GqaQueryMode::SigmoidQGate
            } else {
                GqaQueryMode::Standard
            };
            (LoraAttentionVariant::Gqa { query_mode }, default_rotary_dim)
        };

        let rotary = build_mrope_section_for_rotary_dim(mrope_sec, active_rotary_dim, grid_w);

        let cfg_experts = (match raw_cfg.num_experts.as_ref() {
            Some(&val) => val,
            None => 0,
        })
        .max(st_moe_experts);
        let dense_prefix = match raw_cfg.first_k_dense_replace.as_ref() {
            Some(&val) => val,
            None => 0,
        };
        let moe_freq = raw_cfg.moe_layer_freq.unwrap_or(1).max(1);
        let is_moe_layer = cfg_experts > 0
            && l_idx >= dense_prefix
            && (l_idx - dense_prefix).is_multiple_of(moe_freq);

        let ffn = if is_moe_layer {
            let num_experts = cfg_experts.max(1);
            let top_k = raw_cfg
                .num_experts_per_tok
                .unwrap_or(2)
                .clamp(1, num_experts);
            let routed_scaling = raw_cfg
                .routed_scaling_factor
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(1.0);
            let router_mode = if raw_cfg
                .scoring_func
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("sigmoid"))
            {
                flm_ops::kernels::backward::RouterTopkMode::ScaledSigmoid
            } else {
                flm_ops::kernels::backward::RouterTopkMode::NormalizedSoftmax
            };
            LoraFfnVariant::SparseMoe {
                num_experts,
                top_k,
                routed_scaling,
                router_mode,
            }
        } else {
            match raw_cfg
                .hidden_act
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref()
            {
                Some("gelu" | "gelu_tanh" | "gelu_pytorch_tanh" | "geglu" | "gelu_new") => {
                    LoraFfnVariant::GeluMlp
                }
                Some("silu" | "silu_mlp" | "decomposed_silu") => LoraFfnVariant::SiluMlp,
                _ => LoraFfnVariant::SwiGlu,
            }
        };

        archs.push(LoraLayerArch {
            attention,
            rotary,
            ffn,
        });
    }
    archs
}

fn validate_batch_bounds(
    input_ids: &[u32],
    labels: &[i32],
    vocab_size: usize,
    line_num: usize,
) -> Result<(), JobError> {
    if input_ids.is_empty() || input_ids.len() != labels.len() {
        return Err(JobError::Dataset(format!(
            "dataset line {line_num}: empty or mismatched input_ids/labels lengths"
        )));
    }
    let mut has_supervised = false;
    for (pos, (&tok, &lbl)) in input_ids.iter().zip(labels).enumerate() {
        if (tok as usize) >= vocab_size {
            return Err(JobError::Dataset(format!(
                "dataset line {line_num} pos {pos}: input token_id {tok} >= vocab_size {vocab_size}"
            )));
        }
        if lbl != SFT_IGNORE_INDEX {
            let Ok(lbl_usize) = usize::try_from(lbl) else {
                return Err(JobError::Dataset(format!(
                    "dataset line {line_num} pos {pos}: negative label {lbl} != {SFT_IGNORE_INDEX}"
                )));
            };
            if lbl_usize >= vocab_size {
                return Err(JobError::Dataset(format!(
                    "dataset line {line_num} pos {pos}: label {lbl} outside 0..{vocab_size} (and != {SFT_IGNORE_INDEX})"
                )));
            }
            has_supervised = true;
        }
    }
    if !has_supervised {
        return Err(JobError::Dataset(format!(
            "dataset line {line_num}: zero supervised target tokens"
        )));
    }
    Ok(())
}

fn try_load_tokenizer_if_present(dir: &Path) -> Result<Option<Arc<dyn Tokenizer>>, JobError> {
    let has_explicit_file = dir
        .join(flm_tokenizer::bpe_constants::filenames::TOKENIZER_FLMTOK)
        .exists()
        || dir
            .join(flm_tokenizer::bpe_constants::filenames::TOKENIZER_JSON)
            .exists()
        || dir.join(SPM_TOKENIZER_MODEL_FILENAME).exists();
    if !has_explicit_file {
        return match flm_tokenizer::TokenizerSource::discover(dir) {
            Ok(source) => source.load().map(Some).map_err(|err| {
                JobError::Checkpoint(format!(
                    "failed to load discovered tokenizer in '{}': {err}",
                    dir.display()
                ))
            }),
            Err(err) => {
                tracing::debug!(dir = %dir.display(), %err, "no tokenizer file discovered");
                Ok(None)
            }
        };
    }
    flm_tokenizer::load_tokenizer_from_dir(dir)
        .map(Some)
        .map_err(|err| {
            JobError::Checkpoint(format!(
                "failed to load tokenizer in '{}': {err}",
                dir.display()
            ))
        })
}

fn load_chat_sft_batches(
    req: &FinetuneJobRequest,
    jsonl_path: &Path,
    vocab_size: usize,
) -> Result<Vec<FinetuneDatasetBatch>, JobError> {
    let ds_dir = jsonl_path.parent();
    let p_dir = parent_or_dir(&req.base_checkpoint_path);
    let mut loaded_tok: Option<Arc<dyn Tokenizer>> = match p_dir {
        Some(dir) => try_load_tokenizer_if_present(dir)?,
        None => None,
    };
    if loaded_tok.is_none()
        && let Some(dir) = ds_dir
        && p_dir != Some(dir)
    {
        loaded_tok = try_load_tokenizer_if_present(dir)?;
    }
    let fallback_bpe = default_bpe_tokenizer();
    let tok_ref: &dyn Tokenizer = match loaded_tok.as_deref() {
        Some(t) => t,
        None => &fallback_bpe,
    };

    let raw_cfg = read_raw_model_config(&req.base_checkpoint_path)?;
    let template = match raw_cfg.model_type.as_deref() {
        Some(mt) => match ChatTemplate::for_model_type(mt) {
            Ok(tpl) => tpl,
            Err(err) => {
                tracing::debug!(model_type = %mt, %err, "unknown model_type for ChatTemplate; using ChatML default");
                ChatTemplate::new()
            }
        },
        None => ChatTemplate::new(),
    };
    let pad_token_id = tok_ref
        .eos_token_id()
        .filter(|&id| (id as usize) < vocab_size)
        .unwrap_or(DEFAULT_PAD_TOKEN_ID);
    let mut sft_ds = JsonlSftDataset::new(
        jsonl_path.to_path_buf(),
        JsonlSftConfig {
            max_seq_len: req.max_seq_len.max(1),
            window_max_bytes: DEFAULT_SFT_WINDOW_BYTES,
            pad_token_id,
            job_seed: req.seed,
        },
        template,
    );
    let packed = sft_ds
        .stream_epoch_packed_batches(tok_ref, 0)
        .map_err(JobError::Dataset)?;
    if packed.is_empty() {
        return Err(JobError::Dataset(format!(
            "dataset JSONL '{}' yielded 0 packed SFT batches",
            jsonl_path.display()
        )));
    }
    let mut out = Vec::with_capacity(packed.len());
    for (idx, b) in packed.into_iter().enumerate() {
        validate_batch_bounds(&b.input_ids, &b.labels, vocab_size, idx + 1)?;
        let mask_plan =
            SequenceMaskPlan::from_packed_batch(&b).map_err(|e| JobError::Dataset(e.to_owned()))?;
        out.push(FinetuneDatasetBatch {
            input_ids: b.input_ids,
            labels: b.labels,
            mask_plan,
        });
    }
    Ok(out)
}

pub(super) fn load_dataset_records(
    req: &FinetuneJobRequest,
    vocab_size: usize,
) -> Result<Vec<FinetuneDatasetBatch>, JobError> {
    let Some(ref jsonl_path) = req.dataset_jsonl_path else {
        return Err(JobError::Dataset(ERR_MISSING_DATASET_PATH.to_owned()));
    };
    let raw_jsonl = std::fs::read_to_string(jsonl_path)
        .map_err(|e| JobError::Io(format!("read '{}': {e}", jsonl_path.display())))?;
    let v_bound = vocab_size.max(1);
    let max_s = req.max_seq_len.max(1);

    let mut parsed_lines = Vec::new();
    let mut any_messages = false;
    for (line_idx, raw_line) in raw_jsonl.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: ParsedFinetuneJsonlLine = serde_json::from_str(trimmed).map_err(|e| {
            JobError::Dataset(format!(
                "invalid JSON on line {} of '{}': {e}",
                line_idx + 1,
                jsonl_path.display()
            ))
        })?;
        if rec.messages.is_some() {
            any_messages = true;
        }
        parsed_lines.push((line_idx + 1, rec));
    }
    if parsed_lines.is_empty() {
        return Err(JobError::Dataset(format!(
            "dataset JSONL '{}' is empty",
            jsonl_path.display()
        )));
    }

    if any_messages {
        if parsed_lines.iter().any(|(_, r)| r.messages.is_none()) {
            return Err(JobError::Dataset(format!(
                "dataset JSONL '{}' mixes chat 'messages' and pre-tokenized records",
                jsonl_path.display()
            )));
        }
        return load_chat_sft_batches(req, jsonl_path, v_bound);
    }

    let mut batches = Vec::with_capacity(parsed_lines.len());
    for (line_num, rec) in parsed_lines {
        if let (Some(iv), Some(lv)) = (rec.input_ids, rec.labels) {
            let c = iv.len().min(lv.len()).min(max_s);
            let input_ids: Vec<u32> = iv.into_iter().take(c).collect();
            let labels: Vec<i32> = lv.into_iter().take(c).collect();
            validate_batch_bounds(&input_ids, &labels, v_bound, line_num)?;
            let mask_plan = SequenceMaskPlan::single_sequence(c)
                .map_err(|e| JobError::Dataset(e.to_owned()))?;
            batches.push(FinetuneDatasetBatch {
                input_ids,
                labels,
                mask_plan,
            });
        } else if let Some(toks) = rec.tokens {
            if toks.len() < 2 {
                return Err(JobError::Dataset(format!(
                    "dataset line {line_num}: 'tokens' requires at least 2 token IDs"
                )));
            }
            let capped: Vec<u32> = toks.into_iter().take(max_s + 1).collect();
            for (pos, &tok) in capped.iter().enumerate() {
                if (tok as usize) >= v_bound {
                    return Err(JobError::Dataset(format!(
                        "dataset line {line_num} pos {pos}: token_id {tok} >= vocab_size {v_bound}"
                    )));
                }
            }
            let n = capped.len() - 1;
            let (Some(in_slice), Some(tgt_slice)) = (capped.get(..n), capped.get(1..)) else {
                return Err(JobError::Dataset(format!(
                    "dataset line {line_num}: invalid token window slice"
                )));
            };
            let input_ids = in_slice.to_vec();
            let mut labels = Vec::with_capacity(n);
            for &t in tgt_slice {
                let lbl = i32::try_from(t).map_err(|e| {
                    JobError::Dataset(format!("dataset line {line_num}: token_id overflow: {e}"))
                })?;
                labels.push(lbl);
            }
            let mask_plan = SequenceMaskPlan::single_sequence(n)
                .map_err(|e| JobError::Dataset(e.to_owned()))?;
            batches.push(FinetuneDatasetBatch {
                input_ids,
                labels,
                mask_plan,
            });
        } else {
            return Err(JobError::Dataset(format!(
                "dataset line {line_num}: expected 'messages', ('input_ids' + 'labels'), or 'tokens'"
            )));
        }
    }
    Ok(batches)
}
