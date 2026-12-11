//! On-disk `SafeTensors` layer/expert streaming store and copy-on-write LOMO shard persistence
//! for [`super::StreamedMoeTrainer`] (`L179.D`).

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

use flm_common::{DType, Shape};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor, SafeTensors, WriterProvenance};

use super::StreamedMoeConfig;
use crate::{optim::JobSeededRng, student::STUDENT_SAFETENSORS_FILENAME};

const F32_BYTE_WIDTH: usize = 4;
const HALF_BYTE_WIDTH: usize = 2;
const DEFAULT_TOPK_FALLBACK: usize = 2;
const PROVENANCE_GROUP_SIZE: u32 = 64;
const MOE_WEIGHT_INIT_LIMIT: f32 = 0.08;
const LM_HEAD_INIT_LIMIT: f32 = 0.60;
const KEY_EMBED_TOKENS: &str = "model.embed_tokens.weight";
const KEY_LM_HEAD: &str = "lm_head.weight";
const LAYER_KEY_PREFIX: &str = "model.layers.";
const EXPERT_KEY_MID: &str = ".mlp.experts.";
const META_TOPK_KEY: &str = "num_experts_per_tok";
const SCRATCH_DIR_PREFIX: &str = "flm_moe_lomo_";

static SCRATCH_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
pub(super) struct OwnedScratchDir {
    path: PathBuf,
}

impl OwnedScratchDir {
    pub(super) fn create_unique(tag: &str) -> Result<Self, String> {
        let seq = SCRATCH_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("{SCRATCH_DIR_PREFIX}{tag}_{pid}_{seq}"));
        std::fs::create_dir_all(&path)
            .map_err(|e| format!("create streamed MoE scratch dir '{}': {e}", path.display()))?;
        Ok(Self { path })
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for OwnedScratchDir {
    fn drop(&mut self) {
        if self.path.exists()
            && let Err(err) = std::fs::remove_dir_all(&self.path)
        {
            tracing::debug!(
                path = %self.path.display(),
                error = %err,
                "failed removing streamed MoE scratch directory on drop"
            );
        }
    }
}

/// Materialized single-layer attention, router gate, and routed expert weights streamed from `SafeTensors` on disk.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamedLayerWeights {
    /// Base attention projection `[hidden_size, hidden_size]`.
    pub attn_w: Vec<f32>,
    /// Router gate matrix `[num_experts, hidden_size]`.
    pub gate_w: Vec<f32>,
    /// Routed expert projections `[num_experts][hidden_size * hidden_size]`.
    pub expert_w: Vec<Vec<f32>>,
}

impl StreamedLayerWeights {
    pub(super) fn byte_footprint(&self) -> u64 {
        let elems = self.attn_w.len()
            + self.gate_w.len()
            + self.expert_w.iter().map(Vec::len).sum::<usize>();
        (elems as u64) * (F32_BYTE_WIDTH as u64)
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ProbedMoeCheckpoint {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
}

fn resolve_safetensors_file(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join(STUDENT_SAFETENSORS_FILENAME)
    } else {
        path.to_path_buf()
    }
}

fn decode_st_strict(
    st: &SafeTensors,
    src_label: &Path,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>, String> {
    let info = st.header().tensors.get(name).ok_or_else(|| {
        format!(
            "streamed MoE checkpoint '{}' missing required tensor '{name}'",
            src_label.display()
        )
    })?;
    if info.shape.as_slice() != expected_shape {
        return Err(format!(
            "streamed MoE checkpoint '{}' tensor '{name}' shape {:?} != expected {expected_shape:?}",
            src_label.display(),
            info.shape.as_slice()
        ));
    }
    let expected_elems: usize = expected_shape.iter().copied().product();
    let raw = st.bytes(name).map_err(|e| {
        format!(
            "streamed MoE checkpoint '{}' tensor '{name}' read failed: {e}",
            src_label.display()
        )
    })?;
    let vals: Vec<f32> = match info.dtype {
        DType::F32 => {
            if raw.len() != expected_elems * F32_BYTE_WIDTH {
                return Err(format!(
                    "streamed MoE checkpoint '{}' tensor '{name}' byte length {} != {}",
                    src_label.display(),
                    raw.len(),
                    expected_elems * F32_BYTE_WIDTH
                ));
            }
            raw.as_chunks::<F32_BYTE_WIDTH>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        }
        DType::F16 => {
            if raw.len() != expected_elems * HALF_BYTE_WIDTH {
                return Err(format!(
                    "streamed MoE checkpoint '{}' tensor '{name}' byte length {} != {}",
                    src_label.display(),
                    raw.len(),
                    expected_elems * HALF_BYTE_WIDTH
                ));
            }
            raw.as_chunks::<HALF_BYTE_WIDTH>()
                .0
                .iter()
                .map(|c| bytemuck::pod_read_unaligned::<half::f16>(c).to_f32())
                .collect()
        }
        DType::BF16 => {
            if raw.len() != expected_elems * HALF_BYTE_WIDTH {
                return Err(format!(
                    "streamed MoE checkpoint '{}' tensor '{name}' byte length {} != {}",
                    src_label.display(),
                    raw.len(),
                    expected_elems * HALF_BYTE_WIDTH
                ));
            }
            raw.as_chunks::<HALF_BYTE_WIDTH>()
                .0
                .iter()
                .map(|c| bytemuck::pod_read_unaligned::<half::bf16>(c).to_f32())
                .collect()
        }
        other => {
            return Err(format!(
                "streamed MoE checkpoint '{}' tensor '{name}' unsupported dtype {other:?}",
                src_label.display()
            ));
        }
    };
    if vals.len() != expected_elems || vals.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "streamed MoE checkpoint '{}' tensor '{name}' contains non-finite values",
            src_label.display()
        ));
    }
    Ok(vals)
}

fn attn_tensor_name(layer_idx: usize) -> String {
    format!("model.layers.{layer_idx}.self_attn.q_proj.weight")
}

fn gate_tensor_name(layer_idx: usize) -> String {
    format!("model.layers.{layer_idx}.mlp.gate.weight")
}

fn expert_tensor_name(layer_idx: usize, exp_idx: usize) -> String {
    format!("model.layers.{layer_idx}.mlp.experts.{exp_idx}.down_proj.weight")
}

fn parse_layer_and_expert(name: &str) -> Option<(usize, Option<usize>)> {
    let rest = name.strip_prefix(LAYER_KEY_PREFIX)?;
    let (l_str, tail) = rest.split_once('.')?;
    let l_idx = match l_str.parse::<usize>() {
        Ok(v) => v,
        Err(err) => {
            tracing::trace!(tensor = %name, error = %err, "non-integer layer index");
            return None;
        }
    };
    let dot_tail = format!(".{tail}");
    if let Some(exp_rest) = dot_tail.strip_prefix(EXPERT_KEY_MID)
        && let Some((e_str, _)) = exp_rest.split_once('.')
        && let Ok(e_idx) = e_str.parse::<usize>()
    {
        return Some((l_idx, Some(e_idx)));
    }
    Some((l_idx, None))
}

pub(super) fn probe_and_load_boundary_tables(
    ckpt_path: &Path,
    explicit_top_k: Option<usize>,
) -> Result<(PathBuf, ProbedMoeCheckpoint, Vec<f32>, Vec<f32>), String> {
    let resolved = resolve_safetensors_file(ckpt_path);
    let st = SafeTensors::open(&resolved)
        .map_err(|e| format!("open streamed MoE checkpoint '{}': {e}", resolved.display()))?;
    let emb_info = st.header().tensors.get(KEY_EMBED_TOKENS).ok_or_else(|| {
        format!(
            "streamed MoE checkpoint '{}' missing '{KEY_EMBED_TOKENS}'",
            resolved.display()
        )
    })?;
    let &[vocab_size, hidden_size] = emb_info.shape.as_slice() else {
        return Err(format!(
            "streamed MoE checkpoint '{}' '{KEY_EMBED_TOKENS}' must be 2D, got {:?}",
            resolved.display(),
            emb_info.shape.as_slice()
        ));
    };
    if vocab_size == 0 || hidden_size == 0 {
        return Err(format!(
            "streamed MoE checkpoint '{}' has zero vocab/hidden dimension",
            resolved.display()
        ));
    }

    let mut layer_set = BTreeSet::new();
    let mut expert_set = BTreeSet::new();
    for name in st.header().tensors.keys() {
        if let Some((l_idx, maybe_exp)) = parse_layer_and_expert(name) {
            layer_set.insert(l_idx);
            if let Some(e_idx) = maybe_exp {
                expert_set.insert(e_idx);
            }
        }
    }
    let num_layers = layer_set.len();
    let num_experts = expert_set.len();
    if num_layers == 0 || num_experts == 0 {
        return Err(format!(
            "streamed MoE checkpoint '{}' requires >= 1 layer and >= 1 expert (found layers={num_layers}, experts={num_experts})",
            resolved.display()
        ));
    }
    for l in 0..num_layers {
        if !layer_set.contains(&l) {
            return Err(format!(
                "streamed MoE checkpoint '{}' missing layer {l} of {num_layers}",
                resolved.display()
            ));
        }
        let a_name = attn_tensor_name(l);
        let g_name = gate_tensor_name(l);
        let a_info = st.header().tensors.get(&a_name).ok_or_else(|| {
            format!(
                "streamed MoE checkpoint '{}' missing '{a_name}'",
                resolved.display()
            )
        })?;
        if a_info.shape.as_slice() != [hidden_size, hidden_size] {
            return Err(format!(
                "streamed MoE checkpoint '{}' '{a_name}' shape {:?} != [{hidden_size}, {hidden_size}]",
                resolved.display(),
                a_info.shape.as_slice()
            ));
        }
        let g_info = st.header().tensors.get(&g_name).ok_or_else(|| {
            format!(
                "streamed MoE checkpoint '{}' missing '{g_name}'",
                resolved.display()
            )
        })?;
        if g_info.shape.as_slice() != [num_experts, hidden_size] {
            return Err(format!(
                "streamed MoE checkpoint '{}' '{g_name}' shape {:?} != [{num_experts}, {hidden_size}]",
                resolved.display(),
                g_info.shape.as_slice()
            ));
        }
        for e in 0..num_experts {
            let e_name = expert_tensor_name(l, e);
            let e_info = st.header().tensors.get(&e_name).ok_or_else(|| {
                format!(
                    "streamed MoE checkpoint '{}' missing '{e_name}'",
                    resolved.display()
                )
            })?;
            if e_info.shape.as_slice() != [hidden_size, hidden_size] {
                return Err(format!(
                    "streamed MoE checkpoint '{}' '{e_name}' shape {:?} != [{hidden_size}, {hidden_size}]",
                    resolved.display(),
                    e_info.shape.as_slice()
                ));
            }
        }
    }

    let meta_top_k = st
        .metadata()
        .get(META_TOPK_KEY)
        .and_then(|s| match s.parse::<usize>() {
            Ok(k) if k > 0 => Some(k),
            Ok(_) => None,
            Err(err) => {
                tracing::debug!(error = %err, "invalid num_experts_per_tok metadata");
                None
            }
        });
    let top_k = explicit_top_k
        .or(meta_top_k)
        .unwrap_or_else(|| DEFAULT_TOPK_FALLBACK.min(num_experts));
    if top_k == 0 || top_k > num_experts {
        return Err(format!(
            "invalid streamed MoE top_k={top_k} for num_experts={num_experts}"
        ));
    }

    let tok_embd = decode_st_strict(&st, &resolved, KEY_EMBED_TOKENS, &[vocab_size, hidden_size])?;
    let lm_head = if st.header().tensors.contains_key(KEY_LM_HEAD) {
        decode_st_strict(&st, &resolved, KEY_LM_HEAD, &[vocab_size, hidden_size])?
    } else {
        tok_embd.clone()
    };
    let probed = ProbedMoeCheckpoint {
        vocab_size,
        hidden_size,
        num_layers,
        num_experts,
        top_k,
    };
    Ok((resolved, probed, tok_embd, lm_head))
}

/// Disk-backed `SafeTensors` store streaming one layer at a time with copy-on-write LOMO shards.
#[derive(Debug)]
pub(crate) struct StreamedMoeCheckpointStore {
    source_checkpoint_path: PathBuf,
    cow_work_dir: PathBuf,
    owned_source_dir: Option<Arc<OwnedScratchDir>>,
    owned_cow_dir: Option<Arc<OwnedScratchDir>>,
    streamed_layer_loads: AtomicUsize,
}

impl Clone for StreamedMoeCheckpointStore {
    fn clone(&self) -> Self {
        let cloned_cow = match OwnedScratchDir::create_unique("cow_clone") {
            Ok(dir) => {
                match std::fs::read_dir(&self.cow_work_dir) {
                    Ok(entries) => {
                        for entry_res in entries {
                            match entry_res {
                                Ok(entry) => {
                                    let dst = dir.path().join(entry.file_name());
                                    if let Err(err) = std::fs::copy(entry.path(), &dst) {
                                        tracing::warn!(
                                            dst = %dst.display(),
                                            error = %err,
                                            "failed copying CoW layer shard during StreamedMoeTrainer::clone"
                                        );
                                    }
                                }
                                Err(err) => {
                                    tracing::debug!(
                                        error = %err,
                                        "failed reading CoW shard directory entry during StreamedMoeTrainer::clone"
                                    );
                                }
                            }
                        }
                    }
                    Err(err) => {
                        tracing::debug!(
                            dir = %self.cow_work_dir.display(),
                            error = %err,
                            "cow_work_dir unreadable during StreamedMoeTrainer::clone"
                        );
                    }
                }
                let p = dir.path().to_path_buf();
                (p, Some(Arc::new(dir)))
            }
            Err(err) => {
                tracing::warn!(error = %err, "fallback sharing cow_work_dir on StreamedMoeTrainer::clone");
                (self.cow_work_dir.clone(), self.owned_cow_dir.clone())
            }
        };
        Self {
            source_checkpoint_path: self.source_checkpoint_path.clone(),
            cow_work_dir: cloned_cow.0,
            owned_source_dir: self.owned_source_dir.clone(),
            owned_cow_dir: cloned_cow.1,
            streamed_layer_loads: AtomicUsize::new(
                self.streamed_layer_loads.load(Ordering::Relaxed),
            ),
        }
    }
}

impl StreamedMoeCheckpointStore {
    pub(super) fn new(
        source_checkpoint_path: PathBuf,
        explicit_work_dir: Option<&Path>,
        owned_source_dir: Option<Arc<OwnedScratchDir>>,
    ) -> Result<Self, String> {
        let (cow_work_dir, owned_cow) = if let Some(dir) = explicit_work_dir {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("create LOMO work_dir '{}': {e}", dir.display()))?;
            (dir.to_path_buf(), None)
        } else {
            let d = OwnedScratchDir::create_unique("cow")?;
            let p = d.path().to_path_buf();
            (p, Some(Arc::new(d)))
        };
        Ok(Self {
            source_checkpoint_path,
            cow_work_dir,
            owned_source_dir,
            owned_cow_dir: owned_cow,
            streamed_layer_loads: AtomicUsize::new(0),
        })
    }

    pub(super) fn source_path(&self) -> &Path {
        &self.source_checkpoint_path
    }

    pub(super) fn loads_count(&self) -> usize {
        self.streamed_layer_loads.load(Ordering::Relaxed)
    }

    fn layer_shard_path(&self, layer_idx: usize) -> PathBuf {
        self.cow_work_dir
            .join(format!("layer_{layer_idx}.safetensors"))
    }

    pub(super) fn stream_layer(
        &self,
        layer_idx: usize,
        hidden_size: usize,
        num_experts: usize,
    ) -> Result<StreamedLayerWeights, String> {
        let shard = self.layer_shard_path(layer_idx);
        let active_path = if shard.is_file() {
            shard.as_path()
        } else {
            self.source_checkpoint_path.as_path()
        };
        let st = SafeTensors::open(active_path).map_err(|e| {
            format!(
                "stream layer {layer_idx} from '{}': {e}",
                active_path.display()
            )
        })?;
        self.streamed_layer_loads.fetch_add(1, Ordering::Relaxed);
        let attn_w = decode_st_strict(
            &st,
            active_path,
            &attn_tensor_name(layer_idx),
            &[hidden_size, hidden_size],
        )?;
        let gate_w = decode_st_strict(
            &st,
            active_path,
            &gate_tensor_name(layer_idx),
            &[num_experts, hidden_size],
        )?;
        let mut expert_w = Vec::with_capacity(num_experts);
        for e_idx in 0..num_experts {
            expert_w.push(decode_st_strict(
                &st,
                active_path,
                &expert_tensor_name(layer_idx, e_idx),
                &[hidden_size, hidden_size],
            )?);
        }
        Ok(StreamedLayerWeights {
            attn_w,
            gate_w,
            expert_w,
        })
    }

    pub(super) fn persist_layer(
        &self,
        layer_idx: usize,
        hidden_size: usize,
        num_experts: usize,
        weights: &StreamedLayerWeights,
    ) -> Result<(), String> {
        let shard = self.layer_shard_path(layer_idx);
        let a_name = attn_tensor_name(layer_idx);
        let g_name = gate_tensor_name(layer_idx);
        let mut entries: Vec<(String, [usize; 2], &[f32])> = vec![
            (a_name, [hidden_size, hidden_size], &weights.attn_w),
            (g_name, [num_experts, hidden_size], &weights.gate_w),
        ];
        for (e_idx, ew) in weights.expert_w.iter().enumerate() {
            entries.push((
                expert_tensor_name(layer_idx, e_idx),
                [hidden_size, hidden_size],
                ew,
            ));
        }
        let mut declared = Vec::with_capacity(entries.len());
        for (name, shape, _) in &entries {
            declared.push(
                DeclaredTensor::new(name.clone(), DType::F32, Shape::from(*shape))
                    .map_err(|e| e.to_string())?,
            );
        }
        let prov = WriterProvenance {
            source_digests: vec![format!("lomo_layer_{layer_idx}")],
            source_scheme: "Plain(F32)".to_owned(),
            target_scheme: "Plain(F32)".to_owned(),
            group_size: PROVENANCE_GROUP_SIZE,
            estimator: "LomoFusedUpdate".to_owned(),
            calibration_digest: None,
            writer_version: env!("CARGO_PKG_VERSION").to_owned(),
            command_line: "flm finetune --param-filter lomo-full".to_owned(),
        };
        let mut meta = BTreeMap::new();
        prov.insert_into(&mut meta);
        let mut writer = AtomicFileSafeTensorsWriter::create(&shard, declared, meta)
            .map_err(|e| format!("create LOMO shard '{}': {e}", shard.display()))?;
        for (name, _, vals) in &entries {
            writer
                .write_tensor(name, bytemuck::cast_slice::<f32, u8>(vals))
                .map_err(|e| format!("write LOMO tensor '{name}': {e}"))?;
        }
        writer
            .finish()
            .map_err(|e| format!("finish LOMO shard '{}': {e}", shard.display()))?;
        Ok(())
    }

    pub(super) fn export_full_checkpoint(
        &self,
        dst_path: &Path,
        (vocab_size, hidden_size, num_layers, num_experts, top_k): (
            usize,
            usize,
            usize,
            usize,
            usize,
        ),
        tok_embd: &[f32],
        lm_head: &[f32],
    ) -> Result<(), String> {
        let mut entries: Vec<(String, [usize; 2], Vec<f32>)> = vec![
            (
                KEY_EMBED_TOKENS.to_owned(),
                [vocab_size, hidden_size],
                tok_embd.to_vec(),
            ),
            (
                KEY_LM_HEAD.to_owned(),
                [vocab_size, hidden_size],
                lm_head.to_vec(),
            ),
        ];
        for l_idx in 0..num_layers {
            let lw = self.stream_layer(l_idx, hidden_size, num_experts)?;
            entries.push((
                attn_tensor_name(l_idx),
                [hidden_size, hidden_size],
                lw.attn_w,
            ));
            entries.push((
                gate_tensor_name(l_idx),
                [num_experts, hidden_size],
                lw.gate_w,
            ));
            for (e_idx, ew) in lw.expert_w.into_iter().enumerate() {
                entries.push((
                    expert_tensor_name(l_idx, e_idx),
                    [hidden_size, hidden_size],
                    ew,
                ));
            }
        }
        write_safetensors_entries(dst_path, &entries, top_k)
    }
}

fn write_safetensors_entries(
    dst_path: &Path,
    entries: &[(String, [usize; 2], Vec<f32>)],
    top_k: usize,
) -> Result<(), String> {
    let mut declared = Vec::with_capacity(entries.len());
    for (name, shape, _) in entries {
        declared.push(
            DeclaredTensor::new(name.clone(), DType::F32, Shape::from(*shape))
                .map_err(|e| e.to_string())?,
        );
    }
    let prov = WriterProvenance {
        source_digests: vec!["streamed_moe_checkpoint".to_owned()],
        source_scheme: "Plain(F32)".to_owned(),
        target_scheme: "Plain(F32)".to_owned(),
        group_size: PROVENANCE_GROUP_SIZE,
        estimator: "StreamedMoeSafeTensors".to_owned(),
        calibration_digest: None,
        writer_version: env!("CARGO_PKG_VERSION").to_owned(),
        command_line: "flm finetune".to_owned(),
    };
    let mut meta = BTreeMap::new();
    prov.insert_into(&mut meta);
    meta.insert(META_TOPK_KEY.to_owned(), top_k.to_string());
    let mut writer = AtomicFileSafeTensorsWriter::create(dst_path, declared, meta)
        .map_err(|e| format!("create SafeTensors '{}': {e}", dst_path.display()))?;
    for (name, _, vals) in entries {
        writer
            .write_tensor(name, bytemuck::cast_slice::<f32, u8>(vals))
            .map_err(|e| format!("write SafeTensors '{name}': {e}"))?;
    }
    writer
        .finish()
        .map_err(|e| format!("finish SafeTensors '{}': {e}", dst_path.display()))?;
    Ok(())
}

/// Write a valid deterministic `MoE` `.safetensors` checkpoint to `dst_path` on disk (`L179.D`).
///
/// # Errors
/// Returns an error if `config` geometry is invalid or disk writing fails.
pub fn write_moe_safetensors_checkpoint(
    dst_path: &Path,
    config: StreamedMoeConfig,
    seed: u64,
) -> Result<(), String> {
    if config.num_layers == 0
        || config.hidden_size == 0
        || config.num_experts == 0
        || config.top_k == 0
        || config.top_k > config.num_experts
        || config.vocab_size == 0
    {
        return Err(format!("invalid StreamedMoeConfig geometry: {config:?}"));
    }
    let mut rng = JobSeededRng::new(seed);
    let sample_vec = |len: usize, limit: f32, r: &mut JobSeededRng| -> Vec<f32> {
        (0..len).map(|_i| r.uniform_signed_f32(limit)).collect()
    };
    let (v, d, nl, ne) = (
        config.vocab_size,
        config.hidden_size,
        config.num_layers,
        config.num_experts,
    );
    let mut entries = Vec::with_capacity(2 + nl * (2 + ne));
    entries.push((
        KEY_EMBED_TOKENS.to_owned(),
        [v, d],
        sample_vec(v * d, MOE_WEIGHT_INIT_LIMIT, &mut rng),
    ));
    entries.push((
        KEY_LM_HEAD.to_owned(),
        [v, d],
        sample_vec(v * d, LM_HEAD_INIT_LIMIT, &mut rng),
    ));
    for l_idx in 0..nl {
        entries.push((
            attn_tensor_name(l_idx),
            [d, d],
            sample_vec(d * d, MOE_WEIGHT_INIT_LIMIT, &mut rng),
        ));
        entries.push((
            gate_tensor_name(l_idx),
            [ne, d],
            sample_vec(ne * d, MOE_WEIGHT_INIT_LIMIT, &mut rng),
        ));
        for e_idx in 0..ne {
            entries.push((
                expert_tensor_name(l_idx, e_idx),
                [d, d],
                sample_vec(d * d, MOE_WEIGHT_INIT_LIMIT, &mut rng),
            ));
        }
    }
    write_safetensors_entries(dst_path, &entries, config.top_k)
}
