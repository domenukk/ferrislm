//! GGUF v3 checkpoint loader and tensor mapper (`L144.A.1`, `L172.C.1`).

mod config;
mod io;
mod lfm3;
mod mtp;
mod subblock;

use std::{path::Path, sync::Arc};

use flm_common::{
    AttentionSpec, Error, LayerIdx, LayerPlan, MlpSpec, ModelSpec, NormKind, Result, RoutingSpec,
    memory_budget::{FitPlan, FitStatus, FitTarget},
    policy::{DeviceProfile, MemoryArchitecture},
};
use flm_quant::GROUP_SIZE;
use flm_safetensors::{GgufMappedStore, GgufMetadataValue, GgufTensorType};
use gpu_compute::ComputeDevice;

pub(crate) use self::subblock::gguf_subblock_affine8_sb;
pub use self::{
    config::build_gguf_model_spec,
    io::{discover_sibling_mmproj, is_supported_gguf_block_type, validate_gguf_tensor_types},
    mtp::count_trailing_gguf_nextn_blocks,
};
use self::{
    config::canonical_gguf_arch,
    io::{
        advise_gguf_tensor_dontneed, f64_eps_to_f32, load_bytes_with_mode, load_float_vec,
        load_quant_lin, load_quant_lin_deferred, load_quant_lin_deferred_shared,
        load_quant_lin_mode, load_rmsnorm, load_store_subslice_lin, missing_gguf_tensor, req_bytes,
        req_desc,
    },
};
use super::{
    ActiveLayerMask,
    qwen_linear::{FUSED_QK_BLOCKS, QwenLinearAttnLayout},
};
use crate::{
    AttentionModule, DecoderLayer, DenseMlp, ExpertBundle, KdaAttention, MlaAttention, MlpModule,
    Model, ModelConfig, MoeBlock, QuantLinear, RmsNorm,
    arch::{
        ArchRegistry, Architecture, TensorNamer, TensorRole, WeightPart,
        namer::default_gguf_tensor_name,
    },
    constants::{KDA_CONV_KERNEL_SIZE, QUANT_GROUP_SIZE},
    modules::{
        gqa::{GqaAttention, GqaConfig, GqaProjections},
        kda::{KdaCpuWeights, KdaProjections},
        linear::{GgufGpuUploadMode, GgufStoreSubslice, RepackedTiles},
        mla::MlaProjections,
    },
};

type Store = GgufMappedStore;
type GT = GgufTensorType;
type TR = TensorRole;
type MV = GgufMetadataValue;
type Shape2 = (usize, usize);
type Span3 = (usize, usize, usize);
type DevCtx<'a> = Option<&'a Arc<dyn ComputeDevice>>;
type TripleVec<T> = (Vec<T>, Vec<T>, Vec<T>);

const DEFAULT_NORM_EPS: f32 = 1e-5_f32;
const NO_LOGIT_SOFTCAP: f32 = 0.0_f32;
const MMPROJ_PFX: &str = "mmproj-";
const MMPROJ_EXACT: &str = "mmproj.gguf";
const GGUF_EXT: &str = "gguf";
const META_ARCH: &str = "general.architecture";
const META_CHAT_TMPL: &str = "tokenizer.chat_template";
const META_EMB_LEN: &str = "embedding_length";

const BLK_PFX: &str = "blk";
const W_SFX: &str = "weight";
const SFX_QNORM: &str = "attn_q_norm.weight";
const SFX_KNORM: &str = "attn_k_norm.weight";
const SFX_ATTN_SINKS: &str = "attn_sinks.weight";
const SFX_ROUTER_BIAS: &str = "ffn_gate_inp.bias";
const SFX_EXP_UP_BIAS: &str = "ffn_up_exps.bias";
const SFX_EXP_GATE_BIAS: &str = "ffn_gate_exps.bias";
const SFX_EXP_DOWN_BIAS: &str = "ffn_down_exps.bias";
const SFX_SHEXP_GATE: &str = "ffn_gate_inp_shexp.weight";
const SFX_SSM_A: &str = ".ssm_a";
const SFX_SSM_A_WEIGHT: &str = ".ssm_a.weight";
const ERR_BAD_SSM_A: &str =
    "GGUF ssm_a tensor must contain strictly negative finite -exp(A_log) values";
const MID_EXPS: (&str, &str, &str) = ("ffn_up", "ffn_gate", "ffn_down");
const ALT_ROLES_TABLE: [&str; 25] = [
    "q_a_proj.weight",
    "q_a_layernorm.weight",
    "q_b_proj.weight",
    "kv_a_proj_with_mqa.weight",
    "kv_a_layernorm.weight",
    "kv_b_proj.weight",
    "attn_g.weight g_proj.weight",
    "o_proj.weight dense.weight",
    "attn_qkv.weight ssm_in.weight kda_qkv.weight",
    "kda_q.weight ssm_q.weight attn_q.weight",
    "kda_k.weight ssm_k.weight attn_k.weight",
    "kda_v.weight ssm_v.weight attn_v.weight",
    "kda_f.weight ssm_alpha.weight ssm_f.weight",
    "kda_b.weight ssm_beta.weight ssm_b.weight",
    "attn_gate.weight kda_g.weight ssm_z.weight ssm_g.weight",
    "kda_o.weight kda_out.weight attn_output.weight",
    "kda_q_conv1d.weight ssm_q_conv1d.weight",
    "kda_k_conv1d.weight ssm_k_conv1d.weight",
    "kda_v_conv1d.weight ssm_v_conv1d.weight",
    "ssm_conv1d.weight kda_conv1d.weight",
    "kda_a_log.weight kda_a_log ssm_a ssm_a.weight",
    "kda_dt_bias.weight kda_dt_bias ssm_dt.bias",
    "kda_o_norm.weight ssm_norm.weight",
    "exp_probs_b.bias",
    "post_attention_norm.weight",
];

const ERR_UNSUPPORTED_BLOCK: &str = "has unsupported block type (no zero-copy kernel available)";
const ERR_MISSING_TENSOR: &str = "missing required GGUF tensor";
const ERR_MISSING_SHARD_HINT: &str = "ensure its split .gguf shard is downloaded";
const ERR_BAD_SHAPE: &str = "invalid GGUF tensor shape or byte length";
const ERR_BAD_HDR: &str = "GGUF block slice out of bounds";
const ERR_LAYER_CFG: &str = "invalid layer config index in ModelSpec";
const ERR_MISSING_ARCH: &str = "missing GGUF architecture key";
const LOG_MMPROJ_IO: &str = "mmproj sibling discovery I/O warning";
const LOG_MMPROJ_OK: &str = "Loaded sibling mmproj GGUF";
const LOG_EPS_CONV: &str = "failed converting norm epsilon f64 to f32";
const EMPTY_STR: &str = "";

fn terr(e: impl std::fmt::Display) -> Error {
    Error::Tensor(e.to_string())
}

fn cerr(e: impl std::fmt::Display) -> Error {
    Error::Config(e.to_string())
}

fn gerr(e: impl std::fmt::Display) -> Error {
    Error::Compute(e.to_string())
}

const fn role_alt_gguf_suffixes(role: TR) -> &'static str {
    match role {
        TR::MlaQaProj(_) => ALT_ROLES_TABLE[0],
        TR::MlaQaLayernorm(_) => ALT_ROLES_TABLE[1],
        TR::MlaQbProj(_) => ALT_ROLES_TABLE[2],
        TR::MlaKvAProj(_) => ALT_ROLES_TABLE[3],
        TR::MlaKvALayernorm(_) => ALT_ROLES_TABLE[4],
        TR::MlaKvBProj(_) => ALT_ROLES_TABLE[5],
        TR::MlaGProj(_) => ALT_ROLES_TABLE[6],
        TR::MlaDense(_) | TR::GqaOProj(_) => ALT_ROLES_TABLE[7],
        TR::KdaQkvProj(_) => ALT_ROLES_TABLE[8],
        TR::KdaQProj(_) => ALT_ROLES_TABLE[9],
        TR::KdaKProj(_) => ALT_ROLES_TABLE[10],
        TR::KdaVProj(_) => ALT_ROLES_TABLE[11],
        TR::KdaFProj(_) => ALT_ROLES_TABLE[12],
        TR::KdaBProj(_) => ALT_ROLES_TABLE[13],
        TR::KdaGProj(_) => ALT_ROLES_TABLE[14],
        TR::KdaOProj(_) => ALT_ROLES_TABLE[15],
        TR::KdaQConv(_) => ALT_ROLES_TABLE[16],
        TR::KdaKConv(_) => ALT_ROLES_TABLE[17],
        TR::KdaVConv(_) => ALT_ROLES_TABLE[18],
        TR::KdaConv1d(_) => ALT_ROLES_TABLE[19],
        TR::KdaALog(_) => ALT_ROLES_TABLE[20],
        TR::KdaDtBias(_) => ALT_ROLES_TABLE[21],
        TR::KdaONorm(_) => ALT_ROLES_TABLE[22],
        TR::MoeExpertBias(_) => ALT_ROLES_TABLE[23],
        TR::LayerPostAttentionNorm(_) => ALT_ROLES_TABLE[24],
        _ => EMPTY_STR,
    }
}

const fn sparse_endpoint_bytes(spec: &ModelSpec, mask: ActiveLayerMask) -> u64 {
    let row_b = spec.quant.row_bytes(spec.dims.hidden_size);
    let vocab_b = spec.dims.vocab_size.saturating_mul(row_b) as u64;
    let norm_b = spec.dims.hidden_size.saturating_mul(size_of::<f32>()) as u64;
    let (emb, hd, tied) = (
        mask.includes_embed(),
        mask.includes_head(),
        spec.dims.tie_word_embeddings,
    );
    match (emb, hd, tied) {
        (false, false, _) => 0,
        (true, false, _) => vocab_b,
        (false, true, _) | (true, true, true) => vocab_b.saturating_add(norm_b),
        (true, true, false) => vocab_b.saturating_mul(2).saturating_add(norm_b),
    }
}

fn local_moe_expert_floor_bytes(spec: &ModelSpec, mask: ActiveLayerMask) -> u64 {
    let (mut moe_layers, mut routed_sum) = (0usize, 0usize);
    for plan in &spec.layers {
        if mask.is_layer_active(plan.layer_idx.get())
            && let Some(MlpSpec::Moe(moe)) = spec.mlp_cfgs.get(plan.mlp_cfg.get())
        {
            moe_layers = moe_layers.saturating_add(1);
            routed_sum = routed_sum.saturating_add(moe.n_routed.get());
        }
    }
    if moe_layers == 0 {
        return 0;
    }
    let min_s = moe_layers.saturating_mul(spec.num_experts_per_tok() * 2);
    let slots = min_s.max(flm_common::policy::MIN_SLOTS).min(routed_sum);
    (slots as u64).saturating_mul(spec.expert_bundle_bytes() as u64)
}

pub(crate) fn admit_gguf_fit_plan_for_budget(
    avail: u64,
    unified: bool,
    spec: &ModelSpec,
    mask: ActiveLayerMask,
) -> Result<()> {
    let mut p = DeviceProfile::default();
    p.memory.total_ram_bytes = avail.saturating_mul(2);
    (
        p.memory.available_budget_bytes,
        p.memory.device_local_budget_bytes,
    ) = (avail, avail);
    p.memory.architecture = if unified {
        MemoryArchitecture::Unified
    } else {
        MemoryArchitecture::Discrete
    };
    let total = spec.layers.len();
    let active = mask.active_layer_count(total);
    let remote = total.saturating_sub(active);
    let plan = match (matches!(mask, ActiveLayerMask::All), active == 0) {
        (true, _) => FitPlan::solve(&p, spec, &FitTarget::for_model(spec)),
        (false, true) => {
            let mut cs = spec.clone();
            (cs.layers, cs.attn_cfgs, cs.mlp_cfgs) = (Vec::new(), Vec::new(), Vec::new());
            let mut t = FitTarget::for_model(&cs);
            (t.resident_weight_bytes, t.remote_layers) =
                (sparse_endpoint_bytes(spec, mask), remote);
            FitPlan::solve(&p, &cs, &t)
        }
        (false, false) => {
            let mut t = FitTarget::for_model(spec);
            t.remote_layers = remote;
            t.allocated_expert_cache_bytes =
                (!spec.is_dense()).then(|| local_moe_expert_floor_bytes(spec, mask));
            FitPlan::solve(&p, spec, &t)
        }
    };
    if let FitStatus::DoesNotFit {
        shortfall_bytes,
        required_bytes,
        available_bytes,
    } = plan.status
    {
        return Err(Error::FeasibilityFloorExceeded {
            required_bytes,
            available_bytes,
            shortfall_bytes,
        });
    }
    Ok(())
}

fn admit_gguf_fit_plan(
    context: &dyn ComputeDevice,
    spec: &ModelSpec,
    mask: ActiveLayerMask,
) -> Result<()> {
    let caps = flm_common::host_capabilities(context);
    let avail = match caps.device_memory_bytes {
        0 => flm_stream::read_mem_available_bytes().map_err(gerr)?,
        b => b,
    };
    admit_gguf_fit_plan_for_budget(avail, caps.unified_memory, spec, mask)
}

struct GgufLayerLoadCtx<'a> {
    store: &'a Arc<Store>,
    context: &'a Arc<dyn ComputeDevice>,
    namer: &'a dyn TensorNamer,
    spec: &'a ModelSpec,
    layer_idx: usize,
    eps: f32,
    hadamard: Option<&'a Arc<flm_quant::PrismHadamardMetadata>>,
}

impl GgufLayerLoadCtx<'_> {
    fn blk(&self, sfx: &str) -> String {
        format!("{BLK_PFX}.{}.{sfx}", self.layer_idx)
    }
    fn role_primary(&self, role: TR) -> Option<String> {
        self.namer
            .gguf_name(role, WeightPart::Weight)
            .or_else(|| default_gguf_tensor_name(role, WeightPart::Weight))
            .map(|n| n.0)
    }
    fn find(&self, role: TR) -> Option<String> {
        if let Some(n) = self
            .role_primary(role)
            .filter(|n| self.store.tensors().contains_key(n))
        {
            return Some(n);
        }
        role_alt_gguf_suffixes(role)
            .split_whitespace()
            .map(|s| self.blk(s))
            .find(|c| self.store.tensors().contains_key(c))
    }
    fn find_sfx(&self, sfx: &str) -> Option<String> {
        let cand = self.blk(sfx);
        self.store.tensors().contains_key(&cand).then_some(cand)
    }
    fn req(&self, role: TR) -> Result<String> {
        self.find(role).ok_or_else(|| {
            let nm = self.role_primary(role).unwrap_or_else(|| {
                role_alt_gguf_suffixes(role)
                    .split_whitespace()
                    .next()
                    .map_or_else(|| format!("{role:?}"), |s| self.blk(s))
            });
            missing_gguf_tensor(&nm)
        })
    }
    fn lin_name(&self, nm: &str, in_f: usize, out_f: usize) -> Result<QuantLinear> {
        load_quant_lin_deferred_shared(
            self.store,
            nm,
            (in_f, out_f),
            Some(self.context),
            self.hadamard,
        )
    }
    fn defer_bytes(&self, nm: &str, gt: GT, raw: &[u8], sh: Shape2) -> Result<QuantLinear> {
        let m = GgufGpuUploadMode::DeferToGraphWeights;
        load_bytes_with_mode(nm, gt, raw, sh, Some(self.context), m, self.hadamard)
    }
    fn lin(&self, role: TR, in_f: usize, out_f: usize) -> Result<QuantLinear> {
        self.lin_name(&self.req(role)?, in_f, out_f)
    }
    fn moe_shared_lin(&self, role: TR, in_f: usize, out_f: usize) -> Result<QuantLinear> {
        let nm = self.req(role)?;
        let m = GgufGpuUploadMode::DeferStackedMoeExpert;
        load_quant_lin_mode(
            self.store,
            &nm,
            (in_f, out_f),
            Some(self.context),
            m,
            self.hadamard,
        )
    }
    fn norm(&self, role: TR, dim: usize) -> Result<RmsNorm> {
        let nm = self.req(role)?;
        load_rmsnorm(self.store, &nm, dim, self.eps, self.spec.norm.kind)
    }
    fn fv(&self, nm: &str, len: usize) -> Result<Vec<f32>> {
        load_float_vec(self.store, nm, len, self.hadamard.map(Arc::as_ref))
    }
    fn numel(&self, nm: &str) -> Result<usize> {
        req_desc(self.store, nm)?
            .dimensions
            .iter()
            .try_fold(1usize, |acc, &d| {
                let dim = usize::try_from(d).map_err(terr)?;
                acc.checked_mul(dim).ok_or_else(|| {
                    Error::Tensor(format!("GGUF '{nm}': tensor element count overflow"))
                })
            })
    }
    fn per_expert_types_uniform(&self, mid: &str, ne: usize) -> bool {
        let gt_at = |e| {
            self.store
                .tensors()
                .get(&self.blk(&format!("{mid}.{e}.{W_SFX}")))
                .map(|d| d.ggml_type)
        };
        gt_at(0).is_some_and(|g0| (1..ne).all(|e| gt_at(e) == Some(g0)))
    }
    fn exp(
        &self,
        st: Option<&str>,
        mid: &str,
        (ne, e): Shape2,
        sh: Shape2,
        unif: bool,
    ) -> Result<QuantLinear> {
        let (s_m, m_m) = (
            GgufGpuUploadMode::DeferStackedMoeExpert,
            GgufGpuUploadMode::DeferStackedMoeExpertMixedAffine8,
        );
        if let Some(sn) = st {
            let (gt, raw) = req_bytes(self.store, sn)?;
            if ne == 0 || !raw.len().is_multiple_of(ne) {
                return Err(Error::Tensor(format!("GGUF '{sn}': {ERR_BAD_SHAPE}")));
            }
            let eb = raw.len().div_euclid(ne);
            let byte_offset = e.saturating_mul(eb);
            let sub = raw
                .get(byte_offset..byte_offset + eb)
                .ok_or_else(|| Error::Tensor(ERR_BAD_HDR.to_owned()))?;
            let subslice = GgufStoreSubslice {
                store: self.store,
                tensor_name: sn,
                byte_offset,
            };
            return load_store_subslice_lin(
                Some(subslice),
                sn,
                (gt, sub),
                sh,
                Some(self.context),
                s_m,
                self.hadamard,
            );
        }
        let sfx = format!("{mid}.{e}.{W_SFX}");
        let nm = self
            .find_sfx(&sfx)
            .ok_or_else(|| missing_gguf_tensor(&self.blk(&sfx)))?;
        load_quant_lin_mode(
            self.store,
            &nm,
            sh,
            Some(self.context),
            if unif { s_m } else { m_m },
            self.hadamard,
        )
    }
}

fn load_gguf_gqa(ctx: &GgufLayerLoadCtx<'_>, g: &flm_common::GqaSpec) -> Result<GqaAttention> {
    let (l, h) = (ctx.layer_idx, ctx.spec.dims.hidden_size);
    let (base_q, kv_dim) = (g.q_heads.get() * g.head_dim, g.kv_heads.get() * g.head_dim);
    let q_out = base_q * if g.attn_output_gate { 2 } else { 1 };
    let raw_q = ctx.lin(TR::GqaQProj(l), h, q_out)?;
    let q_proj = if g.attn_output_gate {
        raw_q.deinterleave_heads_2(g.q_heads.get(), g.head_dim)?
    } else {
        raw_q
    };
    let qk_k = g.qk_norm.unwrap_or(ctx.spec.norm.kind);
    let opt_n = |s: &str| {
        ctx.find_sfx(s)
            .map(|n| load_rmsnorm(ctx.store, &n, g.head_dim, ctx.eps, qk_k))
            .transpose()
    };
    let cfg = GqaConfig {
        num_heads: g.q_heads.get(),
        num_kv_heads: g.kv_heads.get(),
        head_dim: g.head_dim,
        softcap: g.logit_softcap.unwrap_or(NO_LOGIT_SOFTCAP),
        sliding_window: g.sliding_window.map_or(0, flm_common::WindowSize::get),
        rope_theta: ctx.spec.rope.theta,
        rope_style: ctx.spec.rope.style,
        attn_output_gate: g.attn_output_gate,
        partial_rotary_factor: ctx.spec.rope.partial_rotary_factor,
    };
    let k_proj = ctx.lin(TR::GqaKProj(l), h, kv_dim)?;
    let v_proj =
        if ctx.find(TR::GqaVProj(l)).is_none() && ctx.spec.arch == flm_common::ArchId::GEMMA2 {
            k_proj.clone()
        } else {
            ctx.lin(TR::GqaVProj(l), h, kv_dim)?
        };
    let projs = GqaProjections {
        q_proj,
        k_proj,
        v_proj,
        o_proj: ctx.lin(TR::GqaOProj(l), base_q, h)?,
        q_norm: opt_n(SFX_QNORM)?,
        k_norm: opt_n(SFX_KNORM)?,
    };
    let mut gqa = GqaAttention::new(cfg, projs).with_rope_spec(&ctx.spec.rope);
    let opt_b = |r: TR, d: usize| {
        ctx.namer
            .gguf_name(r, WeightPart::Biases)
            .filter(|n| ctx.store.tensors().contains_key(&n.0))
            .map(|n| ctx.fv(&n.0, d))
            .transpose()
    };
    let qb = match opt_b(TR::GqaQProj(l), q_out)? {
        Some(raw_qb) if g.attn_output_gate => Some(super::gqa::deinterleave_gated_q_bias(
            &raw_qb,
            g.q_heads.get(),
            g.head_dim,
            "attn_q.bias",
        )?),
        other => other,
    };
    let kb = opt_b(TR::GqaKProj(l), kv_dim)?;
    let vb = opt_b(TR::GqaVProj(l), kv_dim)?;
    let ob = opt_b(TR::GqaOProj(l), h)?;
    if g.qkv_bias || qb.is_some() || kb.is_some() || vb.is_some() {
        gqa = gqa.with_qkv_biases(qb, kb, vb);
    }
    if ob.is_some() {
        gqa = gqa.with_o_bias(ob);
    }
    if let Some(sn) = ctx.find_sfx(SFX_ATTN_SINKS) {
        gqa = gqa.with_attn_sinks(Some(ctx.fv(&sn, g.q_heads.get())?));
    }
    if let Some(gn) = ctx.find_sfx(lfm3::SFX_GGUF_ATTN_GATE) {
        let gate_proj = ctx.lin_name(&gn, h, g.q_heads.get())?;
        gqa = gqa.with_head_attn_gate_proj(Some(gate_proj));
    }
    if let Some(layer_rope) = ctx.spec.quirks.layer_rope(l) {
        gqa.rope_theta = layer_rope.theta;
        gqa.rope_style = layer_rope.style;
        gqa = gqa.with_rope_spec(layer_rope);
    }
    Ok(gqa)
}

fn rep_blocks<T: Copy>(src: &[T], bl: usize, (st, cnt, r): Span3) -> Result<Vec<T>> {
    let mut out = Vec::with_capacity(cnt * bl * r);
    for b in 0..cnt {
        let sl = src
            .get((st + b) * bl..(st + b + 1) * bl)
            .ok_or_else(|| Error::Tensor(ERR_BAD_HDR.to_owned()))?;
        for _ in 0..r {
            out.extend_from_slice(sl);
        }
    }
    Ok(out)
}

fn tile_blocks<T: Copy>(src: &[T], bl: usize, (st, cnt, r): Span3) -> Result<Vec<T>> {
    let start = st
        .checked_mul(bl)
        .ok_or_else(|| Error::Tensor(ERR_BAD_HDR.to_owned()))?;
    let span = cnt
        .checked_mul(bl)
        .ok_or_else(|| Error::Tensor(ERR_BAD_HDR.to_owned()))?;
    let end = start
        .checked_add(span)
        .ok_or_else(|| Error::Tensor(ERR_BAD_HDR.to_owned()))?;
    let total = span
        .checked_mul(r)
        .ok_or_else(|| Error::Tensor(ERR_BAD_HDR.to_owned()))?;
    let sl = src
        .get(start..end)
        .ok_or_else(|| Error::Tensor(ERR_BAD_HDR.to_owned()))?;
    let mut out = Vec::with_capacity(total);
    for _ in 0..r {
        out.extend_from_slice(sl);
    }
    Ok(out)
}

fn split_qkv<T: Copy>(nm: &str, src: &[T], rows: usize, (nh, hd): Shape2) -> Result<TripleVec<T>> {
    if rows == 0 || !src.len().is_multiple_of(rows) {
        return Err(Error::Tensor(format!("GGUF '{nm}': {ERR_BAD_SHAPE}")));
    }
    let lay = QwenLinearAttnLayout::from_dims(rows, nh, hd, KDA_CONV_KERNEL_SIZE)?;
    let (kh, rep, hb) = (
        lay.key_heads(),
        lay.expand_factor(),
        src.len().div_euclid(rows) * hd,
    );
    Ok((
        tile_blocks(src, hb, (0, kh, rep))?,
        tile_blocks(src, hb, (kh, kh, rep))?,
        tile_blocks(src, hb, (kh * FUSED_QK_BLOCKS, nh, 1))?,
    ))
}

fn load_gguf_kda(ctx: &GgufLayerLoadCtx<'_>, k: &flm_common::KdaSpec) -> Result<KdaAttention> {
    let (l, h) = (ctx.layer_idx, ctx.spec.dims.hidden_size);
    let (nh, hd, ck) = (k.num_heads.get(), k.head_dim, k.conv_kernel_size);
    let pd = nh * hd;
    let div_len = |nm: &str, tot: usize, d: usize| -> Result<usize> {
        (d > 0 && tot.is_multiple_of(d))
            .then(|| tot.div_euclid(d))
            .ok_or_else(|| Error::Tensor(format!("GGUF '{nm}': {ERR_BAD_SHAPE}")))
    };
    let (q_proj, k_proj, v_proj, is_qwen) = if let Some(qn) = ctx.find(TR::KdaQkvProj(l)) {
        let ((gt, raw), rows) = (
            req_bytes(ctx.store, &qn)?,
            div_len(&qn, ctx.numel(&qn)?, h)?,
        );
        let (qb, kb, vb) = split_qkv(&qn, raw, rows, (nh, hd))?;
        advise_gguf_tensor_dontneed(ctx.store, &qn);
        let mk = |b: &[u8]| ctx.defer_bytes(&qn, gt, b, (h, pd));
        (mk(&qb)?, mk(&kb)?, mk(&vb)?, true)
    } else {
        let [qp, kp, vp] = [TR::KdaQProj(l), TR::KdaKProj(l), TR::KdaVProj(l)];
        (
            ctx.lin(qp, h, pd)?,
            ctx.lin(kp, h, pd)?,
            ctx.lin(vp, h, pd)?,
            false,
        )
    };
    let fnm = ctx.req(TR::KdaFProj(l))?;
    let f_proj = if ctx.numel(&fnm)? == nh * h && hd > 1 {
        let (gt, raw) = req_bytes(ctx.store, &fnm)?;
        let rep = rep_blocks(raw, raw.len().div_euclid(nh), (0, nh, hd))?;
        advise_gguf_tensor_dontneed(ctx.store, &fnm);
        ctx.defer_bytes(&fnm, gt, &rep, (h, pd))?
    } else {
        ctx.lin_name(&fnm, h, pd)?
    };
    let projs = KdaProjections {
        q_proj,
        k_proj,
        v_proj,
        f_proj,
        b_proj: ctx.lin(TR::KdaBProj(l), h, nh)?,
        g_proj: ctx.lin(TR::KdaGProj(l), h, pd)?,
        o_proj: ctx.lin(TR::KdaOProj(l), pd, h)?,
    };
    let convs = [TR::KdaQConv(l), TR::KdaKConv(l), TR::KdaVConv(l)].map(|r| ctx.find(r));
    let (q_conv_weight, k_conv_weight, v_conv_weight) = if let [Some(q), Some(kv), Some(v)] = convs
    {
        (
            ctx.fv(&q, pd * ck)?,
            ctx.fv(&kv, pd * ck)?,
            ctx.fv(&v, pd * ck)?,
        )
    } else {
        let cn = ctx.req(TR::KdaConv1d(l))?;
        let nel = ctx.numel(&cn)?;
        split_qkv(&cn, &ctx.fv(&cn, nel)?, div_len(&cn, nel, ck)?, (nh, hd))?
    };
    let dt_n = ctx.req(TR::KdaDtBias(l))?;
    let raw_dt = ctx.fv(&dt_n, ctx.numel(&dt_n)?)?;
    let dt_bias = match raw_dt.len() {
        len if len == pd => raw_dt,
        len if len == nh => rep_blocks(&raw_dt, 1, (0, nh, hd))?,
        _ => return Err(Error::Tensor(format!("GGUF '{dt_n}': {ERR_BAD_SHAPE}"))),
    };
    let a_name = ctx.req(TR::KdaALog(l))?;
    let a_log = convert_gguf_kda_a_log(&a_name, ctx.fv(&a_name, nh)?)?;
    let weights = KdaCpuWeights {
        q_conv_weight,
        k_conv_weight,
        v_conv_weight,
        a_log,
        dt_bias,
        o_norm: ctx.norm(TR::KdaONorm(l), hd)?,
    };
    Ok(KdaAttention::new(projs, weights)
        .with_qwen_mode(is_qwen)
        .with_allow_neg_eigval(ctx.spec.quirks.linear_allow_neg_eigval()))
}

/// Converts GGUF `LLM_TENSOR_SSM_A_NOSCAN` (`blk.{l}.ssm_a` = `-exp(A_log)`) back into
/// `A_log = ln(-ssm_a)` expected by [`KdaAttention`], leaving `kda_a_log` tensors untouched.
fn convert_gguf_kda_a_log(name: &str, mut values: Vec<f32>) -> Result<Vec<f32>> {
    if !name.ends_with(SFX_SSM_A) && !name.ends_with(SFX_SSM_A_WEIGHT) {
        return Ok(values);
    }
    for slot in &mut values {
        let v = *slot;
        if !v.is_finite() || v >= 0.0_f32 {
            return Err(Error::Tensor(format!(
                "GGUF '{name}': {ERR_BAD_SSM_A} (got {v})"
            )));
        }
        *slot = (-v).ln();
    }
    Ok(values)
}

fn load_gguf_moe(ctx: &GgufLayerLoadCtx<'_>, moe_cfg: &flm_common::MoeSpec) -> Result<MoeBlock> {
    let (l, h) = (ctx.layer_idx, ctx.spec.dims.hidden_size);
    let (ne, inter) = (moe_cfg.n_routed.get(), moe_cfg.intermediate);
    let sh_i = moe_cfg.shared.as_ref().map_or(0, |s| s.intermediate);
    let gate_weight = ctx.fv(&ctx.req(TR::MoeRouterGate(l))?, ne * h)?;
    let expert_bias = ctx
        .find(TR::MoeExpertBias(l))
        .map_or(Ok(Vec::new()), |b| ctx.fv(&b, ne))?;
    let z_lin = |i, o| QuantLinear::zeros_with_group_size(i, o, GROUP_SIZE);
    let (sh_up, sh_gate, sh_down) = if sh_i > 0 && ctx.find(TR::MoeSharedUpProj(l)).is_some() {
        let u = ctx.moe_shared_lin(TR::MoeSharedUpProj(l), h, sh_i)?;
        let g = ctx.moe_shared_lin(TR::MoeSharedGateProj(l), h, sh_i)?;
        (u, g, ctx.moe_shared_lin(TR::MoeSharedDownProj(l), sh_i, h)?)
    } else {
        (z_lin(h, 0), z_lin(h, 0), z_lin(0, h))
    };
    let [su, sg, sd] = [
        TR::MoeExpertsUpProj(l),
        TR::MoeExpertsGateProj(l),
        TR::MoeExpertsDownProj(l),
    ]
    .map(|r| ctx.find(r));
    let (m_up, m_gt, m_dn) = MID_EXPS;
    let is_u = |s: &Option<String>, m| s.is_some() || ctx.per_expert_types_uniform(m, ne);
    let (u_up, u_gt, u_dn) = (is_u(&su, m_up), is_u(&sg, m_gt), is_u(&sd, m_dn));
    let router_bias = ctx
        .find_sfx(SFX_ROUTER_BIAS)
        .map(|n| ctx.fv(&n, ne))
        .transpose()?;
    let opt_exp_b = |sfx: &str, feat: usize| -> Result<Option<Vec<f32>>> {
        ctx.find_sfx(sfx)
            .map(|n| {
                let vals = ctx.fv(&n, ne.saturating_mul(feat))?;
                advise_gguf_tensor_dontneed(ctx.store, &n);
                Ok(vals)
            })
            .transpose()
    };
    let up_bs = opt_exp_b(SFX_EXP_UP_BIAS, inter)?;
    let gate_bs = opt_exp_b(SFX_EXP_GATE_BIAS, inter)?;
    let down_bs = opt_exp_b(SFX_EXP_DOWN_BIAS, h)?;
    let slice_b = |all: &Option<Vec<f32>>, e: usize, feat: usize| -> Option<Vec<f32>> {
        all.as_ref()
            .and_then(|v| v.get(e * feat..(e + 1) * feat))
            .map(<[f32]>::to_vec)
    };
    let mut experts = Vec::with_capacity(ne);
    for e in 0..ne {
        let up = ctx.exp(su.as_deref(), m_up, (ne, e), (h, inter), u_up)?;
        let gt = ctx.exp(sg.as_deref(), m_gt, (ne, e), (h, inter), u_gt)?;
        let dn = ctx.exp(sd.as_deref(), m_dn, (ne, e), (inter, h), u_dn)?;
        experts.push(ExpertBundle::new(e, up, gt, dn).with_biases(
            slice_b(&up_bs, e, inter),
            slice_b(&gate_bs, e, inter),
            slice_b(&down_bs, e, h),
        ));
    }
    if let Some(first) = experts.first() {
        for (st_name, proj) in [
            (su.as_deref(), &first.up_proj),
            (sg.as_deref(), &first.gate_proj),
            (sd.as_deref(), &first.down_proj),
        ] {
            if let Some(sn) = st_name
                && !proj
                    .repacked_tile_4x8()
                    .is_some_and(RepackedTiles::is_zero_copy_mapped)
            {
                advise_gguf_tensor_dontneed(ctx.store, sn);
            }
        }
    }
    let has_b = !expert_bias.is_empty();
    let mut moe = MoeBlock::new(gate_weight, expert_bias, sh_up, sh_gate, sh_down, experts)?;
    moe.router_bias = router_bias;
    moe.swiglu_variant =
        config::resolve_gguf_moe_swiglu_variant(ctx.spec.arch, ctx.store.metadata())?;
    (moe.layer_id, moe.top_k) = (LayerIdx::new(l), moe_cfg.top_k.get().min(ne));
    let (ng, tg, sc, sm, norm_tk) = match &moe_cfg.routing {
        RoutingSpec::SigmoidGroupTopK(s) => {
            (s.n_group, s.topk_group, s.scaling, false, s.norm_topk)
        }
        RoutingSpec::SoftmaxTopK(s) => (1, 1, 1.0, !has_b, s.norm_topk),
        RoutingSpec::SigmoidTopK(s) => (1, 1, 1.0, false, s.norm_topk),
    };
    (moe.n_group, moe.topk_group) = (ng, tg);
    (moe.routed_scaling, moe.is_softmax_routing, moe.norm_topk) = (sc, sm, norm_tk);
    let seg = ctx.find_sfx(SFX_SHEXP_GATE);
    moe.shared_expert_gate = seg.map(|n| ctx.fv(&n, h)).transpose()?;
    Ok(moe)
}

struct GgufLayerLoadEnv<'a> {
    store: &'a Arc<Store>,
    context: &'a Arc<dyn ComputeDevice>,
    namer: &'a dyn TensorNamer,
    spec: &'a ModelSpec,
    eps: f32,
    hadamard: Option<&'a Arc<flm_quant::PrismHadamardMetadata>>,
}

fn load_gguf_decoder_layer(
    store: &Arc<Store>,
    context: &Arc<dyn ComputeDevice>,
    namer: &dyn TensorNamer,
    spec: &ModelSpec,
    plan: &LayerPlan,
    eps: f32,
    hadamard: Option<&flm_quant::PrismHadamardMetadata>,
) -> Result<DecoderLayer> {
    let shared = hadamard.cloned().map(Arc::new);
    let mut arch_ext = crate::model::ArchRuntimeExt::empty(spec.layers.len());
    let env = GgufLayerLoadEnv {
        store,
        context,
        namer,
        spec,
        eps,
        hadamard: shared.as_ref(),
    };
    load_gguf_decoder_layer_shared(&env, plan, &mut arch_ext)
}

fn load_gguf_decoder_layer_shared(
    env: &GgufLayerLoadEnv<'_>,
    plan: &LayerPlan,
    arch_ext: &mut crate::model::ArchRuntimeExt,
) -> Result<DecoderLayer> {
    let GgufLayerLoadEnv {
        store,
        context,
        namer,
        spec,
        eps,
        hadamard,
    } = *env;
    let (l, h) = (plan.layer_idx.get(), spec.dims.hidden_size);
    let ctx = GgufLayerLoadCtx {
        store,
        context,
        namer,
        spec,
        layer_idx: l,
        eps,
        hadamard,
    };
    let c_err = || Error::Config(ERR_LAYER_CFG.to_owned());
    let attention = match spec.attn_cfgs.get(plan.attn_cfg.get()).ok_or_else(c_err)? {
        AttentionSpec::Gqa(c) => {
            let mut gqa = load_gguf_gqa(&ctx, c)?;
            if let Some(custom_rope) = lfm3::build_gguf_lfm3_layer_rope(
                store.as_ref(),
                spec,
                l,
                c,
                hadamard.map(Arc::as_ref),
            )? {
                gqa = gqa
                    .with_rope_table(custom_rope.inv_freqs.clone(), custom_rope.attention_scaling);
                if let Some(slot) = arch_ext.custom_gqa_ropes.get_mut(l) {
                    *slot = Some(custom_rope);
                }
            }
            AttentionModule::Gqa(gqa)
        }
        AttentionSpec::Kda(c) => AttentionModule::Kda(load_gguf_kda(&ctx, c)?),
        AttentionSpec::Mla(m) => {
            let nh = m.num_heads.get();
            let q_up = nh * (m.qk_nope_head_dim + m.qk_rope_head_dim);
            let kv_up = nh * (m.qk_nope_head_dim + m.v_head_dim);
            let kv_a = m.kv_lora_rank + m.qk_rope_head_dim;
            let gp = ctx.find(TR::MlaGProj(l));
            let projs = MlaProjections {
                q_a_proj: ctx.lin(TR::MlaQaProj(l), h, m.q_lora_rank)?,
                q_a_layernorm: ctx.norm(TR::MlaQaLayernorm(l), m.q_lora_rank)?,
                q_b_proj: ctx.lin(TR::MlaQbProj(l), m.q_lora_rank, q_up)?,
                kv_a_proj_with_mqa: ctx.lin(TR::MlaKvAProj(l), h, kv_a)?,
                kv_a_layernorm: ctx.norm(TR::MlaKvALayernorm(l), m.kv_lora_rank)?,
                kv_b_proj: ctx.lin(TR::MlaKvBProj(l), m.kv_lora_rank, kv_up)?,
                g_proj: gp.map(|gn| ctx.lin_name(&gn, h, nh)).transpose()?,
                dense: ctx.lin(TR::MlaDense(l), nh * m.v_head_dim, h)?,
            };
            AttentionModule::Mla(MlaAttention::new(projs, spec.rope.theta)?)
        }
        AttentionSpec::Mamba2(m) if spec.quirks.lfm3().is_some() => {
            let (attn_mod, short_conv) = lfm3::load_gguf_lfm3_short_conv(
                store,
                context,
                l,
                h,
                m.conv_kernel_size,
                hadamard,
            )?;
            if let Some(slot) = arch_ext.short_conv_layers.get_mut(l) {
                *slot = Some(short_conv);
            }
            attn_mod
        }
        AttentionSpec::Mamba2(_) | AttentionSpec::Rwkv7(_) => {
            return Err(Error::Config(format!(
                "GGUF layer {l}: Mamba2/Rwkv7 recurrent layers require SafeTensors recurrent loader"
            )));
        }
    };
    let mlp = match spec.mlp_cfgs.get(plan.mlp_cfg.get()).ok_or_else(c_err)? {
        MlpSpec::Dense(c) => {
            let i = c.intermediate;
            let gate = ctx.lin(TR::DenseGateProj(l), h, i)?;
            let up = ctx.lin(TR::DenseUpProj(l), h, i)?;
            let down = ctx.lin(TR::DenseDownProj(l), i, h)?;
            MlpModule::Dense(Box::new(DenseMlp::new(gate, up, down)))
        }
        MlpSpec::Moe(c) => MlpModule::Moe(load_gguf_moe(&ctx, c)?),
    };
    let (post_self_attn_layernorm, post_feedforward_layernorm) =
        lfm3::load_gguf_sandwich_norms(store.as_ref(), l, h, eps, spec.norm.kind)?;
    Ok(DecoderLayer {
        layer_idx: plan.layer_idx,
        plan: *plan,
        input_layernorm: ctx.norm(TR::LayerInputNorm(l), h)?,
        post_self_attn_layernorm,
        attention,
        post_attention_layernorm: ctx.norm(TR::LayerPostAttentionNorm(l), h)?,
        post_feedforward_layernorm,
        mlp,
        prerouter: None,
    })
}

fn resolve_spec(s: &Store, arch: Option<&str>) -> Result<(&'static dyn Architecture, ModelSpec)> {
    validate_gguf_tensor_types(s)?;
    let raw = s
        .architecture()
        .ok_or_else(|| Error::Config(format!("{ERR_MISSING_ARCH}: '{META_ARCH}'")))?;
    let adapter =
        ArchRegistry::resolve_gguf(canonical_gguf_arch(arch.unwrap_or(raw))).map_err(cerr)?;
    let pn = ArchRegistry::gguf_arch_for_id(adapter.id()).unwrap_or_else(|| adapter.id().0);
    let has_raw_emb = s.metadata().contains_key(&format!("{raw}.{META_EMB_LEN}"));
    let ma = if has_raw_emb { raw } else { pn };
    let mut dims = ArchRegistry::extract_dims_from_gguf_metadata(ma, s.metadata()).map_err(cerr)?;
    let trailing_nextn = count_trailing_gguf_nextn_blocks(s, dims.num_hidden_layers);
    if trailing_nextn > 0 {
        let adjusted = dims.num_hidden_layers.saturating_sub(trailing_nextn);
        tracing::info!(
            raw_block_count = dims.num_hidden_layers,
            trailing_nextn_blocks = trailing_nextn,
            decoder_layers = adjusted,
            "Separated trailing GGUF nextn MTP block(s) from base decoder layer count"
        );
        dims.num_hidden_layers = adjusted;
    }
    let mut spec = build_gguf_model_spec(adapter, ma, &dims, s.metadata())?;
    let has_mxfp4_exps = s.tensors().iter().any(|(name, desc)| {
        desc.ggml_type == GT::Mxfp4
            && (name.ends_with("ffn_gate_exps.weight")
                || name.ends_with("ffn_up_exps.weight")
                || name.ends_with("ffn_down_exps.weight"))
    });
    if has_mxfp4_exps {
        spec.quant = flm_common::QuantScheme::Mxfp4;
    } else {
        config::refine_dense_gguf_quant_scheme(s, &mut spec);
    }
    Ok((adapter, spec))
}

/// Load a full `Model` directly from an open [`GgufMappedStore`] (`L144.A.1`).
///
/// # Errors
/// Returns [`Error`] if architecture resolution, tensor validation, or layer loading fails.
pub fn load_model_from_gguf_store(
    ctx: Arc<dyn ComputeDevice>,
    store: &Arc<Store>,
    arch: Option<&str>,
    path: Option<&Path>,
) -> Result<Model> {
    load_model_from_gguf_store_with_mask(ctx, store, arch, path, ActiveLayerMask::All)
}

/// Load a `Model` from an open [`GgufMappedStore`] using a sparse [`ActiveLayerMask`] (`L162.C.1`).
///
/// # Errors
/// Returns [`Error`] if architecture resolution, tensor validation, or active layer loading fails.
pub fn load_model_from_gguf_store_with_mask(
    ctx: Arc<dyn ComputeDevice>,
    store: &Arc<Store>,
    arch: Option<&str>,
    model_path: Option<&Path>,
    mask: ActiveLayerMask,
) -> Result<Model> {
    let (adapter, spec) = resolve_spec(store, arch)?;
    admit_gguf_fit_plan(ctx.as_ref(), &spec, mask)?;
    crate::model::graph_weights::quant::affine8::register_affine8_compute_device(&ctx);
    let namer = adapter.namer();
    let (hidden, vocab) = (spec.dims.hidden_size, spec.dims.vocab_size);
    let eps = f64_eps_to_f32(spec.norm.eps);
    let role_nm = |r: TR| {
        namer
            .gguf_name(r, WeightPart::Weight)
            .or_else(|| default_gguf_tensor_name(r, WeightPart::Weight))
            .map_or_else(String::new, |n| n.0)
    };
    let [embed_n, head_n, norm_n] = [TR::TokenEmbedding, TR::LmHead, TR::FinalNorm].map(role_nm);
    let tied = spec.dims.tie_word_embeddings || !store.tensors().contains_key(&head_n);
    let norm = if mask.includes_head() {
        load_rmsnorm(store, &norm_n, hidden, eps, spec.norm.kind)?
    } else {
        RmsNorm::new_with_kind(0, eps, Vec::new(), NormKind::RmsNorm)
    };
    let hadamard = flm_quant::PrismHadamardMetadata::from_gguf_store(store)?.map(Arc::new);
    let hdmd_arc = hadamard.as_ref();
    let hdmd_ref = hadamard.as_deref();
    let ld_v = |nm: &str, dev: bool| {
        load_quant_lin(store, nm, (hidden, vocab), dev.then_some(&ctx), hdmd_arc)
    };
    let need_emb = mask.includes_embed() || (mask.includes_head() && tied);
    let emb_serves_head = tied && mask.includes_head();
    let emb_hadamard = hdmd_ref.is_some_and(|h| {
        h.requires_inverse_output_rotation(&embed_n) || h.requires_input_rotation(&embed_n)
    });
    let shared_emb = need_emb
        .then(|| {
            if emb_serves_head || emb_hadamard {
                ld_v(&embed_n, emb_serves_head)
            } else {
                let (gt, raw) = req_bytes(store, &embed_n)?;
                let emb = QuantLinear::from_gguf_store_embedding_zero_copy(
                    store,
                    &embed_n,
                    gt,
                    raw,
                    (hidden, vocab),
                )?;
                if !emb
                    .repacked_tile_4x8()
                    .is_some_and(RepackedTiles::is_zero_copy_mapped)
                {
                    advise_gguf_tensor_dontneed(store, &embed_n);
                }
                Ok(emb)
            }
        })
        .transpose()?;
    let zlin = || QuantLinear::zeros_with_group_size(0, 0, QUANT_GROUP_SIZE);
    let lm_head = match (mask.includes_head(), &shared_emb, tied) {
        (false, _, _) => zlin(),
        (true, Some(emb), true) => emb.clone(),
        (true, _, _) => ld_v(&head_n, true)?,
    };
    let word_emb = mask
        .includes_embed()
        .then_some(shared_emb)
        .flatten()
        .unwrap_or_else(zlin);
    let cfg = ModelConfig::from_spec(&spec);
    let mut layers = Vec::with_capacity(spec.layers.len());
    let mut arch_ext = crate::model::ArchRuntimeExt::empty(spec.layers.len());
    let layer_env = GgufLayerLoadEnv {
        store,
        context: &ctx,
        namer,
        spec: &spec,
        eps,
        hadamard: hdmd_arc,
    };
    for p in &spec.layers {
        layers.push(if mask.is_layer_active(p.layer_idx.get()) {
            load_gguf_decoder_layer_shared(&layer_env, p, &mut arch_ext)?
        } else {
            super::layers::inactive_decoder_layer(p, &cfg)
        });
    }
    let mtp_modules = mtp::load_gguf_mtp_modules(store, &ctx, namer, &spec, eps, mask, hdmd_ref)?;
    let plans = spec.layers.clone();
    let mut model = Model::new(ctx, cfg, plans, word_emb, layers, norm, lm_head).with_spec(spec);
    if arch_ext.has_any_active() {
        model = model.with_arch_ext(arch_ext);
    }
    if !mtp_modules.is_empty() {
        model = model.with_mtp_layers(mtp_modules);
    }
    if let Some(tokens) = store.vocabulary_tokens() {
        model = model.with_embedded_tokenizer_tokens(tokens.to_vec());
    }
    if let Some(MV::String(tmpl)) = store.metadata().get(META_CHAT_TMPL) {
        model = model.with_chat_template(tmpl.clone());
    }
    if let Some(path) = model_path {
        model.model_dir = path.parent().map(Path::to_path_buf);
        if mask.includes_embed()
            && let Some(mm) = discover_sibling_mmproj(path)
        {
            let meta = crate::vision::register_lazy_mmproj_gguf(&mut model, &mm)?;
            tracing::info!(mmproj = %mm.display(), kind = meta.projector_kind.canonical_name(), "{LOG_MMPROJ_OK}");
        }
    }
    Ok(model)
}

/// Load a full `Model` directly from a `.gguf` file path (`L144.A.1`).
///
/// # Errors
/// Returns [`Error`] if opening the archive or loading the model fails.
pub fn load_model_from_gguf_file(
    ctx: Arc<dyn ComputeDevice>,
    path: impl AsRef<Path>,
    arch: Option<&str>,
) -> Result<Model> {
    load_model_from_gguf_file_with_mask(ctx, path, arch, ActiveLayerMask::All)
}

/// Load a `Model` directly from a `.gguf` file path using a sparse [`ActiveLayerMask`] (`L162.C.1`).
///
/// # Errors
/// Returns [`Error`] if opening the archive or loading the model fails.
pub fn load_model_from_gguf_file_with_mask(
    ctx: Arc<dyn ComputeDevice>,
    path: impl AsRef<Path>,
    arch: Option<&str>,
    mask: ActiveLayerMask,
) -> Result<Model> {
    let p = path.as_ref();
    let store = if matches!(mask, ActiveLayerMask::All) {
        Store::open(p)?
    } else {
        Store::open_filtered(p, |name| {
            super::layers::is_shard_tensor_required_under_mask(name, mask)
        })?
    };
    load_model_from_gguf_store_with_mask(ctx, &Arc::new(store), arch, Some(p), mask)
}

#[cfg(test)]
mod tests;
