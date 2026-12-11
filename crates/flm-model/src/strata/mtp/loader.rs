//! GGUF v3 tensor resolver, sidecar `mtp-*.gguf` discovery, and per-model registry for
//! [`super::StrataMtpHead`].

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::{
    collections::BTreeMap,
    sync::{Arc, RwLock},
};

use flm_common::{Error, Result};
use flm_quant::strata::{
    STRATA_TYPE_BF16, STRATA_TYPE_F32, STRATA_TYPE_Q4_0, STRATA_TYPE_Q8_0, strata_type_row_bytes,
};
use flm_simd::Q8_BLOCK_ELEMS;

use super::{
    super::{
        config::StrataGeometry,
        forward::{StrataModel, StrataSessionState},
        gguf_header::{StrataGgufHeader, StrataGgufTensor, parse_gguf_v3_header_from_byte_source},
        layout::{GdnTensorGroup, HcTensorGroup, LayerMixerLayout, QsaTensorGroup, TensorSpan},
        num::sub_mut,
        ops_gdn::GdnLayerState,
        ops_qsa::{QsaLayerState, StrataRopeFreqs},
        ple_prefetch::{PlePrefetchStats, PleRowPrefetcher},
    },
    EH_CONCAT_FACTOR, MtpEhFusion, MtpFfnGroup, MtpRoutedBackend, MtpRoutedExperts,
    MtpWeightsBacking, StrataMtpHead, StrataMtpHeadReadout, StrataMtpState,
};
#[cfg(not(target_arch = "wasm32"))]
use super::{
    STRATA_MTP_DENSE_TXT, STRATA_MTP_NATIVE_DIR, STRATA_MTP_SIDECAR_PREFIX,
    STRATA_MTP_SIDECAR_SUFFIX,
};

/// Environment opt-in toggle for native `mtp/` directory discovery when automatic discovery is gated.
#[cfg(not(target_arch = "wasm32"))]
const ENV_FLM_STRATA_NATIVE_MTP: &str = "FLM_STRATA_NATIVE_MTP";
/// Enables automatic discovery of `<pack_dir>/mtp/dense.txt` (verified at `7/8` = `87.5%`
/// exact top-1 match on factual QA and `14/16` = `87.5%`,
/// `mean_accepted_k4 = 2.25` on technical prose).
#[cfg(not(target_arch = "wasm32"))]
const AUTO_DISCOVER_NATIVE_MTP_DIR: bool = true;

const LINEAR_TYPES: &[u32] = &[STRATA_TYPE_Q8_0, STRATA_TYPE_Q4_0, STRATA_TYPE_BF16];
const BF16_TYPES: &[u32] = &[STRATA_TYPE_BF16];
const F32_TYPES: &[u32] = &[STRATA_TYPE_F32];
const PACK_ALIGN_BYTES: usize = 64;

impl StrataMtpHead {
    /// Parses and loads a `qwen4exp` MTP block from a GGUF v3 byte slice (`mtp-*.gguf` or trunk).
    ///
    /// # Errors
    /// Returns [`Error::Config`], [`Error::InvalidShape`], or [`Error::InvalidDType`] on mismatch.
    pub fn from_gguf_bytes(raw_gguf: &[u8], geom: &StrataGeometry, label: &str) -> Result<Self> {
        let source = flm_safetensors::SliceSource::from_slice(raw_gguf);
        let hdr = parse_gguf_v3_header_from_byte_source(&source, label)?;
        Self::from_parsed_gguf(&hdr, geom, |off, dst| {
            let start = usize::try_from(off)
                .map_err(|e| Error::InvalidShape(format!("MTP GGUF offset overflow: {e}")))?;
            let end = start
                .checked_add(dst.len())
                .ok_or_else(|| Error::InvalidShape("MTP GGUF slice overflow".to_owned()))?;
            let src = raw_gguf.get(start..end).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "MTP GGUF '{label}' truncated: needed [{start}..{end}) of {} B",
                    raw_gguf.len()
                ))
            })?;
            dst.copy_from_slice(src);
            Ok(())
        })
    }

    /// Loads a companion `qwen4exp` sidecar GGUF (`mtp-*.gguf`) from disk.
    ///
    /// # Errors
    /// Returns [`Error::Io`], [`Error::Config`], or [`Error::InvalidShape`] on failure.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_gguf_file(path: &Path, geom: &StrataGeometry) -> Result<Self> {
        let file = std::fs::File::open(path).map_err(|e| {
            Error::Config(format!("cannot open MTP sidecar {}: {e}", path.display()))
        })?;
        let len = file.metadata().map_err(Error::Io)?.len();
        let label = path.display().to_string();
        let hdr = super::super::gguf_header::parse_gguf_v3_header(&file, len, &label)?;
        Self::from_parsed_gguf(&hdr, geom, |off, dst| {
            super::super::storage::pread_file_exact(&file, off, dst, false)
        })
    }

    /// Auto-discovers `mtp-*.gguf` sidecars in `pack_dir`, or falls back to an in-skeleton
    /// `blk.{geom.n_layers}.nextn.*` block inside `skel_path` when present.
    ///
    /// # Errors
    /// Returns [`Error`] if a discovered sidecar or in-skeleton MTP block is malformed.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn discover_in_pack_dir(
        pack_dir: &Path,
        skel_path: &Path,
        skel_hdr: &StrataGgufHeader,
        geom: &StrataGeometry,
    ) -> Result<Option<Self>> {
        let mut sidecars = Vec::new();
        for entry_res in std::fs::read_dir(pack_dir).map_err(Error::Io)? {
            let entry = entry_res.map_err(Error::Io)?;
            let path = entry.path();
            if path.is_file()
                && let Some(name) = path.file_name().and_then(|n| n.to_str())
                && name.starts_with(STRATA_MTP_SIDECAR_PREFIX)
                && name.ends_with(STRATA_MTP_SIDECAR_SUFFIX)
            {
                sidecars.push(path);
            }
        }
        sidecars.sort();
        if let Some(first_sidecar) = sidecars.first() {
            return Self::open_gguf_file(first_sidecar, geom).map(Some);
        }
        let probe_key = format!("blk.{}.nextn.enorm.weight", geom.n_layers);
        if skel_hdr.tensors.contains_key(&probe_key) {
            return Self::open_gguf_file(skel_path, geom).map(Some);
        }
        let native_dir = pack_dir.join(STRATA_MTP_NATIVE_DIR);
        let native_enabled = AUTO_DISCOVER_NATIVE_MTP_DIR
            || std::env::var(ENV_FLM_STRATA_NATIVE_MTP).as_deref() == Ok("1");
        if native_enabled && native_dir.join(STRATA_MTP_DENSE_TXT).is_file() {
            return Self::open_native_dir(&native_dir, geom).map(Some);
        }
        Ok(None)
    }

    fn from_parsed_gguf(
        hdr: &StrataGgufHeader,
        geom: &StrataGeometry,
        mut read_at: impl FnMut(u64, &mut [u8]) -> Result<()>,
    ) -> Result<Self> {
        let l = geom.n_layers;
        let h = geom.n_embd;
        let p = format!("blk.{l}.");
        let np = format!("{p}nextn.");

        let mut packed = Vec::new();
        let mut pack_span = |mut sp: TensorSpan| -> Result<TensorSpan> {
            let aligned = packed.len().div_ceil(PACK_ALIGN_BYTES) * PACK_ALIGN_BYTES;
            packed.resize(aligned + sp.byte_len, 0);
            read_at(sp.file_offset, sub_mut(&mut packed, aligned, sp.byte_len))?;
            sp.rel_offset = aligned;
            sp.packed_offset = aligned;
            Ok(sp)
        };

        let enorm = pack_span(req_1d(hdr, &format!("{np}enorm.weight"), h, F32_TYPES)?)?;
        let hnorm = pack_span(req_1d(hdr, &format!("{np}hnorm.weight"), h, F32_TYPES)?)?;
        let eh_proj = pack_span(req_2d(
            hdr,
            &format!("{np}eh_proj.weight"),
            EH_CONCAT_FACTOR * h,
            h,
            LINEAR_TYPES,
        )?)?;
        let hc_attn = load_hc_group(hdr, &format!("{p}hc_attn_"), geom, true, &mut pack_span)?;
        let mixer = if hdr.tensors.contains_key(&format!("{p}attn_q.weight")) {
            LayerMixerLayout::Qsa(load_qsa_group(hdr, &p, geom, &mut pack_span)?)
        } else {
            LayerMixerLayout::Gdn(load_gdn_group(hdr, &p, geom, &mut pack_span)?)
        };
        let hc_ffn = load_hc_group(hdr, &format!("{p}hc_ffn_"), geom, true, &mut pack_span)?;
        let ffn = load_ffn_group(hdr, &p, geom, &mut pack_span)?;
        let head_readout = if hdr
            .tensors
            .contains_key(&format!("{np}hc_head_norm.weight"))
        {
            StrataMtpHeadReadout::HcMix(load_hc_group(
                hdr,
                &format!("{np}hc_head_"),
                geom,
                false,
                &mut pack_span,
            )?)
        } else {
            StrataMtpHeadReadout::SharedNorm(pack_span(req_1d(
                hdr,
                &format!("{np}shared_head_norm.weight"),
                h,
                F32_TYPES,
            )?)?)
        };

        Ok(Self {
            block_index: l,
            weights: MtpWeightsBacking::Owned(packed),
            fusion: MtpEhFusion::ConcatEh {
                enorm,
                hnorm,
                eh_proj,
            },
            hc_attn,
            mixer,
            hc_ffn,
            ffn,
            head_readout,
            rope: StrataRopeFreqs::new(geom.n_rot, geom.rope_freq_base),
            draft_vocab: None,
        })
    }
}

fn span_from_tensor(t: &StrataGgufTensor, ne0: usize, ne1: usize) -> Result<TensorSpan> {
    let byte_len = usize::try_from(t.byte_len)
        .map_err(|e| Error::InvalidShape(format!("MTP tensor '{}' too large: {e}", t.name)))?;
    Ok(TensorSpan {
        file_offset: t.file_offset,
        rel_offset: 0,
        packed_offset: 0,
        byte_len,
        ggml_type: t.ggml_type,
        ne0,
        ne1,
    })
}

fn req_1d(hdr: &StrataGgufHeader, name: &str, ne0: usize, allowed: &[u32]) -> Result<TensorSpan> {
    let t = hdr
        .tensors
        .get(name)
        .ok_or_else(|| Error::Config(format!("Strata MTP GGUF missing tensor '{name}'")))?;
    if !matches!(t.dims.as_slice(), [d0] | [d0, 1] if *d0 == ne0 as u64) {
        return Err(Error::InvalidShape(format!(
            "MTP tensor '{name}' dims {:?} != [{ne0}]",
            t.dims
        )));
    }
    if !allowed.contains(&t.ggml_type) {
        return Err(Error::InvalidDType(format!(
            "MTP tensor '{name}' unsupported ggml_type {}",
            t.ggml_type
        )));
    }
    span_from_tensor(t, ne0, 1)
}

fn req_2d(
    hdr: &StrataGgufHeader,
    name: &str,
    ne0: usize,
    ne1: usize,
    allowed: &[u32],
) -> Result<TensorSpan> {
    let t = hdr
        .tensors
        .get(name)
        .ok_or_else(|| Error::Config(format!("Strata MTP GGUF missing tensor '{name}'")))?;
    if !matches!(t.dims.as_slice(), [d0, d1] if *d0 == ne0 as u64 && *d1 == ne1 as u64) {
        return Err(Error::InvalidShape(format!(
            "MTP tensor '{name}' dims {:?} != [{ne0}, {ne1}]",
            t.dims
        )));
    }
    if !allowed.contains(&t.ggml_type) {
        return Err(Error::InvalidDType(format!(
            "MTP tensor '{name}' unsupported ggml_type {}",
            t.ggml_type
        )));
    }
    span_from_tensor(t, ne0, ne1)
}

fn req_3d(
    hdr: &StrataGgufHeader,
    name: &str,
    dims: [usize; 3],
    allowed: &[u32],
) -> Result<TensorSpan> {
    let t = hdr
        .tensors
        .get(name)
        .ok_or_else(|| Error::Config(format!("Strata MTP GGUF missing tensor '{name}'")))?;
    let want = [dims[0] as u64, dims[1] as u64, dims[2] as u64];
    if t.dims.as_slice() != want || !allowed.contains(&t.ggml_type) {
        return Err(Error::InvalidShape(format!(
            "MTP tensor '{name}' invalid dims {:?} (want {want:?}) or type {}",
            t.dims, t.ggml_type
        )));
    }
    span_from_tensor(t, dims[0], dims[1] * dims[2])
}

fn load_hc_group(
    hdr: &StrataGgufHeader,
    prefix: &str,
    geom: &StrataGeometry,
    with_inject: bool,
    pack: &mut impl FnMut(TensorSpan) -> Result<TensorSpan>,
) -> Result<HcTensorGroup> {
    let hcd = geom.hc_dim();
    let lr = geom.hc_low_rank;
    Ok(HcTensorGroup {
        norm: pack(req_1d(
            hdr,
            &format!("{prefix}norm.weight"),
            hcd,
            F32_TYPES,
        )?)?,
        down: pack(req_2d(
            hdr,
            &format!("{prefix}down.weight"),
            hcd,
            lr,
            BF16_TYPES,
        )?)?,
        up: pack(req_2d(
            hdr,
            &format!("{prefix}up.weight"),
            lr,
            hcd,
            BF16_TYPES,
        )?)?,
        inject: if with_inject {
            Some(pack(req_2d(
                hdr,
                &format!("{prefix}inject.weight"),
                hcd,
                geom.hc_count,
                BF16_TYPES,
            )?)?)
        } else {
            None
        },
    })
}

fn load_qsa_group(
    hdr: &StrataGgufHeader,
    p: &str,
    geom: &StrataGeometry,
    pack: &mut impl FnMut(TensorSpan) -> Result<TensorSpan>,
) -> Result<QsaTensorGroup> {
    let h = geom.n_embd;
    let q_dim = geom.n_head * geom.head_dim;
    let kv_dim = geom.n_head_kv * geom.head_dim;
    let ikd = geom.idx_key_dim;
    Ok(QsaTensorGroup {
        attn_q: pack(req_2d(
            hdr,
            &format!("{p}attn_q.weight"),
            h,
            2 * q_dim,
            LINEAR_TYPES,
        )?)?,
        attn_k: pack(req_2d(
            hdr,
            &format!("{p}attn_k.weight"),
            h,
            kv_dim,
            LINEAR_TYPES,
        )?)?,
        attn_v: pack(req_2d(
            hdr,
            &format!("{p}attn_v.weight"),
            h,
            kv_dim,
            LINEAR_TYPES,
        )?)?,
        attn_output: pack(req_2d(
            hdr,
            &format!("{p}attn_output.weight"),
            q_dim,
            h,
            LINEAR_TYPES,
        )?)?,
        attn_q_norm: pack(req_1d(
            hdr,
            &format!("{p}attn_q_norm.weight"),
            geom.head_dim,
            F32_TYPES,
        )?)?,
        attn_k_norm: pack(req_1d(
            hdr,
            &format!("{p}attn_k_norm.weight"),
            geom.head_dim,
            F32_TYPES,
        )?)?,
        idx_q_proj: pack(req_2d(
            hdr,
            &format!("{p}indexer.q_proj.weight"),
            h,
            geom.idx_q_heads * ikd,
            BF16_TYPES,
        )?)?,
        idx_k_proj: pack(req_2d(
            hdr,
            &format!("{p}indexer.k_proj.weight"),
            h,
            ikd,
            BF16_TYPES,
        )?)?,
        idx_q_norm: pack(req_1d(
            hdr,
            &format!("{p}indexer.q_norm.weight"),
            ikd,
            F32_TYPES,
        )?)?,
        idx_k_norm: pack(req_1d(
            hdr,
            &format!("{p}indexer.k_norm.weight"),
            ikd,
            F32_TYPES,
        )?)?,
    })
}

fn load_gdn_group(
    hdr: &StrataGgufHeader,
    p: &str,
    geom: &StrataGeometry,
    pack: &mut impl FnMut(TensorSpan) -> Result<TensorSpan>,
) -> Result<GdnTensorGroup> {
    let h = geom.n_embd;
    let cc = geom.ssm_conv_channels;
    let vd = geom.ssm_value_dim;
    let vh = geom.ssm_v_heads;
    Ok(GdnTensorGroup {
        attn_qkv: pack(req_2d(
            hdr,
            &format!("{p}attn_qkv.weight"),
            h,
            cc,
            LINEAR_TYPES,
        )?)?,
        attn_gate: pack(req_2d(
            hdr,
            &format!("{p}attn_gate.weight"),
            h,
            vd,
            LINEAR_TYPES,
        )?)?,
        ssm_out: pack(req_2d(
            hdr,
            &format!("{p}ssm_out.weight"),
            vd,
            h,
            LINEAR_TYPES,
        )?)?,
        ssm_alpha: pack(req_2d(
            hdr,
            &format!("{p}ssm_alpha.weight"),
            h,
            vh,
            BF16_TYPES,
        )?)?,
        ssm_beta: pack(req_2d(
            hdr,
            &format!("{p}ssm_beta.weight"),
            h,
            vh,
            BF16_TYPES,
        )?)?,
        ssm_conv1d: pack(req_2d(
            hdr,
            &format!("{p}ssm_conv1d.weight"),
            geom.ssm_d_conv,
            cc,
            F32_TYPES,
        )?)?,
        ssm_norm: pack(req_1d(
            hdr,
            &format!("{p}ssm_norm.weight"),
            geom.ssm_state_size,
            F32_TYPES,
        )?)?,
        ssm_dt_bias: pack(req_1d(hdr, &format!("{p}ssm_dt.bias"), vh, F32_TYPES)?)?,
        ssm_a: pack(req_1d(hdr, &format!("{p}ssm_a"), vh, F32_TYPES)?)?,
    })
}

fn load_ffn_group(
    hdr: &StrataGgufHeader,
    p: &str,
    geom: &StrataGeometry,
    pack: &mut impl FnMut(TensorSpan) -> Result<TensorSpan>,
) -> Result<MtpFfnGroup> {
    let h = geom.n_embd;
    let sff = geom.n_ff_shared;
    let shared_gate_inp = pack(req_1d(
        hdr,
        &format!("{p}ffn_gate_inp_shexp.weight"),
        h,
        BF16_TYPES,
    )?)?;
    let shared_gate = pack(req_2d(
        hdr,
        &format!("{p}ffn_gate_shexp.weight"),
        h,
        sff,
        LINEAR_TYPES,
    )?)?;
    let shared_up = pack(req_2d(
        hdr,
        &format!("{p}ffn_up_shexp.weight"),
        h,
        sff,
        LINEAR_TYPES,
    )?)?;
    let shared_down = pack(req_2d(
        hdr,
        &format!("{p}ffn_down_shexp.weight"),
        sff,
        h,
        LINEAR_TYPES,
    )?)?;

    let gate_exps_key = format!("{p}ffn_gate_exps.weight");
    let routed = if let Some(gt) = hdr.tensors.get(&gate_exps_key) {
        let &[_, d1, d2] = gt.dims.as_slice() else {
            return Err(Error::InvalidShape(format!(
                "MTP '{gate_exps_key}' must be 3-D [H, FF_exp, E], got {:?}",
                gt.dims
            )));
        };
        let eff = usize::try_from(d1)
            .map_err(|e| Error::InvalidShape(format!("MTP expert_ff overflow: {e}")))?;
        let n_exp = usize::try_from(d2)
            .map_err(|e| Error::InvalidShape(format!("MTP n_expert overflow: {e}")))?;
        if eff == 0 || !eff.is_multiple_of(Q8_BLOCK_ELEMS) || n_exp == 0 {
            return Err(Error::InvalidShape(format!(
                "MTP routed experts require E > 0 ({n_exp}) and 32-aligned FF ({eff})"
            )));
        }
        let router = pack(req_2d(
            hdr,
            &format!("{p}ffn_gate_inp.weight"),
            h,
            n_exp,
            BF16_TYPES,
        )?)?;
        let gate_exps = pack(req_3d(hdr, &gate_exps_key, [h, eff, n_exp], LINEAR_TYPES)?)?;
        let up_exps = pack(req_3d(
            hdr,
            &format!("{p}ffn_up_exps.weight"),
            [h, eff, n_exp],
            LINEAR_TYPES,
        )?)?;
        let down_exps = pack(req_3d(
            hdr,
            &format!("{p}ffn_down_exps.weight"),
            [eff, h, n_exp],
            LINEAR_TYPES,
        )?)?;
        MtpRoutedBackend::Gguf(MtpRoutedExperts {
            router,
            gate_exps,
            up_exps,
            down_exps,
            n_expert: n_exp,
            n_expert_used: geom.n_expert_used.min(n_exp).max(1),
            expert_ff: eff,
            gate_expert_bytes: eff * strata_type_row_bytes(gate_exps.ggml_type, h)?,
            up_expert_bytes: eff * strata_type_row_bytes(up_exps.ggml_type, h)?,
            down_expert_bytes: h * strata_type_row_bytes(down_exps.ggml_type, eff)?,
        })
    } else {
        MtpRoutedBackend::None
    };

    Ok(MtpFfnGroup {
        routed,
        shared_gate_inp,
        shared_gate,
        shared_up,
        shared_down,
        shared_ff: sff,
    })
}

#[derive(Debug, Default)]
struct ModelSidecarEntry {
    mtp_head: Option<Arc<StrataMtpHead>>,
    ple_prefetcher: Option<Arc<PleRowPrefetcher>>,
}

static MODEL_SIDECAR_REGISTRY: RwLock<BTreeMap<usize, ModelSidecarEntry>> =
    RwLock::new(BTreeMap::new());

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn init_opened_model_sidecars(
    model: &StrataModel,
    skel_path: &Path,
    skel_hdr: &StrataGgufHeader,
) -> Result<()> {
    let mtp_head =
        if model.layout.token_embd.byte_len > 0 && model.layout.output_weight.byte_len > 0 {
            StrataMtpHead::discover_in_pack_dir(model.pack_dir(), skel_path, skel_hdr, &model.geom)?
                .map(Arc::new)
        } else {
            None
        };
    let ple_prefetcher = model.ple_reader.is_some().then(|| {
        Arc::new(PleRowPrefetcher::with_default_capacity(
            model.geom.ple.head_dim,
        ))
    });
    let entry = ModelSidecarEntry {
        mtp_head,
        ple_prefetcher,
    };
    let mut guard = match MODEL_SIDECAR_REGISTRY.write() {
        Ok(map) => map,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.insert(model.sidecar_registry_key(), entry);
    drop(guard);
    Ok(())
}

pub(crate) fn unregister_model_sidecars(model: &StrataModel) {
    let mut guard = match MODEL_SIDECAR_REGISTRY.write() {
        Ok(map) => map,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.remove(&model.sidecar_registry_key());
}

/// Fixed-size `O(1)` rollback bookmark for a [`QsaLayerState`].
///
/// Stores only the committed token position `pos` plus the small fixed-width `idx_tail` and
/// `idx_dead` indexer vectors (`~1 KiB`), restoring `k_cache`, `v_cache`, and `idx_pooled` in
/// `O(1)` via truncation without cloning `O(pos)` KV or pooled-indexer buffers.
#[derive(Debug, Clone)]
pub struct QsaLayerBookmark {
    /// Committed sequence length (`k_cache`/`v_cache` truncated to `pos * kv_stride`).
    pub pos: usize,
    /// Incomplete-block raw indexer keys `[(idx_block - 1) * idx_dim]`.
    pub idx_tail: Vec<f32>,
    /// Spare-slot key written at `pos == 0` (`[idx_dim]`), copied back into trailing `idx_pooled`.
    pub idx_dead: Vec<f32>,
}

/// Compact geometry descriptor needed to restore a [`QsaLayerBookmark`] without full [`StrataGeometry`].
#[derive(Debug, Clone, Copy)]
pub(super) struct QsaBookmarkShape {
    pub(super) kv_stride: usize,
    pub(super) idx_dim: usize,
    pub(super) idx_block: usize,
}

impl QsaBookmarkShape {
    #[must_use]
    pub(super) const fn from_geom(geom: &StrataGeometry) -> Self {
        Self {
            kv_stride: geom.n_head_kv.saturating_mul(geom.head_dim),
            idx_dim: geom.idx_key_dim,
            idx_block: geom.idx_block,
        }
    }
}

impl QsaLayerBookmark {
    /// Captures an `O(1)` rollback bookmark for `qsa` at committed sequence position `pos`.
    #[must_use]
    pub fn capture(qsa: &QsaLayerState, pos: usize) -> Self {
        Self {
            pos,
            idx_tail: qsa.idx_tail.clone(),
            idx_dead: qsa.idx_dead.clone(),
        }
    }

    /// Restores `qsa` bit-identically back to `self.pos` in `O(1)` time without copying KV caches.
    pub fn restore_into(&self, qsa: &mut QsaLayerState, geom: &StrataGeometry) {
        self.restore_with_shape(qsa, QsaBookmarkShape::from_geom(geom));
    }

    pub(super) fn restore_with_shape(&self, qsa: &mut QsaLayerState, shape: QsaBookmarkShape) {
        let kv_len = self.pos.saturating_mul(shape.kv_stride);
        qsa.k_cache.truncate(kv_len);
        qsa.v_cache.truncate(kv_len);
        qsa.idx_tail.clone_from(&self.idx_tail);
        qsa.idx_dead.clone_from(&self.idx_dead);
        let idx_dim = shape.idx_dim;
        let idx_block = shape.idx_block.max(1);
        let completed_blocks = self.pos.div_euclid(idx_block);
        let pooled_len = completed_blocks.saturating_add(1).saturating_mul(idx_dim);
        qsa.idx_pooled.truncate(pooled_len);
        if qsa.idx_pooled.len() < pooled_len {
            qsa.idx_pooled.resize(pooled_len, 0.0);
        }
        let dead_off = completed_blocks.saturating_mul(idx_dim);
        if let Some(dead_slot) = qsa
            .idx_pooled
            .get_mut(dead_off..dead_off.saturating_add(idx_dim))
            && dead_slot.len() == self.idx_dead.len()
        {
            dead_slot.copy_from_slice(&self.idx_dead);
        }
    }

    /// Heap payload byte size retained by this `O(1)` bookmark (independent of `pos`).
    #[must_use]
    pub const fn heap_bytes(&self) -> usize {
        self.idx_tail
            .len()
            .saturating_add(self.idx_dead.len())
            .saturating_mul(size_of::<f32>())
    }
}

/// Snapshot of a [`StrataSessionState`]'s recurrent GDN, `O(1)` QSA bookmarks, and Layer-1 PLE
/// state over a contiguous `[start_layer..end_layer)` range for exact speculative rollback.
#[derive(Debug, Clone)]
pub struct StrataRangeStateSnapshot {
    /// Committed sequence position represented by this snapshot.
    pub pos: usize,
    gdn_entries: Vec<(usize, GdnLayerState)>,
    qsa_entries: Vec<(usize, QsaLayerBookmark)>,
    ple_state: Option<super::super::ops_hc_ple::PleSessionState>,
}

impl StrataRangeStateSnapshot {
    pub(crate) fn with_capacities(pos: usize, n_gdn: usize, n_qsa: usize) -> Self {
        Self {
            pos,
            gdn_entries: Vec::with_capacity(n_gdn),
            qsa_entries: Vec::with_capacity(n_qsa),
            ple_state: None,
        }
    }

    pub(crate) fn push_gdn(&mut self, g_ord: usize, state: GdnLayerState) {
        self.gdn_entries.push((g_ord, state));
    }

    pub(crate) fn push_qsa(&mut self, q_ord: usize, bookmark: QsaLayerBookmark) {
        self.qsa_entries.push((q_ord, bookmark));
    }

    pub(crate) fn set_ple(&mut self, ple: super::super::ops_hc_ple::PleSessionState) {
        self.ple_state = Some(ple);
    }

    /// Total heap bytes held by the `O(1)` QSA bookmarks in this snapshot.
    #[must_use]
    pub fn qsa_bookmark_bytes(&self) -> usize {
        self.qsa_entries
            .iter()
            .fold(0usize, |acc, (_, bm)| acc.saturating_add(bm.heap_bytes()))
    }
}

impl StrataModel {
    #[inline]
    pub(crate) fn sidecar_registry_key(&self) -> usize {
        self.labels.as_ptr().addr()
    }

    /// Returns the attached `qwen4exp` [`StrataMtpHead`] (sidecar `mtp-*.gguf` or trunk), if loaded.
    #[must_use]
    pub fn mtp_head(&self) -> Option<Arc<StrataMtpHead>> {
        let key = self.sidecar_registry_key();
        let guard = match MODEL_SIDECAR_REGISTRY.read() {
            Ok(map) => map,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .get(&key)
            .and_then(|e| e.mtp_head.as_ref().map(Arc::clone))
    }

    /// Returns `true` when this `StrataModel` has a loaded [`StrataMtpHead`].
    #[must_use]
    pub fn has_mtp(&self) -> bool {
        self.mtp_head().is_some()
    }

    /// Attaches an explicitly loaded [`StrataMtpHead`] to this model.
    #[must_use]
    pub fn with_mtp_head(self, mtp_head: StrataMtpHead) -> Self {
        let key = self.sidecar_registry_key();
        let pf = self.ple_prefetcher();
        let mut guard = match MODEL_SIDECAR_REGISTRY.write() {
            Ok(map) => map,
            Err(poisoned) => poisoned.into_inner(),
        };
        let slot = guard.entry(key).or_default();
        slot.mtp_head = Some(Arc::new(mtp_head));
        if slot.ple_prefetcher.is_none() {
            slot.ple_prefetcher = pf;
        }
        drop(guard);
        self
    }

    /// Allocates a fresh [`StrataMtpState`] when [`Self::mtp_head`] is present.
    #[must_use]
    pub fn new_mtp_state(&self) -> Option<StrataMtpState> {
        self.mtp_head()
            .map(|head| StrataMtpState::new(&head, &self.geom, self.fit_plan.context_len))
    }

    /// Returns the bounded [`PleRowPrefetcher`] warming Layer-1 3-gram PLE rows for this model.
    #[must_use]
    pub fn ple_prefetcher(&self) -> Option<Arc<PleRowPrefetcher>> {
        self.ple_reader.as_ref()?;
        let key = self.sidecar_registry_key();
        {
            let guard = match MODEL_SIDECAR_REGISTRY.read() {
                Ok(map) => map,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(pf) = guard.get(&key).and_then(|e| e.ple_prefetcher.as_ref()) {
                return Some(Arc::clone(pf));
            }
        }
        let created = Arc::new(PleRowPrefetcher::with_default_capacity(
            self.geom.ple.head_dim,
        ));
        let out = {
            let mut guard = match MODEL_SIDECAR_REGISTRY.write() {
                Ok(map) => map,
                Err(poisoned) => poisoned.into_inner(),
            };
            let arc = Arc::clone(
                guard
                    .entry(key)
                    .or_default()
                    .ple_prefetcher
                    .get_or_insert_with(|| Arc::clone(&created)),
            );
            drop(guard);
            arc
        };
        Some(out)
    }

    /// Returns [`PlePrefetchStats`] for this model's Layer-1 PLE prefetcher.
    #[must_use]
    pub fn ple_prefetch_stats(&self) -> PlePrefetchStats {
        self.ple_prefetcher()
            .map_or_else(PlePrefetchStats::default, |pf| pf.stats())
    }

    /// Returns the session's oldest-first PLE n-gram predecessor token slice (`len == ngram_size - 1`).
    #[must_use]
    pub fn ple_prev_tokens(state: &StrataSessionState) -> &[i32] {
        &state.ple.prev_tokens
    }

    /// Pre-warms Layer-1 PLE rows for `tokens` from `state.ple.prev_tokens` before layer `0` runs.
    ///
    /// # Errors
    /// Propagates out-of-range token/row or storage read errors.
    pub fn prefetch_ple_batch(&self, state: &StrataSessionState, tokens: &[u32]) -> Result<usize> {
        self.prefetch_ple_tokens_with_prev(&state.ple.prev_tokens, tokens)
    }

    /// Pre-warms Layer-1 PLE rows for `tokens` given oldest-first predecessor slice `prev_tokens`.
    ///
    /// # Errors
    /// Propagates out-of-range token/row or storage read errors.
    pub fn prefetch_ple_tokens_with_prev(
        &self,
        prev_tokens: &[i32],
        tokens: &[u32],
    ) -> Result<usize> {
        let (Some(reader), Some(pf)) = (&self.ple_reader, self.ple_prefetcher()) else {
            return Ok(0);
        };
        pf.prefetch_token_batch(reader, tokens, prev_tokens, &self.geom.ple)
    }

    /// Snapshots ONLY `layer_range`'s active GDN, `O(1)` QSA bookmark, and PLE states at `pos`.
    #[must_use]
    pub fn capture_range_snapshot(
        &self,
        state: &StrataSessionState,
        layer_range: std::ops::Range<usize>,
        pos: usize,
    ) -> StrataRangeStateSnapshot {
        let mut gdn_entries = Vec::new();
        let mut qsa_entries = Vec::new();
        let mut has_ple = false;
        for l in layer_range {
            let Some(layer) = self.layout.layers.get(l) else {
                continue;
            };
            if let Some(g_ord) = layer.gdn_ordinal
                && let Some(gs) = state.gdn_layers.get(g_ord)
            {
                gdn_entries.push((g_ord, gs.clone()));
            }
            if let Some(q_ord) = layer.qsa_ordinal
                && let Some(qs) = state.qsa_layers.get(q_ord)
            {
                qsa_entries.push((q_ord, QsaLayerBookmark::capture(qs, pos)));
            }
            has_ple |= layer.ple.is_some();
        }
        StrataRangeStateSnapshot {
            pos,
            gdn_entries,
            qsa_entries,
            ple_state: has_ple.then(|| state.ple.clone()),
        }
    }

    /// Restores a [`StrataRangeStateSnapshot`] captured by [`Self::capture_range_snapshot`].
    pub fn restore_range_snapshot(
        &self,
        state: &mut StrataSessionState,
        snap: &StrataRangeStateSnapshot,
    ) {
        for &(g_ord, ref gs) in &snap.gdn_entries {
            if let Some(dst) = state.gdn_layers.get_mut(g_ord) {
                dst.clone_from(gs);
            }
        }
        for &(q_ord, ref bm) in &snap.qsa_entries {
            if let Some(dst) = state.qsa_layers.get_mut(q_ord) {
                bm.restore_into(dst, &self.geom);
            }
        }
        if let Some(ref ple_st) = snap.ple_state {
            state.ple.hist.clone_from(&ple_st.hist);
            state.ple.hist_rows = ple_st.hist_rows;
        }
        super::super::forward::set_strata_session_pos(state, snap.pos);
    }
}
