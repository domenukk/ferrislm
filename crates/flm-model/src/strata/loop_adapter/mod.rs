//! Open-Channel Pure-Recurrence Loop Adapter for `Looped-Qwen4-35B-A3B` (`Track L207.C`).
//!
//! Supports `v3` (`sushi/default_t{2,3}`), `v4` (`mlx/default_t{2,3}`, `delta_rms_match: true`),
//! and `alesha_v3` (`T=1..8`).
//!
//! Wires [`StrataLoopAdapter`] into [`StrataModel`] and [`crate::strata::session::StrataSession`]
//! with per-pass isolated `(GdnLayerState, QsaLayerState)` slots via zero-copy `O(1)` RAII pointer
//! swaps so pass `p` never overwrites pass `p - 1`'s recurrent/KV state.

pub mod config;
mod exec;
pub mod ops;
#[cfg(test)]
mod tests;

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, RwLock},
};

pub use config::{
    FILE_ALESHA_V3_MANIFEST, FILE_ALESHA_V3_WEIGHTS, FILE_LOOP_ADAPTER_MANIFEST,
    FILE_LOOP_ADAPTER_WEIGHTS, LoopAdapterActivation, LoopAdapterManifest, LoopCdRef,
    LoopCdRmsMode, MAX_LOOP_ADAPTER_PASSES, MIN_LOOP_ADAPTER_PASSES, MixerSource, SHatMode,
};
pub(crate) use exec::{run_looped_decode_layers, run_looped_prefill_with_ple};
use flm_common::{DType, Error, Result};
use flm_quant::convert::{bf16_bytes_to_f32_vec, f16_bytes_to_f32_vec};
use flm_safetensors::SafeTensors;
pub use ops::{
    CrossPassMixerPassGates, CrossPassMixerStep, DELTA_RMS_MATCH_EPS, HcCrossPassMixerLayerWeights,
    HcWorkspaceEntryWeights, LoopAdapterScratch, LoopLoraHook, LowRankMatrix, OptionalLoraPair,
    WorkspaceEntryPassGates, WorkspaceEntryStep, apply_active_loras_at_hook,
    apply_hc_cross_pass_mixer, apply_hc_workspace_entry, apply_loop_cd_hidden,
    validate_active_loras,
};

use super::{
    forward::{StrataModel, StrataSessionState, StrataStageProfile, session_residual},
    ops_gdn::GdnLayerState,
    ops_hc_ple::PleSessionState,
    ops_qsa::QsaLayerState,
};

const KEY_WS_ENTRY_A_T: &str = "workspace_entry.entry_a_t";
const KEY_WS_ENTRY_A: &str = "workspace_entry.entry_a";
const KEY_WS_ENTRY_B_T: &str = "workspace_entry.entry_b_t";
const KEY_WS_ENTRY_B: &str = "workspace_entry.entry_b";
const KEY_WS_NORM_A: &str = "workspace_entry.norm_a.weight";
const KEY_WS_NORM_S: &str = "workspace_entry.norm_s.weight";
const KEY_LORA_A_SUFFIX: &str = ".lora_a";
const KEY_LORA_B_SUFFIX: &str = ".lora_b";
const ONE_F32: f32 = 1.0;
const ZERO_F32: f32 = 0.0;

/// Loaded, validated Open-Channel Pure-Recurrence Loop Adapter for [`StrataModel`].
#[derive(Debug, Clone)]
pub struct StrataLoopAdapter {
    /// Parsed and validated adapter manifest.
    pub manifest: LoopAdapterManifest,
    /// `HCWorkspaceEntry` weights (applied before `core_start` on passes `p >= 1`).
    pub workspace_entry: HcWorkspaceEntryWeights,
    /// Per-layer `HCCrossPassMixer` weights keyed by physical layer index inside `core_start..core_end`.
    pub mixers: BTreeMap<usize, HcCrossPassMixerLayerWeights>,
    /// Optional non-zero `LoRA` pairs keyed by logical target name (zero-rank/zero-weight pairs stripped).
    pub active_loras: BTreeMap<String, OptionalLoraPair>,
    /// Maximum low-rank bottleneck across entry, mixers, and active `LoRAs`.
    max_rank: usize,
}

impl StrataLoopAdapter {
    /// Parses and validates a [`StrataLoopAdapter`] from a manifest and `SafeTensors` byte buffer.
    ///
    /// Supports `v3` `sushi_compat` (36-key folded), `v4` `mlx` (54-key explicit `*_tanh`), and
    /// raw `alesha_v3` (`T=1..8`) checkpoints.
    ///
    /// # Errors
    /// Returns [`Error::Config`], [`Error::InvalidShape`], or [`Error::Tensor`] on missing or
    /// malformed tensors.
    pub fn from_safetensors_bytes(
        manifest: LoopAdapterManifest,
        safetensors_bytes: &[u8],
    ) -> Result<Self> {
        manifest.validate()?;
        let st = SafeTensors::from_bytes(safetensors_bytes)?;
        Self::from_parsed_safetensors(manifest, &st)
    }

    /// Loads and validates a [`StrataLoopAdapter`] from manifest JSON and `SafeTensors` files on disk.
    ///
    /// # Errors
    /// Returns [`Error::Io`], [`Error::Config`], or [`Error::InvalidShape`] on failure.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_from_files(manifest_path: &Path, weights_path: &Path) -> Result<Self> {
        let manifest = LoopAdapterManifest::from_file(manifest_path)?;
        let st = SafeTensors::open(weights_path)?;
        Self::from_parsed_safetensors(manifest, &st)
    }

    /// Auto-discovers `loop_adapter_mlx.{json,safetensors}` or `ckpt_best_alesha_v3.{json,safetensors}`
    /// inside `pack_dir` or `pack_dir/loop`, returning `Ok(None)` when absent.
    ///
    /// # Errors
    /// Returns [`Error`] if a discovered manifest/weights pair is malformed.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn discover_in_pack_dir(pack_dir: &Path) -> Result<Option<Self>> {
        const LOOP_SUBDIR: &str = "loop";
        let pairs = [
            (FILE_LOOP_ADAPTER_MANIFEST, FILE_LOOP_ADAPTER_WEIGHTS),
            (FILE_ALESHA_V3_MANIFEST, FILE_ALESHA_V3_WEIGHTS),
        ];
        for dir in [pack_dir.to_path_buf(), pack_dir.join(LOOP_SUBDIR)] {
            for (manifest_name, weights_name) in pairs {
                let m_path = dir.join(manifest_name);
                let w_path = dir.join(weights_name);
                if m_path.is_file() && w_path.is_file() {
                    return Self::load_from_files(&m_path, &w_path).map(Some);
                }
            }
        }
        Ok(None)
    }

    fn from_parsed_safetensors(manifest: LoopAdapterManifest, st: &SafeTensors) -> Result<Self> {
        let hc = manifest.hc_count;
        let width = manifest.hidden_size;
        let hcd = manifest.hc_dim();

        let norm_a = load_hc_vec(st, KEY_WS_NORM_A, hc, width)?;
        let norm_s = load_hc_vec(st, KEY_WS_NORM_S, hc, width)?;
        let w_down = load_low_rank(st, KEY_WS_ENTRY_A_T, KEY_WS_ENTRY_A, hcd * 2, None)?;
        let entry_rank = w_down.out_rows;
        let w_up = load_low_rank(st, KEY_WS_ENTRY_B_T, KEY_WS_ENTRY_B, entry_rank, Some(hcd))?;

        let trained_passes = manifest
            .max_trained_passes
            .unwrap_or(manifest.num_passes)
            .min(manifest.num_passes);
        let gate_pass_count = trained_passes.saturating_sub(1);

        let mut ws_pass_gates = Vec::with_capacity(gate_pass_count);
        for pass in 1..=gate_pass_count {
            let gs_key = format!("pass.{pass}.workspace_entry.gs_tanh");
            let gm_raw_key = format!("pass.{pass}.workspace_entry.gm");
            let gm_tanh_key = format!("pass.{pass}.workspace_entry.gm_tanh");
            let gs_tanh = load_hc_vec(st, &gs_key, hc, width)?;
            let effective_gm = load_resolved_delta_gate(
                st,
                DeltaGateSpec {
                    raw_key: &gm_raw_key,
                    tanh_key: &gm_tanh_key,
                    hc,
                    width,
                    delta_rms_match: manifest.delta_rms_match,
                    sushi_compat: manifest.sushi_compat,
                    transform: GateTransform::Tanh,
                },
            )?;
            ws_pass_gates.push(WorkspaceEntryPassGates {
                gs_tanh,
                effective_gm,
            });
        }
        let workspace_entry = HcWorkspaceEntryWeights {
            norm_a,
            norm_s,
            w_down,
            w_up,
            pass_gates: ws_pass_gates,
        };

        let mut max_rank = entry_rank;
        let mut mixers = BTreeMap::new();
        for &layer_idx in &manifest.mixer_layers {
            let norm_key = format!("mixer.{layer_idx}.norm.weight");
            let a_t_key = format!("mixer.{layer_idx}.mix_a_t");
            let a_key = format!("mixer.{layer_idx}.mix_a");
            let b_t_key = format!("mixer.{layer_idx}.mix_b_t");
            let b_key = format!("mixer.{layer_idx}.mix_b");
            let norm_weight = load_hc_vec(st, &norm_key, hc, width)?;
            let mix_down = load_low_rank(st, &a_t_key, &a_key, hcd, None)?;
            let layer_rank = mix_down.out_rows;
            let mix_up = load_low_rank(st, &b_t_key, &b_key, layer_rank, Some(hcd))?;
            max_rank = max_rank.max(layer_rank);

            let mut mix_pass_gates = Vec::with_capacity(gate_pass_count);
            for pass in 1..=gate_pass_count {
                let gam_raw = format!("pass.{pass}.mixer.{layer_idx}.gamma");
                let gam_tanh = format!("pass.{pass}.mixer.{layer_idx}.gamma_tanh");
                let kap_raw = format!("pass.{pass}.mixer.{layer_idx}.one_plus_dkappa");
                let kap_tanh = format!("pass.{pass}.mixer.{layer_idx}.one_plus_dkappa_tanh");
                let effective_gamma = load_resolved_delta_gate(
                    st,
                    DeltaGateSpec {
                        raw_key: &gam_raw,
                        tanh_key: &gam_tanh,
                        hc,
                        width,
                        delta_rms_match: manifest.delta_rms_match,
                        sushi_compat: manifest.sushi_compat,
                        transform: GateTransform::Tanh,
                    },
                )?;
                let effective_one_plus_dkappa = load_resolved_delta_gate(
                    st,
                    DeltaGateSpec {
                        raw_key: &kap_raw,
                        tanh_key: &kap_tanh,
                        hc,
                        width,
                        delta_rms_match: manifest.delta_rms_match,
                        sushi_compat: manifest.sushi_compat,
                        transform: GateTransform::OnePlusTanhDelta,
                    },
                )?;
                mix_pass_gates.push(CrossPassMixerPassGates {
                    effective_one_plus_dkappa,
                    effective_gamma,
                });
            }
            mixers.insert(
                layer_idx,
                HcCrossPassMixerLayerWeights {
                    layer_index: layer_idx,
                    norm_weight,
                    w_down: mix_down,
                    w_up: mix_up,
                    pass_gates: mix_pass_gates,
                },
            );
        }

        let active_loras = load_non_zero_optional_loras(st, &mut max_rank)?;
        Ok(Self {
            manifest,
            workspace_entry,
            mixers,
            active_loras,
            max_rank,
        })
    }

    /// Returns the [`HcCrossPassMixerLayerWeights`] for physical `layer_index`, if configured.
    #[must_use]
    pub fn mixer_for_layer(&self, layer_index: usize) -> Option<&HcCrossPassMixerLayerWeights> {
        self.mixers.get(&layer_index)
    }

    /// Maximum bottleneck rank across workspace entry, mixers, and active `LoRAs`.
    #[must_use]
    pub const fn max_rank(&self) -> usize {
        self.max_rank
    }

    /// Number of active (non-zero, non-stripped) `LoRA` pairs mounted by this adapter.
    #[must_use]
    pub fn active_lora_count(&self) -> usize {
        self.active_loras.len()
    }
}

#[derive(Clone, Copy)]
enum GateTransform {
    Tanh,
    OnePlusTanhDelta,
}

fn decode_safetensor_f32(st: &SafeTensors, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let desc = st
        .desc(name)
        .ok_or_else(|| Error::Tensor(format!("missing loop adapter tensor '{name}'")))?;
    let shape = desc.shape.as_slice().to_vec();
    let raw = st.tensor_bytes(name)?;
    let vals = match desc.dtype {
        DType::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(Error::Tensor(format!(
                    "tensor '{name}' F32 byte length {} not divisible by 4",
                    raw.len()
                )));
            }
            let (chunks, _) = raw.as_chunks::<4>();
            chunks.iter().map(|c| f32::from_le_bytes(*c)).collect()
        }
        DType::BF16 => bf16_bytes_to_f32_vec(&raw)?,
        DType::F16 => f16_bytes_to_f32_vec(&raw)?,
        other => {
            return Err(Error::InvalidDType(format!(
                "loop adapter tensor '{name}' has unsupported dtype {other:?}"
            )));
        }
    };
    Ok((shape, vals))
}

fn load_hc_vec(st: &SafeTensors, name: &str, hc: usize, width: usize) -> Result<Vec<f32>> {
    let (shape, vals) = decode_safetensor_f32(st, name)?;
    let expected = hc * width;
    let valid_shape = shape.as_slice() == [hc, width] || shape.as_slice() == [expected];
    if !valid_shape || vals.len() != expected {
        return Err(Error::InvalidShape(format!(
            "loop adapter tensor '{name}' shape {shape:?} != [{hc}, {width}]"
        )));
    }
    Ok(vals)
}

fn load_low_rank(
    st: &SafeTensors,
    transposed_key: &str,
    row_major_key: &str,
    expected_in_cols: usize,
    expected_out_rows: Option<usize>,
) -> Result<LowRankMatrix> {
    if st.desc(transposed_key).is_some() {
        let (shape, vals) = decode_safetensor_f32(st, transposed_key)?;
        let &[in_cols, out_rows] = shape.as_slice() else {
            return Err(Error::InvalidShape(format!(
                "loop adapter tensor '{transposed_key}' must be 2D, got {shape:?}"
            )));
        };
        if in_cols != expected_in_cols {
            return Err(Error::InvalidShape(format!(
                "loop adapter '{transposed_key}' dim0 {in_cols} != expected in_cols {expected_in_cols}"
            )));
        }
        if let Some(exp_out) = expected_out_rows
            && out_rows != exp_out
        {
            return Err(Error::InvalidShape(format!(
                "loop adapter '{transposed_key}' dim1 {out_rows} != expected out_rows {exp_out}"
            )));
        }
        return LowRankMatrix::from_transposed(in_cols, out_rows, &vals);
    }
    let (shape, vals) = decode_safetensor_f32(st, row_major_key)?;
    let &[out_rows, in_cols] = shape.as_slice() else {
        return Err(Error::InvalidShape(format!(
            "loop adapter tensor '{row_major_key}' must be 2D, got {shape:?}"
        )));
    };
    if in_cols != expected_in_cols {
        return Err(Error::InvalidShape(format!(
            "loop adapter '{row_major_key}' dim1 {in_cols} != expected in_cols {expected_in_cols}"
        )));
    }
    if let Some(exp_out) = expected_out_rows
        && out_rows != exp_out
    {
        return Err(Error::InvalidShape(format!(
            "loop adapter '{row_major_key}' dim0 {out_rows} != expected out_rows {exp_out}"
        )));
    }
    LowRankMatrix::from_row_major(out_rows, in_cols, vals)
}

#[derive(Clone, Copy)]
struct DeltaGateSpec<'a> {
    raw_key: &'a str,
    tanh_key: &'a str,
    hc: usize,
    width: usize,
    delta_rms_match: bool,
    sushi_compat: bool,
    transform: GateTransform,
}

fn load_resolved_delta_gate(st: &SafeTensors, spec: DeltaGateSpec<'_>) -> Result<Vec<f32>> {
    if spec.delta_rms_match {
        if st.desc(spec.tanh_key).is_some() {
            return load_hc_vec(st, spec.tanh_key, spec.hc, spec.width);
        }
        let mut vals = load_hc_vec(st, spec.raw_key, spec.hc, spec.width)?;
        if !spec.sushi_compat {
            for v in &mut vals {
                *v = match spec.transform {
                    GateTransform::Tanh => v.tanh(),
                    GateTransform::OnePlusTanhDelta => ONE_F32 + (*v - ONE_F32).tanh(),
                };
            }
        }
        return Ok(vals);
    }
    load_hc_vec(st, spec.raw_key, spec.hc, spec.width)
}

fn load_non_zero_optional_loras(
    st: &SafeTensors,
    max_rank: &mut usize,
) -> Result<BTreeMap<String, OptionalLoraPair>> {
    let mut lora_prefixes = Vec::new();
    for name in st.tensor_names() {
        if let Some(prefix) = name.strip_suffix(KEY_LORA_A_SUFFIX) {
            lora_prefixes.push(prefix.to_owned());
        }
    }
    lora_prefixes.sort();
    let mut out = BTreeMap::new();
    for prefix in lora_prefixes {
        let a_key = format!("{prefix}{KEY_LORA_A_SUFFIX}");
        let b_key = format!("{prefix}{KEY_LORA_B_SUFFIX}");
        if st.desc(&b_key).is_none() {
            continue;
        }
        let (a_shape, a_vals) = decode_safetensor_f32(st, &a_key)?;
        let (b_shape, b_vals) = decode_safetensor_f32(st, &b_key)?;
        let (&[rank_a, in_cols], &[out_rows, rank_b]) = (a_shape.as_slice(), b_shape.as_slice())
        else {
            return Err(Error::InvalidShape(format!(
                "optional LoRA '{prefix}' must be 2D matrices, got A={a_shape:?} B={b_shape:?}"
            )));
        };
        if rank_a == 0 || rank_b == 0 {
            continue;
        }
        let down = LowRankMatrix::from_row_major(rank_a, in_cols, a_vals)?;
        let up = LowRankMatrix::from_row_major(out_rows, rank_b, b_vals)?;
        if let Some(pair) = OptionalLoraPair::build_or_skip(down, up, ONE_F32)? {
            *max_rank = (*max_rank).max(pair.rank);
            out.insert(prefix, pair);
        }
    }
    Ok(out)
}

/// Per-pass isolated GDN, QSA, and optional PLE recurrent states for `core_start..core_end`.
#[derive(Debug, Clone)]
pub struct CorePassRecurrentState {
    /// Isolated `(gdn_ordinal, GdnLayerState)` pairs for core GDN layers.
    pub gdn_slots: Vec<(usize, GdnLayerState)>,
    /// Isolated `(qsa_ordinal, QsaLayerState)` pairs for core QSA layers.
    pub qsa_slots: Vec<(usize, QsaLayerState)>,
    /// Optional isolated PLE conv state when a PLE layer lies inside `core_start..core_end`.
    pub ple_state: Option<PleSessionState>,
}

impl CorePassRecurrentState {
    fn allocate(model: &StrataModel, core_start: usize, core_end: usize) -> Self {
        let g = &model.geom;
        let ctx_len = model.fit_plan.context_len;
        let mut gdn_slots = Vec::new();
        let mut qsa_slots = Vec::new();
        let mut has_core_ple = false;
        for l in core_start..core_end {
            let Some(layer) = model.layout.layers.get(l) else {
                continue;
            };
            if let Some(g_ord) = layer.gdn_ordinal {
                gdn_slots.push((
                    g_ord,
                    if layer.span_bytes > 0 {
                        GdnLayerState::new(g)
                    } else {
                        GdnLayerState::empty()
                    },
                ));
            }
            if let Some(q_ord) = layer.qsa_ordinal {
                qsa_slots.push((
                    q_ord,
                    if layer.span_bytes > 0 {
                        QsaLayerState::new(g, ctx_len)
                    } else {
                        QsaLayerState::empty()
                    },
                ));
            }
            if layer.ple.is_some() {
                has_core_ple = true;
            }
        }
        Self {
            gdn_slots,
            qsa_slots,
            ple_state: has_core_ple.then(|| PleSessionState::new(g)),
        }
    }

    fn reset(&mut self) {
        for (_, gdn) in &mut self.gdn_slots {
            gdn.reset();
        }
        for (_, qsa) in &mut self.qsa_slots {
            qsa.reset();
        }
        if let Some(ple) = &mut self.ple_state {
            ple.reset();
        }
    }

    fn swap_with_session(&mut self, state: &mut StrataSessionState) {
        for (g_ord, gdn) in &mut self.gdn_slots {
            if let Some(dst) = state.gdn_layers.get_mut(*g_ord) {
                std::mem::swap(dst, gdn);
            }
        }
        for (q_ord, qsa) in &mut self.qsa_slots {
            if let Some(dst) = state.qsa_layers.get_mut(*q_ord) {
                std::mem::swap(dst, qsa);
            }
        }
        if let Some(ple) = &mut self.ple_state {
            std::mem::swap(&mut state.ple, ple);
        }
    }
}

/// Complete per-session isolated loop-pass state (`pass 1..T`) and zero-alloc scratch for
/// [`StrataLoopAdapter`].
///
/// Pass `0` uses `StrataSessionState`'s native `gdn_layers` / `qsa_layers` directly; each extra
/// pass `p in 1..T` owns its own isolated [`CorePassRecurrentState`] swapped in/out via RAII
/// `CorePassSwapGuard` (`O(1)` pointer swap, zero heap copy).
#[derive(Debug, Clone)]
pub struct StrataLoopSessionState {
    /// Core layer range `[core_start, core_end)`.
    pub core_start: usize,
    /// Exclusive core end layer.
    pub core_end: usize,
    /// Total loop passes `T`.
    pub num_passes: usize,
    /// Isolated recurrent/KV states for passes `1..T` (`len == num_passes.saturating_sub(1)`).
    pub extra_passes: Vec<CorePassRecurrentState>,
    /// Pre-allocated single-token and batched loop-adapter scratch.
    pub scratch: LoopAdapterScratch,
    /// Saved pass-0 anchor state (`[hc_dim]`, separated from `scratch` for disjoint borrows).
    pub anchor: Vec<f32>,
    /// Saved pass `p - 1` exit state (`[hc_dim]`, separated from `scratch` for disjoint borrows).
    pub core_exit: Vec<f32>,
    /// Saved `LoopCD-Hidden` reference state (`[hc_dim]`).
    pub cd_ref: Vec<f32>,
    /// Workspace-entry destination staging (`[hc_dim]`).
    pub entry_out: Vec<f32>,
}

impl StrataLoopSessionState {
    /// Allocates isolated per-pass states for `(model, adapter)`.
    #[must_use]
    pub fn allocate(model: &StrataModel, adapter: &StrataLoopAdapter) -> Self {
        let m = &adapter.manifest;
        let extra_count = m.num_passes.saturating_sub(1);
        let mut extra_passes = Vec::with_capacity(extra_count);
        for _ in 0..extra_count {
            extra_passes.push(CorePassRecurrentState::allocate(
                model,
                m.core_start,
                m.core_end,
            ));
        }
        let hcd = m.hc_dim();
        Self {
            core_start: m.core_start,
            core_end: m.core_end,
            num_passes: m.num_passes,
            extra_passes,
            scratch: LoopAdapterScratch::new(hcd, adapter.max_rank()),
            anchor: vec![ZERO_F32; hcd],
            core_exit: vec![ZERO_F32; hcd],
            cd_ref: vec![ZERO_F32; hcd],
            entry_out: vec![ZERO_F32; hcd],
        }
    }

    /// Number of extra isolated pass slots (`num_passes - 1`).
    #[must_use]
    pub const fn extra_pass_count(&self) -> usize {
        self.extra_passes.len()
    }

    /// Borrows the isolated GDN recurrent state slice for `pass` (`0..num_passes`) at core GDN
    /// slot `core_slot_idx`, returning `None` if out of bounds.
    #[must_use]
    pub fn core_gdn_state<'a>(
        &'a self,
        session: &'a StrataSessionState,
        pass: usize,
        core_slot_idx: usize,
    ) -> Option<&'a [f32]> {
        if pass == 0 {
            let (g_ord, _) = self.extra_passes.first()?.gdn_slots.get(core_slot_idx)?;
            session.gdn_layers.get(*g_ord).map(|g| g.state.as_slice())
        } else {
            self.extra_passes
                .get(pass - 1)?
                .gdn_slots
                .get(core_slot_idx)
                .map(|(_, g)| g.state.as_slice())
        }
    }

    /// Resets all extra pass recurrent/KV states and transient scratch buffers to zero.
    pub fn reset(&mut self) {
        for pass_st in &mut self.extra_passes {
            pass_st.reset();
        }
        self.scratch.reset();
        self.anchor.fill(ZERO_F32);
        self.core_exit.fill(ZERO_F32);
        self.cd_ref.fill(ZERO_F32);
        self.entry_out.fill(ZERO_F32);
    }
}

/// RAII guard swapping pass `pass_idx >= 1`'s isolated `(GdnLayerState, QsaLayerState)` slots into
/// `StrataSessionState` for the duration of one core pass and unconditionally restoring them on drop.
struct CorePassSwapGuard<'a> {
    state: &'a mut StrataSessionState,
    pass_slot: &'a mut CorePassRecurrentState,
}

impl<'a> CorePassSwapGuard<'a> {
    fn enter(state: &'a mut StrataSessionState, pass_slot: &'a mut CorePassRecurrentState) -> Self {
        pass_slot.swap_with_session(state);
        Self { state, pass_slot }
    }
}

impl Drop for CorePassSwapGuard<'_> {
    fn drop(&mut self) {
        self.pass_slot.swap_with_session(self.state);
    }
}

// ── Per-model & fallback per-session registry (mirrors `strata::mtp`) ──────────────────────────

type LoopFallbackSessionMap = BTreeMap<(usize, usize), Arc<Mutex<StrataLoopSessionState>>>;

static MODEL_LOOP_ADAPTER_REGISTRY: RwLock<BTreeMap<usize, Arc<StrataLoopAdapter>>> =
    RwLock::new(BTreeMap::new());
static FALLBACK_LOOP_SESSION_REGISTRY: RwLock<LoopFallbackSessionMap> =
    RwLock::new(BTreeMap::new());

/// Auto-discovers and registers a pack-local loop adapter when opening `model`.
///
/// # Errors
/// Returns [`Error`] if a discovered adapter fails validation against `model.geom`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn init_opened_model_loop_adapter(model: &StrataModel, pack_dir: &Path) -> Result<()> {
    if let Some(adapter) = StrataLoopAdapter::discover_in_pack_dir(pack_dir)? {
        model.attach_loop_adapter(adapter)?;
    }
    Ok(())
}

/// Unregisters any loop adapter and fallback per-session states associated with `model` on `Drop`.
pub(crate) fn unregister_model_loop_adapter(model: &StrataModel) {
    let key = model.sidecar_registry_key();
    let mut guard = match MODEL_LOOP_ADAPTER_REGISTRY.write() {
        Ok(map) => map,
        Err(poisoned) => poisoned.into_inner(),
    };
    if guard.remove(&key).is_some() {
        tracing::trace!(key, "unregistered Strata loop adapter");
    }
    drop(guard);

    let mut s_guard = match FALLBACK_LOOP_SESSION_REGISTRY.write() {
        Ok(map) => map,
        Err(poisoned) => poisoned.into_inner(),
    };
    s_guard.retain(|&(m_key, _), _| m_key != key);
}

impl StrataModel {
    /// Returns the attached [`StrataLoopAdapter`], if mounted.
    #[must_use]
    pub fn loop_adapter(&self) -> Option<Arc<StrataLoopAdapter>> {
        let key = self.sidecar_registry_key();
        let guard = match MODEL_LOOP_ADAPTER_REGISTRY.read() {
            Ok(map) => map,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.get(&key).map(Arc::clone)
    }

    /// Returns `true` when this [`StrataModel`] has a mounted [`StrataLoopAdapter`].
    #[must_use]
    pub fn has_loop_adapter(&self) -> bool {
        self.loop_adapter().is_some()
    }

    /// Validates and attaches `adapter` to this [`StrataModel`] in place.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `adapter.manifest` disagrees with this model's geometry.
    pub fn attach_loop_adapter(&self, adapter: StrataLoopAdapter) -> Result<()> {
        adapter.manifest.validate_against_geometry(&self.geom)?;
        validate_active_loras(&adapter.active_loras, &adapter.manifest, self.geom.n_layers)?;
        let key = self.sidecar_registry_key();
        let mut guard = match MODEL_LOOP_ADAPTER_REGISTRY.write() {
            Ok(map) => map,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.insert(key, Arc::new(adapter)).is_some() {
            tracing::debug!(key, "replaced existing Strata loop adapter");
        }
        drop(guard);
        // Clear any stale fallback loop states sized for a previous adapter.
        let mut s_guard = match FALLBACK_LOOP_SESSION_REGISTRY.write() {
            Ok(map) => map,
            Err(poisoned) => poisoned.into_inner(),
        };
        s_guard.retain(|&(m_key, _), _| m_key != key);
        drop(s_guard);
        Ok(())
    }

    /// Builder-style variant of [`Self::attach_loop_adapter`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `adapter.manifest` disagrees with this model's geometry.
    pub fn with_loop_adapter(self, adapter: StrataLoopAdapter) -> Result<Self> {
        self.attach_loop_adapter(adapter)?;
        Ok(self)
    }

    /// Allocates a fresh isolated [`StrataLoopSessionState`] when [`Self::loop_adapter`] is mounted.
    #[must_use]
    pub fn new_loop_session_state(&self) -> Option<StrataLoopSessionState> {
        self.loop_adapter()
            .map(|adapter| StrataLoopSessionState::allocate(self, &adapter))
    }

    /// Layer-major prompt prefill with an explicit caller-owned [`StrataLoopSessionState`].
    ///
    /// # Errors
    /// Propagates shape, context-limit, storage, or loop-adapter errors.
    pub fn prefill_tokens_with_loop_state(
        &self,
        state: &mut StrataSessionState,
        loop_state: &mut StrataLoopSessionState,
        tokens: &[u32],
        logits_out: &mut [f32],
        profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        let adapter = self.loop_adapter().ok_or_else(|| {
            Error::Config(
                "prefill_tokens_with_loop_state called without an attached StrataLoopAdapter"
                    .to_owned(),
            )
        })?;
        self.prefill_tokens_inner(
            state,
            Some((&adapter, loop_state)),
            tokens,
            Some(logits_out),
            profile,
        )
    }

    /// Layer-major intermediate prompt prefill with an explicit caller-owned
    /// [`StrataLoopSessionState`], skipping the final `LM` head projection.
    ///
    /// # Errors
    /// Propagates shape, context-limit, storage, or loop-adapter errors.
    pub fn prefill_tokens_intermediate_with_loop_state(
        &self,
        state: &mut StrataSessionState,
        loop_state: &mut StrataLoopSessionState,
        tokens: &[u32],
        profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        let adapter = self.loop_adapter().ok_or_else(|| {
            Error::Config(
                "prefill_tokens_intermediate_with_loop_state called without an attached StrataLoopAdapter"
                    .to_owned(),
            )
        })?;
        self.prefill_tokens_inner(state, Some((&adapter, loop_state)), tokens, None, profile)
    }

    /// Single-token decode step with an explicit caller-owned [`StrataLoopSessionState`].
    ///
    /// # Errors
    /// Propagates context-limit, shape, storage, or loop-adapter errors.
    pub fn decode_token_with_loop_state(
        &self,
        state: &mut StrataSessionState,
        loop_state: &mut StrataLoopSessionState,
        token_id: u32,
        logits_out: &mut [f32],
        profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        let adapter = self.loop_adapter().ok_or_else(|| {
            Error::Config(
                "decode_token_with_loop_state called without an attached StrataLoopAdapter"
                    .to_owned(),
            )
        })?;
        self.decode_token_inner(
            state,
            Some((&adapter, loop_state)),
            token_id,
            logits_out,
            profile,
        )
    }
}

pub(crate) fn with_fallback_loop_state<R>(
    model: &StrataModel,
    adapter: &StrataLoopAdapter,
    state: &mut StrataSessionState,
    f: impl FnOnce(&mut StrataSessionState, &mut StrataLoopSessionState) -> Result<R>,
) -> Result<R> {
    let key = (
        model.sidecar_registry_key(),
        session_residual(state).as_ptr().addr(),
    );
    let entry = {
        let guard = match FALLBACK_LOOP_SESSION_REGISTRY.read() {
            Ok(map) => map,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.get(&key).map(Arc::clone)
    };
    let cell = if let Some(existing) = entry {
        existing
    } else {
        let created = Arc::new(Mutex::new(StrataLoopSessionState::allocate(model, adapter)));
        let mut guard = match FALLBACK_LOOP_SESSION_REGISTRY.write() {
            Ok(map) => map,
            Err(poisoned) => poisoned.into_inner(),
        };
        let slot = Arc::clone(guard.entry(key).or_insert_with(|| Arc::clone(&created)));
        drop(guard);
        slot
    };
    let mut loop_guard = cell
        .lock()
        .map_err(|err| Error::Compute(format!("loop session state mutex poisoned: {err}")))?;
    if state.position() == 0 {
        loop_guard.reset();
    }
    let result = f(state, &mut loop_guard);
    drop(loop_guard);
    result
}
