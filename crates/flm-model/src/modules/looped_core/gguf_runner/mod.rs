//! Full 48-logical-layer multi-pass looped zero-`RoPE` `MoE` `GGUF` runner for
//! `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`, `Track L198.B-3`).
//!
//! Matches upstream `llama.cpp` (`inkling2` + `inkling2_loop`) equations:
//! - Post-embedding `RMSNorm` (`token_embd_norm.weight`)
//! - Logarithmic position scaling `tau = 1 + alpha * ln(max(1, (pos + 1) / floor))` on global
//!   `!is_swa` layers (`Q` and `R`)
//! - Prelude (`0..core_start`) -> `num_passes` recurrent core passes (`core_start..core_end`) with
//!   cross-pass `mix` + rank-64 gated `control` -> coda (`core_end..num_physical_layers`), each
//!   visit owning an independent KV + 4-ring convolution cache slot
//! - Static + input-dependent dynamic causal short convolutions with `(cur + out) / sqrt(...)`
//! - Per-head scaled L2 clipping (`attn_q_clip`, `attn_rel_clip`), parameter-free value `RMSNorm`,
//!   shared relative-position bias padded with a zero far-distance row, per-query attention sinks,
//!   and sigmoid output gating
//! - Lazy mmap-backed routed `MoE` experts (`NVFP4` with `.scale[e]`, `Q8_0`, `Q5_K`, `Q4_K`,
//!   `Q6_K`, `BF16`, `F16`, `F32`) with exact `SiTU` (`situ_activation`)
//! - Parallel lazy `output.weight` projection across `0..unpadded_vocab_size` + final logit
//!   softcapping, plus zero-double-quantization `FLMIKV1` cartridge export and mount.

mod kernels;
mod spine;

use std::{
    borrow::Cow,
    path::Path,
    thread::{self, ScopedJoinHandle},
};

use flm_common::{Error, ModelSpec, Result, policy::SparseKvPolicy, sampling::f64_to_f32_lossy};
use flm_safetensors::GgufTensorType;
pub(in crate::modules::looped_core) use kernels::compute_global_tau;
use kernels::{
    ATTN_STREAM_COUNT, ConvSlotHistory, CrossPassInput, DynamicConvTaps, ERR_INVALID_CONV_KERNEL,
    ERR_QUANT_ROW_BOUNDS, ERR_WORKER_PANIC, F32AttentionInputs, LOOP_CTRL_COUNT, LOOP_CTRL_FFN,
    MIN_CONV_KERNEL_SIZE, SINGLE_QUERY_COUNT, TWO_USIZE, apply_control, apply_scaled_l2_clip,
    attend_f32_shared_rel_bias, dot_quantized_row, matvec_simd, mix_states, parallel_matvec_f32,
    prepare_attn_inputs, query_row,
};
pub(in crate::modules::looped_core) use spine::resolve_unpadded_vocab_size;
use spine::{
    AttnInputNorms, LazyExpertTensor, LoopControllerLayer, PhysicalSpineLayer,
    detect_worker_threads, load_loop_controller_layer, load_physical_spine_layer,
};

use super::{
    attn_rel::rms_norm_no_gamma_inplace,
    cartridge_bridge::{
        CartridgeExportMetadata, LoopedAttentionQuery, LoopedCartridgeMountReceipt,
        LoopedF32KvBank, LoopedKvBank, LoopedWhtKvBank, export_looped_kv_to_cartridge,
        mount_cartridge_into_looped_kv,
    },
    gate_recurrence::stable_sigmoid,
    gguf_loader::InklingGgufReader,
    kv_f32::{ONE_F32, ONE_F64, ONE_USIZE, ZERO_F32, ZERO_USIZE, arg_err, checked_mul, shape_err},
    moe::{rms_norm_weighted, situ_activation, softcap},
    safetensors_loader::{InklingSafetensorsReader, InklingWeightReader},
};
use crate::{
    arch::inkling::{
        InklingLoopConfig,
        namer::{
            GGUF_INKLING_OUTPUT, GGUF_INKLING_OUTPUT_NORM, GGUF_INKLING_OUTPUT_RES_QUERY,
            GGUF_INKLING_TOKEN_EMBD, GGUF_INKLING_TOKEN_EMBD_NORM,
        },
    },
    modules::sparse_kv::{FINGERPRINT_BYTES, FlmKvCartridge},
};

const EXPERT_WEIGHTS_NORM_EPS: f64 = 1.0e-20;
const LM_HEAD_MIN_PARALLEL_ROWS: usize = 256;

const ERR_INVALID_SCHEDULE: &str = "invalid Inkling looped schedule alignment";
const ERR_TOKEN_OOB: &str = "token_id out of bounds for unpadded_vocab_size";
const ERR_EMBED_DIM_MISMATCH: &str = "custom embedding length mismatch for Inkling hidden_size";
const ERR_EMBED_NON_FINITE: &str = "non-finite value in custom embedding input";
const ERR_STATE_MISMATCH: &str = "InklingGgufState logical layer count mismatch";
const ERR_CONV_SNAPSHOT_MISMATCH: &str = "InklingConvSnapshot slot count mismatch";
const ERR_EMPTY_PROMPT: &str = "prefill_prompt requires at least one token";
const ERR_EMPTY_LOGITS: &str = "cannot compute argmax_token over empty logits";
const ERR_NON_FINITE_LOGIT: &str = "non-finite logit encountered during argmax_token";
const ERR_CARTRIDGE_REQUIRES_WHT: &str =
    "FLMIKV1 cartridge export/mount requires a LoopedKvBank::WhtKv4 InklingGgufState";
const ERR_MOUNT_NON_EMPTY_STATE: &str =
    "destination InklingGgufState must have position == 0 before mounting cartridge";

/// Chronological snapshot of the 4 causal short-convolution ring histories for one logical slot.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingConvSlotSnapshot {
    /// Key short-convolution history `[(n_conv - 1) * kv_dim]`, oldest frame first.
    pub k_conv: Vec<f32>,
    /// Value short-convolution history `[(n_conv - 1) * kv_dim]`, oldest frame first.
    pub v_conv: Vec<f32>,
    /// Post-attention short-convolution history `[(n_conv - 1) * hidden_size]`, oldest frame first.
    pub attn_post_conv: Vec<f32>,
    /// Post-`MoE` short-convolution history `[(n_conv - 1) * hidden_size]`, oldest frame first.
    pub ffn_post_conv: Vec<f32>,
}

/// Complete snapshot of all 4 short-convolution ring histories across every logical layer slot.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingConvSnapshot {
    /// Per-logical-slot convolution history snapshots (`len == logical_layer_count()`).
    pub slots: Vec<InklingConvSlotSnapshot>,
}

/// Mutable per-sequence KV and 4-ring short-convolution state for [`InklingGgufRunner`].
#[derive(Debug)]
pub struct InklingGgufState {
    /// Per-logical-slot KV bank (`F32` or `WHT-KV4`).
    pub kv_bank: LoopedKvBank,
    conv_slots: Vec<ConvSlotHistory>,
    /// Number of tokens processed so far (next causal token position).
    pub position: usize,
}

impl InklingGgufState {
    /// Number of unrolled logical cache slots managed by this state.
    #[must_use]
    pub const fn logical_layer_count(&self) -> usize {
        self.conv_slots.len()
    }

    /// Captures chronological snapshots of all 4 short-convolution rings across every logical slot.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on internal ring bounds mismatch.
    pub fn snapshot_conv(&self) -> Result<InklingConvSnapshot> {
        let mut slots = Vec::with_capacity(self.conv_slots.len());
        for slot in &self.conv_slots {
            slots.push(slot.snapshot()?);
        }
        Ok(InklingConvSnapshot { slots })
    }

    /// Restores all 4 short-convolution rings across every logical slot from `snapshot`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if slot counts or frame lengths mismatch.
    pub fn restore_conv(&mut self, snapshot: &InklingConvSnapshot) -> Result<()> {
        if snapshot.slots.len() != self.conv_slots.len() {
            return Err(shape_err(format!(
                "{ERR_CONV_SNAPSHOT_MISMATCH}: got {}, expected {}",
                snapshot.slots.len(),
                self.conv_slots.len()
            )));
        }
        for (dst, src) in self.conv_slots.iter_mut().zip(snapshot.slots.iter()) {
            dst.restore(src)?;
        }
        Ok(())
    }

    /// Resets KV caches, all 4 short-convolution rings per slot, and sequence position to zero.
    ///
    /// # Errors
    /// Returns [`Error`] if resetting the underlying KV bank fails.
    pub fn reset(&mut self) -> Result<()> {
        self.kv_bank.reset()?;
        for slot in &mut self.conv_slots {
            slot.reset();
        }
        self.position = ZERO_USIZE;
        Ok(())
    }
}

/// Full 48-logical-layer looped zero-`RoPE` `MoE` CPU runtime for `Inkling-2-Mini` (`GGUF` &
/// `SafeTensors`).
///
/// Pre-caches physical spine tensors in `f32` on construction while keeping `token_embd.weight`,
/// `output.weight`, and all `128` routed `MoE` experts lazy from the zero-copy checkpoint mmap.
#[derive(Debug)]
pub struct InklingGgufRunner {
    reader: InklingWeightReader,
    unpadded_vocab_size: usize,
    output_dtype: GgufTensorType,
    output_row_bytes: usize,
    token_embd_norm: Vec<f32>,
    output_norm: Vec<f32>,
    output_res_query: Vec<f32>,
    layers: Vec<PhysicalSpineLayer>,
    loop_layers: Vec<LoopControllerLayer>,
    worker_threads: usize,
}

impl InklingGgufRunner {
    /// Opens, validates, and pre-caches the physical spine of an `Inkling-2-Mini` checkpoint
    /// (`.gguf`, `.safetensors`, `.safetensors.index.json`, or model directory).
    ///
    /// # Errors
    /// Returns [`Error`] if mapping, header validation, schedule alignment, or spine loading fails.
    pub fn open(path: &Path) -> Result<Self> {
        let reader = InklingWeightReader::open_auto(path)?;
        Self::from_weight_reader(reader)
    }

    /// Opens an `Inkling-2-Mini` `SafeTensors` checkpoint explicitly.
    ///
    /// # Errors
    /// Returns [`Error`] if `config.json`, `SafeTensors` shards, or validation fails.
    pub fn open_safetensors(path: &Path) -> Result<Self> {
        let reader = InklingWeightReader::open_safetensors(path)?;
        Self::from_weight_reader(reader)
    }

    /// Constructs a runner from an already-validated [`InklingGgufReader`].
    ///
    /// # Errors
    /// Returns [`Error`] if schedule alignment, `sconv_kernel_size`, `vocab_size_unpadded`, or any
    /// spine tensor decode fails.
    pub fn from_reader(reader: InklingGgufReader) -> Result<Self> {
        Self::from_weight_reader(InklingWeightReader::Gguf(reader))
    }

    /// Constructs a runner from an already-validated [`InklingSafetensorsReader`].
    ///
    /// # Errors
    /// Returns [`Error`] if schedule alignment, `sconv_kernel_size`, `unpadded_vocab_size`, or any
    /// spine tensor decode fails.
    pub fn from_safetensors_reader(reader: InklingSafetensorsReader) -> Result<Self> {
        Self::from_weight_reader(InklingWeightReader::Safetensors(reader))
    }

    /// Constructs a runner from a unified [`InklingWeightReader`] (`GGUF` or `SafeTensors`).
    ///
    /// # Errors
    /// Returns [`Error`] if schedule alignment, `sconv_kernel_size`, `vocab_size_unpadded`, or any
    /// spine tensor decode fails.
    pub fn from_weight_reader(reader: InklingWeightReader) -> Result<Self> {
        let cfg = reader.config();
        let sched = cfg.schedule;
        let block = cfg.attn_res.layers_per_block;
        if cfg.sconv_kernel_size < MIN_CONV_KERNEL_SIZE {
            return Err(Error::Config(format!(
                "{ERR_INVALID_CONV_KERNEL}: got {}",
                cfg.sconv_kernel_size
            )));
        }
        if block == ZERO_USIZE
            || sched.core_start == ZERO_USIZE
            || !sched.core_start.is_multiple_of(block)
            || !sched.core_end.is_multiple_of(block)
        {
            return Err(Error::Config(format!(
                "{ERR_INVALID_SCHEDULE}: core={}..{}, block_size={block}",
                sched.core_start, sched.core_end
            )));
        }
        let unpadded_vocab_size = reader.unpadded_vocab_size()?;
        let out_meta = reader.tensor_meta(GGUF_INKLING_OUTPUT)?;
        let output_dtype = out_meta.dtype;
        let output_row_bytes = output_dtype.byte_len_for_numel(cfg.hidden_size)?;

        let token_embd_norm = reader.read_tensor_f32(GGUF_INKLING_TOKEN_EMBD_NORM)?;
        let output_norm = reader.read_tensor_f32(GGUF_INKLING_OUTPUT_NORM)?;
        let output_res_query = reader.read_tensor_f32(GGUF_INKLING_OUTPUT_RES_QUERY)?;

        let mut layers = Vec::with_capacity(cfg.num_physical_layers);
        for ip in ZERO_USIZE..cfg.num_physical_layers {
            layers.push(load_physical_spine_layer(&reader, cfg, ip)?);
        }
        let mut loop_layers = Vec::with_capacity(sched.core_layer_count());
        for ip in sched.core_range() {
            loop_layers.push(load_loop_controller_layer(&reader, ip)?);
        }

        Ok(Self {
            reader,
            unpadded_vocab_size,
            output_dtype,
            output_row_bytes,
            token_embd_norm,
            output_norm,
            output_res_query,
            layers,
            loop_layers,
            worker_threads: detect_worker_threads(),
        })
    }

    /// Borrows the unified [`InklingWeightReader`] (`GGUF` or `SafeTensors`).
    #[must_use]
    pub const fn weight_reader(&self) -> &InklingWeightReader {
        &self.reader
    }

    /// Borrows the underlying [`InklingGgufReader`] when backed by a `GGUF` checkpoint.
    #[must_use]
    pub const fn gguf_reader(&self) -> Option<&InklingGgufReader> {
        self.reader.gguf_reader()
    }

    /// Borrows the validated [`InklingLoopConfig`].
    #[must_use]
    pub const fn config(&self) -> &InklingLoopConfig {
        self.reader.config()
    }

    /// Unpadded vocabulary size (`output` logit slice length, `200,058` on `Inkling-2-Mini`).
    #[must_use]
    pub const fn unpadded_vocab_size(&self) -> usize {
        self.unpadded_vocab_size
    }

    /// Scoped CPU worker thread count used for parallel row projections.
    #[must_use]
    pub const fn worker_threads(&self) -> usize {
        self.worker_threads
    }

    /// Allocates a fresh exact-`f32` [`InklingGgufState`] with `logical_layer_count()` slots.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid layer dimensions.
    pub fn new_f32_state(&self) -> Result<InklingGgufState> {
        let bank = LoopedKvBank::F32(LoopedF32KvBank::from_config(self.config())?);
        self.build_state_with_bank(bank)
    }

    /// Allocates a fresh `WHT-KV4` [`InklingGgufState`] compatible with `FLMIKV1` cartridges.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid sparse policy or unsupported `WHT` block size.
    pub fn new_wht_kv4_state(&self, policy: SparseKvPolicy) -> Result<InklingGgufState> {
        let bank = LoopedKvBank::WhtKv4(LoopedWhtKvBank::from_config(self.config(), policy)?);
        self.build_state_with_bank(bank)
    }

    /// Exports all unrolled logical KV slots and 4-ring convolution histories from a `WHT-KV4`
    /// [`InklingGgufState`] into a [`FlmKvCartridge`] with zero double quantization.
    ///
    /// # Errors
    /// Returns [`Error`] if `state` is not `WhtKv4`, fails eligibility checks, or has too few tokens.
    pub fn export_cartridge(
        &self,
        spec: &ModelSpec,
        state: &mut InklingGgufState,
        meta: CartridgeExportMetadata,
    ) -> Result<(FlmKvCartridge, InklingConvSnapshot)> {
        self.validate_state(state)?;
        let conv_snapshot = state.snapshot_conv()?;
        let LoopedKvBank::WhtKv4(ref mut bank) = state.kv_bank else {
            return Err(arg_err(ERR_CARTRIDGE_REQUIRES_WHT.to_owned()));
        };
        let cartridge = export_looped_kv_to_cartridge(spec, bank, meta)?;
        Ok((cartridge, conv_snapshot))
    }

    /// Mounts a pre-compiled `FLMIKV1` [`FlmKvCartridge`] into an empty `WHT-KV4`
    /// [`InklingGgufState`], optionally restoring the 4-ring convolution snapshot and syncing
    /// `state.position` to `cartridge.total_tokens`.
    ///
    /// # Errors
    /// Returns [`Error`] if `state` is non-empty, not `WhtKv4`, fingerprint/layout checks fail, or
    /// `conv_snapshot` mismatches.
    pub fn mount_cartridge(
        &self,
        spec: &ModelSpec,
        cartridge: &FlmKvCartridge,
        expected_model_fingerprint: &[u8; FINGERPRINT_BYTES],
        expected_tokenizer_fingerprint: &[u8; FINGERPRINT_BYTES],
        conv_snapshot: Option<&InklingConvSnapshot>,
        state: &mut InklingGgufState,
    ) -> Result<LoopedCartridgeMountReceipt> {
        self.validate_state(state)?;
        if state.position != ZERO_USIZE {
            return Err(arg_err(ERR_MOUNT_NON_EMPTY_STATE.to_owned()));
        }
        let LoopedKvBank::WhtKv4(ref mut bank) = state.kv_bank else {
            return Err(arg_err(ERR_CARTRIDGE_REQUIRES_WHT.to_owned()));
        };
        let receipt = mount_cartridge_into_looped_kv(
            spec,
            cartridge,
            expected_model_fingerprint,
            expected_tokenizer_fingerprint,
            bank,
        )?;
        if let Some(snap) = conv_snapshot {
            state.restore_conv(snap)?;
        }
        state.position = receipt.global_receipt.mounted_tokens;
        Ok(receipt)
    }

    /// Runs a full 48-logical-layer forward step for `token_id` and returns `[unpadded_vocab_size]`
    /// softcapped output logits.
    ///
    /// # Errors
    /// Returns [`Error`] if `token_id >= unpadded_vocab_size`, state mismatches, or decoding fails.
    pub fn step_token(&self, token_id: u32, state: &mut InklingGgufState) -> Result<Vec<f32>> {
        let final_normed = self.step_token_final_normed(token_id, state)?;
        self.project_output_logits(&final_normed)
    }

    /// Runs a full 48-logical-layer forward step for a pre-computed input embedding vector
    /// (`len == hidden_size`, e.g., visual tokens from `Inkling2VisionEncoder`) and returns
    /// `[unpadded_vocab_size]` softcapped output logits.
    ///
    /// # Errors
    /// Returns [`Error`] if `embed_vec.len() != hidden_size`, contains non-finite values, or state mismatches.
    pub fn step_embedding(
        &self,
        embed_vec: &[f32],
        state: &mut InklingGgufState,
    ) -> Result<Vec<f32>> {
        let final_normed = self.step_embedding_final_normed(embed_vec, state)?;
        self.project_output_logits(&final_normed)
    }

    /// Prefills every token in `token_ids` through all 48 logical layers, skipping intermediate
    /// `output.weight` projections and returning the `[unpadded_vocab_size]` logits for the final
    /// prompt token (bit-for-bit identical to calling [`Self::step_token`] per token).
    ///
    /// # Errors
    /// Returns [`Error`] if `token_ids` is empty or any token step fails.
    pub fn prefill_prompt(
        &self,
        token_ids: &[u32],
        state: &mut InklingGgufState,
    ) -> Result<Vec<f32>> {
        let Some((&last_tok, leading)) = token_ids.split_last() else {
            return Err(arg_err(ERR_EMPTY_PROMPT.to_owned()));
        };
        for &tok in leading {
            let _hidden = self.step_token_final_normed(tok, state)?;
        }
        let final_normed = self.step_token_final_normed(last_tok, state)?;
        self.project_output_logits(&final_normed)
    }

    /// Prefills `token_ids` interleaved with multimodal `visual_embeddings` (`[num_visual][hidden_size]`),
    /// replacing `image_token_id` placeholders (or inserting right after the opening prompt token
    /// when no explicit placeholder token is present) and returning final `[unpadded_vocab_size]` logits.
    ///
    /// # Errors
    /// Returns [`Error`] if `token_ids` is empty, any embedding dimension mismatches `hidden_size`,
    /// or forward execution fails.
    pub fn prefill_with_embeddings(
        &self,
        token_ids: &[u32],
        visual_embeddings: &[&[f32]],
        image_token_id: Option<u32>,
        state: &mut InklingGgufState,
    ) -> Result<Vec<f32>> {
        if visual_embeddings.is_empty() {
            return self.prefill_prompt(token_ids, state);
        }
        if token_ids.is_empty() {
            return Err(arg_err(ERR_EMPTY_PROMPT.to_owned()));
        }
        let hidden = self.config().hidden_size;
        for (idx, emb) in visual_embeddings.iter().enumerate() {
            if emb.len() != hidden {
                return Err(shape_err(format!(
                    "{ERR_EMBED_DIM_MISMATCH} at visual token #{idx}: got {}, expected {hidden}",
                    emb.len()
                )));
            }
        }
        let has_placeholder = image_token_id.is_some_and(|img_id| token_ids.contains(&img_id));
        let mut last_final_normed: Option<Vec<f32>> = None;
        let mut inserted_visuals = false;
        let mut visual_cursor = ZERO_USIZE;
        let placeholder_count = image_token_id.map_or(ZERO_USIZE, |id| {
            token_ids.iter().filter(|&&t| t == id).count()
        });

        for (tok_pos, &tok) in token_ids.iter().enumerate() {
            if has_placeholder && Some(tok) == image_token_id {
                if placeholder_count == visual_embeddings.len() {
                    if let Some(emb) = visual_embeddings.get(visual_cursor) {
                        last_final_normed = Some(self.step_embedding_final_normed(emb, state)?);
                        visual_cursor = visual_cursor.saturating_add(ONE_USIZE);
                    }
                } else if !inserted_visuals {
                    for emb in visual_embeddings {
                        last_final_normed = Some(self.step_embedding_final_normed(emb, state)?);
                    }
                    inserted_visuals = true;
                }
                continue;
            }
            last_final_normed = Some(self.step_token_final_normed(tok, state)?);
            if !has_placeholder && !inserted_visuals && tok_pos == ZERO_USIZE {
                for emb in visual_embeddings {
                    last_final_normed = Some(self.step_embedding_final_normed(emb, state)?);
                }
                inserted_visuals = true;
            }
        }
        let final_normed = last_final_normed.ok_or_else(|| arg_err(ERR_EMPTY_PROMPT.to_owned()))?;
        self.project_output_logits(&final_normed)
    }

    /// Returns the greedy `argmax` token ID over `logits`, rejecting empty or non-finite slices.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `logits` is empty or contains non-finite values.
    pub fn argmax_token(logits: &[f32]) -> Result<u32> {
        let Some(&first) = logits.first() else {
            return Err(arg_err(ERR_EMPTY_LOGITS.to_owned()));
        };
        if !first.is_finite() {
            return Err(arg_err(format!("{ERR_NON_FINITE_LOGIT} at 0: {first}")));
        }
        let mut best_idx = ZERO_USIZE;
        let mut best_val = first;
        for (idx, &val) in logits.iter().enumerate().skip(ONE_USIZE) {
            if !val.is_finite() {
                return Err(arg_err(format!("{ERR_NON_FINITE_LOGIT} at {idx}: {val}")));
            }
            if val > best_val {
                best_val = val;
                best_idx = idx;
            }
        }
        u32::try_from(best_idx)
            .map_err(|err| shape_err(format!("argmax token index exceeds u32: {err}")))
    }

    fn build_state_with_bank(&self, kv_bank: LoopedKvBank) -> Result<InklingGgufState> {
        let cfg = self.config();
        let count = cfg.logical_layer_count();
        let mut conv_slots = Vec::with_capacity(count);
        for logical_idx in ZERO_USIZE..count {
            let is_local = cfg
                .is_logical_layer_local(logical_idx)
                .map_err(|err| Error::Config(err.to_string()))?;
            let kv_dim = if is_local {
                checked_mul(cfg.swa_num_key_value_heads, cfg.swa_head_dim, "swa kv_dim")?
            } else {
                checked_mul(cfg.num_key_value_heads, cfg.head_dim, "global kv_dim")?
            };
            conv_slots.push(ConvSlotHistory::new(
                kv_dim,
                cfg.hidden_size,
                cfg.sconv_kernel_size,
            )?);
        }
        Ok(InklingGgufState {
            kv_bank,
            conv_slots,
            position: ZERO_USIZE,
        })
    }

    fn validate_state(&self, state: &InklingGgufState) -> Result<()> {
        let expected = self.config().logical_layer_count();
        if state.kv_bank.logical_layer_count() != expected || state.conv_slots.len() != expected {
            return Err(shape_err(format!(
                "{ERR_STATE_MISMATCH}: kv={}, conv={}, expected {expected}",
                state.kv_bank.logical_layer_count(),
                state.conv_slots.len()
            )));
        }
        Ok(())
    }

    fn step_token_final_normed(
        &self,
        token_id: u32,
        state: &mut InklingGgufState,
    ) -> Result<Vec<f32>> {
        let tok_idx = usize::try_from(token_id)
            .map_err(|err| arg_err(format!("token_id exceeds usize: {err}")))?;
        if tok_idx >= self.unpadded_vocab_size {
            return Err(arg_err(format!(
                "{ERR_TOKEN_OOB}: {token_id} >= {}",
                self.unpadded_vocab_size
            )));
        }
        let raw_emb = self.reader.read_row_f32(GGUF_INKLING_TOKEN_EMBD, tok_idx)?;
        self.step_embedding_final_normed(&raw_emb, state)
    }

    fn step_embedding_final_normed(
        &self,
        raw_emb: &[f32],
        state: &mut InklingGgufState,
    ) -> Result<Vec<f32>> {
        self.validate_state(state)?;
        let cfg = self.config();
        if raw_emb.len() != cfg.hidden_size {
            return Err(shape_err(format!(
                "{ERR_EMBED_DIM_MISMATCH}: got {}, expected {}",
                raw_emb.len(),
                cfg.hidden_size
            )));
        }
        if !raw_emb.iter().all(|v| v.is_finite()) {
            return Err(arg_err(ERR_EMBED_NON_FINITE.to_owned()));
        }
        let sched = cfg.schedule;
        let pos = state.position;
        let tau = compute_global_tau(pos, cfg.log_scaling_n_floor, cfg.log_scaling_alpha)?;

        let mut cur = vec![ZERO_F32; cfg.hidden_size];
        rms_norm_weighted(raw_emb, &self.token_embd_norm, cfg.rms_norm_eps, &mut cur)?;

        let mut blocks: Vec<Vec<f32>> = Vec::new();
        for ip in ZERO_USIZE..sched.core_start {
            let slot = sched
                .logical_index_for_prelude(ip)
                .ok_or_else(|| shape_err("prelude logical index OOB".to_owned()))?;
            let visit = LayerVisit {
                slot,
                phys: ip,
                pos,
                tau,
            };
            cur = self.run_layer(visit, cur, &mut blocks, None, state)?;
        }

        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        for pass in ZERO_USIZE..sched.num_passes {
            let mut bank: Vec<Vec<f32>> = Vec::new();
            let mut bank_out = Vec::new();
            if pass > ZERO_USIZE {
                let bank_start = prelude_blocks.len() + ONE_USIZE;
                let bank_slice = blocks.get(bank_start..).ok_or_else(|| {
                    shape_err(format!(
                        "loop bank start {bank_start} > blocks len {}",
                        blocks.len()
                    ))
                })?;
                bank.extend_from_slice(bank_slice);
                std::mem::swap(&mut bank_out, &mut cur);
                cur.clone_from(&prelude);
                blocks.clone_from(&prelude_blocks);
            }
            for ip in sched.core_range() {
                let slot = sched
                    .logical_index_for_core(ip, pass)
                    .ok_or_else(|| shape_err("core logical index OOB".to_owned()))?;
                let visit = LayerVisit {
                    slot,
                    phys: ip,
                    pos,
                    tau,
                };
                if pass == ZERO_USIZE {
                    cur = self.run_layer(visit, cur, &mut blocks, None, state)?;
                } else {
                    let loop_w = self
                        .loop_layers
                        .get(ip - sched.core_start)
                        .ok_or_else(|| shape_err("loop controller layer OOB".to_owned()))?;
                    let messages = mix_states(
                        &bank,
                        &bank_out,
                        &loop_w.msg_query,
                        LOOP_CTRL_COUNT,
                        cfg.hidden_size,
                    )?;
                    let cross = CrossPassInput {
                        messages: &messages,
                        loop_w,
                    };
                    cur = self.run_layer(visit, cur, &mut blocks, Some(cross), state)?;
                }
            }
        }

        for ip in sched.core_end..sched.num_physical_layers {
            let slot = sched
                .logical_index_for_coda(ip)
                .ok_or_else(|| shape_err("coda logical index OOB".to_owned()))?;
            let visit = LayerVisit {
                slot,
                phys: ip,
                pos,
                tau,
            };
            cur = self.run_layer(visit, cur, &mut blocks, None, state)?;
        }

        let mixed_out = mix_states(
            &blocks,
            &cur,
            &self.output_res_query,
            SINGLE_QUERY_COUNT,
            cfg.hidden_size,
        )?;
        let mut final_normed = vec![ZERO_F32; cfg.hidden_size];
        rms_norm_weighted(
            &mixed_out,
            &self.output_norm,
            cfg.rms_norm_eps,
            &mut final_normed,
        )?;
        state.position = pos + ONE_USIZE;
        Ok(final_normed)
    }

    fn run_layer(
        &self,
        visit: LayerVisit,
        cur: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        cross: Option<CrossPassInput<'_>>,
        state: &mut InklingGgufState,
    ) -> Result<Vec<f32>> {
        let cfg = self.config();
        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let layer = self
            .layers
            .get(visit.phys)
            .ok_or_else(|| shape_err("physical spine layer OOB".to_owned()))?;

        let inp_sa = cur;
        let inputs = prepare_attn_inputs(layer, blocks, &inp_sa, cross, h, eps)?;
        let mut after_attn = self.run_attention(layer, visit, &inputs, state)?;
        if visit.phys.is_multiple_of(cfg.attn_res.layers_per_block) {
            blocks.push(inp_sa);
        } else {
            for (dst, &res) in after_attn.iter_mut().zip(inp_sa.iter()) {
                *dst += res;
            }
        }

        let ffn_inp = after_attn;
        let mut ffn_mixed = mix_states(
            blocks,
            &ffn_inp,
            &layer.ffn_res_query,
            SINGLE_QUERY_COUNT,
            h,
        )?;
        if let Some(cp) = cross {
            let msg_ffn = query_row(cp.messages, LOOP_CTRL_FFN, h)?;
            let ctrl_ffn = cp
                .loop_w
                .ctrls
                .get(LOOP_CTRL_FFN)
                .ok_or_else(|| shape_err("ffn loop controller OOB".to_owned()))?;
            ffn_mixed = apply_control(&ffn_mixed, msg_ffn, ctrl_ffn, h)?;
        }
        let mut ffn_normed = vec![ZERO_F32; h];
        rms_norm_weighted(&ffn_mixed, &layer.ffn_norm, eps, &mut ffn_normed)?;

        let moe_raw = self.run_moe(layer, &ffn_normed)?;
        let mut ffn_out = vec![ZERO_F32; h];
        let conv_slot = state
            .conv_slots
            .get_mut(visit.slot)
            .ok_or_else(|| shape_err("conv slot OOB for ffn_post_conv".to_owned()))?;
        conv_slot
            .ffn_post
            .step_convolve(&moe_raw, &layer.ffn_post_conv, None, &mut ffn_out)?;
        for (dst, &res) in ffn_out.iter_mut().zip(ffn_inp.iter()) {
            *dst += res;
        }
        Ok(ffn_out)
    }

    fn run_attention(
        &self,
        layer: &PhysicalSpineLayer,
        visit: LayerVisit,
        inputs: &[Vec<f32>; ATTN_STREAM_COUNT],
        state: &mut InklingGgufState,
    ) -> Result<Vec<f32>> {
        let cfg = self.config();
        let hidden_size = cfg.hidden_size;
        let q_dim = checked_mul(layer.q_heads, layer.head_dim, "q_dim")?;
        let kv_dim = checked_mul(layer.kv_heads, layer.head_dim, "kv_dim")?;
        let rel_dim = checked_mul(layer.q_heads, cfg.d_rel, "rel_dim")?;
        let [inp_q, inp_k, inp_v] = inputs;

        let mut q_buf = vec![ZERO_F32; q_dim];
        let mut k_raw = vec![ZERO_F32; kv_dim];
        let mut v_raw = vec![ZERO_F32; kv_dim];
        let mut rel_buf = vec![ZERO_F32; rel_dim];
        parallel_matvec_f32(
            &layer.wq,
            inp_q,
            hidden_size,
            &mut q_buf,
            self.worker_threads,
        )?;
        parallel_matvec_f32(
            &layer.wk,
            inp_k,
            hidden_size,
            &mut k_raw,
            self.worker_threads,
        )?;
        parallel_matvec_f32(
            &layer.wv,
            inp_v,
            hidden_size,
            &mut v_raw,
            self.worker_threads,
        )?;
        parallel_matvec_f32(
            &layer.attn_rel,
            inp_q,
            hidden_size,
            &mut rel_buf,
            self.worker_threads,
        )?;

        let (k_dyn_buf, v_dyn_buf) = match &layer.attn_input_norms {
            AttnInputNorms::Swa { .. } => (None, None),
            AttnInputNorms::Global {
                k_conv_proj,
                v_conv_proj,
                ..
            } => {
                let dyn_len = checked_mul(cfg.sconv_kernel_size, layer.kv_heads, "dyn_len")?;
                let mut kd = vec![ZERO_F32; dyn_len];
                let mut vd = vec![ZERO_F32; dyn_len];
                matvec_simd(k_conv_proj, inp_k, hidden_size, &mut kd);
                matvec_simd(v_conv_proj, inp_v, hidden_size, &mut vd);
                (Some(kd), Some(vd))
            }
        };

        let mut k_buf = vec![ZERO_F32; kv_dim];
        let mut v_buf = vec![ZERO_F32; kv_dim];
        {
            let conv_slot = state
                .conv_slots
                .get_mut(visit.slot)
                .ok_or_else(|| shape_err("conv slot OOB for kv conv".to_owned()))?;
            let k_dyn = k_dyn_buf.as_deref().map(|taps| DynamicConvTaps {
                taps,
                n_head_kv: layer.kv_heads,
                head_dim: layer.head_dim,
            });
            let v_dyn = v_dyn_buf.as_deref().map(|taps| DynamicConvTaps {
                taps,
                n_head_kv: layer.kv_heads,
                head_dim: layer.head_dim,
            });
            conv_slot
                .key
                .step_convolve(&k_raw, &layer.attn_k_conv, k_dyn, &mut k_buf)?;
            conv_slot
                .value
                .step_convolve(&v_raw, &layer.attn_v_conv, v_dyn, &mut v_buf)?;
        }

        apply_scaled_l2_clip(
            &mut q_buf,
            Some(&layer.attn_q_clip),
            layer.head_dim,
            cfg.qk_l2_clip_threshold,
        )?;
        apply_scaled_l2_clip(&mut k_buf, None, layer.head_dim, cfg.qk_l2_clip_threshold)?;
        for vh in v_buf.chunks_exact_mut(layer.head_dim) {
            rms_norm_no_gamma_inplace(vh, cfg.rms_norm_eps)?;
        }
        apply_scaled_l2_clip(
            &mut rel_buf,
            Some(&layer.attn_rel_clip),
            cfg.d_rel,
            cfg.rel_l2_clip_threshold,
        )?;

        if !layer.is_swa {
            for slot in &mut q_buf {
                *slot *= visit.tau;
            }
            for slot in &mut rel_buf {
                *slot *= visit.tau;
            }
        }

        let mut sinks = vec![ZERO_F32; layer.q_heads];
        matvec_simd(&layer.attn_sink_proj, inp_q, hidden_size, &mut sinks);

        state.kv_bank.append_token(visit.slot, &k_buf, &v_buf)?;
        let mut ctx = vec![ZERO_F32; q_dim];
        match &state.kv_bank {
            LoopedKvBank::F32(bank) => {
                let kv_layer = bank.layer(visit.slot)?;
                let attn_inputs = F32AttentionInputs {
                    query_pos: visit.pos,
                    q: &q_buf,
                    r: &rel_buf,
                    sinks: &sinks,
                };
                attend_f32_shared_rel_bias(kv_layer, layer, cfg, attn_inputs, &mut ctx)?;
            }
            LoopedKvBank::WhtKv4(bank) => {
                let rel_bias = layer.wht_rel_bias_table(cfg);
                let query = LoopedAttentionQuery {
                    logical_layer: visit.slot,
                    q_heads: layer.q_heads,
                    head_dim: layer.head_dim,
                    q: &q_buf,
                    rel_q: &rel_buf,
                    rel_bias,
                    query_pos: visit.pos,
                    max_key_pos_inclusive: visit.pos,
                    log_scaling_n_floor: cfg.log_scaling_n_floor,
                    log_scaling_alpha: ZERO_F32,
                    sink_logits: Some(&sinks),
                };
                bank.attend(&query, &mut ctx)?;
            }
        }

        let mut gate_logits = vec![ZERO_F32; q_dim];
        parallel_matvec_f32(
            &layer.wqkv_gate,
            inp_q,
            hidden_size,
            &mut gate_logits,
            self.worker_threads,
        )?;
        for (ctx_slot, &gv) in ctx.iter_mut().zip(gate_logits.iter()) {
            *ctx_slot *= stable_sigmoid(gv);
        }

        let mut wo_out = vec![ZERO_F32; hidden_size];
        parallel_matvec_f32(&layer.wo, &ctx, q_dim, &mut wo_out, self.worker_threads)?;

        let mut attn_out = vec![ZERO_F32; hidden_size];
        let conv_slot = state
            .conv_slots
            .get_mut(visit.slot)
            .ok_or_else(|| shape_err("conv slot OOB for attn_post_conv".to_owned()))?;
        conv_slot
            .attn_post
            .step_convolve(&wo_out, &layer.attn_post_conv, None, &mut attn_out)?;
        Ok(attn_out)
    }

    fn run_moe(&self, layer: &PhysicalSpineLayer, x_norm: &[f32]) -> Result<Vec<f32>> {
        let cfg = self.config();
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let mut logits = vec![ZERO_F32; cfg.n_routed_experts];
        matvec_simd(&layer.ffn_gate_inp, x_norm, h, &mut logits);

        let mut ranked: Vec<(usize, f32, f32)> = logits
            .iter()
            .zip(layer.exp_probs_b.iter())
            .enumerate()
            .map(|(idx, (&l, &b))| {
                let sig = stable_sigmoid(l);
                (idx, sig + b, sig)
            })
            .collect();
        ranked.sort_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1).then_with(|| lhs.0.cmp(&rhs.0)));
        ranked.truncate(cfg.num_experts_per_tok);

        let sum_sel: f64 = ranked.iter().map(|entry| f64::from(entry.2)).sum();
        let inv_denom = f64_to_f32_lossy(ONE_F64 / (sum_sel + EXPERT_WEIGHTS_NORM_EPS), ZERO_F32);
        let selected: Vec<(usize, f32)> = ranked
            .into_iter()
            .map(|(idx, _, sig)| (idx, sig * inv_denom * cfg.route_scale))
            .collect();

        let mut jobs = Vec::with_capacity(selected.len());
        for &(exp_idx, weight) in &selected {
            let (gu_raw, _) = self
                .reader
                .read_expert_raw_bytes(&layer.gate_up_exps.name, exp_idx)?;
            let (dn_raw, _) = self
                .reader
                .read_expert_raw_bytes(&layer.down_exps.name, exp_idx)?;
            jobs.push(ExpertJob {
                weight,
                gu_raw,
                dn_raw,
                gu_scale: layer.gate_up_exps.scale_for_expert(exp_idx)?,
                dn_scale: layer.down_exps.scale_for_expert(exp_idx)?,
            });
        }

        let mut expert_outputs = vec![vec![ZERO_F32; h]; jobs.len()];
        let n_threads = self.worker_threads.min(jobs.len()).max(ONE_USIZE);
        if n_threads == ONE_USIZE {
            for (job, dst) in jobs.iter().zip(expert_outputs.iter_mut()) {
                eval_single_expert(
                    job,
                    &layer.gate_up_exps,
                    &layer.down_exps,
                    x_norm,
                    inter,
                    cfg,
                    dst,
                )?;
            }
        } else {
            let chunk_size = jobs.len().div_ceil(n_threads);
            thread::scope(|scope| -> Result<()> {
                let mut handles: Vec<ScopedJoinHandle<'_, Result<()>>> =
                    Vec::with_capacity(n_threads);
                for (job_chunk, out_chunk) in jobs
                    .chunks(chunk_size)
                    .zip(expert_outputs.chunks_mut(chunk_size))
                {
                    let gu_meta = &layer.gate_up_exps;
                    let dn_meta = &layer.down_exps;
                    handles.push(scope.spawn(move || -> Result<()> {
                        for (job, dst) in job_chunk.iter().zip(out_chunk.iter_mut()) {
                            eval_single_expert(job, gu_meta, dn_meta, x_norm, inter, cfg, dst)?;
                        }
                        Ok(())
                    }));
                }
                for handle in handles {
                    handle.join().map_err(|panic_payload| {
                        Error::Tensor(format!("{ERR_WORKER_PANIC}: {panic_payload:?}"))
                    })??;
                }
                Ok(())
            })?;
        }

        let mut moe_out = vec![ZERO_F32; h];
        for (job, exp_out) in jobs.iter().zip(expert_outputs.iter()) {
            let w = job.weight;
            for (dst, &ev) in moe_out.iter_mut().zip(exp_out.iter()) {
                *dst += w * ev;
            }
        }
        Ok(moe_out)
    }

    fn project_output_logits(&self, final_normed: &[f32]) -> Result<Vec<f32>> {
        let vocab = self.unpadded_vocab_size;
        let row_bytes = self.output_row_bytes;
        let dtype = self.output_dtype;
        let softcap_opt = self.config().final_logit_softcapping;
        let needed_bytes = checked_mul(vocab, row_bytes, "output.weight unpadded bytes")?;
        let active_cow =
            self.reader
                .read_linear_raw_slice(GGUF_INKLING_OUTPUT, ZERO_USIZE, needed_bytes)?;
        let active_bytes = active_cow.as_ref();

        let mut logits = vec![ZERO_F32; vocab];
        if vocab >= LM_HEAD_MIN_PARALLEL_ROWS && self.worker_threads > ONE_USIZE {
            let chunk_rows = vocab.div_ceil(self.worker_threads);
            let chunk_bytes = checked_mul(chunk_rows, row_bytes, "lm_head chunk bytes")?;
            thread::scope(|scope| -> Result<()> {
                let mut handles: Vec<ScopedJoinHandle<'_, Result<()>>> =
                    Vec::with_capacity(self.worker_threads);
                for (raw_chunk, out_chunk) in active_bytes
                    .chunks(chunk_bytes)
                    .zip(logits.chunks_mut(chunk_rows))
                {
                    handles.push(scope.spawn(move || -> Result<()> {
                        eval_lm_head_chunk(
                            dtype,
                            row_bytes,
                            raw_chunk,
                            final_normed,
                            softcap_opt,
                            out_chunk,
                        )
                    }));
                }
                for handle in handles {
                    handle.join().map_err(|panic_payload| {
                        Error::Tensor(format!("{ERR_WORKER_PANIC}: {panic_payload:?}"))
                    })??;
                }
                Ok(())
            })?;
        } else {
            eval_lm_head_chunk(
                dtype,
                row_bytes,
                active_bytes,
                final_normed,
                softcap_opt,
                &mut logits,
            )?;
        }
        Ok(logits)
    }
}

#[derive(Clone, Copy)]
struct LayerVisit {
    slot: usize,
    phys: usize,
    pos: usize,
    tau: f32,
}

struct ExpertJob<'a> {
    weight: f32,
    gu_raw: Cow<'a, [u8]>,
    dn_raw: Cow<'a, [u8]>,
    gu_scale: f32,
    dn_scale: f32,
}

fn eval_single_expert(
    job: &ExpertJob<'_>,
    gu_meta: &LazyExpertTensor,
    dn_meta: &LazyExpertTensor,
    x_norm: &[f32],
    inter: usize,
    cfg: &InklingLoopConfig,
    out: &mut [f32],
) -> Result<()> {
    let gu_half_bytes = checked_mul(inter, gu_meta.row_bytes, "gate_up half bytes")?;
    let gate_bytes = job
        .gu_raw
        .get(..gu_half_bytes)
        .ok_or_else(|| shape_err(ERR_QUANT_ROW_BOUNDS.to_owned()))?;
    let up_bytes = job
        .gu_raw
        .get(gu_half_bytes..checked_mul(TWO_USIZE, gu_half_bytes, "gate_up full bytes")?)
        .ok_or_else(|| shape_err(ERR_QUANT_ROW_BOUNDS.to_owned()))?;

    let mut act = vec![ZERO_F32; inter];
    for ((g_row, u_row), dst) in gate_bytes
        .chunks_exact(gu_meta.row_bytes)
        .zip(up_bytes.chunks_exact(gu_meta.row_bytes))
        .zip(act.iter_mut())
    {
        let gv = dot_quantized_row(gu_meta.dtype, g_row, x_norm, job.gu_scale)?;
        let uv = dot_quantized_row(gu_meta.dtype, u_row, x_norm, job.gu_scale)?;
        *dst = situ_activation(gv, uv, cfg.mlp_gate_softcap, cfg.mlp_up_softcap)?;
    }

    for (d_row, dst) in job
        .dn_raw
        .chunks_exact(dn_meta.row_bytes)
        .zip(out.iter_mut())
    {
        *dst = dot_quantized_row(dn_meta.dtype, d_row, &act, job.dn_scale)?;
    }
    Ok(())
}

fn eval_lm_head_chunk(
    dtype: GgufTensorType,
    row_bytes: usize,
    raw_chunk: &[u8],
    final_normed: &[f32],
    softcap_opt: Option<f32>,
    out_chunk: &mut [f32],
) -> Result<()> {
    for (raw_row, dst) in raw_chunk.chunks_exact(row_bytes).zip(out_chunk.iter_mut()) {
        let mut val = dot_quantized_row(dtype, raw_row, final_normed, ONE_F32)?;
        if let Some(cap) = softcap_opt {
            val = softcap(val, cap)?;
        }
        *dst = val;
    }
    Ok(())
}
