//! Persistent device KV caches (`F32` and `WHT-KV4`), 4-ring short-convolution histories,
//! and zero-allocation per-step scratch buffers for [`super::InklingGpuRunner`] (`Track L200`).

use std::sync::Arc;

use flm_common::{Error, Result, Shape, policy::wht_kv4_words_for_elements};
use flm_ops::{
    GpuTensor,
    kernels::inkling::{INKLING_ARGMAX_STAGE1_CHUNKS, INKLING_MAX_MIX_STATES},
};
use flm_quant::wht_kv::WhtKeyDcMean;
use gpu_compute::{CommandStream, ComputeDevice, ComputeKernel};

use super::{InklingStageProfile, expert_cache::StreamedExpertCache};
use crate::{
    arch::inkling::InklingLoopConfig,
    modules::looped_core::{
        gguf_runner::{InklingConvSlotSnapshot, InklingConvSnapshot},
        kv_f32::{ONE_USIZE, ZERO_F32, ZERO_USIZE, checked_mul, shape_err},
    },
};

pub(super) const INITIAL_GLOBAL_CAPACITY: usize = 256;
pub(super) const BYTES_PER_F32: usize = 4;
pub(super) const BYTES_PER_U32: usize = 4;
const CONV_STREAM_Q_K_V_COUNT: usize = 3;
const LOOP_MSG_COUNT: usize = 4;
const ERR_CONV_SNAPSHOT_MISMATCH: &str = "InklingConvSnapshot slot count mismatch";
const ERR_MISSING_SWA_WINDOW: &str = "local SWA logical layer requires sliding_window_size > 0";

pub(super) fn to_u32(val: usize, label: &str) -> Result<u32> {
    u32::try_from(val).map_err(|err| shape_err(format!("{label} overflows u32: {err}")))
}

pub(super) fn to_u64(val: usize, label: &str) -> Result<u64> {
    u64::try_from(val).map_err(|err| shape_err(format!("{label} overflows u64: {err}")))
}

fn resolve_swa_window(cfg: &InklingLoopConfig, logical_idx: usize) -> Result<usize> {
    match cfg.sliding_window_size {
        Some(w) if w > ZERO_USIZE => Ok(w),
        other => Err(Error::Config(format!(
            "{ERR_MISSING_SWA_WINDOW} (logical layer {logical_idx}, got {other:?})"
        ))),
    }
}

fn zero_f32(dev: &Arc<dyn ComputeDevice>, len: usize) -> Result<GpuTensor> {
    let actual = len.max(ONE_USIZE);
    GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::from([actual]),
        &vec![ZERO_F32; actual],
    )
}

fn zero_u32(dev: &Arc<dyn ComputeDevice>, len: usize) -> Result<GpuTensor> {
    let actual = len.max(ONE_USIZE);
    GpuTensor::from_u32(Arc::clone(dev), Shape::from([actual]), &vec![0u32; actual])
}

fn zero_f32_counted(
    dev: &Arc<dyn ComputeDevice>,
    len: usize,
    allocated_bytes: &mut u64,
) -> Result<GpuTensor> {
    let tensor = zero_f32(dev, len)?;
    let bytes = to_u64(tensor.size_bytes(), "scratch f32 tensor bytes")?;
    *allocated_bytes = allocated_bytes.saturating_add(bytes);
    Ok(tensor)
}

fn zero_u32_counted(
    dev: &Arc<dyn ComputeDevice>,
    len: usize,
    allocated_bytes: &mut u64,
) -> Result<GpuTensor> {
    let tensor = zero_u32(dev, len)?;
    let bytes = to_u64(tensor.size_bytes(), "scratch u32 tensor bytes")?;
    *allocated_bytes = allocated_bytes.saturating_add(bytes);
    Ok(tensor)
}

/// Persistent GPU `F32` KV buffer pair for one logical layer slot.
#[derive(Debug)]
pub(super) struct GpuKvSlotF32 {
    pub(super) is_swa: bool,
    pub(super) kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) capacity: usize,
    pub(super) k: GpuTensor,
    pub(super) v: GpuTensor,
}

impl GpuKvSlotF32 {
    fn new(
        dev: &Arc<dyn ComputeDevice>,
        is_swa: bool,
        kv_heads: usize,
        head_dim: usize,
        capacity: usize,
    ) -> Result<Self> {
        let cap = capacity.max(ONE_USIZE);
        let elems = checked_mul(cap, checked_mul(kv_heads, head_dim, "kv_dim")?, "kv elems")?;
        Ok(Self {
            is_swa,
            kv_heads,
            head_dim,
            capacity: cap,
            k: zero_f32(dev, elems)?,
            v: zero_f32(dev, elems)?,
        })
    }

    fn ensure_capacity(
        &mut self,
        dev: &Arc<dyn ComputeDevice>,
        needed_tokens: usize,
        current_tokens: usize,
    ) -> Result<()> {
        if self.is_swa || needed_tokens <= self.capacity {
            return Ok(());
        }
        let mut new_cap = self.capacity.max(INITIAL_GLOBAL_CAPACITY);
        while new_cap < needed_tokens {
            new_cap = new_cap
                .checked_mul(2)
                .ok_or_else(|| shape_err("global F32 KV capacity overflow".to_owned()))?;
        }
        let kv_dim = checked_mul(self.kv_heads, self.head_dim, "kv_dim")?;
        let new_elems = checked_mul(new_cap, kv_dim, "new global kv elems")?;
        let new_k = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([new_elems]))?;
        let new_v = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([new_elems]))?;
        if current_tokens > ZERO_USIZE {
            let copy_bytes = to_u64(
                checked_mul(
                    checked_mul(current_tokens, kv_dim, "copy elems")?,
                    BYTES_PER_F32,
                    "copy bytes",
                )?,
                "kv grow copy bytes",
            )?;
            let mut s = CommandStream::new(Arc::clone(dev));
            s.begin().map_err(|e| Error::Compute(e.to_string()))?;
            s.copy_buffer_offsets(&self.k, 0, &new_k, 0, copy_bytes)
                .map_err(|e| Error::Compute(e.to_string()))?;
            s.copy_buffer_offsets(&self.v, 0, &new_v, 0, copy_bytes)
                .map_err(|e| Error::Compute(e.to_string()))?;
            s.submit_async()
                .map_err(|e| Error::Compute(e.to_string()))?;
            s.wait().map_err(|e| Error::Compute(e.to_string()))?;
        }
        self.k = new_k;
        self.v = new_v;
        self.capacity = new_cap;
        Ok(())
    }

    fn clear_zero(&self) -> Result<()> {
        let zeros = vec![ZERO_F32; self.k.numel()];
        self.k.write_f32(&zeros)?;
        self.v.write_f32(&zeros)?;
        Ok(())
    }
}

/// Persistent GPU `WHT-KV4` buffer pair for one logical slot plus optional frozen key DC mean.
#[derive(Debug)]
pub(super) struct GpuKvSlotWht {
    pub(super) logical_layer: usize,
    pub(super) is_swa: bool,
    pub(super) kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) wht_block: u32,
    pub(super) words_per_head: usize,
    pub(super) words_per_token: usize,
    pub(super) capacity: usize,
    pub(super) k_words: GpuTensor,
    pub(super) v_words: GpuTensor,
    pub(super) dc_mean: Option<(WhtKeyDcMean, GpuTensor)>,
}

impl GpuKvSlotWht {
    fn new(
        dev: &Arc<dyn ComputeDevice>,
        logical_layer: usize,
        is_swa: bool,
        kv_heads: usize,
        head_dim: usize,
        capacity: usize,
    ) -> Result<Self> {
        let wht_block = flm_ops::kernels::wht_kv::select_gpu_wht_block(head_dim)?;
        if wht_block as usize != head_dim {
            return Err(Error::Config(format!(
                "Inkling GPU WHT-KV4 requires head_dim == 64 or 128, got {head_dim}"
            )));
        }
        let words_per_head = wht_kv4_words_for_elements(head_dim);
        let words_per_token = checked_mul(kv_heads, words_per_head, "wht words_per_token")?;
        let cap = capacity.max(ONE_USIZE);
        let total_words = checked_mul(cap, words_per_token, "wht total_words")?;
        Ok(Self {
            logical_layer,
            is_swa,
            kv_heads,
            head_dim,
            wht_block,
            words_per_head,
            words_per_token,
            capacity: cap,
            k_words: zero_u32(dev, total_words)?,
            v_words: zero_u32(dev, total_words)?,
            dc_mean: None,
        })
    }

    fn ensure_capacity(
        &mut self,
        dev: &Arc<dyn ComputeDevice>,
        needed_tokens: usize,
        current_tokens: usize,
    ) -> Result<()> {
        if self.is_swa || needed_tokens <= self.capacity {
            return Ok(());
        }
        let mut new_cap = self.capacity.max(INITIAL_GLOBAL_CAPACITY);
        while new_cap < needed_tokens {
            new_cap = new_cap
                .checked_mul(2)
                .ok_or_else(|| shape_err("global WHT-KV4 capacity overflow".to_owned()))?;
        }
        let new_words = checked_mul(new_cap, self.words_per_token, "new wht words")?;
        let new_k = GpuTensor::alloc_u32(Arc::clone(dev), Shape::from([new_words]))?;
        let new_v = GpuTensor::alloc_u32(Arc::clone(dev), Shape::from([new_words]))?;
        if current_tokens > ZERO_USIZE {
            let copy_bytes = to_u64(
                checked_mul(
                    checked_mul(current_tokens, self.words_per_token, "copy wht words")?,
                    BYTES_PER_U32,
                    "copy wht bytes",
                )?,
                "wht grow copy bytes",
            )?;
            let mut s = CommandStream::new(Arc::clone(dev));
            s.begin().map_err(|e| Error::Compute(e.to_string()))?;
            s.copy_buffer_offsets(&self.k_words, 0, &new_k, 0, copy_bytes)
                .map_err(|e| Error::Compute(e.to_string()))?;
            s.copy_buffer_offsets(&self.v_words, 0, &new_v, 0, copy_bytes)
                .map_err(|e| Error::Compute(e.to_string()))?;
            s.submit_async()
                .map_err(|e| Error::Compute(e.to_string()))?;
            s.wait().map_err(|e| Error::Compute(e.to_string()))?;
        }
        self.k_words = new_k;
        self.v_words = new_v;
        self.capacity = new_cap;
        Ok(())
    }

    fn clear_zero(&mut self) -> Result<()> {
        let zeros = vec![0u8; checked_mul(self.k_words.numel(), BYTES_PER_U32, "zero bytes")?];
        self.k_words
            .device_buffer()
            .write_bytes(0, &zeros)
            .map_err(|e| Error::Compute(format!("reset wht k_words failed: {e}")))?;
        self.v_words
            .device_buffer()
            .write_bytes(0, &zeros)
            .map_err(|e| Error::Compute(format!("reset wht v_words failed: {e}")))?;
        self.dc_mean = None;
        Ok(())
    }
}

/// Compiled WHT-KV4 pack/attention kernels stored alongside a `WhtKv4` [`GpuKvBank`].
#[derive(Debug)]
pub(super) struct GpuWhtKvKernels {
    pub(super) pack_plain: Arc<dyn ComputeKernel>,
    pub(super) pack_dc: Arc<dyn ComputeKernel>,
    pub(super) attend: Arc<dyn ComputeKernel>,
}

/// Device KV storage (`F32` or `WHT-KV4`) across all logical layer visits.
#[derive(Debug)]
pub(super) enum GpuKvBank {
    F32 {
        slots: Vec<GpuKvSlotF32>,
    },
    WhtKv4 {
        policy: flm_common::policy::SparseKvPolicy,
        slots: Vec<GpuKvSlotWht>,
        kernels_64: Option<GpuWhtKvKernels>,
        kernels_128: Option<GpuWhtKvKernels>,
    },
}

impl GpuKvBank {
    pub(super) const fn logical_layer_count(&self) -> usize {
        match self {
            Self::F32 { slots } => slots.len(),
            Self::WhtKv4 { slots, .. } => slots.len(),
        }
    }

    pub(super) fn ensure_global_capacity(
        &mut self,
        dev: &Arc<dyn ComputeDevice>,
        needed_tokens: usize,
        current_tokens: usize,
    ) -> Result<()> {
        match self {
            Self::F32 { slots } => {
                for slot in slots {
                    slot.ensure_capacity(dev, needed_tokens, current_tokens)?;
                }
            }
            Self::WhtKv4 { slots, .. } => {
                for slot in slots {
                    slot.ensure_capacity(dev, needed_tokens, current_tokens)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn reset(&mut self) -> Result<()> {
        match self {
            Self::F32 { slots } => {
                for slot in slots {
                    slot.clear_zero()?;
                }
            }
            Self::WhtKv4 { slots, .. } => {
                for slot in slots {
                    slot.clear_zero()?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn bytes_allocated(&self) -> u64 {
        match self {
            Self::F32 { slots } => slots
                .iter()
                .map(|s| (s.k.size_bytes() + s.v.size_bytes()) as u64)
                .sum(),
            Self::WhtKv4 { slots, .. } => slots
                .iter()
                .map(|s| {
                    let dc = s.dc_mean.as_ref().map_or(0usize, |(_, t)| t.size_bytes());
                    (s.k_words.size_bytes() + s.v_words.size_bytes() + dc) as u64
                })
                .sum(),
        }
    }
}

/// One persistent device circular convolution ring `[(n_conv - 1) * channels]`.
#[derive(Debug)]
pub(super) struct GpuConvRing {
    pub(super) channels: usize,
    pub(super) history_len: usize,
    pub(super) write_slot: usize,
    pub(super) buffer: GpuTensor,
}

impl GpuConvRing {
    fn new(dev: &Arc<dyn ComputeDevice>, channels: usize, kernel_size: usize) -> Result<Self> {
        let history_len = kernel_size.saturating_sub(ONE_USIZE);
        let len = checked_mul(history_len, channels, "gpu conv ring len")?;
        Ok(Self {
            channels,
            history_len,
            write_slot: ZERO_USIZE,
            buffer: zero_f32(dev, len)?,
        })
    }

    fn reset(&mut self) -> Result<()> {
        self.buffer
            .write_f32(&vec![ZERO_F32; self.buffer.numel()])?;
        self.write_slot = ZERO_USIZE;
        Ok(())
    }

    pub(super) const fn advance(&mut self) {
        self.write_slot = (self.write_slot + ONE_USIZE) % self.history_len;
    }

    fn snapshot(&self) -> Result<Vec<f32>> {
        let raw = self.buffer.read_f32()?;
        let mut out = Vec::with_capacity(raw.len());
        for age in ZERO_USIZE..self.history_len {
            let slot = (self.write_slot + age) % self.history_len;
            let start = checked_mul(slot, self.channels, "conv snapshot start")?;
            let frame = raw
                .get(start..start + self.channels)
                .ok_or_else(|| shape_err("gpu conv snapshot OOB".to_owned()))?;
            out.extend_from_slice(frame);
        }
        Ok(out)
    }

    fn validate_restore(
        &self,
        chronological: &[f32],
        ring_label: &str,
        slot_idx: usize,
    ) -> Result<()> {
        let expected = checked_mul(self.history_len, self.channels, "conv restore len")?;
        if chronological.len() != expected {
            return Err(shape_err(format!(
                "gpu conv ring '{ring_label}' slot {slot_idx} restore len {} != expected {expected}",
                chronological.len()
            )));
        }
        Ok(())
    }

    fn restore(&mut self, chronological: &[f32], ring_label: &str, slot_idx: usize) -> Result<()> {
        self.validate_restore(chronological, ring_label, slot_idx)?;
        self.buffer.write_f32(chronological)?;
        self.write_slot = ZERO_USIZE;
        Ok(())
    }
}

/// Saved `write_slot` cursors for one logical [`GpuConvSlot`] used for atomic step rollback.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ConvSlotCursorSnapshot {
    key: usize,
    value: usize,
    attn_post: usize,
    ffn_post: usize,
}

/// Four causal short-convolution rings bound to one unrolled logical layer slot.
#[derive(Debug)]
pub(super) struct GpuConvSlot {
    pub(super) key: GpuConvRing,
    pub(super) value: GpuConvRing,
    pub(super) attn_post: GpuConvRing,
    pub(super) ffn_post: GpuConvRing,
}

impl GpuConvSlot {
    fn new(
        dev: &Arc<dyn ComputeDevice>,
        kv_dim: usize,
        hidden_size: usize,
        kernel_size: usize,
    ) -> Result<Self> {
        Ok(Self {
            key: GpuConvRing::new(dev, kv_dim, kernel_size)?,
            value: GpuConvRing::new(dev, kv_dim, kernel_size)?,
            attn_post: GpuConvRing::new(dev, hidden_size, kernel_size)?,
            ffn_post: GpuConvRing::new(dev, hidden_size, kernel_size)?,
        })
    }

    fn bytes_allocated(&self) -> Result<u64> {
        let total = self
            .key
            .buffer
            .size_bytes()
            .saturating_add(self.value.buffer.size_bytes())
            .saturating_add(self.attn_post.buffer.size_bytes())
            .saturating_add(self.ffn_post.buffer.size_bytes());
        to_u64(total, "conv slot bytes")
    }

    const fn cursor_snapshot(&self) -> ConvSlotCursorSnapshot {
        ConvSlotCursorSnapshot {
            key: self.key.write_slot,
            value: self.value.write_slot,
            attn_post: self.attn_post.write_slot,
            ffn_post: self.ffn_post.write_slot,
        }
    }

    const fn restore_cursors(&mut self, saved: ConvSlotCursorSnapshot) {
        self.key.write_slot = saved.key;
        self.value.write_slot = saved.value;
        self.attn_post.write_slot = saved.attn_post;
        self.ffn_post.write_slot = saved.ffn_post;
    }

    fn reset(&mut self) -> Result<()> {
        self.key.reset()?;
        self.value.reset()?;
        self.attn_post.reset()?;
        self.ffn_post.reset()
    }

    fn snapshot(&self) -> Result<InklingConvSlotSnapshot> {
        Ok(InklingConvSlotSnapshot {
            k_conv: self.key.snapshot()?,
            v_conv: self.value.snapshot()?,
            attn_post_conv: self.attn_post.snapshot()?,
            ffn_post_conv: self.ffn_post.snapshot()?,
        })
    }

    fn validate_restore(&self, snap: &InklingConvSlotSnapshot, slot_idx: usize) -> Result<()> {
        self.key
            .validate_restore(&snap.k_conv, "k_conv", slot_idx)?;
        self.value
            .validate_restore(&snap.v_conv, "v_conv", slot_idx)?;
        self.attn_post
            .validate_restore(&snap.attn_post_conv, "attn_post_conv", slot_idx)?;
        self.ffn_post
            .validate_restore(&snap.ffn_post_conv, "ffn_post_conv", slot_idx)
    }

    fn restore(&mut self, snap: &InklingConvSlotSnapshot, slot_idx: usize) -> Result<()> {
        self.key.restore(&snap.k_conv, "k_conv", slot_idx)?;
        self.value.restore(&snap.v_conv, "v_conv", slot_idx)?;
        self.attn_post
            .restore(&snap.attn_post_conv, "attn_post_conv", slot_idx)?;
        self.ffn_post
            .restore(&snap.ffn_post_conv, "ffn_post_conv", slot_idx)
    }
}

/// Pre-allocated per-state GPU activation scratch (zero per-token allocations, zero aliasing).
#[derive(Debug)]
pub(super) struct GpuStepScratch {
    pub(super) cur: GpuTensor,
    pub(super) inp_sa: GpuTensor,
    pub(super) prelude: GpuTensor,
    pub(super) blocks_norm: GpuTensor,
    pub(super) prelude_blocks_norm: GpuTensor,
    pub(super) bank_norm: GpuTensor,
    pub(super) mix_in: GpuTensor,
    pub(super) mix_out: GpuTensor,
    pub(super) messages: GpuTensor,
    pub(super) ctrl_gate_in: GpuTensor,
    pub(super) ctrl_g: GpuTensor,
    pub(super) ctrl_gain: GpuTensor,
    pub(super) ctrl_forget: GpuTensor,
    pub(super) attn_raw_q: GpuTensor,
    pub(super) attn_raw_k: GpuTensor,
    pub(super) attn_raw_v: GpuTensor,
    pub(super) attn_in_q: GpuTensor,
    pub(super) attn_in_k: GpuTensor,
    pub(super) attn_in_v: GpuTensor,
    pub(super) q_buf: GpuTensor,
    pub(super) k_raw: GpuTensor,
    pub(super) v_raw: GpuTensor,
    pub(super) k_buf: GpuTensor,
    pub(super) v_buf: GpuTensor,
    pub(super) v_norm: GpuTensor,
    pub(super) rel_buf: GpuTensor,
    pub(super) sinks: GpuTensor,
    pub(super) k_dyn: GpuTensor,
    pub(super) v_dyn: GpuTensor,
    pub(super) ctx: GpuTensor,
    pub(super) gate_logits: GpuTensor,
    pub(super) wo_out: GpuTensor,
    pub(super) after_attn: GpuTensor,
    pub(super) ffn_mixed: GpuTensor,
    pub(super) ffn_ctrl_out: GpuTensor,
    pub(super) ffn_normed: GpuTensor,
    pub(super) router_logits: GpuTensor,
    pub(super) router_weights: GpuTensor,
    pub(super) router_indices: GpuTensor,
    pub(super) slot_indices_gu: GpuTensor,
    pub(super) slot_indices_dn: GpuTensor,
    pub(super) gate_up_out: GpuTensor,
    pub(super) situ_act: GpuTensor,
    pub(super) expert_outs: GpuTensor,
    pub(super) moe_raw: GpuTensor,
    pub(super) final_normed: GpuTensor,
    pub(super) logits: GpuTensor,
    pub(super) logit_chunk_tmp: GpuTensor,
    pub(super) argmax_s1_vals: GpuTensor,
    pub(super) argmax_s1_idxs: GpuTensor,
    pub(super) argmax_token: GpuTensor,
    pub(super) dummy_f32: GpuTensor,
    pub(super) allocated_bytes: u64,
}

impl GpuStepScratch {
    pub(super) fn new(
        dev: &Arc<dyn ComputeDevice>,
        cfg: &InklingLoopConfig,
        unpadded_vocab_size: usize,
        max_gate_rank: usize,
        max_unaligned_chunk: usize,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let max_blocks = cfg
            .num_physical_layers
            .div_ceil(cfg.attn_res.layers_per_block.max(ONE_USIZE))
            .saturating_add(2);
        if max_blocks > INKLING_MAX_MIX_STATES {
            return Err(Error::Config(format!(
                "Inkling max AttnRes states ({max_blocks}) exceeds GPU limit ({INKLING_MAX_MIX_STATES})"
            )));
        }
        let max_q_heads = cfg.num_attention_heads.max(cfg.swa_num_attention_heads);
        let max_kv_heads = cfg.num_key_value_heads.max(cfg.swa_num_key_value_heads);
        let max_q_dim = checked_mul(cfg.num_attention_heads, cfg.head_dim, "g q_dim")?.max(
            checked_mul(cfg.swa_num_attention_heads, cfg.swa_head_dim, "s q_dim")?,
        );
        let max_kv_dim = checked_mul(cfg.num_key_value_heads, cfg.head_dim, "g kv_dim")?.max(
            checked_mul(cfg.swa_num_key_value_heads, cfg.swa_head_dim, "s kv_dim")?,
        );
        let max_rel_dim = checked_mul(max_q_heads, cfg.d_rel, "rel_dim")?.max(ONE_USIZE);
        let max_dyn = checked_mul(max_kv_heads, cfg.sconv_kernel_size, "dyn_len")?.max(ONE_USIZE);
        let top_k = cfg.num_experts_per_tok;
        let inter = cfg.intermediate_size;
        let gate_up_len = checked_mul(top_k, checked_mul(inter, 2, "2*inter")?, "gate_up_len")?;
        let act_len = checked_mul(top_k, inter, "act_len")?;
        let exp_out_len = checked_mul(top_k, h, "exp_out_len")?;
        let blocks_elems = checked_mul(max_blocks, h, "blocks_elems")?;
        let mut allocated_bytes: u64 = 0;

        Ok(Self {
            cur: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            inp_sa: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            prelude: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            blocks_norm: zero_f32_counted(dev, blocks_elems, &mut allocated_bytes)?,
            prelude_blocks_norm: zero_f32_counted(dev, blocks_elems, &mut allocated_bytes)?,
            bank_norm: zero_f32_counted(dev, blocks_elems, &mut allocated_bytes)?,
            mix_in: zero_f32_counted(dev, blocks_elems, &mut allocated_bytes)?,
            mix_out: zero_f32_counted(
                dev,
                checked_mul(CONV_STREAM_Q_K_V_COUNT, h, "mix_out")?,
                &mut allocated_bytes,
            )?,
            messages: zero_f32_counted(
                dev,
                checked_mul(LOOP_MSG_COUNT, h, "messages")?,
                &mut allocated_bytes,
            )?,
            ctrl_gate_in: zero_f32_counted(
                dev,
                checked_mul(2, h, "ctrl_gate_in")?,
                &mut allocated_bytes,
            )?,
            ctrl_g: zero_f32_counted(dev, max_gate_rank.max(ONE_USIZE), &mut allocated_bytes)?,
            ctrl_gain: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            ctrl_forget: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            attn_raw_q: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            attn_raw_k: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            attn_raw_v: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            attn_in_q: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            attn_in_k: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            attn_in_v: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            q_buf: zero_f32_counted(dev, max_q_dim, &mut allocated_bytes)?,
            k_raw: zero_f32_counted(dev, max_kv_dim, &mut allocated_bytes)?,
            v_raw: zero_f32_counted(dev, max_kv_dim, &mut allocated_bytes)?,
            k_buf: zero_f32_counted(dev, max_kv_dim, &mut allocated_bytes)?,
            v_buf: zero_f32_counted(dev, max_kv_dim, &mut allocated_bytes)?,
            v_norm: zero_f32_counted(dev, max_kv_dim, &mut allocated_bytes)?,
            rel_buf: zero_f32_counted(dev, max_rel_dim, &mut allocated_bytes)?,
            sinks: zero_f32_counted(dev, max_q_heads, &mut allocated_bytes)?,
            k_dyn: zero_f32_counted(dev, max_dyn, &mut allocated_bytes)?,
            v_dyn: zero_f32_counted(dev, max_dyn, &mut allocated_bytes)?,
            ctx: zero_f32_counted(dev, max_q_dim, &mut allocated_bytes)?,
            gate_logits: zero_f32_counted(dev, max_q_dim, &mut allocated_bytes)?,
            wo_out: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            after_attn: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            ffn_mixed: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            ffn_ctrl_out: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            ffn_normed: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            router_logits: zero_f32_counted(dev, cfg.n_routed_experts, &mut allocated_bytes)?,
            router_weights: zero_f32_counted(dev, top_k, &mut allocated_bytes)?,
            router_indices: zero_u32_counted(dev, top_k, &mut allocated_bytes)?,
            slot_indices_gu: zero_u32_counted(dev, top_k, &mut allocated_bytes)?,
            slot_indices_dn: zero_u32_counted(dev, top_k, &mut allocated_bytes)?,
            gate_up_out: zero_f32_counted(dev, gate_up_len, &mut allocated_bytes)?,
            situ_act: zero_f32_counted(dev, act_len, &mut allocated_bytes)?,
            expert_outs: zero_f32_counted(dev, exp_out_len, &mut allocated_bytes)?,
            moe_raw: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            final_normed: zero_f32_counted(dev, h, &mut allocated_bytes)?,
            logits: zero_f32_counted(dev, unpadded_vocab_size, &mut allocated_bytes)?,
            logit_chunk_tmp: zero_f32_counted(
                dev,
                max_unaligned_chunk.max(ONE_USIZE),
                &mut allocated_bytes,
            )?,
            argmax_s1_vals: zero_f32_counted(
                dev,
                INKLING_ARGMAX_STAGE1_CHUNKS,
                &mut allocated_bytes,
            )?,
            argmax_s1_idxs: zero_u32_counted(
                dev,
                INKLING_ARGMAX_STAGE1_CHUNKS,
                &mut allocated_bytes,
            )?,
            argmax_token: zero_u32_counted(dev, ONE_USIZE, &mut allocated_bytes)?,
            dummy_f32: zero_f32_counted(dev, ONE_USIZE, &mut allocated_bytes)?,
            allocated_bytes,
        })
    }
}

/// Mutable per-sequence GPU KV, 4-ring short-convolution, and scratch state for [`super::InklingGpuRunner`].
#[derive(Debug)]
pub struct InklingGpuState {
    pub(super) kv: GpuKvBank,
    pub(super) conv_slots: Vec<GpuConvSlot>,
    pub(super) conv_bytes_allocated: u64,
    pub(super) conv_cursor_backup: Vec<ConvSlotCursorSnapshot>,
    pub(super) scratch: GpuStepScratch,
    pub(super) expert_cache: Option<StreamedExpertCache>,
    pub(super) stream: CommandStream,
    /// Number of causal tokens processed so far (next causal token position).
    pub position: usize,
    /// When `true`, records per-stage GPU timestamps (if device supports timestamps).
    pub profiling_enabled: bool,
    /// Last per-step GPU stage timing breakdown (populated when `profiling_enabled == true`).
    pub last_profile: Option<InklingStageProfile>,
}

impl InklingGpuState {
    pub(super) fn build_conv_slots(
        dev: &Arc<dyn ComputeDevice>,
        cfg: &InklingLoopConfig,
    ) -> Result<Vec<GpuConvSlot>> {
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
            conv_slots.push(GpuConvSlot::new(
                dev,
                kv_dim,
                cfg.hidden_size,
                cfg.sconv_kernel_size,
            )?);
        }
        Ok(conv_slots)
    }

    pub(super) fn conv_slots_bytes_allocated(slots: &[GpuConvSlot]) -> Result<u64> {
        let mut total: u64 = 0;
        for slot in slots {
            total = total.saturating_add(slot.bytes_allocated()?);
        }
        Ok(total)
    }

    pub(super) fn build_f32_bank(
        dev: &Arc<dyn ComputeDevice>,
        cfg: &InklingLoopConfig,
    ) -> Result<GpuKvBank> {
        let count = cfg.logical_layer_count();
        let mut slots = Vec::with_capacity(count);
        for logical_idx in ZERO_USIZE..count {
            let is_local = cfg
                .is_logical_layer_local(logical_idx)
                .map_err(|err| Error::Config(err.to_string()))?;
            let (kv_heads, head_dim, cap) = if is_local {
                let win = resolve_swa_window(cfg, logical_idx)?;
                (cfg.swa_num_key_value_heads, cfg.swa_head_dim, win)
            } else {
                (
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    INITIAL_GLOBAL_CAPACITY,
                )
            };
            slots.push(GpuKvSlotF32::new(dev, is_local, kv_heads, head_dim, cap)?);
        }
        Ok(GpuKvBank::F32 { slots })
    }

    pub(super) fn build_wht_bank(
        dev: &Arc<dyn ComputeDevice>,
        cfg: &InklingLoopConfig,
        policy: flm_common::policy::SparseKvPolicy,
        kernels_64: Option<GpuWhtKvKernels>,
        kernels_128: Option<GpuWhtKvKernels>,
    ) -> Result<GpuKvBank> {
        let count = cfg.logical_layer_count();
        let mut slots = Vec::with_capacity(count);
        for logical_idx in ZERO_USIZE..count {
            let is_local = cfg
                .is_logical_layer_local(logical_idx)
                .map_err(|err| Error::Config(err.to_string()))?;
            let (kv_heads, head_dim, cap) = if is_local {
                let win = resolve_swa_window(cfg, logical_idx)?;
                (cfg.swa_num_key_value_heads, cfg.swa_head_dim, win)
            } else {
                (
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    INITIAL_GLOBAL_CAPACITY,
                )
            };
            slots.push(GpuKvSlotWht::new(
                dev,
                logical_idx,
                is_local,
                kv_heads,
                head_dim,
                cap,
            )?);
        }
        Ok(GpuKvBank::WhtKv4 {
            policy,
            slots,
            kernels_64,
            kernels_128,
        })
    }

    pub(super) fn snapshot_conv_cursors(&mut self) {
        if self.conv_cursor_backup.len() != self.conv_slots.len() {
            self.conv_cursor_backup
                .resize(self.conv_slots.len(), ConvSlotCursorSnapshot::default());
        }
        for (dst, slot) in self
            .conv_cursor_backup
            .iter_mut()
            .zip(self.conv_slots.iter())
        {
            *dst = slot.cursor_snapshot();
        }
    }

    pub(super) fn restore_conv_cursors(&mut self) {
        for (slot, &saved) in self
            .conv_slots
            .iter_mut()
            .zip(self.conv_cursor_backup.iter())
        {
            slot.restore_cursors(saved);
        }
    }

    /// Number of logical cache slots managed by this GPU state.
    #[must_use]
    pub const fn logical_layer_count(&self) -> usize {
        self.conv_slots.len()
    }

    /// Approximate GPU memory currently held by device KV caches.
    #[must_use]
    pub fn kv_bytes_allocated(&self) -> u64 {
        self.kv.bytes_allocated()
    }

    /// GPU bytes currently allocated for `StreamedExperts` expert slot pools (`0` in `AllResident`).
    #[must_use]
    pub const fn gpu_streamed_pool_bytes(&self) -> u64 {
        match &self.expert_cache {
            Some(cache) => cache.stats().pool_bytes,
            None => 0,
        }
    }

    /// Total GPU bytes currently allocated across KV caches, 4-ring convolution histories,
    /// activation scratch buffers, and `StreamedExperts` slot pools.
    #[must_use]
    pub fn gpu_state_allocated_bytes(&self) -> u64 {
        self.kv
            .bytes_allocated()
            .saturating_add(self.conv_bytes_allocated)
            .saturating_add(self.scratch.allocated_bytes)
            .saturating_add(self.gpu_streamed_pool_bytes())
    }

    /// Enables or disables per-stage GPU timestamp profiling on subsequent steps.
    pub const fn set_profiling_enabled(&mut self, enabled: bool) {
        self.profiling_enabled = enabled;
    }

    /// Current LRU diagnostics when operating in `StreamedExperts` mode.
    #[must_use]
    pub fn streamed_cache_stats(&self) -> Option<super::expert_cache::InklingStreamedCacheStats> {
        self.expert_cache.as_ref().map(StreamedExpertCache::stats)
    }

    /// Resets streamed expert cache counters (`hits`, `misses`, `uploaded_bytes`) while keeping
    /// resident GPU slots and `pool_bytes` intact.
    pub const fn reset_streamed_cache_stats(&mut self) {
        if let Some(ref mut cache) = self.expert_cache {
            cache.reset_stats();
        }
    }

    /// Captures chronological snapshots of all 4 short-convolution rings across every logical slot.
    ///
    /// # Errors
    /// Returns [`Error`] on GPU readback or ring bounds failure.
    pub fn snapshot_conv(&self) -> Result<InklingConvSnapshot> {
        let mut slots = Vec::with_capacity(self.conv_slots.len());
        for slot in &self.conv_slots {
            slots.push(slot.snapshot()?);
        }
        Ok(InklingConvSnapshot { slots })
    }

    /// Validates `snapshot` slot count and all 4 ring lengths for every logical slot without
    /// mutating any device buffers.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if slot count or any ring length mismatches.
    pub(super) fn validate_conv_snapshot(&self, snapshot: &InklingConvSnapshot) -> Result<()> {
        if snapshot.slots.len() != self.conv_slots.len() {
            return Err(shape_err(format!(
                "{ERR_CONV_SNAPSHOT_MISMATCH}: got {}, expected {}",
                snapshot.slots.len(),
                self.conv_slots.len()
            )));
        }
        for (slot_idx, (dst, src)) in self
            .conv_slots
            .iter()
            .zip(snapshot.slots.iter())
            .enumerate()
        {
            dst.validate_restore(src, slot_idx)?;
        }
        Ok(())
    }

    /// Restores all 4 short-convolution rings across every logical slot from `snapshot`.
    ///
    /// # Errors
    /// Returns [`Error`] if slot counts or ring lengths mismatch, or GPU upload fails.
    pub fn restore_conv(&mut self, snapshot: &InklingConvSnapshot) -> Result<()> {
        self.validate_conv_snapshot(snapshot)?;
        for (slot_idx, (dst, src)) in self
            .conv_slots
            .iter_mut()
            .zip(snapshot.slots.iter())
            .enumerate()
        {
            dst.restore(src, slot_idx)?;
        }
        Ok(())
    }

    /// Resets KV caches, convolution rings, sequence position, and last stage profile to zero.
    ///
    /// # Errors
    /// Returns [`Error`] if zeroing GPU buffers fails.
    pub fn reset(&mut self) -> Result<()> {
        self.kv.reset()?;
        for slot in &mut self.conv_slots {
            slot.reset()?;
        }
        self.position = ZERO_USIZE;
        self.last_profile = None;
        Ok(())
    }

    /// Clears cached streamed experts (keeps GPU slot pools allocated).
    pub fn reset_streamed_cache(&mut self) {
        if let Some(ref mut cache) = self.expert_cache {
            cache.reset_contents();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::inkling::{ARCH_ID_INKLING2_LOOP, AttnResConfig, LoopSchedule};

    fn test_cfg(sliding_window_size: Option<usize>) -> Result<InklingLoopConfig> {
        let schedule = LoopSchedule::new(4, 1, 3, 2, 8, ARCH_ID_INKLING2_LOOP)
            .map_err(|err| Error::Config(err.to_string()))?;
        Ok(InklingLoopConfig {
            hidden_size: 64,
            num_physical_layers: 4,
            vocab_size: 16,
            unpadded_vocab_size: Some(16),
            max_position_embeddings: 64,
            tie_word_embeddings: false,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 64,
            swa_num_attention_heads: 2,
            swa_num_key_value_heads: 1,
            swa_head_dim: 64,
            sliding_window_size,
            local_layer_ids: vec![0, 2],
            d_rel: 8,
            rel_extent: 4,
            q_bias: false,
            o_bias: false,
            log_scaling_n_floor: 2,
            log_scaling_alpha: 0.1,
            rms_norm_eps: 1.0e-6,
            use_value_norm_no_gamma: true,
            qk_l2_clip_threshold: None,
            rel_l2_clip_threshold: None,
            final_logit_softcapping: None,
            sconv_kernel_size: 4,
            attn_res: AttnResConfig {
                enabled: true,
                layers_per_block: 2,
                normalize_values: true,
            },
            n_routed_experts: 4,
            num_experts_per_tok: 2,
            n_shared_experts: 0,
            intermediate_size: 16,
            mlp_gate_softcap: None,
            mlp_up_softcap: None,
            route_scale: 1.0,
            use_gate_bias: false,
            schedule,
        })
    }

    #[test]
    fn local_swa_without_sliding_window_fails_loudly() -> Result<()> {
        let dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let policy = flm_common::policy::SparseKvPolicy::default();
        let cfg_none = test_cfg(None)?;
        assert!(matches!(
            InklingGpuState::build_f32_bank(&dev, &cfg_none),
            Err(Error::Config(_))
        ));
        assert!(matches!(
            InklingGpuState::build_wht_bank(&dev, &cfg_none, policy, None, None),
            Err(Error::Config(_))
        ));
        let cfg_zero = test_cfg(Some(0))?;
        assert!(matches!(
            InklingGpuState::build_f32_bank(&dev, &cfg_zero),
            Err(Error::Config(_))
        ));
        let cfg_ok = test_cfg(Some(4))?;
        let bank = InklingGpuState::build_f32_bank(&dev, &cfg_ok)?;
        assert_eq!(bank.logical_layer_count(), cfg_ok.logical_layer_count());
        let wht_bank = InklingGpuState::build_wht_bank(&dev, &cfg_ok, policy, None, None)?;
        assert_eq!(wht_bank.logical_layer_count(), cfg_ok.logical_layer_count());
        Ok(())
    }
}
