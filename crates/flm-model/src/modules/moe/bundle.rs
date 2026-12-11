//! Single routed expert bundle (`ExpertBundle`) and positional-read slot upload helpers (`L170.B.1`).

use flm_common::spec::SwigluVariant;
use flm_ops::kernels::{
    elementwise::swiglu_cpu,
    norm_lowrank_gated::{clamped_swiglu_cpu, oai_swiglu_cpu},
};

use crate::modules::linear::{QuantLinear, RepackedTiles};

const AFFINE4_BIT_WIDTH: u8 = 4;
const AFFINE8_BIT_WIDTH: u8 = 8;

fn add_bias_row(dst: &mut [f32], bias: Option<&[f32]>) {
    if let Some(b) = bias {
        for (v, &bv) in dst.iter_mut().zip(b.iter()) {
            *v += bv;
        }
    }
}

fn add_bias_rows(dst: &mut [f32], stride: usize, bias: Option<&[f32]>) {
    if let Some(b) = bias
        && stride > 0
    {
        for row in dst.chunks_exact_mut(stride) {
            for (v, &bv) in row.iter_mut().zip(b.iter()) {
                *v += bv;
            }
        }
    }
}

fn eval_swiglu_variant_slice(
    variant: SwigluVariant,
    g: &[f32],
    u: &[f32],
    out: &mut [f32],
    ctx: &str,
) -> bool {
    match variant {
        SwigluVariant::Standard => {
            swiglu_cpu(g, u, out);
            true
        }
        SwigluVariant::Clamped { limit } => {
            if let Err(err) = clamped_swiglu_cpu(g, u, limit, out) {
                tracing::warn!("{ctx} clamped_swiglu_cpu failed: {err}");
                return false;
            }
            true
        }
        SwigluVariant::OaiSwiglu { alpha, limit } => {
            if let Err(err) = oai_swiglu_cpu(g, u, alpha, limit, out) {
                tracing::warn!("{ctx} oai_swiglu_cpu failed: {err}");
                return false;
            }
            true
        }
    }
}

fn mxfp4_proj_bytes(proj: &QuantLinear) -> Option<usize> {
    let RepackedTiles::Mxfp4(mat) = proj.repacked_tile_4x8()? else {
        return None;
    };
    Some(mat.slot_proj_bytes())
}

fn copy_mxfp4_proj_into(
    proj: &QuantLinear,
    dst: &mut [u8],
    offset: &mut usize,
) -> flm_common::Result<()> {
    let Some(RepackedTiles::Mxfp4(mat)) = proj.repacked_tile_4x8() else {
        return Err(flm_common::Error::Tensor(
            "expected RepackedTiles::Mxfp4 in copy_mxfp4_proj_into".to_owned(),
        ));
    };
    mat.copy_into_slot_bytes(dst, offset)
}

/// Bundle of quantized projections for one expert in canonical `(up_proj, gate_proj, down_proj)` order (Trap T4).
#[derive(Debug, Clone)]
pub struct ExpertBundle {
    /// Expert index.
    pub expert_id: usize,
    /// Up projection.
    pub up_proj: QuantLinear,
    /// Gate projection.
    pub gate_proj: QuantLinear,
    /// Down projection.
    pub down_proj: QuantLinear,
    /// Optional additive bias for `up_proj` (`[moe_intermediate_size]`, `gpt-oss` `ffn_up_exps.bias`).
    pub up_bias: Option<Vec<f32>>,
    /// Optional additive bias for `gate_proj` (`[moe_intermediate_size]`, `gpt-oss` `ffn_gate_exps.bias`).
    pub gate_bias: Option<Vec<f32>>,
    /// Optional additive bias for `down_proj` (`[hidden_size]`, `gpt-oss` `ffn_down_exps.bias`).
    pub down_bias: Option<Vec<f32>>,
}

impl ExpertBundle {
    /// Create a new expert bundle in strict `(up, gate, down)` order.
    #[must_use]
    pub const fn new(
        expert_id: usize,
        up_proj: QuantLinear,
        gate_proj: QuantLinear,
        down_proj: QuantLinear,
    ) -> Self {
        Self {
            expert_id,
            up_proj,
            gate_proj,
            down_proj,
            up_bias: None,
            gate_bias: None,
            down_bias: None,
        }
    }

    /// Attach optional additive per-expert projection biases in `(up, gate, down)` order.
    #[must_use]
    pub fn with_biases(
        mut self,
        up_bias: Option<Vec<f32>>,
        gate_bias: Option<Vec<f32>>,
        down_bias: Option<Vec<f32>>,
    ) -> Self {
        self.up_bias = up_bias;
        self.gate_bias = gate_bias;
        self.down_bias = down_bias;
        self
    }

    /// Returns `true` when all three projections hold native compact `MXFP4` tiles.
    #[must_use]
    pub fn is_mxfp4(&self) -> bool {
        matches!(
            self.up_proj.repacked_tile_4x8(),
            Some(RepackedTiles::Mxfp4(_))
        ) && matches!(
            self.gate_proj.repacked_tile_4x8(),
            Some(RepackedTiles::Mxfp4(_))
        ) && matches!(
            self.down_proj.repacked_tile_4x8(),
            Some(RepackedTiles::Mxfp4(_))
        )
    }

    /// Returns an [`flm_stream::ExpertBundleRef`] referencing this expert's 9 parameter buffers.
    #[must_use]
    pub fn as_bundle_ref(&self) -> flm_stream::ExpertBundleRef<'_> {
        let bit_width = match self.up_proj.repacked_tile_4x8() {
            Some(RepackedTiles::AffineBits(mat)) => mat.bits.bits_u8(),
            Some(RepackedTiles::Affine8(_)) => AFFINE8_BIT_WIDTH,
            _ => AFFINE4_BIT_WIDTH,
        };
        flm_stream::ExpertBundleRef {
            bit_width,
            gate_w: self.gate_proj.w_q.as_bytes(),
            gate_s: self.gate_proj.scales.as_bytes(),
            gate_b: self.gate_proj.biases.as_bytes(),
            up_w: self.up_proj.w_q.as_bytes(),
            up_s: self.up_proj.scales.as_bytes(),
            up_b: self.up_proj.biases.as_bytes(),
            down_w: self.down_proj.w_q.as_bytes(),
            down_s: self.down_proj.scales.as_bytes(),
            down_b: self.down_proj.biases.as_bytes(),
        }
    }

    /// Returns `true` when all 9 expert parameter buffers can be sliced in-place without
    /// triggering a positional read (`L170.B.1`).
    #[must_use]
    pub fn is_mapped(&self) -> bool {
        if self.is_mxfp4() {
            return false;
        }
        self.up_proj.w_q.is_mapped()
            && self.up_proj.scales.is_mapped()
            && self.up_proj.biases.is_mapped()
            && self.gate_proj.w_q.is_mapped()
            && self.gate_proj.scales.is_mapped()
            && self.gate_proj.biases.is_mapped()
            && self.down_proj.w_q.is_mapped()
            && self.down_proj.scales.is_mapped()
            && self.down_proj.biases.is_mapped()
    }

    /// Total byte length across all expert parameter buffers (`up`, `gate`, `down`),
    /// computed without materializing any `OnceLock` fallback (`L170.B.1`).
    #[must_use]
    pub fn bundle_bytes(&self) -> usize {
        if let (Some(u), Some(g), Some(d)) = (
            mxfp4_proj_bytes(&self.up_proj),
            mxfp4_proj_bytes(&self.gate_proj),
            mxfp4_proj_bytes(&self.down_proj),
        ) {
            return u.saturating_add(g).saturating_add(d);
        }
        self.up_proj.w_q.byte_len()
            + self.up_proj.scales.byte_len()
            + self.up_proj.biases.byte_len()
            + self.gate_proj.w_q.byte_len()
            + self.gate_proj.scales.byte_len()
            + self.gate_proj.biases.byte_len()
            + self.down_proj.w_q.byte_len()
            + self.down_proj.scales.byte_len()
            + self.down_proj.biases.byte_len()
    }

    /// Copy all parameter buffers into `dst` in canonical up-first `(up_proj, gate_proj, down_proj)`
    /// order (Trap T4) without populating any `QuantBuffer` `OnceLock` heap fallback when backed by
    /// [`flm_safetensors::FilePreadSource`] (`L170.B.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Tensor`] if `dst` is smaller than [`Self::bundle_bytes`] or if
    /// reading from the underlying source fails.
    pub fn copy_bundle_bytes_into(&self, dst: &mut [u8]) -> flm_common::Result<usize> {
        let total = self.bundle_bytes();
        if dst.len() < total {
            return Err(flm_common::Error::Tensor(format!(
                "ExpertBundle::copy_bundle_bytes_into: dst len {} < bundle_bytes {}",
                dst.len(),
                total
            )));
        }
        let mut offset = 0usize;
        if self.is_mxfp4() {
            copy_mxfp4_proj_into(&self.up_proj, dst, &mut offset)?;
            copy_mxfp4_proj_into(&self.gate_proj, dst, &mut offset)?;
            copy_mxfp4_proj_into(&self.down_proj, dst, &mut offset)?;
            return Ok(offset);
        }
        macro_rules! copy_part {
            ($buf:expr) => {{
                let len = $buf.byte_len();
                let next = offset + len;
                let sub = dst.get_mut(offset..next).ok_or_else(|| {
                    flm_common::Error::Tensor(format!(
                        "ExpertBundle::copy_bundle_bytes_into slice {offset}..{next} out of bounds"
                    ))
                })?;
                $buf.copy_bytes_into(sub)?;
                offset = next;
            }};
        }
        copy_part!(self.up_proj.w_q);
        copy_part!(self.up_proj.scales);
        copy_part!(self.up_proj.biases);
        copy_part!(self.gate_proj.w_q);
        copy_part!(self.gate_proj.scales);
        copy_part!(self.gate_proj.biases);
        copy_part!(self.down_proj.w_q);
        copy_part!(self.down_proj.scales);
        copy_part!(self.down_proj.biases);
        Ok(offset)
    }

    /// Write this expert bundle into `slot` of `pool` without materializing any `QuantBuffer`
    /// `OnceLock` fallback when backed by [`flm_safetensors::FilePreadSource`] (`L170.B.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if reading the expert weights or writing the slot fails.
    pub fn write_into_slot(
        &self,
        pool: &dyn flm_stream::SlotPool,
        slot: flm_common::SlotId,
    ) -> flm_common::Result<usize> {
        if self.is_mapped() {
            let bundle = self.as_bundle_ref();
            return pool.write_slot_bundle(slot, &bundle).map_err(|err| {
                flm_common::Error::Compute(format!("Failed to write expert bundle to slot: {err}"))
            });
        }
        let total = self.bundle_bytes();
        if pool.is_mapped() {
            let mut inner_err: Option<flm_common::Error> = None;
            let mut writer = |dst: &mut [u8]| -> flm_stream::Result<()> {
                match self.copy_bundle_bytes_into(dst) {
                    Ok(written) if written == total => Ok(()),
                    Ok(written) => {
                        inner_err = Some(flm_common::Error::Tensor(format!(
                            "direct slot bundle copy wrote {written} bytes, expected {total}"
                        )));
                        Err(flm_stream::StreamError::Io(std::io::Error::other(
                            "direct slot bundle copy length mismatch",
                        )))
                    }
                    Err(err) => {
                        inner_err = Some(err);
                        Err(flm_stream::StreamError::Io(std::io::Error::other(
                            "direct slot bundle copy failed",
                        )))
                    }
                }
            };
            return match pool.write_slot_with(slot, total, &mut writer) {
                Ok(written) => Ok(written),
                Err(err) => match inner_err {
                    Some(orig) => Err(orig),
                    None => Err(flm_common::Error::Compute(format!(
                        "Failed to write expert bundle directly into mapped slot: {err}"
                    ))),
                },
            };
        }
        thread_local! {
            #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
            static PREAD_SLOT_SCRATCH: std::cell::RefCell<Vec<u8>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        PREAD_SLOT_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            if scratch.len() < total {
                scratch.resize(total, 0);
            }
            let buf = scratch.get_mut(..total).ok_or_else(|| {
                flm_common::Error::Tensor(
                    "pread slot scratch buffer slice out of bounds".to_owned(),
                )
            })?;
            let written = self.copy_bundle_bytes_into(buf)?;
            let data = buf.get(..written).ok_or_else(|| {
                flm_common::Error::Tensor("pread slot written range out of bounds".to_owned())
            })?;
            pool.write_slot(slot, data).map_err(|err| {
                flm_common::Error::Compute(format!(
                    "Failed to write pread expert bundle to slot: {err}"
                ))
            })?;
            Ok(written)
        })
    }

    /// Execute the expert on input $x$: `y = down_proj(silu(gate_proj(x)) * up_proj(x))`.
    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        let inter = self.gate_proj.out_features;
        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];
        let mut intermediate = vec![0.0f32; inter];
        self.forward_with_scratch(x, &mut gate, &mut up, &mut intermediate, out);
    }

    /// Execute the expert on input $x$ using caller-supplied scratch slices.
    pub fn forward_with_scratch(
        &self,
        x: &[f32],
        gate: &mut [f32],
        up: &mut [f32],
        intermediate: &mut [f32],
        out: &mut [f32],
    ) {
        self.forward_with_scratch_limit(x, 0.0, gate, up, intermediate, out);
    }

    /// Execute the expert on input $x$ using caller-supplied scratch slices and optional `SwiGLU`
    /// clamping limit (`limit > 0.0` clamps `gate = min(gate, limit)` and `up = clamp(up, -limit, limit)`).
    pub fn forward_with_scratch_limit(
        &self,
        x: &[f32],
        swiglu_limit: f32,
        gate: &mut [f32],
        up: &mut [f32],
        intermediate: &mut [f32],
        out: &mut [f32],
    ) {
        let variant = if swiglu_limit > 0.0 {
            SwigluVariant::Clamped {
                limit: swiglu_limit,
            }
        } else {
            SwigluVariant::Standard
        };
        self.forward_with_scratch_variant(x, variant, gate, up, intermediate, out);
    }

    /// Execute the expert on input $x$ with a strongly-typed [`SwigluVariant`] and optional
    /// per-expert biases (`gate_bias`, `up_bias`, `down_bias`).
    pub fn forward_with_scratch_variant(
        &self,
        x: &[f32],
        variant: SwigluVariant,
        gate: &mut [f32],
        up: &mut [f32],
        intermediate: &mut [f32],
        out: &mut [f32],
    ) {
        let inter = self.gate_proj.out_features;
        if let (Some(g), Some(u), Some(inter_slice)) = (
            gate.get_mut(..inter),
            up.get_mut(..inter),
            intermediate.get_mut(..inter),
        ) {
            self.gate_proj.forward(x, g);
            add_bias_row(g, self.gate_bias.as_deref());
            self.up_proj.forward(x, u);
            add_bias_row(u, self.up_bias.as_deref());
            if !eval_swiglu_variant_slice(
                variant,
                g,
                u,
                inter_slice,
                "ExpertBundle::forward_with_scratch_variant",
            ) {
                return;
            }
            self.down_proj.forward(inter_slice, out);
            add_bias_row(out, self.down_bias.as_deref());
        }
    }

    /// Execute the expert on a batch of `num_tokens` tokens on a single worker thread.
    pub fn forward_batch_single_thread(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        out_batch: &mut [f32],
    ) {
        let inter = self.gate_proj.out_features;
        let total_inter = num_tokens * inter;
        let mut gate = vec![0.0f32; total_inter];
        let mut up = vec![0.0f32; total_inter];
        let mut intermediate = vec![0.0f32; total_inter];
        self.forward_batch_single_thread_with_scratch(
            x_batch,
            num_tokens,
            &mut gate,
            &mut up,
            &mut intermediate,
            out_batch,
        );
    }

    /// Execute the expert on a batch of `num_tokens` tokens using pre-allocated intermediate buffers.
    pub fn forward_batch_single_thread_with_scratch(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        gate: &mut [f32],
        up: &mut [f32],
        intermediate: &mut [f32],
        out_batch: &mut [f32],
    ) {
        self.forward_batch_single_thread_with_scratch_limit(
            x_batch,
            num_tokens,
            0.0,
            (gate, up, intermediate),
            out_batch,
        );
    }

    /// Execute the expert on a batch of `num_tokens` tokens with optional `SwiGLU` clamping limit.
    pub fn forward_batch_single_thread_with_scratch_limit(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        swiglu_limit: f32,
        scratch: (&mut [f32], &mut [f32], &mut [f32]),
        out_batch: &mut [f32],
    ) {
        let variant = if swiglu_limit > 0.0 {
            SwigluVariant::Clamped {
                limit: swiglu_limit,
            }
        } else {
            SwigluVariant::Standard
        };
        self.forward_batch_single_thread_with_scratch_variant(
            x_batch, num_tokens, variant, scratch, out_batch,
        );
    }

    /// Execute the expert on a batch of `num_tokens` tokens with a strongly-typed [`SwigluVariant`]
    /// and optional per-expert biases (`gate_bias`, `up_bias`, `down_bias`).
    pub fn forward_batch_single_thread_with_scratch_variant(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        variant: SwigluVariant,
        scratch: (&mut [f32], &mut [f32], &mut [f32]),
        out_batch: &mut [f32],
    ) {
        let (gate, up, intermediate) = scratch;
        let inter = self.gate_proj.out_features;
        let total_inter = num_tokens * inter;
        if total_inter == 0 {
            return;
        }
        if let (Some(g), Some(u), Some(inter_slice)) = (
            gate.get_mut(..total_inter),
            up.get_mut(..total_inter),
            intermediate.get_mut(..total_inter),
        ) {
            self.gate_proj
                .forward_batch_single_thread(x_batch, num_tokens, g);
            add_bias_rows(g, inter, self.gate_bias.as_deref());
            self.up_proj
                .forward_batch_single_thread(x_batch, num_tokens, u);
            add_bias_rows(u, inter, self.up_bias.as_deref());
            if !eval_swiglu_variant_slice(
                variant,
                g,
                u,
                inter_slice,
                "ExpertBundle::forward_batch_single_thread_with_scratch_variant",
            ) {
                return;
            }
            self.down_proj
                .forward_batch_single_thread(inter_slice, num_tokens, out_batch);
            add_bias_rows(
                out_batch,
                self.down_proj.out_features,
                self.down_bias.as_deref(),
            );
        }
    }
}
