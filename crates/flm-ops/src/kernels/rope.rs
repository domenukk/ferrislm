//! Rotary Position Embedding (`RoPE`) kernels with Interleaved and `NeoX` layouts.

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

pub use super::rope_scaling::{
    Llama3Params, ROPE_THETA_10K, YarnParams, compute_inv_freq_linear, compute_inv_freq_llama3,
    compute_inv_freq_standard, compute_inv_freq_yarn, compute_rope_inv_freq,
    rope_attention_scaling,
};
use crate::tensor::GpuTensor;

mod mrope;
pub use mrope::{
    compute_yarn_freq_and_mscale_cpu, imrope_yarn_cpu, imrope_yarn_gpu, mrope_cpu_with_freqs,
    mrope_interleaved_cpu, mrope_interleaved_gpu, mrope_interleaved_gpu_slice, mrope_neox_cpu,
    mrope_neox_gpu, mrope_neox_gpu_slice, rope_yarn_ramp_cpu, select_mrope_pos_cpu,
};

/// Kernel identifier for interleaved `RoPE`.
pub const ID_ROPE_INTERLEAVED: KernelId = KernelId::new("rope_interleaved");
/// Kernel identifier for `NeoX` (half-split) `RoPE`.
pub const ID_ROPE_NEOX: KernelId = KernelId::new("rope_neox");
/// Kernel identifier for M-RoPE interleaved.
pub const ID_MROPE_INTERLEAVED: KernelId = KernelId::new("mrope_interleaved");
/// Kernel identifier for M-RoPE `NeoX`.
pub const ID_MROPE_NEOX: KernelId = KernelId::new("mrope_neox");
/// Entry point of the interleaved kernels of `rope.tmpl.wgsl`.
pub const ROPE_INTERLEAVED_ENTRY: &str = "rope_interleaved_kernel";
/// Entry point of the `NeoX` kernels of `rope.tmpl.wgsl`.
pub const ROPE_NEOX_ENTRY: &str = "rope_neox_kernel";

/// ROPE mode selector: standard linear 1D RoPE.
pub const ROPE_MODE_LINEAR: u32 = 0;
/// ROPE mode selector: multimodal 3D M-RoPE.
pub const ROPE_MODE_MROPE: u32 = 1;

/// Default M-RoPE section partition for temporal, height, width frequency pairs.
pub const MROPE_DEFAULT_SECTION: [u32; 3] = [16, 24, 24];

/// Base frequency theta for rotary embeddings ($6 \times 10^6$).
pub const ROPE_THETA: f64 = 6_000_000.0;
/// Single-precision base frequency theta ([`ROPE_THETA`]) for WGSL shader templates.
pub const ROPE_THETA_F32: f32 = 6_000_000.0;
/// Standard linear rotary embedding dimension ($64$).
pub const ROTARY_DIM: usize = 64;
/// Standard linear rotary embedding dimension for shader templates.
pub const ROTARY_DIM_U32: u32 = 64;
/// Multimodal M-RoPE rotary embedding dimension ($128$).
pub const MROPE_ROTARY_DIM: usize = 128;
/// Multimodal M-RoPE rotary embedding dimension for shader templates.
pub const MROPE_ROTARY_DIM_U32: u32 = 128;

/// `@workgroup_size` of standard `rope.wgsl` (`ROPE_WORKGROUP_SIZE = 64`, supporting up to `rotary_dim = 128`).
pub const ROPE_WORKGROUP_SIZE: u32 = 64;
/// `@workgroup_size` of `M-RoPE` `rope.wgsl` (`MROPE_WORKGROUP_SIZE = 64`).
pub const MROPE_WORKGROUP_SIZE: u32 = 64;

/// `cos` / `sin` magnitude factor of every `RoPE` variant without attention scaling.
pub const UNIT_ROPE_ATTENTION_SCALING: f32 = 1.0;
/// Rotary pairs whose `sin` / `cos` tables fit the stack buffers of [`rope_cpu_table`].
const MAX_STACK_ROPE_PAIRS: usize = 256;
/// `ROPE_THETA` template constant of the table-driven kernel, which never reads it.
const TABLE_KERNEL_UNUSED_THETA: f32 = 0.0;

/// Coordinate pairing layout for rotary position embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RopeLayout {
    /// Interleaved pairing: `[-x1, x0, -x3, x2, ...]` (Bailing).
    Interleaved,
    /// `NeoX` half-split pairing: `[-x_{D/2..}, x_{..D/2}]` (Llama, Mistral, Qwen, Gemma).
    NeoX,
}

/// Push constant parameters for `RoPE` kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct RopeParams {
    /// Number of tokens in sequence.
    pub total_tokens: u32,
    /// Number of heads.
    pub num_heads: u32,
    /// Dimension per head.
    pub head_dim: u32,
    /// Position offset (e.g. cache length).
    pub pos_offset: u32,
    /// Base frequency theta (0.0 uses default `ROPE_THETA`).
    pub theta: f32,
    /// M-RoPE temporal section size (`s0`).
    pub mrope_section_0: u32,
    /// M-RoPE height section size (`s1`).
    pub mrope_section_1: u32,
    /// M-RoPE width section size (`s2`).
    pub mrope_section_2: u32,
    /// M-RoPE 4th extra section size (`s3`).
    pub mrope_section_3: u32,
    /// Interleaved 4D M-RoPE selector (`1` for `IMROPE` `sector % 3` interleaving, `0` for contiguous).
    pub is_imrope: u32,
    /// `YaRN` / linear frequency scale (`freq_scale`, `0.0` or `1.0` for unscaled).
    pub freq_scale: f32,
    /// `YaRN` base attention scaling factor (`attn_factor`, `0.0` or `1.0` for default).
    pub attn_factor: f32,
    /// `YaRN` extrapolation ramp factor (`ext_factor`, `0.0` disables ramp blending).
    pub ext_factor: f32,
    /// `YaRN` low correction dimension (`corr_dims[0]`).
    pub corr_dim_0: f32,
    /// `YaRN` high correction dimension (`corr_dims[1]`).
    pub corr_dim_1: f32,
    /// Coordinate stride per token in `mrope_positions` (`3` for 3D `[t, h, w]`, `4` for 4D `[t, h, w, e]`).
    pub pos_stride: u32,
}

impl RopeParams {
    /// Construct parameters for linear 1D `RoPE`.
    #[must_use]
    pub const fn linear(
        total_tokens: u32,
        num_heads: u32,
        head_dim: u32,
        pos_offset: u32,
        theta: f32,
    ) -> Self {
        Self {
            total_tokens,
            num_heads,
            head_dim,
            pos_offset,
            theta,
            mrope_section_0: 0,
            mrope_section_1: 0,
            mrope_section_2: 0,
            mrope_section_3: 0,
            is_imrope: 0,
            freq_scale: 0.0,
            attn_factor: 0.0,
            ext_factor: 0.0,
            corr_dim_0: 0.0,
            corr_dim_1: 0.0,
            pos_stride: 3,
        }
    }

    /// Construct parameters for the table-driven linear kernel ([`compile_rope_table_kernel`]):
    /// `rotary_dim = 2 * inv_freq.len()` rotated dimensions and a `cos` / `sin` magnitude factor.
    ///
    /// `theta` is the base the table was derived from. The GPU table kernel ignores it; the CPU
    /// reference device cannot read the `inv_freq` binding and recomputes the unscaled standard
    /// table from `theta` and `rotary_dim` instead.
    #[must_use]
    pub const fn table(
        (total_tokens, num_heads, head_dim): (u32, u32, u32),
        pos_offset: u32,
        rotary_dim: u32,
        (theta, attention_scaling): (f32, f32),
    ) -> Self {
        Self {
            mrope_section_0: rotary_dim,
            attn_factor: attention_scaling,
            ..Self::linear(total_tokens, num_heads, head_dim, pos_offset, theta)
        }
    }

    /// Construct parameters for 3D `M-RoPE`.
    #[must_use]
    pub const fn mrope(
        total_tokens: u32,
        num_heads: u32,
        head_dim: u32,
        pos_offset: u32,
        theta: f32,
        mrope_section: [u32; 3],
    ) -> Self {
        Self {
            total_tokens,
            num_heads,
            head_dim,
            pos_offset,
            theta,
            mrope_section_0: mrope_section[0],
            mrope_section_1: mrope_section[1],
            mrope_section_2: mrope_section[2],
            mrope_section_3: 0,
            is_imrope: 0,
            freq_scale: 0.0,
            attn_factor: 0.0,
            ext_factor: 0.0,
            corr_dim_0: 0.0,
            corr_dim_1: 0.0,
            pos_stride: 3,
        }
    }

    /// Construct parameters for 4D `IMROPE` (`sector % 3` interleaving) with `YaRN` `mscale` + `corr_dims` ramp (`L110.M.1`).
    #[must_use]
    pub const fn imrope_yarn(
        (total_tokens, num_heads, head_dim): (u32, u32, u32),
        theta: f32,
        sections: [u32; 4],
        is_imrope: bool,
        (freq_scale, attn_factor, ext_factor): (f32, f32, f32),
        corr_dims: [f32; 2],
    ) -> Self {
        Self {
            total_tokens,
            num_heads,
            head_dim,
            pos_offset: 0,
            theta,
            mrope_section_0: sections[0],
            mrope_section_1: sections[1],
            mrope_section_2: sections[2],
            mrope_section_3: sections[3],
            is_imrope: if is_imrope { 1 } else { 0 },
            freq_scale,
            attn_factor,
            ext_factor,
            corr_dim_0: corr_dims[0],
            corr_dim_1: corr_dims[1],
            pos_stride: 4,
        }
    }

    /// Returns the active M-RoPE section triple.
    #[must_use]
    pub const fn mrope_section(&self) -> [u32; 3] {
        if self.mrope_section_0 == 0 && self.mrope_section_1 == 0 && self.mrope_section_2 == 0 {
            MROPE_DEFAULT_SECTION
        } else {
            [
                self.mrope_section_0,
                self.mrope_section_1,
                self.mrope_section_2,
            ]
        }
    }

    /// Returns the active 4D M-RoPE sections `[s0, s1, s2, s3]`.
    #[must_use]
    pub const fn mrope_sections_4d(&self) -> [u32; 4] {
        if self.mrope_section_0 == 0
            && self.mrope_section_1 == 0
            && self.mrope_section_2 == 0
            && self.mrope_section_3 == 0
        {
            [
                MROPE_DEFAULT_SECTION[0],
                MROPE_DEFAULT_SECTION[1],
                MROPE_DEFAULT_SECTION[2],
                0,
            ]
        } else {
            [
                self.mrope_section_0,
                self.mrope_section_1,
                self.mrope_section_2,
                self.mrope_section_3,
            ]
        }
    }
}

/// Exact CPU reference for interleaved `RoPE` rotation on a tensor slice.
///
/// # Panics
///
/// Panics if `x.len != total_tokens * num_heads * head_dim` or `head_dim < ROTARY_DIM`.
pub fn rope_interleaved_cpu(
    x: &mut [f32],
    total_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    pos_offset: usize,
) {
    rope_cpu_with_freqs(
        x,
        total_tokens,
        num_heads,
        head_dim,
        pos_offset,
        RopeLayout::Interleaved,
        None,
    );
}

/// Exact CPU reference for `NeoX` / half-split `RoPE` rotation on a tensor slice.
///
/// # Panics
///
/// Panics if `x.len != total_tokens * num_heads * head_dim` or `head_dim < ROTARY_DIM`.
pub fn rope_neox_cpu(
    x: &mut [f32],
    total_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    pos_offset: usize,
) {
    rope_cpu_with_freqs(
        x,
        total_tokens,
        num_heads,
        head_dim,
        pos_offset,
        RopeLayout::NeoX,
        None,
    );
}

/// Exact CPU reference for parameterized `RoPE` rotation supporting both layouts and custom frequency tables.
///
/// `custom_inv_freq = None` selects the Bailing default table (`ROTARY_DIM` dims, `ROPE_THETA`).
/// See [`rope_cpu_table`] for the layout.
///
/// # Panics
///
/// Panics if `x.len != total_tokens * num_heads * head_dim` or the table rotates more than
/// `head_dim` dimensions.
pub fn rope_cpu_with_freqs(
    x: &mut [f32],
    total_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    layout: RopeLayout,
    custom_inv_freq: Option<&[f32]>,
) {
    let default_freqs;
    let inv_freq = if let Some(freqs) = custom_inv_freq {
        freqs
    } else {
        default_freqs = compute_inv_freq_standard(ROTARY_DIM, ROPE_THETA);
        &default_freqs
    };
    rope_cpu_table(
        x,
        (total_tokens, num_heads, head_dim),
        pos_offset,
        layout,
        RopeTable {
            inv_freq,
            attention_scaling: UNIT_ROPE_ATTENTION_SCALING,
        },
    );
}

/// Inverse-frequency table and `cos` / `sin` magnitude factor of one `RoPE` application.
#[derive(Debug, Clone, Copy)]
pub struct RopeTable<'a> {
    /// One inverse frequency per rotary pair; the table rotates `2 * inv_freq.len()` dimensions.
    pub inv_freq: &'a [f32],
    /// Factor multiplied into `cos` and `sin` (HF `attention_scaling`, `1.0` unless `YaRN`).
    pub attention_scaling: f32,
}

impl RopeTable<'_> {
    /// Number of head dimensions the table rotates.
    #[must_use]
    pub const fn rotary_dim(&self) -> usize {
        self.inv_freq.len().saturating_mul(2)
    }
}

/// Exact CPU reference for table-driven `RoPE` rotation, the layout every `RoPE` kernel shares.
///
/// With `half = table.inv_freq.len()` and `rotary_dim = 2 * half`:
/// - [`RopeLayout::NeoX`] rotates pairs `(i, i + half)` of dims `[0, rotary_dim)` (HF `rotate_half`
///   on `x[..., :rotary_dim]`), leaving `[rotary_dim, head_dim)` untouched;
/// - [`RopeLayout::Interleaved`] rotates pairs `(2i, 2i + 1)` of the trailing span
///   `[head_dim - rotary_dim, head_dim)` (Bailing / `DeepSeek` `q_pe` sub-head).
///
/// Pair `i` of token `t` is rotated by `(pos_offset + t) * inv_freq[i]`, and `cos` / `sin` are
/// multiplied by `table.attention_scaling`.
///
/// # Panics
///
/// Panics if `x.len != total_tokens * num_heads * head_dim` or `table.rotary_dim() > head_dim`.
pub fn rope_cpu_table(
    x: &mut [f32],
    (total_tokens, num_heads, head_dim): (usize, usize, usize),
    pos_offset: usize,
    layout: RopeLayout,
    table: RopeTable<'_>,
) {
    assert_eq!(x.len(), total_tokens * num_heads * head_dim);
    let half_d = table.inv_freq.len();
    let rotary_dim = table.rotary_dim();
    assert!(
        rotary_dim <= head_dim,
        "RoPE table rotates {rotary_dim} dims but head_dim is {head_dim}"
    );

    let mut sin_stack = [0.0f32; MAX_STACK_ROPE_PAIRS];
    let mut cos_stack = [1.0f32; MAX_STACK_ROPE_PAIRS];
    let mut sin_heap: Vec<f32>;
    let mut cos_heap: Vec<f32>;
    let (sin_tab, cos_tab): (&mut [f32], &mut [f32]) =
        if let (Some(s), Some(c)) = (sin_stack.get_mut(..half_d), cos_stack.get_mut(..half_d)) {
            (s, c)
        } else {
            sin_heap = vec![0.0f32; half_d];
            cos_heap = vec![1.0f32; half_d];
            (&mut sin_heap, &mut cos_heap)
        };
    let scaling = f64::from(table.attention_scaling);

    for (t, tok_slice) in x.chunks_exact_mut(num_heads * head_dim).enumerate() {
        let pos_f64 = u32::try_from(pos_offset + t).map_or(0.0, f64::from);
        for ((s_out, c_out), &freq) in sin_tab
            .iter_mut()
            .zip(cos_tab.iter_mut())
            .zip(table.inv_freq)
        {
            let (s, c) = (pos_f64 * f64::from(freq)).sin_cos();
            // NOLINT: f64 sin/cos in [-1, 1] rounds cleanly to f32
            #[expect(
                clippy::cast_possible_truncation,
                reason = "f64 sin/cos in [-1, 1] rounds cleanly to f32"
            )]
            {
                *s_out = (s * scaling) as f32;
                *c_out = (c * scaling) as f32;
            }
        }
        let (sin_tab, cos_tab) = (&*sin_tab, &*cos_tab);

        for head_slice in tok_slice.chunks_exact_mut(head_dim) {
            match layout {
                RopeLayout::Interleaved => {
                    let Some(rope_slice) = head_slice.get_mut(head_dim - rotary_dim..head_dim)
                    else {
                        continue;
                    };
                    let (chunks8, rem8) = rope_slice.as_chunks_mut::<8>();
                    let (sin4, sin_rem) = sin_tab.as_chunks::<4>();
                    let (cos4, cos_rem) = cos_tab.as_chunks::<4>();
                    for ((pair4, &[s0, s1, s2, s3]), &[c0, c1, c2, c3]) in
                        chunks8.iter_mut().zip(sin4).zip(cos4)
                    {
                        let [v0, v1, v2, v3, v4, v5, v6, v7] = *pair4;
                        pair4[0] = v0 * c0 - v1 * s0;
                        pair4[1] = v0 * s0 + v1 * c0;
                        pair4[2] = v2 * c1 - v3 * s1;
                        pair4[3] = v2 * s1 + v3 * c1;
                        pair4[4] = v4 * c2 - v5 * s2;
                        pair4[5] = v4 * s2 + v5 * c2;
                        pair4[6] = v6 * c3 - v7 * s3;
                        pair4[7] = v6 * s3 + v7 * c3;
                    }
                    let (rem_pairs, _) = rem8.as_chunks_mut::<2>();
                    for ((pair, &s), &c) in rem_pairs.iter_mut().zip(sin_rem).zip(cos_rem) {
                        let [ve, vo] = *pair;
                        pair[0] = ve * c - vo * s;
                        pair[1] = ve * s + vo * c;
                    }
                }
                RopeLayout::NeoX => {
                    let Some(rope_slice) = head_slice.get_mut(..rotary_dim) else {
                        continue;
                    };
                    let (x1_slice, x2_slice) = rope_slice.split_at_mut(half_d);
                    let (x1_chunks8, x1_rem) = x1_slice.as_chunks_mut::<8>();
                    let (x2_chunks8, x2_rem) = x2_slice.as_chunks_mut::<8>();
                    let (sin8, sin_rem) = sin_tab.as_chunks::<8>();
                    let (cos8, cos_rem) = cos_tab.as_chunks::<8>();
                    for (((x1, x2), &s), &c) in
                        x1_chunks8.iter_mut().zip(x2_chunks8).zip(sin8).zip(cos8)
                    {
                        let [a0, a1, a2, a3, a4, a5, a6, a7] = *x1;
                        let [b0, b1, b2, b3, b4, b5, b6, b7] = *x2;
                        x1[0] = a0 * c[0] - b0 * s[0];
                        x1[1] = a1 * c[1] - b1 * s[1];
                        x1[2] = a2 * c[2] - b2 * s[2];
                        x1[3] = a3 * c[3] - b3 * s[3];
                        x1[4] = a4 * c[4] - b4 * s[4];
                        x1[5] = a5 * c[5] - b5 * s[5];
                        x1[6] = a6 * c[6] - b6 * s[6];
                        x1[7] = a7 * c[7] - b7 * s[7];

                        x2[0] = a0 * s[0] + b0 * c[0];
                        x2[1] = a1 * s[1] + b1 * c[1];
                        x2[2] = a2 * s[2] + b2 * c[2];
                        x2[3] = a3 * s[3] + b3 * c[3];
                        x2[4] = a4 * s[4] + b4 * c[4];
                        x2[5] = a5 * s[5] + b5 * c[5];
                        x2[6] = a6 * s[6] + b6 * c[6];
                        x2[7] = a7 * s[7] + b7 * c[7];
                    }
                    for (((v1, v2), &s), &c) in
                        x1_rem.iter_mut().zip(x2_rem).zip(sin_rem).zip(cos_rem)
                    {
                        let a = *v1;
                        let b = *v2;
                        *v1 = a * c - b * s;
                        *v2 = a * s + b * c;
                    }
                }
            }
        }
    }
}

/// Dispatch interleaved partial `RoPE` kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or dimensions overflow `u32`.
pub fn rope_interleaved_gpu(
    kernel: &dyn ComputeKernel,
    in_out: &GpuTensor,
    total_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    pos_offset: usize,
) -> Result<()> {
    let params = RopeParams::linear(
        u32::try_from(total_tokens)
            .map_err(|e| Error::Compute(format!("total_tokens overflow: {e}")))?,
        u32::try_from(num_heads).map_err(|e| Error::Compute(format!("num_heads overflow: {e}")))?,
        u32::try_from(head_dim).map_err(|e| Error::Compute(format!("head_dim overflow: {e}")))?,
        u32::try_from(pos_offset)
            .map_err(|e| Error::Compute(format!("pos_offset overflow: {e}")))?,
        0.0,
    );

    let grid = Dispatch::new(params.total_tokens, params.num_heads, 1);
    crate::kernels::dispatch_kernel_sync(in_out.device().as_ref(), kernel, grid, &[in_out], &params)
}

/// Dispatch `NeoX` (half-split) partial `RoPE` kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or dimensions overflow `u32`.
pub fn rope_neox_gpu(
    kernel: &dyn ComputeKernel,
    in_out: &GpuTensor,
    total_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    pos_offset: usize,
) -> Result<()> {
    let params = RopeParams::linear(
        u32::try_from(total_tokens)
            .map_err(|e| Error::Compute(format!("total_tokens overflow: {e}")))?,
        u32::try_from(num_heads).map_err(|e| Error::Compute(format!("num_heads overflow: {e}")))?,
        u32::try_from(head_dim).map_err(|e| Error::Compute(format!("head_dim overflow: {e}")))?,
        u32::try_from(pos_offset)
            .map_err(|e| Error::Compute(format!("pos_offset overflow: {e}")))?,
        0.0,
    );

    let grid = Dispatch::new(params.total_tokens, params.num_heads, 1);
    crate::kernels::dispatch_kernel_sync(in_out.device().as_ref(), kernel, grid, &[in_out], &params)
}

/// Dispatch the table-driven `RoPE` kernel ([`compile_rope_table_kernel`]) on GPU, rotating
/// `2 * inv_freq.numel()` dimensions exactly as [`rope_cpu_table`] does.
///
/// `theta` only matters on the CPU reference device (see [`RopeParams::table`]).
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or dimensions overflow `u32`.
pub fn rope_table_gpu(
    kernel: &dyn ComputeKernel,
    in_out: &GpuTensor,
    inv_freq: &GpuTensor,
    (total_tokens, num_heads, head_dim): (usize, usize, usize),
    pos_offset: usize,
    (theta, attention_scaling): (f32, f32),
) -> Result<()> {
    let to_u32 = |value: usize, what: &str| {
        u32::try_from(value).map_err(|e| Error::Compute(format!("{what} overflow: {e}")))
    };
    let params = RopeParams::table(
        (
            to_u32(total_tokens, "total_tokens")?,
            to_u32(num_heads, "num_heads")?,
            to_u32(head_dim, "head_dim")?,
        ),
        to_u32(pos_offset, "pos_offset")?,
        to_u32(inv_freq.numel().saturating_mul(2), "rotary_dim")?,
        (theta, attention_scaling),
    );

    let grid = Dispatch::new(params.total_tokens, params.num_heads, 1);
    crate::kernels::dispatch_kernel_sync(
        in_out.device().as_ref(),
        kernel,
        grid,
        &[in_out, inv_freq],
        &params,
    )
}

/// Compile the table-driven `RoPE` kernel (`rope.tmpl.wgsl`) for `layout`.
///
/// Reads one inverse frequency per pair from binding 1 and rotates `params.mrope_section_0`
/// dimensions ([`RopeParams::table`]), matching [`rope_cpu_table`]. Keeps the layout's kernel id
/// ([`ID_ROPE_NEOX`] / [`ID_ROPE_INTERLEAVED`]) so the CPU reference device dispatches it to the
/// same reference.
///
/// # Errors
///
/// Returns [`Error::Compute`] for a dtype other than `F32` / `F16`, or if shader expansion or
/// compilation fails.
pub fn compile_rope_table_kernel(
    device: &dyn gpu_compute::ComputeDevice,
    dtype: flm_common::DType,
    layout: RopeLayout,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let scalar = match dtype {
        flm_common::DType::F32 => crate::shader::Scalar::F32,
        flm_common::DType::F16 => crate::shader::Scalar::F16,
        other => {
            return Err(Error::Compute(format!(
                "RoPE table kernel supports F32 / F16 activations, not {other:?}"
            )));
        }
    };
    let (id, entry) = match layout {
        RopeLayout::Interleaved => (ID_ROPE_INTERLEAVED, ROPE_INTERLEAVED_ENTRY),
        RopeLayout::NeoX => (ID_ROPE_NEOX, ROPE_NEOX_ENTRY),
    };
    let expanded = crate::shader::rope::Params::builder()
        .scalar(scalar)
        .workgroup_size(ROPE_WORKGROUP_SIZE)
        .rope_theta(TABLE_KERNEL_UNUSED_THETA)
        .rotary_dim(ROTARY_DIM_U32)
        .rope_mode(ROPE_MODE_LINEAR)
        .custom_freqs(true)
        .build()
        .expand();
    crate::kernels::compile_single_variant_kernel(device, id, entry, Some(expanded))
}

/// Compile the indirect-position linear `RoPE` kernel (`rope.tmpl.wgsl`, `INDIRECT_POS = true`)
/// reading `position` from `step_words[0]` for secondary command-buffer replay (`L172.A.1`).
///
/// When `custom_freqs` is `true`, `inv_freq` sits at `@binding(1)` and `step_words` at
/// `@binding(2)`; otherwise `step_words` sits at `@binding(1)`.
///
/// # Errors
/// Returns [`Error::Compute`] if `dtype` is unsupported or pipeline compilation fails.
pub fn compile_rope_indirect_kernel(
    device: &dyn gpu_compute::ComputeDevice,
    dtype: flm_common::DType,
    layout: RopeLayout,
    custom_freqs: bool,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let scalar = match dtype {
        flm_common::DType::F32 => crate::shader::Scalar::F32,
        flm_common::DType::F16 => crate::shader::Scalar::F16,
        other => {
            return Err(Error::Compute(format!(
                "RoPE indirect kernel supports F32 / F16 activations, not {other:?}"
            )));
        }
    };
    let (id, entry) = match layout {
        RopeLayout::Interleaved => (ID_ROPE_INTERLEAVED, ROPE_INTERLEAVED_ENTRY),
        RopeLayout::NeoX => (ID_ROPE_NEOX, ROPE_NEOX_ENTRY),
    };
    let theta_const = if custom_freqs {
        TABLE_KERNEL_UNUSED_THETA
    } else {
        ROPE_THETA_F32
    };
    let tpl = crate::shader::rope::Params::builder()
        .scalar(scalar)
        .workgroup_size(ROPE_WORKGROUP_SIZE)
        .rope_theta(theta_const)
        .rotary_dim(ROTARY_DIM_U32)
        .rope_mode(ROPE_MODE_LINEAR)
        .custom_freqs(custom_freqs)
        .indirect_pos(true)
        .build()
        .template();
    let spec = crate::embedded_spirv::resolve_kernel_spec(device, id, entry, Some(&tpl), None);
    device
        .compile(&spec)
        .map_err(|err| Error::Compute(format!("compile indirect {id} failed: {err}")))
}

/// Kernel identifier for in-place `RoPE` context shift (`rope_shift_inplace`, `L110.L.1`).
pub const ID_ROPE_SHIFT_INPLACE: KernelId = KernelId::new("rope_shift_inplace");
/// Entry point name for `rope_shift_inplace.tmpl.wgsl`.
pub const ROPE_SHIFT_INPLACE_ENTRY: &str = "rope_shift_inplace_kernel";
/// `layout` push-constant code selecting interleaved `(2i, 2i + 1)` pairs in `rope_shift_inplace`.
pub const ROPE_SHIFT_LAYOUT_INTERLEAVED: u32 = 0;
/// `layout` push-constant code selecting `NeoX` `(i, i + rotary_dim / 2)` pairs in `rope_shift_inplace`.
pub const ROPE_SHIFT_LAYOUT_NEOX: u32 = 1;

impl RopeLayout {
    /// `layout` push-constant code understood by `rope_shift_inplace.tmpl.wgsl`.
    #[must_use]
    pub const fn shift_layout_code(self) -> u32 {
        match self {
            Self::Interleaved => ROPE_SHIFT_LAYOUT_INTERLEAVED,
            Self::NeoX => ROPE_SHIFT_LAYOUT_NEOX,
        }
    }

    /// Offset of the rotary slice inside a `head_dim`-wide key head, matching [`rope_cpu_with_freqs`]:
    /// interleaved rotates the trailing `rotary_dim` lanes, `NeoX` the leading ones.
    #[must_use]
    pub const fn rotary_offset(self, head_dim: usize, rotary_dim: usize) -> usize {
        match self {
            Self::Interleaved => head_dim.saturating_sub(rotary_dim),
            Self::NeoX => 0,
        }
    }
}

/// Push constant parameters for `rope_shift_inplace.tmpl.wgsl` (`L110.L.1`).
///
/// The inverse frequencies are never implied: they are passed alongside the parameters
/// (`inv_freq` binding on GPU, `inv_freqs` slice on CPU) and must hold `rotary_dim / 2` entries.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct RopeShiftInplaceParams {
    /// Starting token index in `in_out` (`n_keep`).
    pub start_token: u32,
    /// Number of tokens to rotate in-place (`len - n_keep - n_discard`).
    pub num_tokens: u32,
    /// Number of key heads per token (`kv_heads` for GQA, `1` for MLA).
    pub num_heads: u32,
    /// Stride per head in floats (`head_dim` for GQA, latent + rotary width for MLA).
    pub head_dim: u32,
    /// Offset in floats within each head slice where the rotary lanes begin.
    pub rope_offset: u32,
    /// Number of rotary lanes (`2 * inv_freqs.len()`).
    pub rotary_dim: u32,
    /// Signed position shift delta (`-n_discard`).
    pub shift_delta: i32,
    /// Pairing layout code ([`ROPE_SHIFT_LAYOUT_INTERLEAVED`] or [`ROPE_SHIFT_LAYOUT_NEOX`]).
    pub layout: u32,
}

/// Token/head region of a key buffer rotated by one `rope_shift_inplace` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RopeShiftRegion {
    /// First rotated token.
    pub start_token: usize,
    /// Number of rotated tokens.
    pub num_tokens: usize,
    /// Key heads per token.
    pub num_heads: usize,
    /// Floats between consecutive heads.
    pub head_stride: usize,
    /// Offset of the rotary lanes inside each head.
    pub rope_offset: usize,
}

fn shift_u32(value: usize, what: &str) -> Result<u32> {
    u32::try_from(value)
        .map_err(|err| Error::InvalidShape(format!("rope_shift_inplace {what} ({value}): {err}")))
}

impl RopeShiftInplaceParams {
    /// Build validated shift parameters for `region`, rotating by `shift_delta` positions with the
    /// forward-pass `inv_freqs` and `layout` of the layer that produced the keys.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if the rotary lanes do not fit inside a head or any value
    /// overflows the `u32`/`i32` push-constant fields.
    pub fn new(
        region: RopeShiftRegion,
        inv_freqs: &[f32],
        layout: RopeLayout,
        shift_delta: i64,
    ) -> Result<Self> {
        let rotary_dim = inv_freqs.len().saturating_mul(2);
        if region.rope_offset.saturating_add(rotary_dim) > region.head_stride {
            return Err(Error::InvalidShape(format!(
                "rope_shift_inplace rotary lanes [{}..{}) exceed head stride {}",
                region.rope_offset,
                region.rope_offset.saturating_add(rotary_dim),
                region.head_stride
            )));
        }
        let shift_delta = i32::try_from(shift_delta).map_err(|err| {
            Error::InvalidShape(format!(
                "rope_shift_inplace shift_delta ({shift_delta}): {err}"
            ))
        })?;
        Ok(Self {
            start_token: shift_u32(region.start_token, "start_token")?,
            num_tokens: shift_u32(region.num_tokens, "num_tokens")?,
            num_heads: shift_u32(region.num_heads, "num_heads")?,
            head_dim: shift_u32(region.head_stride, "head_stride")?,
            rope_offset: shift_u32(region.rope_offset, "rope_offset")?,
            rotary_dim: shift_u32(rotary_dim, "rotary_dim")?,
            shift_delta,
            layout: layout.shift_layout_code(),
        })
    }

    fn validate(&self, inv_freqs: &[f32], buffer_len: usize) -> Result<()> {
        let rotary_dim = self.rotary_dim as usize;
        if inv_freqs.len().saturating_mul(2) != rotary_dim {
            return Err(Error::InvalidShape(format!(
                "rope_shift_inplace expects {} inverse frequencies for rotary_dim {rotary_dim}, got {}",
                rotary_dim.div_euclid(2),
                inv_freqs.len()
            )));
        }
        if self.layout != ROPE_SHIFT_LAYOUT_INTERLEAVED && self.layout != ROPE_SHIFT_LAYOUT_NEOX {
            return Err(Error::InvalidShape(format!(
                "rope_shift_inplace unknown layout code {}",
                self.layout
            )));
        }
        let end_token = (self.start_token as usize).saturating_add(self.num_tokens as usize);
        let required = end_token
            .saturating_mul(self.num_heads as usize)
            .saturating_mul(self.head_dim as usize);
        if required > buffer_len {
            return Err(Error::InvalidShape(format!(
                "rope_shift_inplace needs {required} floats but the key buffer holds {buffer_len}"
            )));
        }
        Ok(())
    }
}

/// Compile the `rope_shift_inplace` GPU compute kernel (`L110.L.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader expansion or compilation fails.
pub fn compile_rope_shift_inplace_kernel(
    device: &dyn gpu_compute::ComputeDevice,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    crate::kernels::compile_single_variant_kernel(
        device,
        ID_ROPE_SHIFT_INPLACE,
        ROPE_SHIFT_INPLACE_ENTRY,
        crate::shader::rope_shift_inplace::TEST_MATRIX
            .first()
            .copied()
            .map(crate::shader::rope_shift_inplace::Params::expand),
    )
}

/// Exact CPU reference for in-place `RoPE` delta rotation (`L110.L.1`).
///
/// Rotates every pair `p` of the rotary lanes by `shift_delta * inv_freqs[p]`, which composes with
/// the forward rotation at position `pos` into the forward rotation at `pos + shift_delta`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `inv_freqs` does not match `params.rotary_dim`, the layout
/// code is unknown, or `in_out` is too short for the described region.
pub fn rope_shift_inplace_cpu(
    in_out: &mut [f32],
    params: &RopeShiftInplaceParams,
    inv_freqs: &[f32],
) -> Result<()> {
    params.validate(inv_freqs, in_out.len())?;
    let head_dim = params.head_dim as usize;
    let num_heads = params.num_heads as usize;
    let rope_offset = params.rope_offset as usize;
    let half_rotary = inv_freqs.len();
    let delta = f64::from(params.shift_delta);
    let rotations: Vec<(f32, f32)> = inv_freqs
        .iter()
        .map(|&freq| {
            let (sin_f64, cos_f64) = (delta * f64::from(freq)).sin_cos();
            // NOLINT: sin/cos lie in [-1, 1] and round to the nearest f32
            #[expect(
                clippy::cast_possible_truncation,
                reason = "f64 sin/cos in [-1, 1] rounds cleanly to f32"
            )]
            (sin_f64 as f32, cos_f64 as f32)
        })
        .collect();
    let start = (params.start_token as usize) * num_heads * head_dim;
    let end = start + (params.num_tokens as usize) * num_heads * head_dim;
    let Some(region) = in_out.get_mut(start..end) else {
        return Err(Error::InvalidShape(format!(
            "rope_shift_inplace region [{start}..{end}) out of bounds"
        )));
    };
    for head in region.chunks_exact_mut(head_dim) {
        let Some(rotary) = head.get_mut(rope_offset..rope_offset + 2 * half_rotary) else {
            return Err(Error::InvalidShape(
                "rope_shift_inplace rotary lanes exceed head".to_owned(),
            ));
        };
        for (pair_idx, &(sin_val, cos_val)) in rotations.iter().enumerate() {
            let (idx0, idx1) = if params.layout == ROPE_SHIFT_LAYOUT_NEOX {
                (pair_idx, pair_idx + half_rotary)
            } else {
                (2 * pair_idx, 2 * pair_idx + 1)
            };
            let (Some(&v0), Some(&v1)) = (rotary.get(idx0), rotary.get(idx1)) else {
                return Err(Error::InvalidShape(
                    "rope_shift_inplace pair index out of bounds".to_owned(),
                ));
            };
            if let Some(d0) = rotary.get_mut(idx0) {
                *d0 = v0 * cos_val - v1 * sin_val;
            }
            if let Some(d1) = rotary.get_mut(idx1) {
                *d1 = v0 * sin_val + v1 * cos_val;
            }
        }
    }
    Ok(())
}

/// Dispatch `rope_shift_inplace` on a GPU buffer binding (`L110.L.1`), uploading `inv_freqs`
/// into the kernel's `inv_freq` binding.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `inv_freqs` does not match `params.rotary_dim` or
/// `in_out` is too short, and [`Error::Compute`] if allocation or dispatch fails.
pub fn rope_shift_inplace_gpu(
    device: &dyn gpu_compute::ComputeDevice,
    kernel: &dyn ComputeKernel,
    in_out: &dyn gpu_compute::Binding,
    inv_freqs: &[f32],
    params: &RopeShiftInplaceParams,
) -> Result<()> {
    let in_out_bytes = usize::try_from(in_out.size_bytes())
        .map_err(|err| Error::InvalidShape(format!("rope_shift_inplace buffer size: {err}")))?;
    params.validate(inv_freqs, in_out_bytes.div_euclid(size_of::<f32>()))?;
    if params.num_tokens == 0 || params.num_heads == 0 || inv_freqs.is_empty() {
        return Ok(());
    }
    let freq_buf = gpu_compute::DeviceAlloc::storage::<f32>(device, inv_freqs.len())
        .map_err(|err| Error::Compute(format!("rope_shift_inplace inv_freq alloc: {err}")))?;
    freq_buf
        .write_at(0, inv_freqs)
        .map_err(|err| Error::Compute(format!("rope_shift_inplace inv_freq upload: {err}")))?;
    let grid = Dispatch::new(params.num_tokens, params.num_heads, 1);
    crate::kernels::dispatch_kernel_sync(device, kernel, grid, &[in_out, &freq_buf], params)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rope_neox_cpu_orthogonality() {
        let mut x = vec![0.0f32; 64];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (u16::try_from(i).map_or(0.0, f32::from) + 1.0) / 64.0;
        }
        let orig_norm_sq: f32 = x.iter().map(|v| v * v).sum();
        rope_neox_cpu(&mut x, 1, 1, 64, 10);
        let rot_norm_sq: f32 = x.iter().map(|v| v * v).sum();
        let rel_diff = (orig_norm_sq - rot_norm_sq).abs() / orig_norm_sq;
        assert!(rel_diff < 1e-5);
    }

    const SHIFT_TEST_HEADS: usize = 2;
    const SHIFT_TEST_HEAD_DIM: usize = 128;
    const SHIFT_TEST_ORIG_POS: usize = 300;
    const SHIFT_TEST_DISCARD: usize = 192;
    const SHIFT_TEST_TOLERANCE: f32 = 1e-4;

    fn shift_test_vector() -> Vec<f32> {
        (0..SHIFT_TEST_HEADS * SHIFT_TEST_HEAD_DIM)
            .map(|i| (f32::from(u16::try_from(i).expect("u16")) * 0.13).sin())
            .collect()
    }

    /// Forward-rotate at `orig`, shift by `-discard`, and compare with a forward rotation at
    /// `orig - discard` computed by the independent forward reference [`rope_cpu_with_freqs`].
    fn assert_shift_matches_forward(layout: RopeLayout, inv_freqs: &[f32]) {
        let new_pos = SHIFT_TEST_ORIG_POS - SHIFT_TEST_DISCARD;
        let mut shifted = shift_test_vector();
        let mut fresh = shift_test_vector();
        rope_cpu_with_freqs(
            &mut shifted,
            1,
            SHIFT_TEST_HEADS,
            SHIFT_TEST_HEAD_DIM,
            SHIFT_TEST_ORIG_POS,
            layout,
            Some(inv_freqs),
        );
        let region = RopeShiftRegion {
            start_token: 0,
            num_tokens: 1,
            num_heads: SHIFT_TEST_HEADS,
            head_stride: SHIFT_TEST_HEAD_DIM,
            rope_offset: layout.rotary_offset(SHIFT_TEST_HEAD_DIM, 2 * inv_freqs.len()),
        };
        let delta = -i64::try_from(SHIFT_TEST_DISCARD).expect("i64");
        let params = RopeShiftInplaceParams::new(region, inv_freqs, layout, delta).expect("params");
        rope_shift_inplace_cpu(&mut shifted, &params, inv_freqs).expect("shift");
        rope_cpu_with_freqs(
            &mut fresh,
            1,
            SHIFT_TEST_HEADS,
            SHIFT_TEST_HEAD_DIM,
            new_pos,
            layout,
            Some(inv_freqs),
        );
        for (a, b) in shifted.iter().zip(fresh.iter()) {
            assert!(
                (a - b).abs() < SHIFT_TEST_TOLERANCE,
                "{layout:?} rotary {} mismatch: {a} vs {b}",
                2 * inv_freqs.len()
            );
        }
    }

    #[test]
    fn test_rope_shift_inplace_matches_forward_rope_interleaved_6m() {
        assert_shift_matches_forward(
            RopeLayout::Interleaved,
            &compute_inv_freq_standard(ROTARY_DIM, ROPE_THETA),
        );
    }

    #[test]
    fn test_rope_shift_inplace_matches_forward_rope_neox_full_rotary_10k() {
        assert_shift_matches_forward(
            RopeLayout::NeoX,
            &compute_inv_freq_standard(SHIFT_TEST_HEAD_DIM, ROPE_THETA_10K),
        );
    }

    #[test]
    fn test_rope_shift_inplace_matches_forward_rope_neox_partial_rotary() {
        let partial_rotary = SHIFT_TEST_HEAD_DIM.div_euclid(4);
        assert_shift_matches_forward(
            RopeLayout::NeoX,
            &compute_inv_freq_standard(partial_rotary, ROPE_THETA_10K),
        );
    }

    #[test]
    fn test_rope_shift_inplace_rejects_mismatched_frequencies() {
        let inv_freqs = compute_inv_freq_standard(ROTARY_DIM, ROPE_THETA);
        let region = RopeShiftRegion {
            start_token: 0,
            num_tokens: 1,
            num_heads: 1,
            head_stride: ROTARY_DIM,
            rope_offset: 0,
        };
        let params = RopeShiftInplaceParams::new(region, &inv_freqs, RopeLayout::Interleaved, -1)
            .expect("p");
        let mut keys = vec![0.0f32; ROTARY_DIM];
        let short = inv_freqs.get(1..).expect("slice");
        assert!(rope_shift_inplace_cpu(&mut keys, &params, short).is_err());
        let mut too_short = vec![0.0f32; ROTARY_DIM - 1];
        assert!(rope_shift_inplace_cpu(&mut too_short, &params, &inv_freqs).is_err());
    }
}
