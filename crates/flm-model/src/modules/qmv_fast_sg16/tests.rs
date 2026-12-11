//! GPU parity tests for the 16-lane-row decode kernels in [`super`] (`L172.D.1`).
//!
//! Every kernel runs on each available GPU backend whose subgroup width is a multiple of 16 and
//! is compared with an `f64` reference of the same affine-group dequantisation.

use flm_ops::kernels::qgemm::{
    FLAT_LAYOUT_WINDOW_BASE_SLOT, FLAT_LAYOUT_WINDOW_SLOT_COUNT, GatherQmvParams,
    QMV_ACCUMULATE_OUT_FLAG, QmvParams, RmsnormQmvParams, SwigluDownProjParams,
};
use gpu_compute::{Binding, CommandStream, TypedBuffer};

use super::*;

/// `(out_features, in_features)` covering one and two rows per cluster, a ragged last
/// workgroup, and inputs shorter and longer than one 16-lane stride of words.
const SHAPES: [(u32, u32); 5] = [(37, 64), (300, 256), (901, 1536), (2051, 512), (1024, 2048)];
const RMS_EPS: f32 = 1e-6;
const ABS_TOL: f64 = 2e-3;
const REL_TOL: f64 = 2e-4;
/// log2 of the 64-code quantisation group.
const GROUP_SHIFT: u32 = 6;
/// log2 of the eight codes packed per word.
const WORD_SHIFT: u32 = 3;
const CODES_PER_WORD: usize = 8;
const BITS_PER_CODE: usize = 4;
const CODE_MASK: u32 = 0xF;
/// bf16 values per `u32` word of the slot arena.
const BF16_PER_WORD: usize = 2;
const BYTES_PER_WORD: usize = 4;

struct Lcg(u64);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let [_, _, _, _, b4, b5, b6, b7] = self.0.to_le_bytes();
        u32::from_le_bytes([b4, b5, b6, b7])
    }

    /// Uniform in `[-1, 1)`: a random mantissa in `[1, 2)`, mapped linearly.
    fn unit(&mut self) -> f32 {
        f32::from_bits(0x3F80_0000 | (self.next_u32() >> 9)).mul_add(2.0, -3.0)
    }
}

/// Rounds `v` to bf16 (truncation) and returns its 16 bits.
const fn bf16_bits(v: f32) -> u32 {
    v.to_bits() >> 16
}

fn bf16_value(bits: u32) -> f64 {
    f64::from(f32::from_bits(bits << 16))
}

fn to_u32(v: usize) -> u32 {
    u32::try_from(v).expect("test dimension fits u32")
}

fn to_usize(v: u32) -> usize {
    usize::try_from(v).expect("test dimension fits usize")
}

fn widen(v: &[f32]) -> Vec<f64> {
    v.iter().copied().map(f64::from).collect()
}

/// Dot product of one quantised row with `act`: `sum_g sum_c (scale_g * q_c + bias_g) * act_c`.
fn affine_row_dot(words: &[u32], scale_bias: impl Fn(usize) -> (f64, f64), act: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (w, &word) in words.iter().enumerate() {
        let (scale, bias) = scale_bias(w >> WORD_SHIFT);
        for c in 0..CODES_PER_WORD {
            let q = f64::from((word >> (BITS_PER_CODE * c)) & CODE_MASK);
            acc += scale.mul_add(q, bias) * act[w * CODES_PER_WORD + c];
        }
    }
    acc
}

/// Dense 4-bit matrix with packed bf16 `(scale | bias << 16)` words, as `qmv_fast` binds it.
struct DenseProblem {
    out_f: u32,
    in_f: u32,
    act: Vec<f32>,
    w_q: Vec<u32>,
    packed_sb: Vec<u32>,
}

impl DenseProblem {
    fn new(out_f: u32, in_f: u32, seed: u64) -> Self {
        let mut rng = Lcg(seed);
        let groups = to_usize(out_f * (in_f >> GROUP_SHIFT));
        Self {
            out_f,
            in_f,
            act: std::iter::repeat_with(|| rng.unit())
                .take(to_usize(in_f))
                .collect(),
            w_q: std::iter::repeat_with(|| rng.next_u32())
                .take(to_usize(out_f * (in_f >> WORD_SHIFT)))
                .collect(),
            packed_sb: std::iter::repeat_with(|| {
                let scale = bf16_bits(rng.unit() * 0.05);
                let bias = bf16_bits(rng.unit() * 0.1);
                scale | (bias << 16)
            })
            .take(groups)
            .collect(),
        }
    }

    fn reference(&self, act: &[f64]) -> Vec<f64> {
        let words_per_row = to_usize(self.in_f >> WORD_SHIFT);
        let groups_per_row = to_usize(self.in_f >> GROUP_SHIFT);
        (0..to_usize(self.out_f))
            .map(|row| {
                let words = &self.w_q[row * words_per_row..(row + 1) * words_per_row];
                let sb = |g: usize| {
                    let packed = self.packed_sb[row * groups_per_row + g];
                    (bf16_value(packed & 0xFFFF), bf16_value(packed >> 16))
                };
                affine_row_dot(words, sb, act)
            })
            .collect()
    }
}

fn assert_close(got: &[f32], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: output length");
    for (row, (&g, &w)) in got.iter().zip(want).enumerate() {
        let err = (f64::from(g) - w).abs();
        assert!(
            err <= REL_TOL.mul_add(w.abs(), ABS_TOL),
            "{what}: row {row} got {g} want {w} (err {err})"
        );
    }
}

fn sg16_devices() -> Vec<flm_testkit::gpu::TestDevice> {
    flm_testkit::gpu::devices_under_test()
        .into_iter()
        .filter(|d| d.name != flm_testkit::gpu::DEVICE_NAME_CPU)
        .filter(|d| {
            let ok = device_supports_sg16_rows(d.device.caps());
            if !ok {
                flm_testkit::gpu::warn_gpu_skip(d.name, "subgroup width not a multiple of 16");
            }
            ok
        })
        .collect()
}

fn run(
    device: &Arc<dyn ComputeDevice>,
    kernel: &dyn ComputeKernel,
    grid: Dispatch,
    bindings: &[&dyn Binding],
    push: &[u8],
) {
    let mut cmd = CommandStream::recording(Arc::clone(device)).expect("recording stream");
    cmd.dispatch_with(kernel, grid, bindings, push)
        .expect("dispatch");
    cmd.submit_and_wait().expect("submit");
}

fn upload<T: gpu_compute::ShaderType + Send + Sync + 'static>(
    device: &Arc<dyn ComputeDevice>,
    data: &[T],
) -> TypedBuffer<T> {
    TypedBuffer::<T>::storage_from(device.as_ref(), data).expect("upload test buffer")
}

#[test]
fn test_sg16_qmv_matches_reference_and_accumulates() {
    let _guard = flm_testkit::gpu::serial_guard();
    let devices = sg16_devices();
    if devices.is_empty() {
        flm_testkit::warn_no_gpu();
        return;
    }
    for dev in devices {
        let device = &dev.device;
        let kernels = get_or_compile_sg16_kernels(device).expect("compile sg16 kernels");
        for (seed, &(out_f, in_f)) in (0x5EED_u64..).zip(SHAPES.iter()) {
            let problem = DenseProblem::new(out_f, in_f, seed);
            let want = problem.reference(&widen(&problem.act));
            let mut rng = Lcg(seed ^ 0xFF);
            let prior: Vec<f32> = std::iter::repeat_with(|| rng.unit())
                .take(to_usize(out_f))
                .collect();
            let act_buf = upload(device, &problem.act);
            let w_buf = upload(device, &problem.w_q);
            let sb_buf = upload(device, &problem.packed_sb);
            let out_buf = upload(device, &prior);
            let bindings: [&dyn Binding; 4] = [&act_buf, &w_buf, &sb_buf, &out_buf];
            let grid = crate::modules::qmv_fast::fast_qmv_grid(out_f);

            let params = QmvParams {
                out_features: out_f,
                in_features: in_f,
            };
            run(
                device,
                kernels.qmv.as_ref(),
                grid,
                &bindings,
                bytemuck::bytes_of(&params),
            );
            let what = format!("{} qmv {out_f}x{in_f}", dev.name);
            assert_close(&out_buf.read().expect("read output"), &want, &what);

            out_buf.write(&prior).expect("reset output");
            let accumulate = QmvParams {
                out_features: out_f | QMV_ACCUMULATE_OUT_FLAG,
                in_features: in_f,
            };
            run(
                device,
                kernels.qmv.as_ref(),
                grid,
                &bindings,
                bytemuck::bytes_of(&accumulate),
            );
            let want_acc: Vec<f64> = want
                .iter()
                .zip(&prior)
                .map(|(w, &p)| w + f64::from(p))
                .collect();
            assert_close(
                &out_buf.read().expect("read output"),
                &want_acc,
                &format!("{what} +="),
            );
        }
    }
}

#[test]
fn test_sg16_rmsnorm_qmv_matches_reference() {
    let _guard = flm_testkit::gpu::serial_guard();
    let devices = sg16_devices();
    if devices.is_empty() {
        flm_testkit::warn_no_gpu();
        return;
    }
    for dev in devices {
        let device = &dev.device;
        let kernels = get_or_compile_sg16_kernels(device).expect("compile sg16 kernels");
        for (seed, &(out_f, in_f)) in (0xA11CE_u64..).zip(SHAPES.iter()) {
            let problem = DenseProblem::new(out_f, in_f, seed);
            let mut rng = Lcg(seed ^ 0xBEEF);
            let norm_w: Vec<f32> = std::iter::repeat_with(|| rng.unit().mul_add(0.5, 1.0))
                .take(to_usize(in_f))
                .collect();
            let act = widen(&problem.act);
            let mean_sq = act.iter().map(|v| v * v).sum::<f64>() / f64::from(in_f);
            let inv_rms = (mean_sq + f64::from(RMS_EPS)).sqrt().recip();
            let normed: Vec<f64> = act
                .iter()
                .zip(&norm_w)
                .map(|(v, &nw)| v * inv_rms * f64::from(nw))
                .collect();
            let want = problem.reference(&normed);

            let act_buf = upload(device, &problem.act);
            let norm_buf = upload(device, &norm_w);
            let w_buf = upload(device, &problem.w_q);
            let sb_buf = upload(device, &problem.packed_sb);
            let out_buf =
                TypedBuffer::<f32>::storage(device.as_ref(), to_usize(out_f)).expect("output");
            let params = RmsnormQmvParams {
                out_features: out_f,
                in_features: in_f,
                eps: RMS_EPS,
            };
            let bindings: [&dyn Binding; 5] = [&act_buf, &norm_buf, &w_buf, &sb_buf, &out_buf];
            run(
                device,
                kernels.rmsnorm_qmv.as_ref(),
                crate::modules::qmv_fast::fast_qmv_grid(out_f),
                &bindings,
                bytemuck::bytes_of(&params),
            );
            let what = format!("{} rmsnorm_qmv {out_f}x{in_f}", dev.name);
            assert_close(&out_buf.read().expect("read output"), &want, &what);
        }
    }
}

/// Stacked experts: words `[expert][row][word]`, bf16-exact `f32` scale/bias per
/// `[expert][row][group]`.
struct ExpertProblem {
    out_f: u32,
    in_f: u32,
    experts: u32,
    w_q: Vec<u32>,
    scales: Vec<f32>,
    biases: Vec<f32>,
}

/// Slot arena with one slot per expert: packed weights, then bf16 scales, then bf16 biases.
struct SlotArena {
    words: Vec<u32>,
    stride_words: u32,
    scales_byte_offset: u32,
    biases_byte_offset: u32,
}

impl ExpertProblem {
    fn new(out_f: u32, in_f: u32, experts: u32, seed: u64) -> Self {
        let mut rng = Lcg(seed);
        let groups = to_usize(experts * out_f * (in_f >> GROUP_SHIFT));
        // bf16-representable scales/biases, so the slot arena's bf16 copy is exact.
        let bf16_round = |v: f32| f32::from_bits(bf16_bits(v) << 16);
        Self {
            out_f,
            in_f,
            experts,
            w_q: std::iter::repeat_with(|| rng.next_u32())
                .take(to_usize(experts * out_f * (in_f >> WORD_SHIFT)))
                .collect(),
            scales: std::iter::repeat_with(|| bf16_round(rng.unit() * 0.05))
                .take(groups)
                .collect(),
            biases: std::iter::repeat_with(|| bf16_round(rng.unit() * 0.1))
                .take(groups)
                .collect(),
        }
    }

    /// `expert`'s output rows for activation `act`.
    fn reference(&self, expert: u32, act: &[f64]) -> Vec<f64> {
        let words_per_row = to_usize(self.in_f >> WORD_SHIFT);
        let groups_per_row = to_usize(self.in_f >> GROUP_SHIFT);
        let out = to_usize(self.out_f);
        let first_row = to_usize(expert) * out;
        (first_row..first_row + out)
            .map(|row| {
                let words = &self.w_q[row * words_per_row..(row + 1) * words_per_row];
                let sb = |g: usize| {
                    let i = row * groups_per_row + g;
                    (f64::from(self.scales[i]), f64::from(self.biases[i]))
                };
                affine_row_dot(words, sb, act)
            })
            .collect()
    }

    fn slot_arena(&self) -> SlotArena {
        let w_words = to_usize(self.out_f * (self.in_f >> WORD_SHIFT));
        let groups = to_usize(self.out_f * (self.in_f >> GROUP_SHIFT));
        let sb_words = groups.div_ceil(BF16_PER_WORD);
        let stride = w_words + 2 * sb_words;
        let mut words = vec![0u32; stride * to_usize(self.experts)];
        for (e, slot) in words.chunks_exact_mut(stride).enumerate() {
            slot[..w_words].copy_from_slice(&self.w_q[e * w_words..(e + 1) * w_words]);
            for g in 0..groups {
                let shift = 16 * (g % BF16_PER_WORD);
                let word = g >> 1;
                slot[w_words + word] |= bf16_bits(self.scales[e * groups + g]) << shift;
                slot[w_words + sb_words + word] |= bf16_bits(self.biases[e * groups + g]) << shift;
            }
        }
        SlotArena {
            words,
            stride_words: to_u32(stride),
            scales_byte_offset: to_u32(w_words * BYTES_PER_WORD),
            biases_byte_offset: to_u32((w_words + sb_words) * BYTES_PER_WORD),
        }
    }

    fn packed_sb(&self) -> Vec<u32> {
        self.scales
            .iter()
            .zip(self.biases.iter())
            .map(|(&s, &b)| bf16_bits(s) | (bf16_bits(b) << 16))
            .collect()
    }
}

#[test]
fn test_sg16_gather_qmv_matches_reference_flat_and_slot_pool() {
    const EXPERTS: u32 = 6;
    const PICKED: [u32; 4] = [4, 1, 5, 2];
    const TOP_K: u32 = 4;
    let _guard = flm_testkit::gpu::serial_guard();
    let devices = sg16_devices();
    if devices.is_empty() {
        flm_testkit::warn_no_gpu();
        return;
    }
    for dev in devices {
        let device = &dev.device;
        let kernels = get_or_compile_sg16_kernels(device).expect("compile sg16 kernels");
        for (seed, &(out_f, in_f)) in
            (0x6A7_u64..).zip([(512u32, 1536u32), (1536, 512), (37, 64)].iter())
        {
            let problem = ExpertProblem::new(out_f, in_f, EXPERTS, seed);
            let mut rng = Lcg(seed ^ 0x77);
            let act: Vec<f32> = std::iter::repeat_with(|| rng.unit())
                .take(to_usize(in_f))
                .collect();
            let act64 = widen(&act);
            let want: Vec<f64> = PICKED
                .iter()
                .flat_map(|&e| problem.reference(e, &act64))
                .collect();
            let act_buf = upload(device, &act);
            let idx_buf = upload(device, &PICKED);
            let out_len = to_usize(TOP_K * out_f);
            let out_buf = TypedBuffer::<f32>::storage(device.as_ref(), out_len).expect("output");
            let grid = gather_mr16_grid(out_f, TOP_K);

            let w_buf = upload(device, &problem.w_q);
            let psb_buf = upload(device, &problem.packed_sb());
            let flat = GatherQmvParams {
                out_features: out_f,
                in_features: in_f,
                top_k: TOP_K,
                num_experts: EXPERTS,
                slot_stride_words: 0,
                proj_w_offset_words: 0,
                proj_s_offset_bytes: 0,
                proj_b_offset_bytes: 0,
                window_base_slot: FLAT_LAYOUT_WINDOW_BASE_SLOT,
                window_slot_count: FLAT_LAYOUT_WINDOW_SLOT_COUNT,
                overflow_slot_idx: EXPERTS,
            };
            let bindings: [&dyn Binding; 5] = [&act_buf, &idx_buf, &w_buf, &psb_buf, &out_buf];
            run(
                device,
                kernels.gather_qmv.as_ref(),
                grid,
                &bindings,
                bytemuck::bytes_of(&flat),
            );
            let what = format!("{} gather flat {out_f}x{in_f}", dev.name);
            assert_close(&out_buf.read().expect("read output"), &want, &what);

            let arena = problem.slot_arena();
            let arena_buf = upload(device, &arena.words);
            out_buf
                .write(&vec![f32::NAN; out_len])
                .expect("reset output");
            let pooled = GatherQmvParams {
                slot_stride_words: arena.stride_words,
                proj_s_offset_bytes: arena.scales_byte_offset,
                proj_b_offset_bytes: arena.biases_byte_offset,
                window_base_slot: 0,
                window_slot_count: EXPERTS,
                ..flat
            };
            let bindings: [&dyn Binding; 5] =
                [&act_buf, &idx_buf, &arena_buf, &arena_buf, &out_buf];
            run(
                device,
                kernels.gather_qmv.as_ref(),
                grid,
                &bindings,
                bytemuck::bytes_of(&pooled),
            );
            let what = format!("{} gather slot-pool {out_f}x{in_f}", dev.name);
            assert_close(&out_buf.read().expect("read output"), &want, &what);
        }
    }
}

#[test]
fn test_sg16_swiglu_down_proj_matches_reference() {
    const EXPERTS: u32 = 5;
    const PICKED: [u32; 3] = [3, 0, 4];
    const TOP_K: u32 = 3;
    let _guard = flm_testkit::gpu::serial_guard();
    let devices = sg16_devices();
    if devices.is_empty() {
        flm_testkit::warn_no_gpu();
        return;
    }
    let silu = |v: f64| v / (1.0 + (-v).exp());
    for dev in devices {
        let device = &dev.device;
        let kernels = get_or_compile_sg16_kernels(device).expect("compile sg16 kernels");
        for (seed, &(out_f, in_f)) in (0x5A1_u64..).zip([(1536u32, 512u32), (101, 128)].iter()) {
            let problem = ExpertProblem::new(out_f, in_f, EXPERTS, seed);
            let mut rng = Lcg(seed ^ 0xD0);
            let gate: Vec<f32> = std::iter::repeat_with(|| 3.0 * rng.unit())
                .take(to_usize(TOP_K * in_f))
                .collect();
            let up: Vec<f32> = std::iter::repeat_with(|| rng.unit())
                .take(to_usize(TOP_K * in_f))
                .collect();
            let in_len = to_usize(in_f);
            let want: Vec<f64> = PICKED
                .iter()
                .enumerate()
                .flat_map(|(k, &e)| {
                    let act: Vec<f64> = (k * in_len..(k + 1) * in_len)
                        .map(|c| silu(f64::from(gate[c])) * f64::from(up[c]))
                        .collect();
                    problem.reference(e, &act)
                })
                .collect();
            let arena = problem.slot_arena();
            let gate_buf = upload(device, &gate);
            let up_buf = upload(device, &up);
            let idx_buf = upload(device, &PICKED);
            let arena_buf = upload(device, &arena.words);
            let out_buf = TypedBuffer::<f32>::storage(device.as_ref(), to_usize(TOP_K * out_f))
                .expect("output");
            let params = SwigluDownProjParams {
                out_features: out_f,
                in_features: in_f,
                num_experts: EXPERTS,
                slot_stride_words: arena.stride_words,
                proj_w_offset_words: 0,
                proj_s_offset_bytes: arena.scales_byte_offset,
                proj_b_offset_bytes: arena.biases_byte_offset,
                window_base_slot: 0,
                window_slot_count: EXPERTS,
                overflow_slot_idx: EXPERTS,
                swiglu_limit: 0.0,
                reserved_align: 0,
            };
            let bindings: [&dyn Binding; 6] = [
                &gate_buf, &up_buf, &idx_buf, &arena_buf, &arena_buf, &out_buf,
            ];
            run(
                device,
                kernels.swiglu_down_proj.as_ref(),
                gather_mr16_grid(out_f, TOP_K),
                &bindings,
                bytemuck::bytes_of(&params),
            );
            let what = format!("{} swiglu_down_proj {out_f}x{in_f}", dev.name);
            assert_close(&out_buf.read().expect("read output"), &want, &what);
        }
    }
}

#[test]
fn test_registry_decode_kernels_count_as_f32_on_every_backend() {
    let _guard = flm_testkit::gpu::serial_guard();
    let devices = sg16_devices();
    if devices.is_empty() {
        flm_testkit::warn_no_gpu();
        return;
    }
    for dev in devices {
        let reg = flm_ops::registry::KernelRegistry::new(Arc::clone(&dev.device))
            .expect("build kernel registry");
        for kernel in [
            reg.qmv_4bit.as_ref(),
            reg.rmsnorm_qmv.as_ref(),
            reg.gather_qmv_4bit.as_ref(),
            reg.swiglu_down_proj.as_ref(),
        ] {
            assert!(
                kernel_reads_f32_input(kernel),
                "{}: registry kernel {} must count as reading f32 activations \
                 (embedded SPIR-V carries no reflected binding types)",
                dev.name,
                kernel.id().as_str()
            );
        }
    }
}

#[test]
fn test_sg32_moe_row_cluster_matches_reference() {
    const EXPERTS: u32 = 6;
    const PICKED: [u32; 4] = [4, 1, 5, 2];
    const TOP_K: u32 = 4;
    let _guard = flm_testkit::gpu::serial_guard();
    let devices: Vec<_> = flm_testkit::gpu::devices_under_test()
        .into_iter()
        .filter(|d| d.name != flm_testkit::gpu::DEVICE_NAME_CPU)
        .filter(|d| device_supports_sg32_mr_rows(d.device.caps()))
        .collect();
    if devices.is_empty() {
        flm_testkit::warn_no_gpu();
        return;
    }
    let silu = |v: f64| v / (1.0 + (-v).exp());
    for dev in devices {
        let device = &dev.device;
        let kernels = compile_moe_mr_pair(device.as_ref(), ROW_LANES_SG32)
            .expect("compile sg32 moe_mr16 pair");
        assert_eq!(kernels.gather_qmv.id(), ID_GATHER_QMV_4BIT_MR16);
        assert_eq!(kernels.swiglu_down_proj.id(), ID_SWIGLU_DOWN_PROJ_MR16);

        for (seed, &(out_f, in_f)) in
            (0x32A7_u64..).zip([(512u32, 1536u32), (1536, 512), (37, 64)].iter())
        {
            let problem = ExpertProblem::new(out_f, in_f, EXPERTS, seed);
            let mut rng = Lcg(seed ^ 0x55);
            let act: Vec<f32> = std::iter::repeat_with(|| rng.unit())
                .take(to_usize(in_f))
                .collect();
            let act64 = widen(&act);
            let want: Vec<f64> = PICKED
                .iter()
                .flat_map(|&e| problem.reference(e, &act64))
                .collect();
            let arena = problem.slot_arena();
            let act_buf = upload(device, &act);
            let idx_buf = upload(device, &PICKED);
            let arena_buf = upload(device, &arena.words);
            let out_buf =
                TypedBuffer::<f32>::storage(device.as_ref(), to_usize(TOP_K * out_f)).expect("out");
            let pooled = GatherQmvParams {
                out_features: out_f,
                in_features: in_f,
                top_k: TOP_K,
                num_experts: EXPERTS,
                slot_stride_words: arena.stride_words,
                proj_w_offset_words: 0,
                proj_s_offset_bytes: arena.scales_byte_offset,
                proj_b_offset_bytes: arena.biases_byte_offset,
                window_base_slot: 0,
                window_slot_count: EXPERTS,
                overflow_slot_idx: EXPERTS,
            };
            let bindings: [&dyn Binding; 5] =
                [&act_buf, &idx_buf, &arena_buf, &arena_buf, &out_buf];
            run(
                device,
                kernels.gather_qmv.as_ref(),
                gather_mr16_grid(out_f, TOP_K),
                &bindings,
                bytemuck::bytes_of(&pooled),
            );
            assert_close(
                &out_buf.read().expect("read"),
                &want,
                &format!("{} sg32 gather {out_f}x{in_f}", dev.name),
            );
        }

        for (seed, &(out_f, in_f)) in (0x3251_u64..).zip([(1536u32, 512u32), (101, 128)].iter()) {
            let problem = ExpertProblem::new(out_f, in_f, EXPERTS, seed);
            let mut rng = Lcg(seed ^ 0xCC);
            let gate: Vec<f32> = std::iter::repeat_with(|| 3.0 * rng.unit())
                .take(to_usize(TOP_K * in_f))
                .collect();
            let up: Vec<f32> = std::iter::repeat_with(|| rng.unit())
                .take(to_usize(TOP_K * in_f))
                .collect();
            let in_len = to_usize(in_f);
            let want: Vec<f64> = PICKED
                .iter()
                .enumerate()
                .flat_map(|(k, &e)| {
                    let act: Vec<f64> = (k * in_len..(k + 1) * in_len)
                        .map(|c| silu(f64::from(gate[c])) * f64::from(up[c]))
                        .collect();
                    problem.reference(e, &act)
                })
                .collect();
            let arena = problem.slot_arena();
            let gate_buf = upload(device, &gate);
            let up_buf = upload(device, &up);
            let idx_buf = upload(device, &PICKED);
            let arena_buf = upload(device, &arena.words);
            let out_buf =
                TypedBuffer::<f32>::storage(device.as_ref(), to_usize(TOP_K * out_f)).expect("out");
            let params = SwigluDownProjParams {
                out_features: out_f,
                in_features: in_f,
                num_experts: EXPERTS,
                slot_stride_words: arena.stride_words,
                proj_w_offset_words: 0,
                proj_s_offset_bytes: arena.scales_byte_offset,
                proj_b_offset_bytes: arena.biases_byte_offset,
                window_base_slot: 0,
                window_slot_count: EXPERTS,
                overflow_slot_idx: EXPERTS,
                swiglu_limit: 0.0,
                reserved_align: 0,
            };
            let bindings: [&dyn Binding; 6] = [
                &gate_buf, &up_buf, &idx_buf, &arena_buf, &arena_buf, &out_buf,
            ];
            run(
                device,
                kernels.swiglu_down_proj.as_ref(),
                gather_mr16_grid(out_f, TOP_K),
                &bindings,
                bytemuck::bytes_of(&params),
            );
            assert_close(
                &out_buf.read().expect("read"),
                &want,
                &format!("{} sg32 swiglu_down {out_f}x{in_f}", dev.name),
            );
        }
    }
}

#[test]
fn test_moe_combine_residual_params_decode_layout_and_flags() {
    use flm_ops::kernels::moe::{
        MOE_COMBINE_RESIDUAL_FLAG_GUARD, MOE_COMBINE_RESIDUAL_FLAG_SHARED, MoeCombineResidualParams,
    };
    // Eight 4-byte words, matching the WGSL push-constant struct.
    assert_eq!(size_of::<MoeCombineResidualParams>(), 32);

    let plain = MoeCombineResidualParams::decode(8, 1536, false, None);
    assert_eq!(
        (plain.total_tokens, plain.top_k, plain.hidden_dim),
        (1, 8, 1536)
    );
    assert_eq!(plain.flags, 0);
    assert_eq!(plain.clip_alpha.to_bits(), 0.0f32.to_bits());
    assert_eq!((plain.perm_lo, plain.perm_hi, plain.has_perm), (0, 0, 0));

    let guarded = MoeCombineResidualParams::decode(8, 1536, true, Some(64.0));
    assert_eq!(
        guarded.flags,
        MOE_COMBINE_RESIDUAL_FLAG_SHARED | MOE_COMBINE_RESIDUAL_FLAG_GUARD
    );
    assert_eq!(guarded.clip_alpha.to_bits(), 64.0f32.to_bits());

    let nan_only = MoeCombineResidualParams::decode(8, 1536, false, Some(0.0));
    assert_eq!(nan_only.flags, MOE_COMBINE_RESIDUAL_FLAG_GUARD);

    let permuted = guarded.with_permutation(0x7654_3210, 0xFEDC_BA98);
    assert_eq!(
        (permuted.perm_lo, permuted.perm_hi, permuted.has_perm),
        (0x7654_3210, 0xFEDC_BA98, 1)
    );
    assert_eq!(permuted.flags, guarded.flags);
}

#[test]
fn test_moe_combine_residual_zero_ulp_and_clip_nan_parity() {
    const HIDDEN_DIM: u32 = 300;
    const TOP_K: u32 = 8;
    const CLIP_ALPHA: f32 = 64.0;
    const PERM: [usize; 8] = [5, 0, 7, 2, 6, 1, 4, 3];
    let _guard = flm_testkit::gpu::serial_guard();
    let devices: Vec<_> = flm_testkit::gpu::devices_under_test()
        .into_iter()
        .filter(|d| d.name != flm_testkit::gpu::DEVICE_NAME_CPU)
        .collect();
    if devices.is_empty() {
        flm_testkit::warn_no_gpu();
        return;
    }
    let mut perm_lo = 0u32;
    for (k, &src_k) in PERM.iter().enumerate() {
        perm_lo |= to_u32(src_k) << (k * 4);
    }
    for dev in devices {
        let device = &dev.device;
        let reg = flm_ops::registry::KernelRegistry::new(Arc::clone(device))
            .expect("build kernel registry");
        let kernel = get_or_compile_moe_combine_residual_kernel(device, flm_common::DType::F32)
            .expect("compile moe_combine_residual");
        assert_eq!(kernel.id(), ID_MOE_COMBINE_RESIDUAL);

        let mut rng = Lcg(0x0C04_B1AE);
        let h_len = to_usize(HIDDEN_DIM);
        let exp_out: Vec<f32> = std::iter::repeat_with(|| rng.unit())
            .take(to_usize(TOP_K * HIDDEN_DIM))
            .collect();
        let weights: Vec<f32> = std::iter::repeat_with(|| (rng.unit() + 1.0) * 0.125)
            .take(to_usize(TOP_K))
            .collect();
        let shared: Vec<f32> = std::iter::repeat_with(|| rng.unit()).take(h_len).collect();
        let mut h_init: Vec<f32> = std::iter::repeat_with(|| rng.unit()).take(h_len).collect();
        h_init[7] = f32::NAN;
        h_init[42] = 100.0;
        h_init[99] = -100.0;
        // Exercise the `w == 0` skip of the routed sum.
        let mut weights = weights;
        weights[3] = 0.0;

        let exp_buf = upload(device, &exp_out);
        let w_buf = upload(device, &weights);
        let shared_buf = upload(device, &shared);
        let dummy_buf = upload(device, &[0.0f32; 4]);
        let grid = Dispatch::linear(HIDDEN_DIM.div_ceil(MOE_COMBINE_WORKGROUP_SIZE));
        let elem_grid = Dispatch::linear(
            HIDDEN_DIM.div_ceil(flm_ops::kernels::elementwise::ELEMENTWISE_WORKGROUP_SIZE),
        );

        // `(guard, expected fires)`: disabled, NaN-only, NaN + `±CLIP_ALPHA` clamp.
        let guards = [(None, 0u32), (Some(0.0f32), 1), (Some(CLIP_ALPHA), 3)];
        for ((has_shared, has_perm), (guard, want_fires)) in
            [(false, false), (true, false), (true, true)]
                .into_iter()
                .flat_map(|sp| guards.into_iter().map(move |g| (sp, g)))
        {
            let h_buf = upload(device, &h_init);
            let fire_buf = upload(device, &[0u32]);
            let mut params = flm_ops::kernels::moe::MoeCombineResidualParams::decode(
                TOP_K, HIDDEN_DIM, has_shared, guard,
            );
            if has_perm {
                params = params.with_permutation(perm_lo, 0);
            }
            let bindings: [&dyn Binding; 5] = [&exp_buf, &w_buf, &shared_buf, &h_buf, &fire_buf];
            run(
                device,
                kernel.as_ref(),
                grid,
                &bindings,
                bytemuck::bytes_of(&params),
            );
            let got = h_buf.read().expect("read inout_h");
            let fires = fire_buf.read().expect("read fire_counter")[0];
            let what = format!(
                "{} (has_shared={has_shared}, has_perm={has_perm}, guard={guard:?})",
                dev.name
            );
            assert_eq!(fires, want_fires, "{what}: Trap T1 fires");

            // Unfused reference: moe_combine -> add -> [clip_nan_guard_inplace].
            let mlp_ref_buf = upload(device, &shared);
            let h_ref_buf = upload(device, &h_init);
            let fire_ref_buf = upload(device, &[0u32]);
            let combine_params = flm_ops::kernels::moe::MoeCombineParams {
                total_tokens: 1,
                top_k: TOP_K,
                hidden_dim: HIDDEN_DIM,
                add_to_output: u32::from(has_shared),
                use_shared_gate: 0,
                pad0: params.perm_lo,
                pad1: params.perm_hi,
                pad2: params.has_perm,
            };
            let add_params = flm_ops::kernels::elementwise::ElementwiseParams {
                num_elements: HIDDEN_DIM,
                alpha: 0.0,
            };
            let mut cmd = CommandStream::recording(Arc::clone(device)).expect("recording stream");
            cmd.dispatch_with(
                reg.moe_combine.as_ref(),
                grid,
                &[&exp_buf, &w_buf, &mlp_ref_buf, &dummy_buf, &dummy_buf],
                bytemuck::bytes_of(&combine_params),
            )
            .expect("moe_combine");
            cmd.barrier_compute().expect("barrier");
            cmd.dispatch_with(
                reg.add.as_ref(),
                elem_grid,
                &[&mlp_ref_buf, &h_ref_buf],
                bytemuck::bytes_of(&add_params),
            )
            .expect("add");
            if let Some(alpha) = guard {
                let clip_params = flm_ops::kernels::elementwise::ElementwiseParams {
                    num_elements: HIDDEN_DIM,
                    alpha,
                };
                cmd.barrier_compute().expect("barrier");
                cmd.dispatch_with(
                    reg.clip_nan_guard_inplace.as_ref(),
                    elem_grid,
                    &[&h_ref_buf, &fire_ref_buf],
                    bytemuck::bytes_of(&clip_params),
                )
                .expect("clip_nan_guard_inplace");
            }
            cmd.submit_and_wait().expect("submit unfused");
            let unfused = h_ref_buf.read().expect("read h_ref");
            let unfused_fires = fire_ref_buf.read().expect("read fire_ref")[0];
            assert_eq!(fires, unfused_fires, "{what}: fused vs unfused fires");

            for dim in 0..h_len {
                if unfused[dim].is_nan() {
                    assert!(got[dim].is_nan(), "{what}: dim {dim} must stay NaN");
                    continue;
                }
                assert_eq!(
                    got[dim].to_bits(),
                    unfused[dim].to_bits(),
                    "{what}: zero-ULP GPU mismatch vs unfused at dim {dim}: got {} unfused {}",
                    got[dim],
                    unfused[dim],
                );
                let mut acc = 0.0f64;
                for k in 0..to_usize(TOP_K) {
                    let w = f64::from(weights[k]);
                    if w != 0.0 {
                        let src_k = if has_perm { PERM[k] } else { k };
                        acc += w * f64::from(exp_out[src_k * h_len + dim]);
                    }
                }
                let mlp_val = if has_shared {
                    f64::from(shared[dim]) + acc
                } else {
                    acc
                };
                let v = f64::from(h_init[dim]) + mlp_val;
                let want = match guard {
                    Some(_) if v.is_nan() => 0.0,
                    Some(alpha) if alpha > 0.0 => v.clamp(-f64::from(alpha), f64::from(alpha)),
                    _ => v,
                };
                assert!(
                    (f64::from(got[dim]) - want).abs() < 1e-5,
                    "{what}: f64 reference mismatch at dim {dim}: got {} want {want}",
                    got[dim],
                );
            }
        }
    }
}
