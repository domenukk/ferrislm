use std::sync::Mutex;

use fast_rands::{Rand, RomuDuoJrRand};
use gpu_compute::{
    BufferDesc, BufferRef, CommandRecorder, Dispatch, ReadbackTicket, Stage, Submission,
    buffer::DeviceBuffer,
};

use super::*;
use crate::kernels::gemm::{GemmCpuInputs, gemm_cpu};

type DevRes<T> = std::result::Result<T, DeviceError>;
const TEST_RNG_SEED: u64 = 0x172A_2001;
const SPIRV_MMA_PARITY_TOL: f32 = 2e-3;
const WGSL_PARITY_TOL: f32 = 1e-5;

fn conv_u(v: u32) -> Result<usize> {
    usize::try_from(v).map_err(|e| Error::Compute(e.to_string()))
}
fn at<T: Copy>(s: &[T], i: usize) -> Result<T> {
    s.get(i)
        .copied()
        .ok_or_else(|| Error::Compute("oob".to_owned()))
}

fn eval_spirv_f16_qmm(
    words: &[u32],
    sg_size: u32,
    (rows_m, cols_n, depth_k, gs): (usize, usize, usize, usize),
    (act, w_q, scales, biases): (&[f32], &[u32], &[f32], &[f32]),
    out: &mut [f32],
) -> Result<()> {
    validate_coop_matrix_spirv_words(words, sg_size).map_err(Error::Compute)?;
    let mut consts = vec![0u32; conv_u(at(words, 3)?)?];
    let (mut k_id, mut m_id, mut s_id, mut idx) = (0usize, 0usize, 0usize, 5usize);
    while let Some(&hdr) = words.get(idx) {
        let (wc, op) = (conv_u(hdr >> 16)?, hdr & 0xFFFF);
        let ops = words
            .get(idx + 1..idx + wc)
            .ok_or_else(|| Error::Compute("bad spv".to_owned()))?;
        if op == OP_CONSTANT
            && let (Some(&id), Some(&v)) = (ops.get(1), ops.get(2))
        {
            if let Some(slot) = consts.get_mut(conv_u(id)?) {
                *slot = v;
            }
        } else if op == OP_I_ADD && ops.get(1) == Some(&90) {
            k_id = conv_u(at(ops, 3)?)?;
        } else if op == OP_BITWISE_AND {
            m_id = conv_u(at(ops, 3)?)?;
        } else if op == OP_I_MUL && ops.get(1) == Some(&121) {
            s_id = conv_u(at(ops, 3)?)?;
        }
        idx += wc;
    }
    let (k_step, mask, shift_mul) = (
        conv_u(at(&consts, k_id)?)?,
        at(&consts, m_id)?,
        conv_u(at(&consts, s_id)?)?,
    );
    if k_step != COOP_MATRIX_TILE_K {
        return Err(Error::Compute(format!("unexpected K-loop step {k_step}")));
    }
    let (w_row, g_row) = (depth_k.div_euclid(NIBBLES_PER_U32), depth_k.div_euclid(gs));
    out.fill(0.0);
    for tr in (0..rows_m).step_by(COOP_MATRIX_TILE_M) {
        for tc in (0..cols_n).step_by(COOP_MATRIX_TILE_N) {
            let mut acc = [[0.0f32; 16]; 16];
            for kb in (0..depth_k).step_by(k_step) {
                for gk in kb..kb + k_step {
                    let (gi, wi, sh) = (gk.div_euclid(gs), gk.div_euclid(8), (gk % 8) * shift_mul);
                    for co in 0..16 {
                        let gn = tc + co;
                        let (sc, bi, word) = (
                            at(scales, gn * g_row + gi)?,
                            at(biases, gn * g_row + gi)?,
                            at(w_q, gn * w_row + wi)?,
                        );
                        let nib = u8::try_from((word >> sh) & mask)
                            .map_err(|e| Error::Compute(e.to_string()))?;
                        let bh = f32::from(half::f16::from_f32(f32::from(nib) * sc + bi));
                        for (ro, a_row) in acc.iter_mut().enumerate() {
                            let av =
                                f32::from(half::f16::from_f32(at(act, (tr + ro) * depth_k + gk)?));
                            if let Some(cell) = a_row.get_mut(co) {
                                *cell += av * bh;
                            }
                        }
                    }
                }
            }
            for (ro, a_row) in acc.iter().enumerate() {
                for (co, &val) in a_row.iter().enumerate() {
                    if let Some(dst) = out.get_mut((tr + ro) * cols_n + tc + co) {
                        *dst = val;
                    }
                }
            }
        }
    }
    Ok(())
}

fn read_buffer_ref_bytes(br: &BufferRef<'_>) -> DevRes<Vec<u8>> {
    let de = |r: String| DeviceError::ExecutionFailed { reason: r };
    let byte_len = if br.len_bytes > 0 {
        br.len_bytes
    } else {
        br.buffer.size_bytes().saturating_sub(br.offset_bytes)
    };
    let mut v = vec![0u8; usize::try_from(byte_len).map_err(|e| de(e.to_string()))?];
    br.buffer.read_bytes(br.offset_bytes, &mut v)?;
    Ok(v)
}

fn eval_packed_spirv_f16_qmm(
    words: &[u32],
    sg_size: u32,
    (rows_m, cols_n, depth_k, gs): (usize, usize, usize, usize),
    (act, w_q, packed_sb): (&[f32], &[u32], &[u32]),
    accumulate: bool,
    out: &mut [f32],
) -> Result<()> {
    validate_coop_matrix_packed_spirv_words(words, sg_size).map_err(Error::Compute)?;
    let (w_row, g_row) = (depth_k.div_euclid(NIBBLES_PER_U32), depth_k.div_euclid(gs));
    if !accumulate {
        out.fill(0.0);
    }
    for tr in (0..rows_m).step_by(COOP_MATRIX_TILE_M) {
        for tc in (0..cols_n).step_by(COOP_MATRIX_TILE_N) {
            let mut acc = [[0.0f32; 16]; 16];
            if accumulate {
                for (ro, a_row) in acc.iter_mut().enumerate() {
                    for (co, cell) in a_row.iter_mut().enumerate() {
                        *cell = at(out, (tr + ro) * cols_n + tc + co)?;
                    }
                }
            }
            for kb in (0..depth_k).step_by(COOP_MATRIX_TILE_K) {
                for gk in kb..kb + COOP_MATRIX_TILE_K {
                    let (gi, wi, sh) = (gk.div_euclid(gs), gk.div_euclid(8), (gk % 8) * 4);
                    for co in 0..16 {
                        let gn = tc + co;
                        let sb = at(packed_sb, gn * g_row + gi)?;
                        let sc = f32::from_bits(sb << 16);
                        let bi = f32::from_bits(sb & 0xFFFF_0000);
                        let word = at(w_q, gn * w_row + wi)?;
                        let nib = u8::try_from((word >> sh) & NIBBLE_MASK)
                            .map_err(|e| Error::Compute(e.to_string()))?;
                        let bh = f32::from(half::f16::from_f32(f32::from(nib) * sc + bi));
                        for (ro, a_row) in acc.iter_mut().enumerate() {
                            let av =
                                f32::from(half::f16::from_f32(at(act, (tr + ro) * depth_k + gk)?));
                            if let Some(cell) = a_row.get_mut(co) {
                                *cell += av * bh;
                            }
                        }
                    }
                }
            }
            for (ro, a_row) in acc.iter().enumerate() {
                for (co, &val) in a_row.iter().enumerate() {
                    if let Some(dst) = out.get_mut((tr + ro) * cols_n + tc + co) {
                        *dst = val;
                    }
                }
            }
        }
    }
    Ok(())
}

fn run_coop_kernel(ck: &CoopMatrixKernel, b: &[BufferRef<'_>], pc: &[u8]) -> DevRes<()> {
    let de = |r: String| DeviceError::ExecutionFailed { reason: r };
    let &[m_u, n_raw, k_u, g_u] =
        bytemuck::try_from_bytes::<[u32; 4]>(pc).map_err(|e| de(e.to_string()))?;
    let m = usize::try_from(m_u).map_err(|e| de(e.to_string()))?;
    let k = usize::try_from(k_u).map_err(|e| de(e.to_string()))?;
    let gs = usize::try_from(g_u).map_err(|e| de(e.to_string()))?;
    if ck.id() == ID_QMM_PACKED {
        let [b0, b1, b2, b3] = b else {
            return Err(de("expected 4 bindings for packed coop kernel".to_owned()));
        };
        let accum = (n_raw & COOP_MATRIX_ACCUM_FLAG_BIT) != 0;
        let n =
            usize::try_from(n_raw & !COOP_MATRIX_ACCUM_FLAG_BIT).map_err(|e| de(e.to_string()))?;
        let (ab, wb, psb) = (
            read_buffer_ref_bytes(b0)?,
            read_buffer_ref_bytes(b1)?,
            read_buffer_ref_bytes(b2)?,
        );
        let mut out_f = if accum {
            let prior = read_buffer_ref_bytes(b3)?;
            bytemuck::cast_slice::<u8, f32>(&prior).to_vec()
        } else {
            vec![0.0f32; m * n]
        };
        eval_packed_spirv_f16_qmm(
            ck.spirv_words(),
            ck.workgroup_size()[0],
            (m, n, k, gs),
            (
                bytemuck::cast_slice(&ab),
                bytemuck::cast_slice(&wb),
                bytemuck::cast_slice(&psb),
            ),
            accum,
            &mut out_f,
        )
        .map_err(|e| de(e.to_string()))?;
        return b3
            .buffer
            .write_bytes(b3.offset_bytes, bytemuck::cast_slice(&out_f));
    }
    let [b0, b1, b2, b3, b4] = b else {
        return Err(de("expected 5 bindings".to_owned()));
    };
    let n = usize::try_from(n_raw).map_err(|e| de(e.to_string()))?;
    let (ab, wb, sb, bb) = (
        read_buffer_ref_bytes(b0)?,
        read_buffer_ref_bytes(b1)?,
        read_buffer_ref_bytes(b2)?,
        read_buffer_ref_bytes(b3)?,
    );
    let mut out_f = vec![0.0f32; m * n];
    let bufs = (
        bytemuck::cast_slice(&ab),
        bytemuck::cast_slice(&wb),
        bytemuck::cast_slice(&sb),
        bytemuck::cast_slice(&bb),
    );
    eval_spirv_f16_qmm(
        ck.spirv_words(),
        ck.workgroup_size()[0],
        (m, n, k, gs),
        bufs,
        &mut out_f,
    )
    .map_err(|e| de(e.to_string()))?;
    b4.buffer
        .write_bytes(b4.offset_bytes, bytemuck::cast_slice(&out_f))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RecordedCoopDispatch {
    id: KernelId,
    binding_count: usize,
    push_words: Vec<u32>,
    grid: Dispatch,
}

#[derive(Debug)]
struct TestCoopDevice {
    inner: crate::CpuDevice,
    caps: DeviceCaps,
    dispatched: Arc<Mutex<Vec<KernelId>>>,
    dispatch_log: Arc<Mutex<Vec<RecordedCoopDispatch>>>,
    spirv_compiles: core::sync::atomic::AtomicUsize,
}

impl TestCoopDevice {
    fn new_with_sg(supports_coop: bool, sg_size: u32) -> Self {
        let mut caps = crate::device::cpu::CPU_DEVICE_CAPS;
        caps.kind_hint = gpu_compute::DeviceKindHint::DiscreteGpu;
        caps.supports_f16 = true;
        caps.supports_cooperative_matrix = supports_coop;
        caps.subgroup.subgroup_size = sg_size;
        caps.subgroup.supports_basic = true;
        caps.subgroup.supports_arithmetic = true;
        Self {
            inner: crate::CpuDevice::new(),
            caps,
            dispatched: Arc::new(Mutex::new(Vec::new())),
            dispatch_log: Arc::new(Mutex::new(Vec::new())),
            spirv_compiles: core::sync::atomic::AtomicUsize::new(0),
        }
    }
    fn new(supports_coop: bool) -> Self {
        Self::new_with_sg(supports_coop, COOP_MATRIX_WORKGROUP_SIZE_X)
    }
    fn spirv_compile_count(&self) -> usize {
        self.spirv_compiles
            .load(core::sync::atomic::Ordering::Relaxed)
    }
    fn take_dispatch_log(&self) -> Result<Vec<RecordedCoopDispatch>> {
        let mut guard = self
            .dispatch_log
            .lock()
            .map_err(|e| Error::Compute(e.to_string()))?;
        Ok(core::mem::take(&mut *guard))
    }
    fn assert_ran(
        &self,
        variant: QmmBackendVariant,
        exp_v: QmmBackendVariant,
        exp_k: KernelId,
    ) -> Result<()> {
        let ran = core::mem::take(
            &mut *self
                .dispatched
                .lock()
                .map_err(|e| Error::Compute(e.to_string()))?,
        );
        assert_eq!((variant, ran), (exp_v, vec![exp_k]));
        Ok(())
    }
}

#[derive(Debug)]
struct TestCoopRecorder {
    inner: Box<dyn CommandRecorder>,
    dispatched: Arc<Mutex<Vec<KernelId>>>,
    dispatch_log: Arc<Mutex<Vec<RecordedCoopDispatch>>>,
}

impl CommandRecorder for TestCoopRecorder {
    fn copy(&mut self, s: BufferRef<'_>, d: BufferRef<'_>) -> DevRes<()> {
        self.inner.copy(s, d)
    }
    fn barrier(&mut self, s: Stage, d: Stage) -> DevRes<()> {
        self.inner.barrier(s, d)
    }
    fn dispatch(
        &mut self,
        k: &dyn ComputeKernel,
        g: Dispatch,
        b: &[BufferRef<'_>],
        pc: &[u8],
    ) -> DevRes<()> {
        self.dispatched
            .lock()
            .map_err(|e| DeviceError::ExecutionFailed {
                reason: e.to_string(),
            })?
            .push(k.id());
        let push_words = match bytemuck::try_cast_slice::<u8, u32>(pc) {
            Ok(words) => words.to_vec(),
            Err(err) => {
                return Err(DeviceError::ExecutionFailed {
                    reason: format!("misaligned push constants: {err}"),
                });
            }
        };
        self.dispatch_log
            .lock()
            .map_err(|e| DeviceError::ExecutionFailed {
                reason: e.to_string(),
            })?
            .push(RecordedCoopDispatch {
                id: k.id(),
                binding_count: b.len(),
                push_words,
                grid: g,
            });
        match k.as_any().downcast_ref::<CoopMatrixKernel>() {
            Some(ck) => run_coop_kernel(ck, b, pc),
            None => self.inner.dispatch(k, g, b, pc),
        }
    }
    fn submit(self: Box<Self>) -> DevRes<Box<dyn Submission>> {
        self.inner.submit()
    }
}

impl ComputeDevice for TestCoopDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn name(&self) -> &'static str {
        "test_coop_device"
    }
    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }
    fn alloc(&self, d: &BufferDesc) -> DevRes<Arc<dyn DeviceBuffer>> {
        self.inner.alloc(d)
    }
    fn compile(&self, spec: &KernelSpec<'_>) -> DevRes<Arc<dyn ComputeKernel>> {
        if let KernelSource::Spirv {
            words,
            workgroup_size: ws,
            push_constant_size: pcs,
            ..
        } = &spec.source
        {
            self.spirv_compiles
                .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            if spec.id == ID_QMM_PACKED {
                validate_coop_matrix_packed_spirv_words(words, ws[0]).map_err(|reason| {
                    DeviceError::CompilationFailed {
                        id: spec.id,
                        reason,
                    }
                })?;
                return Ok(Arc::new(CoopMatrixKernel {
                    id: spec.id,
                    workgroup_size: *ws,
                    push_constant_size: *pcs,
                    spirv_words: (*words).to_vec(),
                }));
            }
            CoopMatrixQmmProvider::new().compile(spec.id, spec)
        } else {
            self.inner.compile(spec)
        }
    }
    fn recorder(&self) -> DevRes<Box<dyn CommandRecorder>> {
        Ok(Box::new(TestCoopRecorder {
            inner: self.inner.recorder()?,
            dispatched: Arc::clone(&self.dispatched),
            dispatch_log: Arc::clone(&self.dispatch_log),
        }))
    }
    fn enqueue_read(&self, b: &dyn DeviceBuffer, o: usize, l: usize) -> DevRes<ReadbackTicket> {
        self.inner.enqueue_read(b, o, l)
    }
    fn poll_read(&self, t: ReadbackTicket) -> DevRes<Option<Vec<u8>>> {
        self.inner.poll_read(t)
    }
}

#[test]
fn test_complete_spirv_validation_and_hardware_capability_enforcement() -> Result<()> {
    let p = CoopMatrixQmmProvider::new();
    for sg_size in [16u32, 32u32, 64u32] {
        let words_sg = build_coop_matrix_qmm_spirv_words(sg_size);
        validate_coop_matrix_spirv_words(&words_sg, sg_size).map_err(Error::Compute)?;
        let wg_sg = [sg_size, 1, 1];
        let spec_sg = KernelSpec::from_spirv(ID_QMM, &words_sg, &COOP_MATRIX_GEMM_BINDINGS, wg_sg)
            .with_entry_point(COOP_MATRIX_ENTRY_POINT)
            .with_push_constant_size(COOP_MATRIX_PUSH_CONSTANT_BYTES);
        let ck_sg = p
            .compile(ID_QMM, &spec_sg)
            .map_err(|e| Error::Compute(e.to_string()))?;
        assert_eq!((ck_sg.id(), ck_sg.workgroup_size()), (ID_QMM, wg_sg));

        let dev_sg = TestCoopDevice::new_with_sg(true, sg_size);
        assert!(CoopMatrixQmmProvider::is_hardware_supported(&dev_sg));
        let compiled_sg = p.compile_for_device(&dev_sg)?;
        assert_eq!(compiled_sg.workgroup_size(), wg_sg);
    }

    for bad_sg in [0u32, 1, 8, 48, 128] {
        let bad_dev = TestCoopDevice::new_with_sg(true, bad_sg);
        assert!(!CoopMatrixQmmProvider::is_hardware_supported(&bad_dev));
        assert!(p.compile_for_device(&bad_dev).is_err());
        let bad_words = build_coop_matrix_qmm_spirv_words(bad_sg);
        assert!(validate_coop_matrix_spirv_words(&bad_words, bad_sg).is_err());
    }

    let words = build_coop_matrix_qmm_spirv_words(COOP_MATRIX_WORKGROUP_SIZE_X);
    let wg = [COOP_MATRIX_WORKGROUP_SIZE_X, 1, 1];
    assert!(validate_coop_matrix_spirv_words(&words, 64).is_err());

    let (mut stub, mut idx, mut null_id) = (words.clone(), 5usize, 0u32);
    while let Some(&hdr) = stub.get(idx) {
        let (wc, op) = (conv_u(hdr >> 16)?, hdr & 0xFFFF);
        if op == OP_CONSTANT_NULL {
            null_id = at(&stub, idx + 2)?;
        } else if op == OP_COOPERATIVE_MATRIX_MUL_ADD_KHR
            && let Some(b_op) = stub.get_mut(idx + 4)
        {
            *b_op = null_id;
        }
        idx += wc;
    }
    assert!(validate_coop_matrix_spirv_words(&stub, COOP_MATRIX_WORKGROUP_SIZE_X).is_err());
    let trunc = words
        .get(..12)
        .ok_or_else(|| Error::Compute("short".to_owned()))?;
    let bad = KernelSpec::from_spirv(ID_QMM, trunc, &COOP_MATRIX_GEMM_BINDINGS, wg);
    assert!(matches!(
        p.compile(ID_QMM, &bad),
        Err(DeviceError::CompilationFailed { .. })
    ));
    assert!(matches!(
        p.compile_for_device(&crate::CpuDevice::new()),
        Err(Error::Compute(_))
    ));
    Ok(())
}

#[test]
fn test_spirv_k_loop_execution_and_accurate_telemetry_variants() -> Result<()> {
    use flm_common::Shape;

    use crate::{
        kernels::gemm::{ID_GEMM, ID_GEMM_BIAS},
        tensor::GpuTensor,
    };
    let mut rng = RomuDuoJrRand::with_seed(TEST_RNG_SEED);
    let (m, n, k, gs, w_row, g_row) = (32usize, 32usize, 64usize, 64usize, 8usize, 1usize);
    let mut gf = |len: usize, lo: f32, st: f32, mv: u64| -> Vec<f32> {
        (0..len)
            .map(|i| {
                let v = (rng.next() ^ (i as u64)) % mv;
                let [b0, b1, ..] = v.to_le_bytes();
                lo + f32::from(u16::from_le_bytes([b0, b1])) * st
            })
            .collect()
    };
    let (act, sc, bi) = (
        gf(m * k, -0.5, 0.001, 1000),
        gf(n * g_row, 0.01, 0.0001, 400),
        gf(n * g_row, -0.1, 0.001, 200),
    );
    let wq: Vec<u32> = (0..(n * w_row))
        .map(|i| {
            let [r0, r1, r2, r3, ..] = rng.next().to_le_bytes();
            let [i0, i1, i2, i3, ..] = (i as u64).to_le_bytes();
            u32::from_le_bytes([r0 ^ i0, r1 ^ i1, r2 ^ i2, r3 ^ i3])
        })
        .collect();
    let pb: Vec<f32> = (0..n)
        .map(|i| f32::from((i as u64).to_le_bytes()[0]) * 0.05)
        .collect();
    let mut cpu = vec![0.0f32; m * n];
    gemm_cpu(&mut GemmCpuInputs {
        a: &act,
        w_q: &wq,
        scales: &sc,
        biases: &bi,
        proj_bias: None,
        m,
        n,
        k,
        out_c: &mut cpu,
    })?;

    let cd = Arc::new(TestCoopDevice::new(true));
    let dev: Arc<dyn ComputeDevice> = Arc::<TestCoopDevice>::clone(&cd);
    let mut out = vec![0.0f32; m * n];
    let vc = execute_coop_matrix_qmm_on_device(
        Arc::clone(&dev),
        &act,
        &wq,
        &sc,
        &bi,
        (m, n, k, gs),
        &mut out,
    )?;
    cd.assert_ran(vc, QmmBackendVariant::VulkanCooperativeMatrix, ID_QMM)?;
    assert!(
        out.iter()
            .zip(&cpu)
            .all(|(&x, &y)| (x - y).abs() <= SPIRV_MMA_PARITY_TOL)
    );

    let mut reg = crate::registry::KernelRegistry::new_for_device(Arc::clone(&dev))?;
    let mk = |sh: [usize; 2], s: &[f32]| GpuTensor::from_f32(Arc::clone(&dev), Shape::from(sh), s);
    let (a_g, s_g, b_g) = (
        mk([m, k], &act)?,
        mk([n, g_row], &sc)?,
        mk([n, g_row], &bi)?,
    );
    let pb_g = GpuTensor::from_f32(Arc::clone(&dev), Shape::from([n]), &pb)?;
    let w_g = GpuTensor::from_u32(Arc::clone(&dev), Shape::from([n, w_row]), &wq)?;
    let out_g = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([m, n]))?;
    let gt = |bias| GemmTensors {
        a: &a_g,
        w_q: &w_g,
        scales: &s_g,
        biases: &b_g,
        out_c: &out_g,
        proj_bias: bias,
    };

    let vb = dispatch_coop_matrix_or_fallback_qmm(dev.as_ref(), &reg, &gt(Some(&pb_g)), m, n, k)?;
    cd.assert_ran(vb, QmmBackendVariant::HandTiledWgsl, ID_GEMM_BIAS)?;
    let a20 = act
        .get(..20 * k)
        .ok_or_else(|| Error::InvalidShape("a20".to_owned()))?;
    let o20 = out
        .get_mut(..20 * n)
        .ok_or_else(|| Error::InvalidShape("o20".to_owned()))?;
    let vu = execute_coop_matrix_qmm_on_device(
        Arc::clone(&dev),
        a20,
        &wq,
        &sc,
        &bi,
        (20, n, k, gs),
        o20,
    )?;
    cd.assert_ran(vu, QmmBackendVariant::HandTiledWgsl, ID_GEMM)?;

    reg.disable_kernel("qmm_4bit");
    let vd = dispatch_coop_matrix_or_fallback_qmm(dev.as_ref(), &reg, &gt(None), m, n, k)?;
    cd.assert_ran(vd, QmmBackendVariant::HandTiledWgsl, ID_GEMM)?;
    assert!(
        out_g
            .read_f32()?
            .iter()
            .zip(&cpu)
            .all(|(&x, &y)| (x - y).abs() <= WGSL_PARITY_TOL)
    );

    let fd = Arc::new(TestCoopDevice::new(false));
    let f_dev: Arc<dyn ComputeDevice> = Arc::<TestCoopDevice>::clone(&fd);
    let vf =
        execute_coop_matrix_qmm_on_device(f_dev, &act, &wq, &sc, &bi, (m, n, k, gs), &mut out)?;
    fd.assert_ran(vf, QmmBackendVariant::HandTiledWgsl, ID_GEMM)
}

#[test]
fn test_record_coop_matrix_qmm_device_cache_reuses_kernel_without_recompile() -> Result<()> {
    use flm_common::Shape;

    use crate::tensor::GpuTensor;

    const REPEAT_RECORDS: usize = 4;
    let (m, n, k, w_row, g_row) = (32usize, 32usize, 64usize, 8usize, 1usize);
    let cd1 = Arc::new(TestCoopDevice::new(true));
    let dev1: Arc<dyn ComputeDevice> = Arc::<TestCoopDevice>::clone(&cd1);
    let k_first = get_or_compile_coop_matrix_kernel(&dev1)?;
    let k_second = get_or_compile_coop_matrix_kernel(&dev1)?;
    assert!(Arc::ptr_eq(&k_first, &k_second));
    assert_eq!(cd1.spirv_compile_count(), 1);
    let weak_k = Arc::downgrade(&k_first);

    let reg = crate::registry::KernelRegistry::new_for_device(Arc::clone(&dev1))?;
    let a_g = GpuTensor::from_f32(Arc::clone(&dev1), Shape::from([m, k]), &vec![0.1f32; m * k])?;
    let w_g = GpuTensor::from_u32(
        Arc::clone(&dev1),
        Shape::from([n, w_row]),
        &vec![0x3210_7654u32; n * w_row],
    )?;
    let s_g = GpuTensor::from_f32(
        Arc::clone(&dev1),
        Shape::from([n, g_row]),
        &vec![0.02f32; n * g_row],
    )?;
    let b_g = GpuTensor::from_f32(
        Arc::clone(&dev1),
        Shape::from([n, g_row]),
        &vec![-0.05f32; n * g_row],
    )?;
    let out_g = GpuTensor::alloc_f32(Arc::clone(&dev1), Shape::from([m, n]))?;
    let tensors = GemmTensors {
        a: &a_g,
        w_q: &w_g,
        scales: &s_g,
        biases: &b_g,
        out_c: &out_g,
        proj_bias: None,
    };
    let mut stream = gpu_compute::CommandStream::recording(Arc::clone(&dev1))
        .map_err(|e| crate::kernels::device_error(&e))?;
    for _ in 0..REPEAT_RECORDS {
        let v = record_coop_matrix_or_fallback_qmm(&mut stream, &reg, &tensors, m, n, k)?;
        assert_eq!(v, QmmBackendVariant::VulkanCooperativeMatrix);
    }
    stream
        .submit_and_wait()
        .map_err(|e| crate::kernels::device_error(&e))?;
    assert_eq!(cd1.spirv_compile_count(), 1);
    let ran = core::mem::take(
        &mut *cd1
            .dispatched
            .lock()
            .map_err(|e| Error::Compute(e.to_string()))?,
    );
    assert_eq!(ran, vec![ID_QMM; REPEAT_RECORDS]);

    drop((stream, out_g, b_g, s_g, w_g, a_g, reg));
    drop((k_first, k_second, dev1, cd1));

    let cd2 = Arc::new(TestCoopDevice::new(true));
    let dev2: Arc<dyn ComputeDevice> = Arc::<TestCoopDevice>::clone(&cd2);
    let k_fresh = get_or_compile_coop_matrix_kernel(&dev2)?;
    assert_eq!(weak_k.strong_count(), 0);
    assert_eq!(cd2.spirv_compile_count(), 1);
    assert!(Arc::ptr_eq(
        &k_fresh,
        &get_or_compile_coop_matrix_kernel(&dev2)?
    ));
    assert_eq!(cd2.spirv_compile_count(), 1);
    Ok(())
}

#[test]
fn test_packed_bf16x2_accum_spirv_validation_across_subgroup_sizes() -> Result<()> {
    for sg_size in [16u32, 32u32, 64u32] {
        let words = build_coop_matrix_qmm_packed_spirv_words(sg_size);
        validate_coop_matrix_packed_spirv_words(&words, sg_size).map_err(Error::Compute)?;
        let dev = TestCoopDevice::new_with_sg(true, sg_size);
        assert!(can_record_coop_matrix_packed(&dev, (16, 32, 64, 64)));
        assert!(!can_record_coop_matrix_packed(&dev, (15, 32, 64, 64)));
        assert!(!can_record_coop_matrix_packed(&dev, (16, 30, 64, 64)));
    }
    for bad_sg in [0u32, 8u32, 48u32, 128u32] {
        let bad_words = build_coop_matrix_qmm_packed_spirv_words(bad_sg);
        assert!(validate_coop_matrix_packed_spirv_words(&bad_words, bad_sg).is_err());
        let bad_dev = TestCoopDevice::new_with_sg(true, bad_sg);
        assert!(!can_record_coop_matrix_packed(&bad_dev, (16, 32, 64, 64)));
    }
    let words32 = build_coop_matrix_qmm_packed_spirv_words(32);
    assert!(validate_coop_matrix_packed_spirv_words(&words32, 64).is_err());
    Ok(())
}

fn pack_bf16x2_pair(scale: f32, bias: f32) -> (u32, f32, f32) {
    let sc_hi = scale.to_bits() & 0xFFFF_0000;
    let bi_hi = bias.to_bits() & 0xFFFF_0000;
    let packed = bi_hi | (sc_hi >> 16);
    (packed, f32::from_bits(sc_hi), f32::from_bits(bi_hi))
}

fn coop_buf_from_slice<T: bytemuck::Pod + gpu_compute::ShaderType + Send + Sync + 'static>(
    dev: &dyn ComputeDevice,
    data: &[T],
) -> Result<gpu_compute::TypedBuffer<T>> {
    gpu_compute::TypedBuffer::<T>::storage_with(dev, data.len(), |dst| dst.copy_from_slice(data))
        .map_err(|e| crate::kernels::device_error(&e))
}

struct CoopRuntimeInputs<'a> {
    act: &'a [f32],
    w_q: &'a [u32],
    packed_sb: &'a [u32],
    scales: &'a [f32],
    biases: &'a [f32],
    c_init: &'a [f32],
    cpu_gemm: &'a [f32],
    cpu_accum: &'a [f32],
}

fn verify_coop_bindings_runtime_on_device(
    dev: &Arc<dyn ComputeDevice>,
    (m, n, k, gs): (usize, usize, usize, usize),
    inp: &CoopRuntimeInputs<'_>,
) -> Result<()> {
    let map_dev = |e: DeviceError| crate::kernels::device_error(&e);
    let a_buf = coop_buf_from_slice(dev.as_ref(), inp.act)?;
    let w_buf = coop_buf_from_slice(dev.as_ref(), inp.w_q)?;
    let psb_buf = coop_buf_from_slice(dev.as_ref(), inp.packed_sb)?;
    let sc_buf = coop_buf_from_slice(dev.as_ref(), inp.scales)?;
    let bi_buf = coop_buf_from_slice(dev.as_ref(), inp.biases)?;
    let out_buf = gpu_compute::TypedBuffer::<f32>::storage(dev.as_ref(), m * n).map_err(map_dev)?;

    // 1. PackedBf16x2, accumulate = false
    let mut stream = gpu_compute::CommandStream::recording(Arc::clone(dev)).map_err(map_dev)?;
    record_coop_matrix_packed_bindings(
        &mut stream,
        dev,
        [&a_buf, &w_buf, &psb_buf, &out_buf],
        (m, n, k, gs),
        false,
    )?;
    stream.submit_and_wait().map_err(map_dev)?;
    let mut got = vec![0.0f32; m * n];
    out_buf.read_into(&mut got).map_err(map_dev)?;
    for (&x, &y) in got.iter().zip(inp.cpu_gemm.iter()) {
        assert!(
            (x - y).abs() <= SPIRV_MMA_PARITY_TOL,
            "packed coop accum=false mismatch: got={x} exp={y}"
        );
    }

    // 2. PackedBf16x2, accumulate = true (C_out = C_init + A @ B^T)
    out_buf.write(inp.c_init).map_err(map_dev)?;
    let mut stream = gpu_compute::CommandStream::recording(Arc::clone(dev)).map_err(map_dev)?;
    record_coop_matrix_packed_bindings(
        &mut stream,
        dev,
        [&a_buf, &w_buf, &psb_buf, &out_buf],
        (m, n, k, gs),
        true,
    )?;
    stream.submit_and_wait().map_err(map_dev)?;
    out_buf.read_into(&mut got).map_err(map_dev)?;
    for (&x, &y) in got.iter().zip(inp.cpu_accum.iter()) {
        assert!(
            (x - y).abs() <= SPIRV_MMA_PARITY_TOL,
            "packed coop accum=true mismatch: got={x} exp={y}"
        );
    }

    // 3. SeparateF32, beta = 0
    out_buf.write(inp.c_init).map_err(map_dev)?;
    let mut stream = gpu_compute::CommandStream::recording(Arc::clone(dev)).map_err(map_dev)?;
    record_coop_matrix_separate_bindings(
        &mut stream,
        dev,
        [&a_buf, &w_buf, &sc_buf, &bi_buf, &out_buf],
        (m, n, k, gs),
    )?;
    stream.submit_and_wait().map_err(map_dev)?;
    out_buf.read_into(&mut got).map_err(map_dev)?;
    for (&x, &y) in got.iter().zip(inp.cpu_gemm.iter()) {
        assert!(
            (x - y).abs() <= SPIRV_MMA_PARITY_TOL,
            "separate coop mismatch: got={x} exp={y}"
        );
    }
    Ok(())
}

#[test]
fn test_record_coop_matrix_packed_and_separate_bindings_runtime_and_accumulate() -> Result<()> {
    let mut rng = RomuDuoJrRand::with_seed(TEST_RNG_SEED ^ 0x188D);
    let (m, n, k, gs) = (32usize, 32usize, 64usize, 64usize);
    let (w_row, g_row) = (k.div_euclid(NIBBLES_PER_U32), k.div_euclid(gs));
    let gf = |rng: &mut RomuDuoJrRand, len: usize, lo: f32, st: f32, mv: u64| -> Vec<f32> {
        (0..len)
            .map(|i| {
                let v = (rng.next() ^ (i as u64)) % mv;
                let [b0, b1, ..] = v.to_le_bytes();
                lo + f32::from(u16::from_le_bytes([b0, b1])) * st
            })
            .collect()
    };
    let act = gf(&mut rng, m * k, -0.5, 0.001, 1000);
    let w_q: Vec<u32> = (0..(n * w_row))
        .map(|i| {
            let [r0, r1, r2, r3, ..] = rng.next().to_le_bytes();
            let [i0, i1, i2, i3, ..] = (i as u64).to_le_bytes();
            u32::from_le_bytes([r0 ^ i0, r1 ^ i1, r2 ^ i2, r3 ^ i3])
        })
        .collect();
    let raw_sc = gf(&mut rng, n * g_row, 0.02, 0.0002, 300);
    let raw_bi = gf(&mut rng, n * g_row, -0.1, 0.001, 200);
    let mut packed_sb = Vec::with_capacity(n * g_row);
    let mut scales = Vec::with_capacity(n * g_row);
    let mut biases = Vec::with_capacity(n * g_row);
    for (&s, &b) in raw_sc.iter().zip(raw_bi.iter()) {
        let (p, sr, br) = pack_bf16x2_pair(s, b);
        packed_sb.push(p);
        scales.push(sr);
        biases.push(br);
    }
    let c_init = gf(&mut rng, m * n, 1.25, 0.003, 500);

    let mut cpu_gemm = vec![0.0f32; m * n];
    gemm_cpu(&mut GemmCpuInputs {
        a: &act,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        proj_bias: None,
        m,
        n,
        k,
        out_c: &mut cpu_gemm,
    })?;
    let cpu_accum: Vec<f32> = c_init
        .iter()
        .zip(cpu_gemm.iter())
        .map(|(&c, &g)| c + g)
        .collect();

    let runtime_inp = CoopRuntimeInputs {
        act: &act,
        w_q: &w_q,
        packed_sb: &packed_sb,
        scales: &scales,
        biases: &biases,
        c_init: &c_init,
        cpu_gemm: &cpu_gemm,
        cpu_accum: &cpu_accum,
    };

    for sg_size in [32u32, 64u32] {
        let cd = Arc::new(TestCoopDevice::new_with_sg(true, sg_size));
        let dev: Arc<dyn ComputeDevice> = Arc::<TestCoopDevice>::clone(&cd);
        verify_coop_bindings_runtime_on_device(&dev, (m, n, k, gs), &runtime_inp)?;
        let log = cd.take_dispatch_log()?;
        let [d0, d1, d2] = log.as_slice() else {
            return Err(Error::Compute(format!(
                "expected 3 coop dispatches, got {}",
                log.len()
            )));
        };
        let exp_grid = Dispatch::xy(2, 2);
        assert_eq!(d0.id, ID_QMM_PACKED);
        assert_eq!(d0.binding_count, 4);
        assert_eq!(d0.push_words, vec![32, 32, 64, 64]);
        assert_eq!(d0.grid, exp_grid);
        assert_eq!(d1.id, ID_QMM_PACKED);
        assert_eq!(d1.binding_count, 4);
        assert_eq!(
            d1.push_words,
            vec![32, 32 | COOP_MATRIX_ACCUM_FLAG_BIT, 64, 64]
        );
        assert_eq!(d2.id, ID_QMM);
        assert_eq!(d2.binding_count, 5);
        assert_eq!(d2.push_words, vec![32, 32, 64, 64]);
        assert_eq!(cd.spirv_compile_count(), 2);

        // Verify BindingSlice sub-slice recording + kernel cache hit (0 new compiles).
        let map_dev = |e: DeviceError| crate::kernels::device_error(&e);
        let mut padded_out = vec![-9.0f32; m * n * 2];
        if let Some(dst_tail) = padded_out.get_mut(m * n..) {
            dst_tail.copy_from_slice(&c_init);
        }
        let a_b = coop_buf_from_slice(dev.as_ref(), &act)?;
        let w_b = coop_buf_from_slice(dev.as_ref(), &w_q)?;
        let p_b = coop_buf_from_slice(dev.as_ref(), &packed_sb)?;
        let o_b = coop_buf_from_slice(dev.as_ref(), &padded_out)?;
        let o_slice = gpu_compute::BindingSlice::elements(&o_b, m * n, m * n).map_err(map_dev)?;
        let mut stream =
            gpu_compute::CommandStream::recording(Arc::clone(&dev)).map_err(map_dev)?;
        record_coop_matrix_packed_bindings(
            &mut stream,
            &dev,
            [&a_b, &w_b, &p_b, &o_slice],
            (m, n, k, gs),
            true,
        )?;
        stream.submit_and_wait().map_err(map_dev)?;
        let mut read_padded = vec![0.0f32; m * n * 2];
        o_b.read_into(&mut read_padded).map_err(map_dev)?;
        let (head, tail) = read_padded.split_at(m * n);
        for &untouched in head {
            assert!((untouched - (-9.0f32)).abs() <= f32::EPSILON);
        }
        for (&x, &y) in tail.iter().zip(cpu_accum.iter()) {
            assert!((x - y).abs() <= SPIRV_MMA_PARITY_TOL);
        }
        assert_eq!(cd.spirv_compile_count(), 2);
    }

    // Unsupported device & misaligned dimensions must return typed InvalidShape errors.
    let no_coop: Arc<dyn ComputeDevice> = Arc::new(TestCoopDevice::new(false));
    let map_dev = |e: DeviceError| crate::kernels::device_error(&e);
    let a_b = coop_buf_from_slice(no_coop.as_ref(), &act)?;
    let w_b = coop_buf_from_slice(no_coop.as_ref(), &w_q)?;
    let p_b = coop_buf_from_slice(no_coop.as_ref(), &packed_sb)?;
    let s_b = coop_buf_from_slice(no_coop.as_ref(), &scales)?;
    let b_b = coop_buf_from_slice(no_coop.as_ref(), &biases)?;
    let o_b = gpu_compute::TypedBuffer::<f32>::storage(no_coop.as_ref(), m * n).map_err(map_dev)?;
    let mut stream =
        gpu_compute::CommandStream::recording(Arc::clone(&no_coop)).map_err(map_dev)?;
    assert!(matches!(
        record_coop_matrix_packed_bindings(
            &mut stream,
            &no_coop,
            [&a_b, &w_b, &p_b, &o_b],
            (m, n, k, gs),
            true,
        ),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        record_coop_matrix_separate_bindings(
            &mut stream,
            &no_coop,
            [&a_b, &w_b, &s_b, &b_b, &o_b],
            (m, n, k, gs),
        ),
        Err(Error::InvalidShape(_))
    ));

    // Live hardware device probe across all discovered backends: execute directly when
    // VK_KHR_cooperative_matrix is advertised, or assert explicit rejection on GPUs without it.
    #[cfg(not(target_arch = "wasm32"))]
    for td in flm_testkit::gpu::devices_under_test() {
        let hw_dev = td.device;
        if CoopMatrixQmmProvider::is_hardware_supported(hw_dev.as_ref()) {
            verify_coop_bindings_runtime_on_device(&hw_dev, (m, n, k, gs), &runtime_inp)?;
        } else {
            assert!(!can_record_coop_matrix_packed(
                hw_dev.as_ref(),
                (m, n, k, gs)
            ));
            let va = coop_buf_from_slice(hw_dev.as_ref(), &act)?;
            let vw = coop_buf_from_slice(hw_dev.as_ref(), &w_q)?;
            let vp = coop_buf_from_slice(hw_dev.as_ref(), &packed_sb)?;
            let vs = coop_buf_from_slice(hw_dev.as_ref(), &scales)?;
            let vb = coop_buf_from_slice(hw_dev.as_ref(), &biases)?;
            let vo = gpu_compute::TypedBuffer::<f32>::storage(hw_dev.as_ref(), m * n)
                .map_err(map_dev)?;
            let mut hw_stream =
                gpu_compute::CommandStream::recording(Arc::clone(&hw_dev)).map_err(map_dev)?;
            assert!(matches!(
                record_coop_matrix_packed_bindings(
                    &mut hw_stream,
                    &hw_dev,
                    [&va, &vw, &vp, &vo],
                    (m, n, k, gs),
                    true,
                ),
                Err(Error::InvalidShape(_))
            ));
            assert!(matches!(
                record_coop_matrix_separate_bindings(
                    &mut hw_stream,
                    &hw_dev,
                    [&va, &vw, &vs, &vb, &vo],
                    (m, n, k, gs),
                ),
                Err(Error::InvalidShape(_))
            ));
        }
    }
    Ok(())
}
