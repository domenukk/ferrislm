// verification-level: V5
//! Conformance and dispatch tests for `CpuDevice` in `flm-ops`.
#![cfg(test)]

use flm_ops::{
    CpuDevice,
    kernels::{
        elementwise::{ElementwiseParams, ID_CLIP_NAN_GUARD, ID_SILU, ID_SWIGLU, SwigluParams},
        image_patchify::{
            ID_IMAGE_PATCHIFY_BICUBIC, ImagePatchifyCpuInputs, ImagePatchifyParams,
            ImageResampleFilter, image_patchify_cpu,
        },
        norm::{ID_RMSNORM, NormParams},
        qgemm::{ID_QMV_4BIT, QmvParams},
        rope::{ID_ROPE_INTERLEAVED, RopeParams},
        sampling::{ArgmaxParams, ID_ARGMAX},
    },
};
use gpu_compute::{
    buffer::{BufferDesc, BufferRef},
    device::ComputeDevice,
    dispatch::Dispatch,
    kernel::KernelSpec,
};

#[test]
fn test_cpu_device_conformance_suite() {
    let device = CpuDevice::new();
    gpu_compute::conformance::run_conformance(&device)
        .expect("CpuDevice must pass full gpu-compute conformance suite");
}

#[test]
fn test_cpu_device_silu_dispatch() {
    let device = CpuDevice::new();
    let n = 8usize;
    let n_u32 = u32::try_from(n).unwrap();
    let desc = BufferDesc::storage((n * size_of::<f32>()) as u64);
    let in_buf = device.alloc(&desc).unwrap();
    let out_buf = device.alloc(&desc).unwrap();

    let input_vals = [-2.0f32, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0];
    in_buf
        .write_bytes(0, bytemuck::cast_slice(&input_vals))
        .unwrap();

    let spec = KernelSpec::new(ID_SILU, "");
    let kernel = device.compile(&spec).unwrap();

    let mut recorder = device.recorder().unwrap();
    let in_ref = BufferRef::entire(in_buf.as_ref());
    let out_ref = BufferRef::entire(out_buf.as_ref());

    let params = ElementwiseParams {
        num_elements: n_u32,
        alpha: 0.0,
    };
    recorder
        .dispatch(
            kernel.as_ref(),
            Dispatch::linear(n_u32),
            &[in_ref, out_ref],
            bytemuck::bytes_of(&params),
        )
        .unwrap();

    let mut sub = recorder.submit().unwrap();
    sub.wait().unwrap();

    let mut out_vals = vec![0.0f32; n];
    out_buf
        .read_bytes(0, bytemuck::cast_slice_mut(&mut out_vals))
        .unwrap();

    for (&inp, &out) in input_vals.iter().zip(out_vals.iter()) {
        let expected = inp / (1.0 + (-inp).exp());
        assert!(
            (out - expected).abs() < 1e-6,
            "silu({inp}) = {out}, expected {expected}"
        );
    }
}

#[test]
fn test_cpu_device_swiglu_dispatch() {
    let device = CpuDevice::new();
    let n = 4usize;
    let n_u32 = u32::try_from(n).unwrap();
    let desc = BufferDesc::storage((n * size_of::<f32>()) as u64);
    let gate_buf = device.alloc(&desc).unwrap();
    let up_buf = device.alloc(&desc).unwrap();
    let out_buf = device.alloc(&desc).unwrap();

    let gate_vals = [0.0f32, 1.0, -1.0, 2.0];
    let up_vals = [2.0f32, 3.0, 4.0, 5.0];
    gate_buf
        .write_bytes(0, bytemuck::cast_slice(&gate_vals))
        .unwrap();
    up_buf
        .write_bytes(0, bytemuck::cast_slice(&up_vals))
        .unwrap();

    let spec = KernelSpec::new(ID_SWIGLU, "");
    let kernel = device.compile(&spec).unwrap();

    let mut recorder = device.recorder().unwrap();
    let gate_ref = BufferRef::entire(gate_buf.as_ref());
    let up_ref = BufferRef::entire(up_buf.as_ref());
    let out_ref = BufferRef::entire(out_buf.as_ref());

    let params = SwigluParams {
        num_elements: n_u32,
        mode: 0,
    };
    recorder
        .dispatch(
            kernel.as_ref(),
            Dispatch::linear(n_u32),
            &[gate_ref, up_ref, out_ref],
            bytemuck::bytes_of(&params),
        )
        .unwrap();

    let mut sub = recorder.submit().unwrap();
    sub.wait().unwrap();

    let mut out_vals = vec![0.0f32; n];
    out_buf
        .read_bytes(0, bytemuck::cast_slice_mut(&mut out_vals))
        .unwrap();

    for ((&g, &u), &out) in gate_vals.iter().zip(up_vals.iter()).zip(out_vals.iter()) {
        let silu_g = g / (1.0 + (-g).exp());
        let expected = silu_g * u;
        assert!(
            (out - expected).abs() < 1e-6,
            "swiglu({g}, {u}) = {out}, expected {expected}"
        );
    }
}

#[test]
fn test_cpu_device_rmsnorm_dispatch() {
    let device = CpuDevice::new();
    let hidden_dim = 4usize;
    let desc = BufferDesc::storage((hidden_dim * size_of::<f32>()) as u64);
    let in_buf = device.alloc(&desc).unwrap();
    let weight_buf = device.alloc(&desc).unwrap();
    let out_buf = device.alloc(&desc).unwrap();

    let in_vals = [1.0f32, 2.0, 3.0, 4.0];
    let weight_vals = [1.0f32, 1.0, 1.0, 1.0];
    in_buf
        .write_bytes(0, bytemuck::cast_slice(&in_vals))
        .unwrap();
    weight_buf
        .write_bytes(0, bytemuck::cast_slice(&weight_vals))
        .unwrap();

    let spec = KernelSpec::new(ID_RMSNORM, "");
    let kernel = device.compile(&spec).unwrap();

    let mut recorder = device.recorder().unwrap();
    let in_ref = BufferRef::entire(in_buf.as_ref());
    let weight_ref = BufferRef::entire(weight_buf.as_ref());
    let out_ref = BufferRef::entire(out_buf.as_ref());

    let params = NormParams {
        hidden_dim: u32::try_from(hidden_dim).unwrap(),
        eps: 1e-5,
    };
    recorder
        .dispatch(
            kernel.as_ref(),
            Dispatch::linear(1),
            &[in_ref, weight_ref, out_ref],
            bytemuck::bytes_of(&params),
        )
        .unwrap();

    let mut sub = recorder.submit().unwrap();
    sub.wait().unwrap();

    let mut out_vals = vec![0.0f32; hidden_dim];
    out_buf
        .read_bytes(0, bytemuck::cast_slice_mut(&mut out_vals))
        .unwrap();

    let sum_sq: f32 = in_vals.iter().map(|&x| x * x).sum();
    let rms = (sum_sq / 4.0 + 1e-5).sqrt();
    for (&inp, &out) in in_vals.iter().zip(out_vals.iter()) {
        let expected = inp / rms;
        assert!(
            (out - expected).abs() < 1e-5,
            "rmsnorm: {out} vs expected {expected}"
        );
    }
}

#[test]
fn test_cpu_device_argmax_dispatch() {
    let device = CpuDevice::new();
    let n = 8usize;
    let in_desc = BufferDesc::storage((n * size_of::<f32>()) as u64);
    let out_desc = BufferDesc::storage(size_of::<u32>() as u64);

    let in_buf = device.alloc(&in_desc).unwrap();
    let out_buf = device.alloc(&out_desc).unwrap();

    let logits = [1.2f32, 3.4, -0.5, 9.8, 4.1, -10.0, 7.3, 0.0];
    in_buf
        .write_bytes(0, bytemuck::cast_slice(&logits))
        .unwrap();

    let spec = KernelSpec::new(ID_ARGMAX, "");
    let kernel = device.compile(&spec).unwrap();

    let mut recorder = device.recorder().unwrap();
    let in_ref = BufferRef::entire(in_buf.as_ref());
    let out_ref = BufferRef::entire(out_buf.as_ref());

    let params = ArgmaxParams {
        size: u32::try_from(n).unwrap(),
    };
    recorder
        .dispatch(
            kernel.as_ref(),
            Dispatch::linear(1),
            &[in_ref, out_ref],
            bytemuck::bytes_of(&params),
        )
        .unwrap();

    let mut sub = recorder.submit().unwrap();
    sub.wait().unwrap();

    let mut best_idx = [0u32; 1];
    out_buf
        .read_bytes(0, bytemuck::cast_slice_mut(&mut best_idx))
        .unwrap();
    assert_eq!(best_idx.first().copied().unwrap_or(0), 3);
}

#[test]
fn test_cpu_device_clip_nan_guard_dispatch() {
    let device = CpuDevice::new();
    let n = 4usize;
    let n_u32 = u32::try_from(n).unwrap();
    let desc = BufferDesc::storage((n * size_of::<f32>()) as u64);
    let in_buf = device.alloc(&desc).unwrap();
    let out_buf = device.alloc(&desc).unwrap();

    let input = [f32::NAN, -2000.0, 500.0, 2000.0];
    in_buf.write_bytes(0, bytemuck::cast_slice(&input)).unwrap();

    let spec = KernelSpec::new(ID_CLIP_NAN_GUARD, "");
    let kernel = device.compile(&spec).unwrap();

    let mut recorder = device.recorder().unwrap();
    let in_ref = BufferRef::entire(in_buf.as_ref());
    let out_ref = BufferRef::entire(out_buf.as_ref());

    let params = ElementwiseParams {
        num_elements: n_u32,
        alpha: 1000.0,
    };
    recorder
        .dispatch(
            kernel.as_ref(),
            Dispatch::linear(n_u32),
            &[in_ref, out_ref],
            bytemuck::bytes_of(&params),
        )
        .unwrap();

    let mut sub = recorder.submit().unwrap();
    sub.wait().unwrap();

    let mut output = [0.0f32; 4];
    out_buf
        .read_bytes(0, bytemuck::cast_slice_mut(&mut output))
        .unwrap();
    assert!((output.first().copied().unwrap_or(0.0) - 0.0).abs() < 1e-6);
    assert!((output.get(1).copied().unwrap_or(0.0) - (-1000.0)).abs() < 1e-6);
    assert!((output.get(2).copied().unwrap_or(0.0) - 500.0).abs() < 1e-6);
    assert!((output.get(3).copied().unwrap_or(0.0) - 1000.0).abs() < 1e-6);
}

#[test]
fn test_cpu_device_qmv_4bit_dispatch() {
    use flm_quant::QuantizedMatrix;

    let device = CpuDevice::new();
    let in_features = 64usize;
    let out_features = 32usize;

    // Generate deterministic test weights
    let group_size = 64usize;
    let num_groups = (out_features * in_features).div_euclid(group_size);
    let words = (out_features * in_features).div_euclid(8);

    let w_q = vec![0x1111_1111u32; words];
    let scales = vec![0.5f32; num_groups];
    let biases = vec![-1.0f32; num_groups];
    let x = vec![1.0f32; in_features];

    let x_buf = device
        .alloc(&BufferDesc::storage((in_features * 4) as u64))
        .unwrap();
    let w_buf = device
        .alloc(&BufferDesc::storage((w_q.len() * 4) as u64))
        .unwrap();
    let scales_buf = device
        .alloc(&BufferDesc::storage((scales.len() * 4) as u64))
        .unwrap();
    let biases_buf = device
        .alloc(&BufferDesc::storage((biases.len() * 4) as u64))
        .unwrap();
    let out_buf = device
        .alloc(&BufferDesc::storage((out_features * 4) as u64))
        .unwrap();

    x_buf.write_bytes(0, bytemuck::cast_slice(&x)).unwrap();
    w_buf.write_bytes(0, bytemuck::cast_slice(&w_q)).unwrap();
    scales_buf
        .write_bytes(0, bytemuck::cast_slice(&scales))
        .unwrap();
    biases_buf
        .write_bytes(0, bytemuck::cast_slice(&biases))
        .unwrap();

    let spec = KernelSpec::new(ID_QMV_4BIT, "");
    let kernel = device.compile(&spec).unwrap();

    let mut recorder = device.recorder().unwrap();
    let out_feat_u32 = u32::try_from(out_features).unwrap();
    let in_feat_u32 = u32::try_from(in_features).unwrap();
    let params = QmvParams {
        out_features: out_feat_u32,
        in_features: in_feat_u32,
    };
    recorder
        .dispatch(
            kernel.as_ref(),
            Dispatch::linear(out_feat_u32),
            &[
                BufferRef::entire(x_buf.as_ref()),
                BufferRef::entire(w_buf.as_ref()),
                BufferRef::entire(scales_buf.as_ref()),
                BufferRef::entire(biases_buf.as_ref()),
                BufferRef::entire(out_buf.as_ref()),
            ],
            bytemuck::bytes_of(&params),
        )
        .unwrap();

    let mut sub = recorder.submit().unwrap();
    sub.wait().unwrap();

    let mut out_res = vec![0.0f32; out_features];
    out_buf
        .read_bytes(0, bytemuck::cast_slice_mut(&mut out_res))
        .unwrap();

    // Verify against direct QuantizedMatrix cpu reference
    let matrix = QuantizedMatrix::from_dims(
        &w_q,
        &scales,
        &biases,
        out_features,
        in_features,
        group_size,
    );
    let mut expected = vec![0.0f32; out_features];
    flm_quant::matmul::qmv(&x, &matrix, &mut expected).unwrap();

    for (a, b) in out_res.iter().zip(expected.iter()) {
        assert!((a - b).abs() < 1e-5);
    }
}

#[test]
fn test_cpu_device_rope_interleaved_dispatch() {
    let device = CpuDevice::new();
    let total_tokens = 2usize;
    let num_heads = 2usize;
    let head_dim = flm_ops::kernels::rope::ROTARY_DIM;
    let total_elems = total_tokens * num_heads * head_dim;

    let buf = device
        .alloc(&BufferDesc::storage(
            u64::try_from(total_elems.saturating_mul(4)).unwrap(),
        ))
        .unwrap();
    let init_vals: Vec<f32> = (0..total_elems)
        .map(|i| f32::from(u16::try_from(i).unwrap()) * 0.01)
        .collect();
    buf.write_bytes(0, bytemuck::cast_slice(&init_vals))
        .unwrap();

    let spec = KernelSpec::new(ID_ROPE_INTERLEAVED, "");
    let kernel = device.compile(&spec).unwrap();

    let mut recorder = device.recorder().unwrap();
    let total_tokens_u32 = u32::try_from(total_tokens).unwrap();
    let num_heads_u32 = u32::try_from(num_heads).unwrap();
    let head_dim_u32 = u32::try_from(head_dim).unwrap();
    let params = RopeParams::linear(total_tokens_u32, num_heads_u32, head_dim_u32, 0, 0.0);
    recorder
        .dispatch(
            kernel.as_ref(),
            Dispatch::new(total_tokens_u32, num_heads_u32, 1),
            &[BufferRef::entire(buf.as_ref())],
            bytemuck::bytes_of(&params),
        )
        .unwrap();

    let mut sub = recorder.submit().unwrap();
    sub.wait().unwrap();

    let mut out = vec![0.0f32; total_elems];
    buf.read_bytes(0, bytemuck::cast_slice_mut(&mut out))
        .unwrap();

    let mut expected = init_vals;
    flm_ops::kernels::rope::rope_interleaved_cpu(
        &mut expected,
        total_tokens,
        num_heads,
        head_dim,
        0,
    );
    for (a, b) in out.iter().zip(expected.iter()) {
        assert!((a - b).abs() < 1e-5);
    }
}

#[test]
fn test_canonical_kernel_bijection() {
    use std::collections::HashSet;

    use flm_ops::device::cpu::{ALL_CANONICAL_KERNELS, ALL_REGISTERED_KERNEL_IDS, CanonicalKernel};

    assert_eq!(
        ALL_CANONICAL_KERNELS.len(),
        ALL_REGISTERED_KERNEL_IDS.len(),
        "ALL_CANONICAL_KERNELS and ALL_REGISTERED_KERNEL_IDS length mismatch"
    );

    let mut seen_canonical = HashSet::new();
    let mut seen_ids = HashSet::new();

    for &canonical in ALL_CANONICAL_KERNELS {
        assert!(
            seen_canonical.insert(canonical),
            "Duplicate CanonicalKernel variant in ALL_CANONICAL_KERNELS: {canonical:?}"
        );
        let id = canonical.id();
        let converted = CanonicalKernel::try_from(id)
            .expect("every canonical.id() must be convertible back to CanonicalKernel");
        assert_eq!(
            converted, canonical,
            "CanonicalKernel::id() -> try_from round-trip must be identity"
        );
    }

    for &id in ALL_REGISTERED_KERNEL_IDS {
        assert!(
            seen_ids.insert(id.as_str()),
            "Duplicate KernelId in ALL_REGISTERED_KERNEL_IDS: {}",
            id.as_str()
        );
        let canonical = CanonicalKernel::try_from(id)
            .expect("every registered KernelId must be convertible to CanonicalKernel");
        assert_eq!(
            canonical.id(),
            id,
            "CanonicalKernel::try_from -> id() round-trip must be identity"
        );
    }

    assert_eq!(
        seen_canonical.len(),
        ALL_CANONICAL_KERNELS.len(),
        "Expected all canonical kernels to be unique and accounted for"
    );
    assert_eq!(
        seen_ids.len(),
        ALL_REGISTERED_KERNEL_IDS.len(),
        "Expected all registered kernel IDs to be unique and accounted for"
    );
}

#[test]
fn test_all_canonical_kernels_compile_on_cpu_device() {
    use flm_ops::device::cpu::ALL_CANONICAL_KERNELS;
    use gpu_compute::kernel::KernelId;

    let device = CpuDevice::new();
    for &canonical in ALL_CANONICAL_KERNELS {
        let spec = KernelSpec::new(canonical.id(), "");
        let compiled = device.compile(&spec);
        assert!(
            compiled.is_ok(),
            "CpuDevice failed to compile canonical kernel {}",
            canonical.id()
        );
    }

    let unknown = KernelSpec::new(KernelId::new("non_existent_kernel"), "");
    assert!(
        device.compile(&unknown).is_err(),
        "CpuDevice must fail compilation for unknown kernels"
    );
}

#[test]
fn test_cpu_device_gemv_lora_dispatch() {
    use flm_ops::kernels::gemv_lora::{
        GemvLoraParams, ID_GEMV_LORA_A, ID_GEMV_LORA_B_ADD, gemv_lora_cpu,
    };

    let device = CpuDevice::new();
    let in_features = 4usize;
    let out_features = 8usize;
    let rank = 2usize;
    let scale = 2.0f32;

    let x = [1.0f32, 2.0, 3.0, 4.0];
    let lora_a = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]; // rank * in_features = 2 * 4 = 8
    let lora_b = [0.1f32; 16]; // out_features * rank = 8 * 2 = 16
    let initial_y = [10.0f32; 8];

    let buf_x = device
        .alloc(&BufferDesc::storage(
            (in_features * size_of::<f32>()) as u64,
        ))
        .unwrap();
    let buf_a = device
        .alloc(&BufferDesc::storage(
            (lora_a.len() * size_of::<f32>()) as u64,
        ))
        .unwrap();
    let buf_h = device
        .alloc(&BufferDesc::storage((rank * size_of::<f32>()) as u64))
        .unwrap();
    let buf_b = device
        .alloc(&BufferDesc::storage(
            (lora_b.len() * size_of::<f32>()) as u64,
        ))
        .unwrap();
    let buf_y = device
        .alloc(&BufferDesc::storage(
            (out_features * size_of::<f32>()) as u64,
        ))
        .unwrap();

    buf_x.write_bytes(0, bytemuck::cast_slice(&x)).unwrap();
    buf_a.write_bytes(0, bytemuck::cast_slice(&lora_a)).unwrap();
    buf_b.write_bytes(0, bytemuck::cast_slice(&lora_b)).unwrap();
    buf_y
        .write_bytes(0, bytemuck::cast_slice(&initial_y))
        .unwrap();

    let kernel_a = device
        .compile(&KernelSpec::new(ID_GEMV_LORA_A, ""))
        .unwrap();
    let kernel_b = device
        .compile(&KernelSpec::new(ID_GEMV_LORA_B_ADD, ""))
        .unwrap();

    let in_features_u32 = u32::try_from(in_features).expect("in_features fits in u32");
    let out_features_u32 = u32::try_from(out_features).expect("out_features fits in u32");
    let rank_u32 = u32::try_from(rank).expect("rank fits in u32");
    let params = GemvLoraParams {
        in_features: in_features_u32,
        out_features: out_features_u32,
        rank: rank_u32,
        scale,
    };

    let mut recorder = device.recorder().unwrap();
    let ref_x = BufferRef::entire(buf_x.as_ref());
    let ref_a = BufferRef::entire(buf_a.as_ref());
    let ref_h = BufferRef::entire(buf_h.as_ref());
    let ref_b = BufferRef::entire(buf_b.as_ref());
    let ref_y = BufferRef::entire(buf_y.as_ref());

    recorder
        .dispatch(
            kernel_a.as_ref(),
            Dispatch::new(1, 1, 1),
            &[ref_x, ref_a, ref_h],
            bytemuck::bytes_of(&params),
        )
        .unwrap();

    recorder
        .dispatch(
            kernel_b.as_ref(),
            Dispatch::new(1, 1, 1),
            &[ref_h, ref_b, ref_y],
            bytemuck::bytes_of(&params),
        )
        .unwrap();

    let mut sub = recorder.submit().unwrap();
    sub.wait().unwrap();

    let mut out_y = vec![0.0f32; out_features];
    buf_y
        .read_bytes(0, bytemuck::cast_slice_mut(&mut out_y))
        .unwrap();

    let mut expected_y = initial_y.to_vec();
    gemv_lora_cpu(&x, &lora_a, &lora_b, &params, &mut expected_y);

    for (&actual, &expected) in out_y.iter().zip(expected_y.iter()) {
        assert!((actual - expected).abs() < 1e-6);
    }
}

#[test]
fn test_cpu_device_image_patchify_dispatch() {
    const SRC_W: usize = 28;
    const SRC_H: usize = 28;
    const DST_W: usize = 28;
    const DST_H: usize = 28;
    const PATCH_SIZE: usize = 14;
    const MERGE_SIZE: usize = 2;
    const TEMPORAL_SIZE: usize = 1;
    const CHANNELS: usize = 3;

    let device = CpuDevice::new();
    let num_pixels = SRC_W * SRC_H;
    let in_bytes_len = num_pixels * CHANNELS;

    let mut in_bytes = vec![0u8; in_bytes_len];
    for (i, byte) in in_bytes.iter_mut().enumerate() {
        *byte = match u8::try_from(i % 256).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
    }

    let num_patches = DST_W.div_euclid(PATCH_SIZE) * DST_H.div_euclid(PATCH_SIZE);
    let patch_dim = CHANNELS * TEMPORAL_SIZE * PATCH_SIZE * PATCH_SIZE;
    let out_elements = num_patches * patch_dim;

    let in_desc = BufferDesc::storage(in_bytes_len as u64);
    let out_desc = BufferDesc::storage((out_elements * size_of::<f32>()) as u64);

    let in_buf = device.alloc(&in_desc).expect("alloc in_buf");
    let out_buf = device.alloc(&out_desc).expect("alloc out_buf");

    in_buf.write_bytes(0, &in_bytes).expect("write in_buf");

    let spec = KernelSpec::new(ID_IMAGE_PATCHIFY_BICUBIC, "");
    let kernel = device.compile(&spec).expect("compile patchify");

    let params = ImagePatchifyParams::new_2d(
        match u32::try_from(SRC_W).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(SRC_H).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(DST_W).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(DST_H).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        1.0 / 255.0,
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5],
    );

    let mut recorder = device.recorder().expect("recorder");
    let in_ref = BufferRef::entire(in_buf.as_ref());
    let out_ref = BufferRef::entire(out_buf.as_ref());

    recorder
        .dispatch(
            kernel.as_ref(),
            Dispatch::new(1, 1, 1),
            &[in_ref, out_ref],
            bytemuck::bytes_of(&params),
        )
        .expect("dispatch");

    let mut sub = recorder.submit().expect("submit");
    sub.wait().expect("wait");

    let mut actual_patches = vec![0.0f32; out_elements];
    out_buf
        .read_bytes(0, bytemuck::cast_slice_mut(&mut actual_patches))
        .expect("read out_buf");

    let mut expected_patches = vec![0.0f32; out_elements];
    let mut cpu_inputs = ImagePatchifyCpuInputs {
        in_rgb8: &in_bytes,
        src_w: SRC_W,
        src_h: SRC_H,
        dst_w: DST_W,
        dst_h: DST_H,
        patch_size: PATCH_SIZE,
        merge_size: MERGE_SIZE,
        temporal_size: TEMPORAL_SIZE,
        temporal_idx: 0,
        group_idx: 0,
        rescale_factor: 1.0 / 255.0,
        image_mean: [0.5, 0.5, 0.5],
        image_std: [0.5, 0.5, 0.5],
        resample: ImageResampleFilter::Bicubic,
        out_patches: &mut expected_patches,
    };
    image_patchify_cpu(&mut cpu_inputs).expect("image_patchify_cpu");

    for (idx, (&act, &exp)) in actual_patches
        .iter()
        .zip(expected_patches.iter())
        .enumerate()
    {
        assert!(
            (act - exp).abs() < 1e-5,
            "patchify mismatch at index {idx}: actual {act}, expected {exp}"
        );
    }
}
