// verification-level: V5
//! Regression tests for `WgpuCommandRecorder` pipeline state tracking (`pipeline_uid`) and
//! `BindGroupCache` structural layout keying (`layout_signature`) when distinct `WgpuKernel`
//! pipelines share a logical `KernelId` within a single `wgpu::ComputePass`.
#![cfg(test)]
#![cfg(feature = "wgpu")]

use std::io::Write as _;

use gpu_compute::{
    BufferDesc, BufferRef, ComputeDevice, Dispatch, KernelId, KernelSpec, Stage, wgpu::WgpuDevice,
};

const DOUBLE_INTO_WGSL: &str = include_str!("shaders/double_into.tmpl.wgsl");
const ADD_SEVEN_INTO_WGSL: &str = include_str!("shaders/add_seven_into.tmpl.wgsl");
const AFFINE_WGSL: &str = include_str!("shaders/test_l142_hazard_tracker_affine.tmpl.wgsl");
const BINARY_ADD_WGSL: &str = include_str!("shaders/test_l142_hazard_tracker_binary_add.tmpl.wgsl");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PairU32 {
    a: u32,
    b: u32,
}

fn try_wgpu_device() -> Option<WgpuDevice> {
    match WgpuDevice::new() {
        Ok(dev) => Some(dev),
        Err(err) => {
            let mut err_out = std::io::stderr().lock();
            assert!(
                writeln!(
                    err_out,
                    "_environment_: WgpuDevice unavailable ({err}); skipping test"
                )
                .is_ok()
            );
            None
        }
    }
}

fn read_u32_vec(buf: &dyn gpu_compute::DeviceBuffer, len: usize) -> Vec<u32> {
    let mut raw = vec![0_u8; len * 4];
    buf.read_bytes(0, &mut raw)
        .expect("read_bytes must succeed");
    bytemuck::cast_slice(&raw).to_vec()
}

#[test]
fn test_wgpu_same_kernel_id_different_binding_counts_and_layouts_in_single_pass() {
    let Some(device) = try_wgpu_device() else {
        return;
    };

    // Compile four distinct pipelines under the exact same logical `KernelId`:
    // 1. `double_into`: 2 bindings (0: read_write, 1: read_write), no push constants.
    // 2. `add_seven`:   2 bindings (0: read_write, 1: read_write), no push constants (identical layout, different shader).
    // 3. `affine`:      2 bindings (0: read,       1: read_write), 8-byte push constants (different binding-0 mutability).
    // 4. `binary_add`:  3 bindings (0: read, 1: read, 2: read_write), 8-byte push constants (different binding count).
    let shared_id = KernelId::new("shared_logical_op_family");
    let k_double = device
        .compile(&KernelSpec::new(shared_id, DOUBLE_INTO_WGSL))
        .expect("compile double_into");
    let k_add7 = device
        .compile(&KernelSpec::new(shared_id, ADD_SEVEN_INTO_WGSL))
        .expect("compile add_seven_into");
    let k_affine = device
        .compile(&KernelSpec::new(shared_id, AFFINE_WGSL))
        .expect("compile affine");
    let k_bin_add = device
        .compile(&KernelSpec::new(shared_id, BINARY_ADD_WGSL))
        .expect("compile binary_add");

    let count = 64_usize;
    let byte_len = (count * 4) as u64;
    let src_vals: Vec<u32> = (0..64_u32).map(|i| i + 1).collect();

    let buf_a = device
        .alloc(&BufferDesc::storage(byte_len).with_label("same_kid_a"))
        .expect("alloc buf_a");
    let buf_b = device
        .alloc(&BufferDesc::storage(byte_len).with_label("same_kid_b"))
        .expect("alloc buf_b");
    let buf_c = device
        .alloc(&BufferDesc::storage(byte_len).with_label("same_kid_c"))
        .expect("alloc buf_c");
    buf_a
        .write_bytes(0, bytemuck::cast_slice(&src_vals))
        .expect("write buf_a");

    // Dispatch all four back-to-back separated only by `Stage::Compute -> Stage::Compute` barriers
    // so `WgpuCommandRecorder` keeps a single open `wgpu::ComputePass`:
    //   Step 1 (`k_double`,  [a, b]):    b[i] = a[i] * 2
    //   Step 2 (`k_add7`,    [b, c]):    c[i] = b[i] + 7        (tests `pipeline_uid` switch with identical layout)
    //   Step 3 (`k_affine`,  [a, b]):    b[i] = a[i] * 3 + 5    (tests `BindGroupCache` `layout_signature` on same `[a, b]` pair!)
    //   Step 4 (`k_bin_add`, [b, c, a]): a[i] = b[i] * 2 + c[i] + 11 (tests 2-binding -> 3-binding switch in same ComputePass!)
    let mut rec = device.recorder().expect("recorder");
    rec.dispatch(
        k_double.as_ref(),
        Dispatch::linear(1),
        &[
            BufferRef::entire(buf_a.as_ref()),
            BufferRef::entire(buf_b.as_ref()),
        ],
        &[],
    )
    .expect("dispatch k_double");
    rec.barrier(Stage::Compute, Stage::Compute)
        .expect("compute barrier 1");
    rec.dispatch(
        k_add7.as_ref(),
        Dispatch::linear(1),
        &[
            BufferRef::entire(buf_b.as_ref()),
            BufferRef::entire(buf_c.as_ref()),
        ],
        &[],
    )
    .expect("dispatch k_add7");
    rec.barrier(Stage::Compute, Stage::Compute)
        .expect("compute barrier 2");
    let affine_params = PairU32 { a: 3, b: 5 };
    rec.dispatch(
        k_affine.as_ref(),
        Dispatch::linear(1),
        &[
            BufferRef::entire(buf_a.as_ref()),
            BufferRef::entire(buf_b.as_ref()),
        ],
        bytemuck::bytes_of(&affine_params),
    )
    .expect("dispatch k_affine");
    rec.barrier(Stage::Compute, Stage::Compute)
        .expect("compute barrier 3");
    let bin_params = PairU32 { a: 2, b: 11 };
    rec.dispatch(
        k_bin_add.as_ref(),
        Dispatch::linear(1),
        &[
            BufferRef::entire(buf_b.as_ref()),
            BufferRef::entire(buf_c.as_ref()),
            BufferRef::entire(buf_a.as_ref()),
        ],
        bytemuck::bytes_of(&bin_params),
    )
    .expect("dispatch k_bin_add");

    let mut sub = rec.submit().expect("submit single-pass multi-layout ops");
    sub.wait().expect("wait single-pass multi-layout ops");

    let got_a = read_u32_vec(buf_a.as_ref(), count);
    let got_b = read_u32_vec(buf_b.as_ref(), count);
    let got_c = read_u32_vec(buf_c.as_ref(), count);
    for (i, &x) in src_vals.iter().enumerate() {
        let exp_c = (x * 2) + 7;
        let exp_b = (x * 3) + 5;
        let exp_a = (exp_b * 2) + exp_c + 11;
        assert_eq!(got_c[i], exp_c, "c[{i}] mismatch (add_seven_into)");
        assert_eq!(got_b[i], exp_b, "b[{i}] mismatch (affine)");
        assert_eq!(got_a[i], exp_a, "a[{i}] mismatch (binary_add)");
    }
}
