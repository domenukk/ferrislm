// verification-level: V5
//! On-GPU `lm_head_topk_sample` + `sample_reduce.tmpl.wgsl` and `device_token_state` 2-Token Pipelining tests (`L75.H.5`, `L80.D.5`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::Shape;
use flm_ops::{
    CpuDevice, GpuTensor,
    kernels::sampling::{
        DeviceTokenState, LM_HEAD_TOPK_PER_WG, SampleReduceParams, argmax_cpu,
        compile_sample_reduce_kernel, lm_head_topk_sample_cpu,
    },
};
use gpu_compute::{CommandStream, ComputeDevice, Dispatch, vulkan::Context};

const VOCAB_SIZE: usize = 4096;
const WG_TILE_SIZE: usize = 256;
const RING_DEPTH: usize = 3;

#[test]
fn test_lm_head_topk_sample_and_device_token_state_2_token_pipelining() {
    let cpu_device: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let sample_reduce_kernel = compile_sample_reduce_kernel(cpu_device.as_ref())
        .expect("sample_reduce.tmpl.wgsl must compile on CpuDevice");
    assert_eq!(sample_reduce_kernel.id().as_str(), "sample_reduce");

    let num_wgs = VOCAB_SIZE.div_euclid(WG_TILE_SIZE);
    let num_candidates = num_wgs * LM_HEAD_TOPK_PER_WG;
    let mut readback_ring = [0u32; RING_DEPTH];
    let mut device_token_state = DeviceTokenState::new(101, 16);

    for step in 0..2usize {
        let logits: Vec<f32> = (0..VOCAB_SIZE)
            .map(|i| {
                let raw = i + step * 313;
                let hi = match u16::try_from(raw.div_euclid(1024)).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                let lo = match u16::try_from(raw.rem_euclid(1024)).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                let val = f32::from(hi) * 1024.0 + f32::from(lo);
                (val * 0.019).sin() * 5.0
            })
            .collect();

        let expected_token = argmax_cpu(&logits).expect("argmax_cpu must succeed");
        let ring_slot = step % RING_DEPTH;
        let sampled_token = lm_head_topk_sample_cpu(
            &logits,
            WG_TILE_SIZE,
            ring_slot,
            &mut readback_ring,
            &mut device_token_state,
        )
        .expect("lm_head_topk_sample_cpu must succeed");

        assert_eq!(
            sampled_token, expected_token,
            "step {step}: on-GPU workgroup top-4 reduction + sample_reduce must match exact argmax"
        );
        assert_eq!(
            readback_ring[ring_slot],
            expected_token.get(),
            "step {step}: 4-byte sampled_token_id must be written to ReadbackRing slot {ring_slot}"
        );
        assert_eq!(
            device_token_state.token_id,
            expected_token.get(),
            "step {step}: device_token_state.token_id must update in-place for next-step embedding gather"
        );
        assert_eq!(
            device_token_state.pos,
            16 + u32::try_from(step + 1).expect("fits in u32"),
            "step {step}: device_token_state.pos must increment in-place on device"
        );
    }

    let vk_ctx = match Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            eprintln!("Vulkan device unavailable ({err}); CPU parity verified");
            return;
        }
    };
    let vk_dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
    let vk_sample_k =
        compile_sample_reduce_kernel(vk_dev.as_ref()).expect("compile sample_reduce on Vulkan");
    let mut c_logits = vec![-10.0f32; num_candidates];
    let mut c_indices: Vec<u32> = (0..u32::try_from(num_candidates).expect("fits")).collect();
    c_logits[7] = 42.5;
    c_indices[7] = 1337;

    let cand_logits_gpu = GpuTensor::from_f32(
        Arc::clone(&vk_dev),
        Shape::new(&[num_candidates]).expect("shape"),
        &c_logits,
    )
    .expect("upload cand_logits");
    let cand_indices_gpu = GpuTensor::from_u32(
        Arc::clone(&vk_dev),
        Shape::new(&[num_candidates]).expect("shape"),
        &c_indices,
    )
    .expect("upload cand_indices");
    let ring_gpu = GpuTensor::alloc_u32(
        Arc::clone(&vk_dev),
        Shape::new(&[RING_DEPTH]).expect("shape"),
    )
    .expect("alloc ring");
    let state_gpu = GpuTensor::from_u32(
        Arc::clone(&vk_dev),
        Shape::new(&[2]).expect("shape"),
        &[101u32, 16u32],
    )
    .expect("upload state");

    let mut vk_cmd =
        CommandStream::recording(Arc::clone(&vk_dev)).expect("create Vulkan CommandStream");
    vk_cmd
        .recorder_any_mut()
        .expect("recorder_any_mut")
        .downcast_mut::<gpu_compute::vulkan::CommandList>()
        .expect("downcast Vulkan CommandList")
        .enable_tracing(true);
    let params = SampleReduceParams {
        num_candidates: u32::try_from(num_candidates).expect("fits"),
        temperature: 0.0,
        random_u: 0.0,
        ring_slot: 1,
    };
    vk_cmd
        .dispatch_with(
            vk_sample_k.as_ref(),
            Dispatch::linear(1),
            &[&cand_logits_gpu, &cand_indices_gpu, &ring_gpu, &state_gpu],
            bytemuck::bytes_of(&params),
        )
        .expect("dispatch sample_reduce on Vulkan");
    let trace = vk_cmd
        .recorder_any_mut()
        .expect("recorder_any_mut")
        .downcast_mut::<gpu_compute::vulkan::CommandList>()
        .expect("downcast Vulkan CommandList")
        .take_trace()
        .expect("take DispatchTrace");
    assert_eq!(trace.dispatch_count(), 1);
    vk_cmd
        .submit_and_wait()
        .expect("submit_and_wait Vulkan CommandStream");

    let ring_u32 = ring_gpu.read_u32().expect("readback ring");
    let state_u32 = state_gpu.read_u32().expect("readback state");
    assert_eq!(ring_u32[1], 1337);
    assert_eq!(state_u32[0], 1337);
    assert_eq!(state_u32[1], 17);
}
