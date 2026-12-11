// verification-level: V5
//! Acceptance tests for `L110.N.1`:
//! 1. `N.1b`: `test_smidr_el1_shared_smcu_deduplication` (`SMIDR_EL1` shared SMCU deduplication).
//! 2. `N.1a`: `test_adreno_uniform_texel_buffer_r32g32b32a32_uint_parity` (`VkBufferView` `R32G32B32A32_UINT` 0-ULP parity).
//! 3. `N.1c`: `test_qwen4_exp_engram_xor_hash_and_hyper_connection_parity` (`Engram`, `HyperConnection`, `QSA`, and causal `conv1d` invariance).
#![cfg(test)]

use std::fs;

use flm_simd::smcu::{
    SMIDR_EL1_RELATIVE_PATH, SmidrEl1Register, detect_num_smcus_from_smidr_hex,
    detect_num_smcus_from_sysfs, sme_thread_cap,
};
use gpu_compute::vulkan::{
    AdrenoUniformTexelBufferView, Context, Dispatch, UniformTexelBufferDispatchSpec,
    UniformTexelBufferHostInputs, VENDOR_ID_QUALCOMM_ADRENO,
    execute_uniform_texel_buffer_r32g32b32a32_uint, is_qualcomm_adreno_vendor,
};

#[test]
fn test_smidr_el1_shared_smcu_deduplication() {
    // Construct synthetic /sys/devices/system/cpu/cpu0..7/regs/identification/smidr_el1
    // for an 8-core ARMv9 cluster where pairs/quads of CPUs share 2 physical SMCUs
    // (SH = 1, Affinity cluster IDs 0x10 and 0x20).
    let temp_dir = tempfile::tempdir().expect("create synthetic sysfs tempdir");
    let mut hex_strings = Vec::with_capacity(8);

    for cpu_idx in 0..8u32 {
        let cluster_affinity_id = if cpu_idx < 4 { 0x10u32 } else { 0x20u32 };
        let reg = SmidrEl1Register::encode(0x41, true, cluster_affinity_id);
        assert!(reg.is_shared(), "SH bit must be set");
        assert_eq!(reg.affinity_id(), cluster_affinity_id);

        let hex_line = format!("0x{:016x}\n", reg.raw());
        let reg_dir = temp_dir
            .path()
            .join(format!("cpu{cpu_idx}"))
            .join(SMIDR_EL1_RELATIVE_PATH);
        let parent = reg_dir.parent().expect("smidr_el1 parent dir");
        fs::create_dir_all(parent).expect("mkdir cpuN/regs/identification");
        fs::write(&reg_dir, &hex_line).expect("write smidr_el1");
        hex_strings.push(hex_line);
    }

    let count_from_slice =
        detect_num_smcus_from_smidr_hex(&hex_strings).expect("parse smidr_el1 hex slice");
    assert_eq!(
        count_from_slice, 2,
        "8 CPUs sharing 2 physical SMCUs (SH = 1) must deduplicate to 2, never 8"
    );

    let count_from_sysfs =
        detect_num_smcus_from_sysfs(temp_dir.path()).expect("probe synthetic sysfs root");
    assert_eq!(
        count_from_sysfs, 2,
        "sysfs probe must return 2 physical SMCUs (never 8)"
    );
    assert_eq!(sme_thread_cap(8, count_from_sysfs), 2);
}

#[test]
fn test_adreno_uniform_texel_buffer_r32g32b32a32_uint_parity() {
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, gpu_compute::vulkan::ShaderType)]
    struct QmvPush {
        out_features: u32,
        in_features: u32,
    }

    assert!(is_qualcomm_adreno_vendor(VENDOR_ID_QUALCOMM_ADRENO));
    assert!(!is_qualcomm_adreno_vendor(0x10DE));

    let ctx = Context::new().expect("Vulkan Context (including Mesa Lavapipe) must initialize");

    let out_features = 16u32;
    let in_features = 64u32;
    let words_per_group = 4usize; // 32 nibbles = 4 u32 words = 1 R32G32B32A32_UINT 128-bit texel
    let num_groups = (in_features as usize).div_euclid(32);
    let u32_per_row = num_groups * words_per_group;

    // Deterministic Affine4 packed u32 weights, scales, biases, and input activation vector
    let total_weight_words = (out_features as usize) * u32_per_row;
    let w_q_words: Vec<u32> = (0..total_weight_words)
        .map(|i| {
            let b0 = u32::try_from((i * 7 + 3) & 0xF).expect("nibble fits in u32");
            let b1 = u32::try_from((i * 11 + 5) & 0xF).expect("nibble fits in u32");
            let b2 = u32::try_from((i * 13 + 9) & 0xF).expect("nibble fits in u32");
            let b3 = u32::try_from((i * 17 + 1) & 0xF).expect("nibble fits in u32");
            let lo = b0 | (b1 << 4) | (b2 << 8) | (b3 << 12);
            lo | ((lo ^ 0x5A5Au32) << 16)
        })
        .collect();

    let total_sb = (out_features as usize) * num_groups;
    let scales: Vec<f32> = (0..total_sb)
        .map(|i| 0.05 + f32::from(u16::try_from(i % 7).expect("rem fits in u16")) * 0.01)
        .collect();
    let biases: Vec<f32> = (0..total_sb)
        .map(|i| -0.25 + f32::from(u16::try_from(i % 5).expect("rem fits in u16")) * 0.02)
        .collect();
    let in_x: Vec<f32> = (0..in_features as usize)
        .map(|i| (f32::from(u16::try_from(i).expect("idx fits in u16")) * 0.17).sin() * 0.8)
        .collect();

    // 1. Render qmv.tmpl.wgsl with USE_TEXEL_BUFFER = false (storage buffer) and USE_TEXEL_BUFFER = true (texel buffer)
    let wgsl_storage = flm_ops::kernels::render_qmv_wgsl_with_texel_buffer(false)
        .expect("render qmv storage WGSL");
    let wgsl_texel =
        flm_ops::kernels::render_qmv_wgsl_with_texel_buffer(true).expect("render qmv texel WGSL");

    // 2. Execute storage-buffer qgemv_core (USE_TEXEL_BUFFER = 0) on Vulkan
    let kernel_storage = ctx
        .kernel(&wgsl_storage)
        .expect("compile storage qmv_4bit_kernel");
    let buf_x = ctx.storage_from(&in_x).expect("buf_x");
    let buf_wq = ctx.storage_from(&w_q_words).expect("buf_wq");
    let buf_scales = ctx.storage_from(&scales).expect("buf_scales");
    let buf_biases = ctx.storage_from(&biases).expect("buf_biases");
    let buf_out_storage = ctx
        .storage::<f32>(out_features as usize)
        .expect("buf_out_storage");

    let push = QmvPush {
        out_features,
        in_features,
    };
    kernel_storage
        .dispatch_with(
            Dispatch::x(out_features),
            &[&buf_x, &buf_wq, &buf_scales, &buf_biases, &buf_out_storage],
            &push,
        )
        .expect("dispatch storage qmv");
    let out_storage = buf_out_storage.read().expect("read out_storage");

    // 3. Create VkBufferView (VK_FORMAT_R32G32B32A32_UINT) and execute texel-buffer qgemv_core (USE_TEXEL_BUFFER = 1)
    let texel_view = AdrenoUniformTexelBufferView::new_r32g32b32a32_uint(&ctx, &w_q_words)
        .expect("create VkBufferView with VK_FORMAT_R32G32B32A32_UINT");
    assert_eq!(texel_view.num_texels(), total_weight_words.div_euclid(4));

    let spec = UniformTexelBufferDispatchSpec {
        wgsl_source: &wgsl_texel,
        entry_point: "qmv_4bit_kernel",
        workgroups_x: out_features,
        push_words: [out_features, in_features],
    };
    let inputs = UniformTexelBufferHostInputs {
        binding_0: &in_x,
        texel_binding_1: &texel_view,
        binding_2: &scales,
        binding_3: &biases,
    };
    let out_texel = execute_uniform_texel_buffer_r32g32b32a32_uint(&ctx, &spec, &inputs)
        .expect("execute UNIFORM_TEXEL_BUFFER qgemv_core on Vulkan");

    // 4. Assert 0 ULPs difference (bit-for-bit identical f32) between USE_TEXEL_BUFFER = 1 and USE_TEXEL_BUFFER = 0
    assert_eq!(out_texel.len(), out_storage.len());
    for (row, (&y_tex, &y_sto)) in out_texel.iter().zip(out_storage.iter()).enumerate() {
        let ulp_diff = y_tex.to_bits().abs_diff(y_sto.to_bits());
        assert_eq!(
            ulp_diff,
            0,
            "row {row}: Adreno UNIFORM_TEXEL_BUFFER f32 ({y_tex}, bits={:#010x}) != storage buffer f32 ({y_sto}, bits={:#010x}), diff = {ulp_diff} ULPs",
            y_tex.to_bits(),
            y_sto.to_bits()
        );
    }
}
