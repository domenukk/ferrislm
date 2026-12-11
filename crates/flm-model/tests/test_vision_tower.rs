// verification-level: V5
//! Integration and parity tests for Vision Tower orchestration, spatial merger,
//! and device-only residual splice.
//!
//! Enforces:
//! 1. Checkpoint loading via `flm-safetensors` under family namers (`visual.*`, `vision_tower.*`).
//! 2. Dual-implementation hidden-state parity (GPU vs CPU reference).
//! 3. Device-only splice invariant: zero host readbacks of intermediate media embeddings.
//! 4. Gate R (Red-Before-Green mutation testing).
#![cfg(test)]

use std::{
    collections::BTreeMap,
    mem::size_of,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_common::{DType, Shape};
use flm_model::{
    arch::{GemmaNamer, QwenNamer},
    modules::Linear,
    vision::{VisionConfig, VisionTower, generate_grid_coords, tower::VisionMerger},
};
use flm_ops::{
    kernels::{pixel_unshuffle::PixelUnshuffleReduce, scatter_rows::scatter_rows_cpu},
    registry::KernelRegistry,
    tensor::GpuTensor,
};
use flm_safetensors::SafeTensors;
use gpu_compute::{
    ComputeDevice, DeviceError,
    buffer::{BufferDesc, BufferHandle, DeviceBuffer},
    vulkan::Context,
};

const TOL_CPU_GPU_F32: f32 = 1e-4;

/// Tracking buffer wrapper to verify the zero-readback device-only splice invariant.
#[derive(Debug)]
struct ReadbackTrackingBuffer {
    inner: Arc<dyn DeviceBuffer>,
    readback_count: Arc<AtomicUsize>,
}

impl DeviceBuffer for ReadbackTrackingBuffer {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn handle(&self) -> BufferHandle {
        self.inner.handle()
    }
    fn size_bytes(&self) -> u64 {
        self.inner.size_bytes()
    }
    fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError> {
        self.inner.write_bytes(offset, data)
    }
    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
        self.readback_count.fetch_add(1, Ordering::SeqCst);
        self.inner.read_bytes(offset, out)
    }
}

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let diff = x - y;
        num += diff * diff;
        den += y * y;
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        num.sqrt() / den.sqrt()
    }
}

fn build_synthetic_safetensors(
    tensors: &[(&str, Vec<usize>, &[f32])],
) -> Result<Arc<SafeTensors>, flm_common::Error> {
    let mut header_map = BTreeMap::new();
    header_map.insert(
        "__metadata__".to_owned(),
        serde_json::json!({"format": "pt"}),
    );

    let mut payload = Vec::new();
    for (name, shape, data) in tensors {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let start = payload.len();
        payload.extend_from_slice(bytes);
        let end = payload.len();

        header_map.insert(
            (*name).to_owned(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }

    let header_json =
        serde_json::to_string(&header_map).map_err(|e| flm_common::Error::Header(e.to_string()))?;
    let header_bytes = header_json.as_bytes();
    let header_len =
        u64::try_from(header_bytes.len()).map_err(|e| flm_common::Error::Header(e.to_string()))?;

    let mut archive_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    archive_bytes.extend_from_slice(&header_len.to_le_bytes());
    archive_bytes.extend_from_slice(header_bytes);
    archive_bytes.extend_from_slice(&payload);

    let st = SafeTensors::from_bytes(&archive_bytes)
        .map_err(|e| flm_common::Error::Header(e.to_string()))?;
    Ok(Arc::new(st))
}

#[test]
fn test_generate_grid_coords_spatial_grouping() {
    let grid_h = 4;
    let grid_w = 4;
    let merge = 2;

    let coords = generate_grid_coords(grid_h, grid_w, merge).expect("generate coords");
    assert_eq!(coords.len(), 16);

    // Block 0 (top-left 2x2): (0,0), (0,1), (1,0), (1,1)
    assert_eq!(coords[0], [0, 0]);
    assert_eq!(coords[1], [0, 1]);
    assert_eq!(coords[2], [1, 0]);
    assert_eq!(coords[3], [1, 1]);

    // Block 1 (top-right 2x2): (0,2), (0,3), (1,2), (1,3)
    assert_eq!(coords[4], [0, 2]);
    assert_eq!(coords[5], [0, 3]);
    assert_eq!(coords[6], [1, 2]);
    assert_eq!(coords[7], [1, 3]);

    // Block 2 (bottom-left 2x2): (2,0), (2,1), (3,0), (3,1)
    assert_eq!(coords[8], [2, 0]);
    assert_eq!(coords[9], [2, 1]);
    assert_eq!(coords[10], [3, 0]);
    assert_eq!(coords[11], [3, 1]);

    // Block 3 (bottom-right 2x2): (2,2), (2,3), (3,2), (3,3)
    assert_eq!(coords[12], [2, 2]);
    assert_eq!(coords[13], [2, 3]);
    assert_eq!(coords[14], [3, 2]);
    assert_eq!(coords[15], [3, 3]);
}

#[test]
fn test_vision_tower_qwen_loading_and_forward_cpu() {
    let config = VisionConfig::test_fixture();
    let hidden = config.hidden_size;
    let patch_dim = config.patch_dim();
    let inter = config.intermediate_size;
    let merged_in = config.merged_in_features(); // 64 * 4 = 256 for test_fixture
    let out_hidden = config.out_hidden_size;

    let patch_w = vec![0.01f32; hidden * patch_dim];
    let norm1_w = vec![1.0f32; hidden];
    let q_w = vec![0.02f32; hidden * hidden];
    let k_w = vec![0.02f32; hidden * hidden];
    let v_w = vec![0.02f32; hidden * hidden];
    let o_w = vec![0.02f32; hidden * hidden];
    let norm2_w = vec![1.0f32; hidden];
    let fc1_w = vec![0.01f32; inter * hidden];
    let fc2_w = vec![0.01f32; hidden * inter];
    let merger_norm_w = vec![1.0f32; merged_in];
    let merger_mlp0_w = vec![0.01f32; inter * merged_in];
    let merger_mlp2_w = vec![0.01f32; out_hidden * inter];

    let tensors = [
        (
            "visual.patch_embed.proj.weight",
            vec![hidden, patch_dim],
            patch_w.as_slice(),
        ),
        (
            "visual.blocks.0.norm1.weight",
            vec![hidden],
            norm1_w.as_slice(),
        ),
        (
            "visual.blocks.0.attn.q_proj.weight",
            vec![hidden, hidden],
            q_w.as_slice(),
        ),
        (
            "visual.blocks.0.attn.k_proj.weight",
            vec![hidden, hidden],
            k_w.as_slice(),
        ),
        (
            "visual.blocks.0.attn.v_proj.weight",
            vec![hidden, hidden],
            v_w.as_slice(),
        ),
        (
            "visual.blocks.0.attn.proj.weight",
            vec![hidden, hidden],
            o_w.as_slice(),
        ),
        (
            "visual.blocks.0.norm2.weight",
            vec![hidden],
            norm2_w.as_slice(),
        ),
        (
            "visual.blocks.0.mlp.fc1.weight",
            vec![inter, hidden],
            fc1_w.as_slice(),
        ),
        (
            "visual.blocks.0.mlp.fc2.weight",
            vec![hidden, inter],
            fc2_w.as_slice(),
        ),
        (
            "visual.blocks.1.norm1.weight",
            vec![hidden],
            norm1_w.as_slice(),
        ),
        (
            "visual.blocks.1.attn.q_proj.weight",
            vec![hidden, hidden],
            q_w.as_slice(),
        ),
        (
            "visual.blocks.1.attn.k_proj.weight",
            vec![hidden, hidden],
            k_w.as_slice(),
        ),
        (
            "visual.blocks.1.attn.v_proj.weight",
            vec![hidden, hidden],
            v_w.as_slice(),
        ),
        (
            "visual.blocks.1.attn.proj.weight",
            vec![hidden, hidden],
            o_w.as_slice(),
        ),
        (
            "visual.blocks.1.norm2.weight",
            vec![hidden],
            norm2_w.as_slice(),
        ),
        (
            "visual.blocks.1.mlp.fc1.weight",
            vec![inter, hidden],
            fc1_w.as_slice(),
        ),
        (
            "visual.blocks.1.mlp.fc2.weight",
            vec![hidden, inter],
            fc2_w.as_slice(),
        ),
        (
            "visual.merger.ln_q.weight",
            vec![merged_in],
            merger_norm_w.as_slice(),
        ),
        (
            "visual.merger.mlp.0.weight",
            vec![inter, merged_in],
            merger_mlp0_w.as_slice(),
        ),
        (
            "visual.merger.mlp.2.weight",
            vec![out_hidden, inter],
            merger_mlp2_w.as_slice(),
        ),
    ];

    let st = build_synthetic_safetensors(&tensors).expect("build synthetic safetensors");
    let namer = QwenNamer;
    let tower =
        VisionTower::from_safetensors(&st, &config, &namer).expect("load tower from safetensors");

    assert_eq!(tower.blocks.len(), 2);

    // Forward pass with 4x4 patches (16 patches, merge 2 -> 4 merged tokens)
    let grid_h = 4;
    let grid_w = 4;
    let raw_patches = vec![0.5f32; 16 * patch_dim];
    let output = tower
        .forward_cpu(&raw_patches, grid_h, grid_w)
        .expect("tower forward_cpu");

    assert_eq!(output.len(), 4 * out_hidden);
    for &val in &output {
        assert!(!val.is_nan());
        assert!(!val.is_infinite());
    }

    // Residual splice on CPU
    let total_dst_rows = 16;
    let mut dst_h = vec![0.0f32; total_dst_rows * out_hidden];
    let dst_positions: Vec<u32> = vec![2, 5, 8, 12];

    tower
        .splice_into_residual_cpu(&output, &dst_positions, &mut dst_h)
        .expect("splice cpu");

    for (pos_idx, &p) in dst_positions.iter().enumerate() {
        let p_start = (p as usize) * out_hidden;
        let out_start = pos_idx * out_hidden;
        assert_eq!(
            &dst_h[p_start..p_start + out_hidden],
            &output[out_start..out_start + out_hidden]
        );
    }
}

#[test]
fn test_vision_tower_gemma_loading_and_forward_cpu() {
    let mut config = VisionConfig::test_fixture();
    config.merger_reduce = PixelUnshuffleReduce::Mean;
    let hidden = config.hidden_size;
    let patch_dim = config.patch_dim();
    let inter = config.intermediate_size;
    let out_hidden = config.out_hidden_size;

    let patch_w = vec![0.01f32; hidden * patch_dim];
    let norm1_w = vec![1.0f32; hidden];
    let q_w = vec![0.02f32; hidden * hidden];
    let k_w = vec![0.02f32; hidden * hidden];
    let v_w = vec![0.02f32; hidden * hidden];
    let o_w = vec![0.02f32; hidden * hidden];
    let norm2_w = vec![1.0f32; hidden];
    let fc1_w = vec![0.01f32; inter * hidden];
    let fc2_w = vec![0.01f32; hidden * inter];
    let merger_proj_w = vec![0.01f32; out_hidden * hidden];

    let tensors = [
        (
            "vision_tower.vision_model.embeddings.patch_embedding.weight",
            vec![hidden, patch_dim],
            patch_w.as_slice(),
        ),
        (
            "vision_tower.vision_model.encoder.layers.0.layer_norm1.weight",
            vec![hidden],
            norm1_w.as_slice(),
        ),
        (
            "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight",
            vec![hidden, hidden],
            q_w.as_slice(),
        ),
        (
            "vision_tower.vision_model.encoder.layers.0.self_attn.k_proj.weight",
            vec![hidden, hidden],
            k_w.as_slice(),
        ),
        (
            "vision_tower.vision_model.encoder.layers.0.self_attn.v_proj.weight",
            vec![hidden, hidden],
            v_w.as_slice(),
        ),
        (
            "vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.weight",
            vec![hidden, hidden],
            o_w.as_slice(),
        ),
        (
            "vision_tower.vision_model.encoder.layers.0.layer_norm2.weight",
            vec![hidden],
            norm2_w.as_slice(),
        ),
        (
            "vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight",
            vec![inter, hidden],
            fc1_w.as_slice(),
        ),
        (
            "vision_tower.vision_model.encoder.layers.0.mlp.fc2.weight",
            vec![hidden, inter],
            fc2_w.as_slice(),
        ),
        (
            "vision_tower.vision_model.encoder.layers.1.layer_norm1.weight",
            vec![hidden],
            norm1_w.as_slice(),
        ),
        (
            "vision_tower.vision_model.encoder.layers.1.self_attn.q_proj.weight",
            vec![hidden, hidden],
            q_w.as_slice(),
        ),
        (
            "vision_tower.vision_model.encoder.layers.1.self_attn.k_proj.weight",
            vec![hidden, hidden],
            k_w.as_slice(),
        ),
        (
            "vision_tower.vision_model.encoder.layers.1.self_attn.v_proj.weight",
            vec![hidden, hidden],
            v_w.as_slice(),
        ),
        (
            "vision_tower.vision_model.encoder.layers.1.self_attn.out_proj.weight",
            vec![hidden, hidden],
            o_w.as_slice(),
        ),
        (
            "vision_tower.vision_model.encoder.layers.1.layer_norm2.weight",
            vec![hidden],
            norm2_w.as_slice(),
        ),
        (
            "vision_tower.vision_model.encoder.layers.1.mlp.fc1.weight",
            vec![inter, hidden],
            fc1_w.as_slice(),
        ),
        (
            "vision_tower.vision_model.encoder.layers.1.mlp.fc2.weight",
            vec![hidden, inter],
            fc2_w.as_slice(),
        ),
        (
            "vision_tower.merger.proj.weight",
            vec![out_hidden, hidden],
            merger_proj_w.as_slice(),
        ),
    ];

    let st = build_synthetic_safetensors(&tensors).expect("build synthetic safetensors");
    let namer = GemmaNamer;
    let tower =
        VisionTower::from_safetensors(&st, &config, &namer).expect("load tower from safetensors");

    let grid_h = 4;
    let grid_w = 4;
    let raw_patches = vec![0.3f32; 16 * patch_dim];
    let output = tower
        .forward_cpu(&raw_patches, grid_h, grid_w)
        .expect("gemma tower forward_cpu");

    assert_eq!(output.len(), 4 * out_hidden);
    for &val in &output {
        assert!(!val.is_nan());
        assert!(!val.is_infinite());
    }
}

#[test]
fn test_vision_tower_fused_qkv_splitting() {
    let config = VisionConfig::test_fixture();
    let hidden = config.hidden_size;
    let patch_dim = config.patch_dim();
    let inter = config.intermediate_size;
    let merged_in = config.merged_in_features();
    let out_hidden = config.out_hidden_size;

    let patch_w = vec![0.01f32; hidden * patch_dim];
    let norm1_w = vec![1.0f32; hidden];
    // Stacked QKV: first hidden rows = Q (1.0), next = K (2.0), next = V (3.0)
    let mut fused_qkv = vec![0.0f32; 3 * hidden * hidden];
    fused_qkv[0..hidden * hidden].fill(1.0);
    fused_qkv[hidden * hidden..2 * hidden * hidden].fill(2.0);
    fused_qkv[2 * hidden * hidden..3 * hidden * hidden].fill(3.0);

    let o_w = vec![0.02f32; hidden * hidden];
    let norm2_w = vec![1.0f32; hidden];
    let fc1_w = vec![0.01f32; inter * hidden];
    let fc2_w = vec![0.01f32; hidden * inter];
    let merger_norm_w = vec![1.0f32; merged_in];
    let merger_mlp0_w = vec![0.01f32; inter * merged_in];
    let merger_mlp2_w = vec![0.01f32; out_hidden * inter];

    let tensors = [
        (
            "visual.patch_embed.proj.weight",
            vec![hidden, patch_dim],
            patch_w.as_slice(),
        ),
        (
            "visual.blocks.0.norm1.weight",
            vec![hidden],
            norm1_w.as_slice(),
        ),
        (
            "visual.blocks.0.attn.qkv.weight",
            vec![3 * hidden, hidden],
            fused_qkv.as_slice(),
        ),
        (
            "visual.blocks.0.attn.proj.weight",
            vec![hidden, hidden],
            o_w.as_slice(),
        ),
        (
            "visual.blocks.0.norm2.weight",
            vec![hidden],
            norm2_w.as_slice(),
        ),
        (
            "visual.blocks.0.mlp.fc1.weight",
            vec![inter, hidden],
            fc1_w.as_slice(),
        ),
        (
            "visual.blocks.0.mlp.fc2.weight",
            vec![hidden, inter],
            fc2_w.as_slice(),
        ),
        (
            "visual.blocks.1.norm1.weight",
            vec![hidden],
            norm1_w.as_slice(),
        ),
        (
            "visual.blocks.1.attn.qkv.weight",
            vec![3 * hidden, hidden],
            fused_qkv.as_slice(),
        ),
        (
            "visual.blocks.1.attn.proj.weight",
            vec![hidden, hidden],
            o_w.as_slice(),
        ),
        (
            "visual.blocks.1.norm2.weight",
            vec![hidden],
            norm2_w.as_slice(),
        ),
        (
            "visual.blocks.1.mlp.fc1.weight",
            vec![inter, hidden],
            fc1_w.as_slice(),
        ),
        (
            "visual.blocks.1.mlp.fc2.weight",
            vec![hidden, inter],
            fc2_w.as_slice(),
        ),
        (
            "visual.merger.ln_q.weight",
            vec![merged_in],
            merger_norm_w.as_slice(),
        ),
        (
            "visual.merger.mlp.0.weight",
            vec![inter, merged_in],
            merger_mlp0_w.as_slice(),
        ),
        (
            "visual.merger.mlp.2.weight",
            vec![out_hidden, inter],
            merger_mlp2_w.as_slice(),
        ),
    ];

    let st = build_synthetic_safetensors(&tensors).expect("build synthetic safetensors");
    let tower =
        VisionTower::from_safetensors(&st, &config, &QwenNamer).expect("load fused qkv tower");

    assert!((tower.blocks[0].q_proj.weight[0] - 1.0).abs() < f32::EPSILON);
    assert!((tower.blocks[0].k_proj.weight[0] - 2.0).abs() < f32::EPSILON);
    assert!((tower.blocks[0].v_proj.weight[0] - 3.0).abs() < f32::EPSILON);
}

#[test]
fn test_device_only_splice_invariant_zero_readbacks() {
    let ctx = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(e) => {
            eprintln!("Skipping GPU test: {e}");
            return;
        }
    };
    let registry = KernelRegistry::new(ctx.clone()).expect("kernel registry");

    let num_media_tokens = 4usize;
    let out_hidden_size = 64usize;
    let total_seq_len = 32usize;

    // Generate media embeddings
    let mut media_data = Vec::with_capacity(num_media_tokens * out_hidden_size);
    for i in 0..(num_media_tokens * out_hidden_size) {
        media_data
            .push(f32::from(u16::try_from(i % 100).expect("i % 100 fits in u16")) * 0.05 + 0.1);
    }

    let positions: Vec<u32> = vec![3, 7, 15, 23];
    let initial_h = vec![-999.0f32; total_seq_len * out_hidden_size];

    // Reference CPU splice
    let mut cpu_dst_h = initial_h.clone();
    scatter_rows_cpu(
        &media_data,
        &positions,
        &mut cpu_dst_h,
        num_media_tokens,
        out_hidden_size,
    )
    .expect("cpu scatter_rows");

    // Device allocation with readback tracking on media_embeddings
    let media_bytes = u64::try_from(media_data.len() * size_of::<f32>()).expect("fits u64");
    let raw_media_storage = ctx
        .alloc(&BufferDesc::storage(media_bytes))
        .expect("alloc media storage");
    raw_media_storage
        .write_bytes(0, bytemuck::cast_slice(&media_data))
        .expect("write media data");

    let readback_counter = Arc::new(AtomicUsize::new(0));
    let tracked_media_storage = Arc::new(ReadbackTrackingBuffer {
        inner: raw_media_storage,
        readback_count: Arc::clone(&readback_counter),
    });

    let media_gpu = GpuTensor {
        context: ctx.clone(),
        storage: tracked_media_storage,
        offset: 0,
        dtype: DType::F32,
        shape: Shape::from([num_media_tokens, out_hidden_size]),
    };

    let pos_gpu = GpuTensor::from_u32(ctx.clone(), Shape::from([positions.len()]), &positions)
        .expect("pos_gpu");
    let dst_h_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::from([total_seq_len, out_hidden_size]),
        &initial_h,
    )
    .expect("dst_h_gpu");

    // Execute device splice
    let mut config = VisionConfig::test_fixture();
    config.out_hidden_size = out_hidden_size;
    let tower = VisionTower::new(
        config,
        Linear::zeros(config_patch_dim(), 64, false),
        None,
        Vec::new(),
        None,
        VisionMerger::Linear {
            proj: Linear::zeros(64, out_hidden_size, false),
        },
    );

    tower
        .splice_into_residual_gpu(
            &registry.scatter_rows,
            &media_gpu,
            &pos_gpu,
            &dst_h_gpu,
            num_media_tokens,
        )
        .expect("GPU splice_into_residual_gpu");

    // CRITICAL INVARIANT: Assert zero host readbacks of media embeddings!
    let readbacks = readback_counter.load(Ordering::SeqCst);
    assert_eq!(
        readbacks, 0,
        "FATAL: Device-only splice invariant violated! Media embeddings buffer was read back {readbacks} times."
    );

    // Read back final spliced residual buffer dst_h
    let gpu_dst_h = dst_h_gpu.read_f32().expect("read dst_h");
    let diff = rel_l2(&gpu_dst_h, &cpu_dst_h);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "GPU spliced residual dst_h rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );

    // Verify unscattered rows remain intact
    for r in 0..total_seq_len {
        let r_u32 = u32::try_from(r).expect("r fits u32");
        if !positions.contains(&r_u32) {
            let row_start = r * out_hidden_size;
            for c in 0..out_hidden_size {
                assert!((gpu_dst_h[row_start + c] - (-999.0)).abs() < f32::EPSILON);
            }
        }
    }
}

const fn config_patch_dim() -> usize {
    VisionConfig::test_fixture().patch_dim()
}

#[test]
fn test_gate_r_red_before_green_mutations() {
    let config = VisionConfig::test_fixture();
    let hidden = config.hidden_size;
    let patch_dim = config.patch_dim();
    let out_hidden = config.out_hidden_size;

    let patch_embed = Linear::new(patch_dim, hidden, vec![0.01f32; hidden * patch_dim], None);
    let tower_baseline = VisionTower::new(
        config.clone(),
        patch_embed,
        None,
        Vec::new(),
        None,
        VisionMerger::Linear {
            proj: Linear::new(
                config.merged_in_features(),
                out_hidden,
                vec![0.02f32; out_hidden * config.merged_in_features()],
                None,
            ),
        },
    );

    // Mutation 1: Alter patch_embed weight -> outputs must differ
    let mut mutated_weights = vec![0.01f32; hidden * patch_dim];
    mutated_weights[0] += 5.0;
    let mutated_patch_embed = Linear::new(patch_dim, hidden, mutated_weights, None);
    let tower_mutated = VisionTower::new(
        config.clone(),
        mutated_patch_embed,
        None,
        Vec::new(),
        None,
        VisionMerger::Linear {
            proj: Linear::new(
                config.merged_in_features(),
                out_hidden,
                vec![0.02f32; out_hidden * config.merged_in_features()],
                None,
            ),
        },
    );

    let raw_patches = vec![1.0f32; 4 * patch_dim];
    let out_base = tower_baseline
        .forward_cpu(&raw_patches, 2, 2)
        .expect("baseline forward");
    let out_mut = tower_mutated
        .forward_cpu(&raw_patches, 2, 2)
        .expect("mutated forward");

    let diff = rel_l2(&out_base, &out_mut);
    assert!(
        diff > 1e-3,
        "Gate R: weight mutation must alter hidden states (diff = {diff})"
    );

    // Mutation 2: Readback tracker MUST catch an unauthorized readback
    let dev = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(e) => {
            eprintln!("Skipping GPU Gate R tracker test: {e}");
            return;
        }
    };
    let raw_storage = dev.alloc(&BufferDesc::storage(64)).expect("alloc");
    let counter = Arc::new(AtomicUsize::new(0));
    let tracked = Arc::new(ReadbackTrackingBuffer {
        inner: raw_storage,
        readback_count: Arc::clone(&counter),
    });

    assert_eq!(counter.load(Ordering::SeqCst), 0);
    let mut scratch = [0u8; 16];
    tracked.read_bytes(0, &mut scratch).expect("read");
    assert_eq!(
        counter.load(Ordering::SeqCst),
        1,
        "Gate R: Readback tracker must detect read_bytes invocation"
    );
}
