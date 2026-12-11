// verification-level: V5
//! Integration tests for `L115.B.4`: Real video container frame extraction (`decode_video_frames_rgb8`),
//! rejection of corrupt/undecodable video bitstreams (zero black-frame fallbacks), `temporal_patch_size = 2`
//! 3D tubelet packing, and timestamp-scaled `M-RoPE` (`compute_video_mrope_temporal_positions`).
#![forbid(unsafe_code)]
#![cfg(test)]

use std::sync::Arc;

use flm_model::{
    ModelConfig,
    model::{Model, multimodal::compute_video_mrope_temporal_positions},
    modules::{linear::QuantLinear, norm::RmsNorm, vision::VisionPatchProjector},
};
use flm_ops::{CpuDevice, image::decode_video_frames_rgb8};

fn build_test_model_with_vision() -> Model {
    let config = ModelConfig::from_json_str(
        &flm_testkit::TinyModelSpec {
            num_layers: 1,
            num_experts: 8,
            hidden_size: 16,
            intermediate_size: 32,
            group_size: 16,
            vocab_size: 64,
        }
        .config_json_string(),
    )
    .expect("parse ModelConfig");
    let device: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(CpuDevice::new());
    let model = Model::new(
        device,
        config,
        Vec::new(),
        QuantLinear::zeros(64, 16),
        Vec::new(),
        RmsNorm::unity(16),
        QuantLinear::zeros(64, 16),
    );
    let patch_size = 14;
    let patch_dim = patch_size * patch_size * 3;
    let weights: Vec<f32> = (0..(16 * patch_dim))
        .map(|i| {
            let rem = match u8::try_from((i * 23 + 11) % 101).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(rem) - 50.0_f32) * 0.015_f32
        })
        .collect();
    let projector = VisionPatchProjector::new(patch_size, 16, weights, None).expect("projector");
    model.with_vision_projector(projector)
}

fn build_4frame_motion_ppm_video(reverse: bool) -> Vec<u8> {
    let w = 28usize;
    let h = 28usize;
    let mut stream = Vec::new();
    let coords = [(2usize, 2usize), (8, 8), (14, 14), (20, 20)];
    for f in 0..4 {
        let (sq_x, sq_y) = if reverse { coords[3 - f] } else { coords[f] };
        stream.extend_from_slice(format!("P6\n{w} {h}\n255\n").as_bytes());
        for py in 0..h {
            for px in 0..w {
                if px >= sq_x && px < sq_x + 6 && py >= sq_y && py < sq_y + 6 {
                    stream.extend_from_slice(&[255, 20, 20]); // Red moving square
                } else {
                    stream.extend_from_slice(&[10, 10, 30]); // Dark background
                }
            }
        }
    }
    stream
}

#[test]
fn test_corrupt_video_bytes_return_typed_error_never_zero_black_frame() {
    let model = build_test_model_with_vision();
    let corrupt_mp4 =
        b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mdat\xde\xad\xbe\xef\x00\x11\x22\x33";
    assert!(
        decode_video_frames_rgb8(corrupt_mp4).is_err(),
        "corrupt undecodable MP4 bitstream must return Err"
    );
    assert!(
        model.encode_video_bytes(corrupt_mp4, 2, 1, 1).is_err(),
        "encode_video_bytes must return Err on undecodable video bytes, never a zeroed black frame"
    );
}

#[test]
fn test_4frame_motion_video_tubelets_and_timestamp_mrope() {
    let model = build_test_model_with_vision();
    let video_tl_to_br = build_4frame_motion_ppm_video(false);
    let video_br_to_tl = build_4frame_motion_ppm_video(true);

    let frames = decode_video_frames_rgb8(&video_tl_to_br).expect("decode 4-frame video");
    assert_eq!(frames.len(), 4);
    assert_eq!(frames[0].timestamp_ms, 0);
    assert_eq!(frames[1].timestamp_ms, 500);
    assert_eq!(frames[2].timestamp_ms, 1000);
    assert_eq!(frames[3].timestamp_ms, 1500);

    // Verify timestamp-scaled M-RoPE temporal position IDs for 2 tubelets
    let timestamps: Vec<u64> = frames.iter().map(|f| f.timestamp_ms).collect();
    let pos_t = compute_video_mrope_temporal_positions(&timestamps, 500);
    assert_eq!(pos_t, vec![1, 3]);

    // Encode into grid_t = 2 tubelets (`4 frames / temporal_patch_size=2`), grid_h = 1, grid_w = 1
    let emb_forward = model
        .encode_video_bytes(&video_tl_to_br, 2, 1, 1)
        .expect("encode forward motion video");
    let emb_reverse = model
        .encode_video_bytes(&video_br_to_tl, 2, 1, 1)
        .expect("encode reverse motion video");

    assert_eq!(emb_forward.len(), 2 * 16);
    assert!(
        emb_forward.iter().any(|&v| v.abs() > 1e-3),
        "tubelet embeddings must be non-zero"
    );

    // Tubelet 0 (frames 0..1) must differ from Tubelet 1 (frames 2..3)
    let tubelet_0 = &emb_forward[0..16];
    let tubelet_1 = &emb_forward[16..32];
    let inter_tubelet_diff: f32 = tubelet_0
        .iter()
        .zip(tubelet_1.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        inter_tubelet_diff > 1e-2,
        "adjacent temporal tubelets must be frame-distinct (inter_tubelet_diff={inter_tubelet_diff})"
    );

    // Forward motion (top-left -> bottom-right) vs reverse motion (bottom-right -> top-left) must differ
    let direction_diff: f32 = emb_forward
        .iter()
        .zip(emb_reverse.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        direction_diff > 1e-2,
        "tubelet embeddings must differentiate motion direction (direction_diff={direction_diff})"
    );
}
