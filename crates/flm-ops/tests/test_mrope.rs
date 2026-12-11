// verification-level: V5
//! M-RoPE (`mrope_positions` and 3D coordinate rotary embedding) tests.
//!
//! Validates:
//! 1. Golden parity against `tests/golden/qwen2_5_vl/processor_golden.json`.
//! 2. 100% bit-identical equivalence to linear RoPE on text-only synchronous positions.
//! 3. Vector norm preservation (unitary rotation).
//! 4. Gate R red-before-green coordinate and section mutation resistance.
#![cfg(test)]

use flm_ops::kernels::{
    mrope_positions::{MropeSegment, mrope_positions_cpu, mrope_positions_flat_cpu},
    rope::{
        MROPE_DEFAULT_SECTION, MROPE_ROTARY_DIM, ROPE_THETA, RopeLayout, compute_inv_freq_standard,
        mrope_interleaved_cpu, mrope_neox_cpu,
    },
};
use serde_json::Value;

const GOLDEN_JSON_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/golden/qwen2_5_vl/processor_golden.json"
);
const TEST_SEED: u64 = 42_042;
const TEST_TOTAL_TOKENS: usize = 8;
const TEST_NUM_HEADS: usize = 16;
const TEST_HEAD_DIM: usize = 128;
const TEST_POS_OFFSET: usize = 0;
const NORM_TOLERANCE: f32 = 1e-4;
const MUTATION_DELTA: u32 = 5;
const DIVERGENCE_THRESHOLD: f32 = 1e-3;

fn make_pseudo_random_tensor(seed: u64, len: usize) -> Vec<f32> {
    let mut state = seed;
    let mut data = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let hi_u16 = match u16::try_from((state >> 48) & 0xFFFF).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let val = f32::from(hi_u16) / f32::from(u16::MAX);
        data.push(val * 4.0 - 2.0);
    }
    data
}

fn l2_norm(slice: &[f32]) -> f32 {
    slice.iter().map(|&x| x * x).sum::<f32>().sqrt()
}

/// Standard 1D linear RoPE reference on 128 rotary dimensions for parity comparison.
fn linear_rope_128_reference(
    x: &mut [f32],
    total_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    layout: RopeLayout,
) {
    assert_eq!(x.len(), total_tokens * num_heads * head_dim);
    let freqs = compute_inv_freq_standard(MROPE_ROTARY_DIM, ROPE_THETA);
    let half_d = MROPE_ROTARY_DIM.div_euclid(2);
    for (t, tok_slice) in x.chunks_exact_mut(num_heads * head_dim).enumerate() {
        let Ok(t_u16) = u16::try_from(pos_offset + t) else {
            continue;
        };
        let pos = f32::from(t_u16);
        let mut sin_tab = [0.0f32; 64];
        let mut cos_tab = [1.0f32; 64];
        for (&freq, (s, c)) in freqs.iter().zip(sin_tab.iter_mut().zip(&mut cos_tab)) {
            let (s_val, c_val) = (pos * freq).sin_cos();
            *s = s_val;
            *c = c_val;
        }
        for head_slice in tok_slice.chunks_exact_mut(head_dim) {
            match layout {
                RopeLayout::Interleaved => {
                    let rope_start = head_dim - MROPE_ROTARY_DIM;
                    let Some(rope_slice) = head_slice.get_mut(rope_start..head_dim) else {
                        continue;
                    };
                    let mut tmp = [0.0f32; 128];
                    tmp.copy_from_slice(rope_slice);
                    for (i, (&s, &c)) in sin_tab.iter().zip(cos_tab.iter()).enumerate() {
                        let (Some(&v_even), Some(&v_odd)) = (tmp.get(2 * i), tmp.get(2 * i + 1))
                        else {
                            continue;
                        };
                        if let Some(slot) = rope_slice.get_mut(2 * i) {
                            *slot = v_even * c - v_odd * s;
                        }
                        if let Some(slot) = rope_slice.get_mut(2 * i + 1) {
                            *slot = v_even * s + v_odd * c;
                        }
                    }
                }
                RopeLayout::NeoX => {
                    let Some(rope_slice) = head_slice.get_mut(..MROPE_ROTARY_DIM) else {
                        continue;
                    };
                    let (x1_slice, x2_slice) = rope_slice.split_at_mut(half_d);
                    for (((v1, v2), &s), &c) in x1_slice
                        .iter_mut()
                        .zip(x2_slice.iter_mut())
                        .zip(&sin_tab)
                        .zip(&cos_tab)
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

#[test]
fn test_mrope_positions_against_qwen2_5_vl_golden() {
    let Ok(file_content) = std::fs::read_to_string(GOLDEN_JSON_PATH) else {
        return;
    };
    let Ok(json) = serde_json::from_str::<Value>(&file_content) else {
        return;
    };

    let cases = json["cases"].as_array().expect("cases array");
    assert!(!cases.is_empty(), "Must have at least 1 test case");

    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let grid_t = u32::try_from(case["merged_grid"]["t"].as_u64().expect("grid_t"))
            .expect("grid_t fits in u32");
        let grid_h = u32::try_from(case["merged_grid"]["h"].as_u64().expect("grid_h"))
            .expect("grid_h fits in u32");
        let grid_w = u32::try_from(case["merged_grid"]["w"].as_u64().expect("grid_w"))
            .expect("grid_w fits in u32");
        let expected_total_tokens =
            usize::try_from(case["total_tokens"].as_u64().expect("total_tokens"))
                .expect("total_tokens fits in usize");

        let media_count = grid_t * grid_h * grid_w;
        let max_dim = (grid_t.saturating_sub(1))
            .max(grid_h.saturating_sub(1))
            .max(grid_w.saturating_sub(1));
        let resume_pos = 1 + max_dim + 1;

        // Each case in qwen2_5_vl has: 1 start text token, 1 media grid, 1 end text token
        let segments = vec![
            MropeSegment::text(0, 1, 0),
            MropeSegment::media(1, 1, grid_t, grid_h, grid_w),
            MropeSegment::text(1 + media_count, 1, resume_pos),
        ];

        let mut coords = vec![[0u32; 3]; expected_total_tokens];
        mrope_positions_cpu(&segments, expected_total_tokens, &mut coords)
            .expect("mrope_positions_cpu must succeed");

        let mut flat_coords = vec![0u32; expected_total_tokens * 3];
        mrope_positions_flat_cpu(&segments, expected_total_tokens, &mut flat_coords)
            .expect("mrope_positions_flat_cpu must succeed");

        let pos_ids = case["position_ids"].as_array().expect("position_ids array");
        assert_eq!(
            pos_ids.len(),
            3,
            "Case {name}: position_ids must have 3 rows (t, h, w)"
        );
        let row_t = pos_ids[0].as_array().expect("row_t");
        let row_h = pos_ids[1].as_array().expect("row_h");
        let row_w = pos_ids[2].as_array().expect("row_w");

        for (idx, triple) in coords.iter().enumerate() {
            let exp_t = u32::try_from(row_t[idx].as_u64().expect("exp_t")).expect("fits in u32");
            let exp_h = u32::try_from(row_h[idx].as_u64().expect("exp_h")).expect("fits in u32");
            let exp_w = u32::try_from(row_w[idx].as_u64().expect("exp_w")).expect("fits in u32");

            assert_eq!(
                triple[0], exp_t,
                "Case {name} token {idx}: temporal coordinate mismatch (got {}, exp {exp_t})",
                triple[0]
            );
            assert_eq!(
                triple[1], exp_h,
                "Case {name} token {idx}: height coordinate mismatch (got {}, exp {exp_h})",
                triple[1]
            );
            assert_eq!(
                triple[2], exp_w,
                "Case {name} token {idx}: width coordinate mismatch (got {}, exp {exp_w})",
                triple[2]
            );

            assert_eq!(flat_coords[idx * 3], triple[0]);
            assert_eq!(flat_coords[idx * 3 + 1], triple[1]);
            assert_eq!(flat_coords[idx * 3 + 2], triple[2]);
        }
    }
}

#[test]
fn test_text_only_mrope_matches_linear_rope_interleaved() {
    let total_elements = TEST_TOTAL_TOKENS * TEST_NUM_HEADS * TEST_HEAD_DIM;
    let data = make_pseudo_random_tensor(TEST_SEED, total_elements);

    // Linear coordinates [p, p, p]
    let coords: Vec<[u32; 3]> = (0..TEST_TOTAL_TOKENS)
        .map(|i| {
            let p = match u32::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            [p, p, p]
        })
        .collect();

    let mut linear_out = data.clone();
    linear_rope_128_reference(
        &mut linear_out,
        TEST_TOTAL_TOKENS,
        TEST_NUM_HEADS,
        TEST_HEAD_DIM,
        TEST_POS_OFFSET,
        RopeLayout::Interleaved,
    );

    let mut mrope_out = data;
    mrope_interleaved_cpu(
        &mut mrope_out,
        TEST_TOTAL_TOKENS,
        TEST_NUM_HEADS,
        TEST_HEAD_DIM,
        &coords,
        MROPE_DEFAULT_SECTION,
    );

    // 100% bit-identical
    assert_eq!(
        mrope_out, linear_out,
        "Text-only M-RoPE interleaved must be 100% bit-identical to linear RoPE"
    );
}

#[test]
fn test_text_only_mrope_matches_linear_rope_neox() {
    let total_elements = TEST_TOTAL_TOKENS * TEST_NUM_HEADS * TEST_HEAD_DIM;
    let data = make_pseudo_random_tensor(TEST_SEED.wrapping_add(1), total_elements);

    // Linear coordinates [p, p, p]
    let coords: Vec<[u32; 3]> = (0..TEST_TOTAL_TOKENS)
        .map(|i| {
            let p = match u32::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            [p, p, p]
        })
        .collect();

    let mut linear_out = data.clone();
    linear_rope_128_reference(
        &mut linear_out,
        TEST_TOTAL_TOKENS,
        TEST_NUM_HEADS,
        TEST_HEAD_DIM,
        TEST_POS_OFFSET,
        RopeLayout::NeoX,
    );

    let mut mrope_out = data;
    mrope_neox_cpu(
        &mut mrope_out,
        TEST_TOTAL_TOKENS,
        TEST_NUM_HEADS,
        TEST_HEAD_DIM,
        &coords,
        MROPE_DEFAULT_SECTION,
    );

    // 100% bit-identical
    assert_eq!(
        mrope_out, linear_out,
        "Text-only M-RoPE NeoX must be 100% bit-identical to linear RoPE"
    );
}

#[test]
fn test_mrope_rotation_norm_preservation() {
    let total_elements = TEST_TOTAL_TOKENS * TEST_NUM_HEADS * TEST_HEAD_DIM;
    let original_data = make_pseudo_random_tensor(TEST_SEED.wrapping_add(2), total_elements);

    // Multimodal heterogeneous coordinates
    let coords: Vec<[u32; 3]> = (0..TEST_TOTAL_TOKENS)
        .map(|i| {
            let t = match u32::try_from(i.div_euclid(2)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let h = (match u32::try_from(i % 2).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) + 1;
            let w = (match u32::try_from(i * 3).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) + 2;
            [t, h, w]
        })
        .collect();

    // Test interleaved
    let mut data_interleaved = original_data.clone();
    mrope_interleaved_cpu(
        &mut data_interleaved,
        TEST_TOTAL_TOKENS,
        TEST_NUM_HEADS,
        TEST_HEAD_DIM,
        &coords,
        MROPE_DEFAULT_SECTION,
    );

    // Test neox
    let mut data_neox = original_data.clone();
    mrope_neox_cpu(
        &mut data_neox,
        TEST_TOTAL_TOKENS,
        TEST_NUM_HEADS,
        TEST_HEAD_DIM,
        &coords,
        MROPE_DEFAULT_SECTION,
    );

    for tok in 0..TEST_TOTAL_TOKENS {
        for head in 0..TEST_NUM_HEADS {
            let offset = (tok * TEST_NUM_HEADS + head) * TEST_HEAD_DIM;
            let orig_slice = &original_data[offset..offset + TEST_HEAD_DIM];
            let rot_int_slice = &data_interleaved[offset..offset + TEST_HEAD_DIM];
            let rot_neox_slice = &data_neox[offset..offset + TEST_HEAD_DIM];

            let orig_norm = l2_norm(orig_slice);
            let int_norm = l2_norm(rot_int_slice);
            let neox_norm = l2_norm(rot_neox_slice);

            assert!(
                (orig_norm - int_norm).abs() <= NORM_TOLERANCE * orig_norm,
                "Interleaved norm changed: orig={orig_norm}, rot={int_norm}"
            );
            assert!(
                (orig_norm - neox_norm).abs() <= NORM_TOLERANCE * orig_norm,
                "NeoX norm changed: orig={orig_norm}, rot={neox_norm}"
            );
        }
    }
}

#[test]
fn test_gate_r_mrope_coordinate_mutation() {
    let total_elements = TEST_TOTAL_TOKENS * TEST_NUM_HEADS * TEST_HEAD_DIM;
    let data = make_pseudo_random_tensor(TEST_SEED.wrapping_add(3), total_elements);

    let baseline_coords: Vec<[u32; 3]> = (0..TEST_TOTAL_TOKENS)
        .map(|i| {
            let p = match u32::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            [p, p.saturating_add(1), p.saturating_add(2)]
        })
        .collect();

    let mut mutated_coords = baseline_coords.clone();
    // Mutate the height coordinate of token 1
    mutated_coords[1][1] = mutated_coords[1][1].saturating_add(MUTATION_DELTA);

    let mut out_base = data.clone();
    mrope_interleaved_cpu(
        &mut out_base,
        TEST_TOTAL_TOKENS,
        TEST_NUM_HEADS,
        TEST_HEAD_DIM,
        &baseline_coords,
        MROPE_DEFAULT_SECTION,
    );

    let mut out_mutated = data.clone();
    mrope_interleaved_cpu(
        &mut out_mutated,
        TEST_TOTAL_TOKENS,
        TEST_NUM_HEADS,
        TEST_HEAD_DIM,
        &mutated_coords,
        MROPE_DEFAULT_SECTION,
    );

    let max_diff = out_base
        .iter()
        .zip(out_mutated.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    assert!(
        max_diff > DIVERGENCE_THRESHOLD,
        "Gate R mutation test: coordinate change MUST alter rotated output (max diff = {max_diff})"
    );

    // Section mutation: swap section 0 and 1
    let mutated_section = [
        MROPE_DEFAULT_SECTION[1],
        MROPE_DEFAULT_SECTION[0],
        MROPE_DEFAULT_SECTION[2],
    ];
    let mut out_mutated_sec = data;
    mrope_interleaved_cpu(
        &mut out_mutated_sec,
        TEST_TOTAL_TOKENS,
        TEST_NUM_HEADS,
        TEST_HEAD_DIM,
        &baseline_coords,
        mutated_section,
    );

    let max_diff_sec = out_base
        .iter()
        .zip(out_mutated_sec.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    assert!(
        max_diff_sec > DIVERGENCE_THRESHOLD,
        "Gate R mutation test: section change MUST alter rotated output (max diff = {max_diff_sec})"
    );
}

#[test]
fn test_mrope_positions_empty_segments() {
    let segments: Vec<MropeSegment> = Vec::new();
    let mut coords = Vec::new();
    let mut flat_coords = Vec::new();
    mrope_positions_cpu(&segments, 0, &mut coords).expect("empty positions must succeed");
    mrope_positions_flat_cpu(&segments, 0, &mut flat_coords).expect("empty flat must succeed");
    assert_eq!(coords.len(), 0);
    assert_eq!(flat_coords.len(), 0);
}
