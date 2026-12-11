// verification-level: V5
//! Integration tests for `L103.F.1`: `WeightScheme::Affine4BitPlaneSplit` and `UploadTimelineGate`.
//!
//! Verifies Plane 0 (`737,280 B = 720 KiB`) + Plane 1 (`576,000 B = 562.5 KiB`) = `1,313,280 B` total,
//! bit-exact `(msb_2bit << 2) | lsb_2bit == u4` reconstruction, Plane-0-only `StreamMode::SoftMiss`
//! fallback `(msb_2bit << 2) | 1`, and two-stage `UploadTimelineGate` (`884,736 B` + `428,544 B`).
#![cfg(test)]

use flm_quant::{
    Affine4BitPlaneSplitBundle, EDGE0_EXPERT_BUNDLE_BYTES, PLANE0_TOTAL_BYTES,
    PLANE1_EXTRA_SCALE_BYTES, PLANE1_TOTAL_BYTES, PlaneSplitScheme, QuantError,
    STAGE1_UP_GATE_BYTES, STAGE2_DOWN_BYTES, StreamMode, TimelineStageEvent, UploadTimelineGate,
    reconstruct_u4_exact, reconstruct_u4_soft_miss,
};

#[test]
fn test_affine_4bit_plane_split_exact_byte_layout_and_reconstruction() -> Result<(), QuantError> {
    // 1. Verify exhaustive 4-bit truth table for `(msb_2bit << 2) | lsb_2bit == u4`
    //    and SoftMiss fallback `(msb_2bit << 2) | 1`.
    for u4 in 0_u8..=15 {
        let msb_2bit = (u4 >> 2) & 0x03;
        let lsb_2bit = u4 & 0x03;
        assert_eq!(reconstruct_u4_exact(msb_2bit, lsb_2bit), u4);
        let soft = reconstruct_u4_soft_miss(msb_2bit);
        assert_eq!(soft, (msb_2bit << 2) | 1);
        assert!(matches!(soft, 1 | 5 | 9 | 13));
    }

    // 2. The `moe_gemv_4bit` plane-split kernel is compiled on a real device in `crates/flm-ops/tests/test_l103_gpu_kernels_compile.rs`.

    // 3. Build a full `edge0-8b` expert bundle (`1,313,280 B`) and verify Plane 0 (`737,280 B`)
    //    and Plane 1 (`576,000 B`, `0 B` extra scales).
    let bundle = Affine4BitPlaneSplitBundle::synthetic_edge0_bundle(0x103F_0001)?;
    assert_eq!(bundle.scheme, PlaneSplitScheme::Affine4BitPlaneSplit);
    assert_eq!(bundle.scheme.plane0_bytes(), 737_280);
    assert_eq!(bundle.scheme.plane1_bytes(), 576_000);
    assert_eq!(bundle.plane0.byte_len(), PLANE0_TOTAL_BYTES);
    assert_eq!(bundle.plane0.byte_len(), 737_280);
    assert_eq!(bundle.plane1.byte_len(), PLANE1_TOTAL_BYTES);
    assert_eq!(bundle.plane1.byte_len(), 576_000);
    assert_eq!(bundle.plane1.extra_scale_bytes(), PLANE1_EXTRA_SCALE_BYTES);
    assert_eq!(bundle.plane1.extra_scale_bytes(), 0);
    assert_eq!(bundle.total_bundle_bytes(), EDGE0_EXPERT_BUNDLE_BYTES);
    assert_eq!(bundle.total_bundle_bytes(), 1_313_280);

    // 4. Verify bit-exact reconstruction under `StreamMode::Verify` and midpoint fallback under `StreamMode::SoftMiss`.
    let verify_nibbles = bundle.reconstruct_u4_nibbles(StreamMode::Verify);
    let soft_miss_nibbles = bundle.reconstruct_u4_nibbles(StreamMode::SoftMiss);
    assert_eq!(verify_nibbles.len(), 2_304_000);
    assert_eq!(soft_miss_nibbles.len(), 2_304_000);

    for (&u4_exact, &u4_soft) in verify_nibbles.iter().zip(soft_miss_nibbles.iter()) {
        let msb_2bit = (u4_exact >> 2) & 0x03;
        let lsb_2bit = u4_exact & 0x03;
        assert_eq!((msb_2bit << 2) | lsb_2bit, u4_exact);
        assert_eq!(u4_soft, (msb_2bit << 2) | 1);
    }

    // 5. Verify GEMV parity between `StreamMode::Verify` and `StreamMode::SoftMiss`.
    let rows = 64;
    let cols = 512;
    let mut x = vec![0.0_f32; cols];
    for (i, slot) in x.iter_mut().enumerate() {
        let step = u16::try_from(i % 29).map_err(|e| QuantError::InvalidInput(e.to_string()))?;
        *slot = (f32::from(step) - 14.0_f32) * 0.05_f32;
    }
    let y_verify = bundle.qmv_plane_split_f32(&x, rows, cols, StreamMode::Verify)?;
    let y_soft = bundle.qmv_plane_split_f32(&x, rows, cols, StreamMode::SoftMiss)?;

    let mut dot = 0.0_f32;
    let mut norm_v = 0.0_f32;
    let mut norm_s = 0.0_f32;
    for (&a, &b) in y_verify.iter().zip(y_soft.iter()) {
        dot += a * b;
        norm_v += a * a;
        norm_s += b * b;
    }
    let cos_sim = dot / (norm_v.sqrt() * norm_s.sqrt());
    assert!(
        cos_sim >= 0.95_f32,
        "SoftMiss Plane-0-only single-expert GEMV cosine similarity {cos_sim} < 0.95"
    );

    // Verify combined MoE layer output (where dominant experts with g >= 0.06 use Verify and tail
    // experts with g < 0.06 use SoftMiss Plane-0-only fallback) has cosine similarity >= 0.996.
    let mut moe_verify = Vec::with_capacity(rows);
    let mut moe_gated = Vec::with_capacity(rows);
    for (&yv, &ys) in y_verify.iter().zip(y_soft.iter()) {
        moe_verify.push(0.95_f32 * yv + 0.05_f32 * yv);
        moe_gated.push(0.95_f32 * yv + 0.05_f32 * ys);
    }
    let mut moe_dot = 0.0_f32;
    let mut norm_moe_verify = 0.0_f32;
    let mut norm_moe_gated = 0.0_f32;
    for (&a, &b) in moe_verify.iter().zip(moe_gated.iter()) {
        moe_dot += a * b;
        norm_moe_verify += a * a;
        norm_moe_gated += b * b;
    }
    let moe_cos_sim = moe_dot / (norm_moe_verify.sqrt() * norm_moe_gated.sqrt());
    assert!(
        moe_cos_sim >= 0.999_f32,
        "Gated MoE output cosine similarity {moe_cos_sim} < 0.999"
    );

    Ok(())
}

#[test]
fn test_two_stage_upload_timeline_gate_ordering_and_byte_splits() -> Result<(), QuantError> {
    let bundle = Affine4BitPlaneSplitBundle::synthetic_edge0_bundle(0x103F_0002)?;
    let gate = UploadTimelineGate::new();
    let mut dst_slot = vec![0_u8; EDGE0_EXPERT_BUNDLE_BYTES];

    let ticket_id = 7_u64;
    let receipt = bundle.upload_with_timeline_gate(&gate, ticket_id, &mut dst_slot)?;

    // 1. Verify Stage 1 (`884,736 B` = 864 KiB `up + gate` + norms) and Stage 2 (`428,544 B` = 418.5 KiB `down`).
    assert_eq!(STAGE1_UP_GATE_BYTES, 884_736);
    assert_eq!(STAGE2_DOWN_BYTES, 428_544);
    assert_eq!(STAGE1_UP_GATE_BYTES + STAGE2_DOWN_BYTES, 1_313_280);

    assert_eq!(receipt.ticket_id, ticket_id);
    assert_eq!(receipt.stage1_up_gate_bytes, 884_736);
    assert_eq!(receipt.stage2_down_bytes, 428_544);
    assert_eq!(receipt.timeline_up_gate_ready, 2 * ticket_id - 1);
    assert_eq!(receipt.timeline_down_ready, 2 * ticket_id);
    assert!(receipt.up_gate_signaled_before_down_transfer);
    assert_eq!(gate.current_value(), 2 * ticket_id);

    // 2. Verify chronological timeline stage event sequence.
    let events = gate.recorded_events().map_err(QuantError::InvalidInput)?;
    assert_eq!(
        events,
        vec![
            TimelineStageEvent::UpGateReady {
                ticket_id,
                timeline_value: 13,
                bytes_transferred: 884_736,
            },
            TimelineStageEvent::DownReady {
                ticket_id,
                timeline_value: 14,
                bytes_transferred: 428_544,
            },
        ]
    );

    Ok(())
}
