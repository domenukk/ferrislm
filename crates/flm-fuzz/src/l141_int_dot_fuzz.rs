#![forbid(unsafe_code)]
//! `L141.B.2` + `L182.A`: Coverage-guided `LibAFL` (`HitcountsMapObserver<StdMapObserver>` +
//! `MaxMapFeedback`) + `Autarkie` differential fuzz harness for integer dot-product kernels.

use flm_quant::flm_cpu_kernels::{
    BlockIQ4_NL, BlockQ4_K, BlockQ8_0, BlockQ8_1, BlockQ8_K, CpuFeatureSet, CpuKernelTable,
    CpuKernelTier, avx_vnni_dot_q8_0_q8_1_raw, avx512_vnni_dot_q8_0_q8_1_raw,
};
use libafl::{executors::ExitKind, inputs::BytesInput};

use crate::{
    autarkie::{Autarkie, AutarkieCursor, AutarkieInput, SanitizerCoverage},
    coverage::{
        CorpusGrowthReport, CoverageRecorder, acquire_non_inproc_test_guard,
        run_coverage_guided_bytes_campaign,
    },
};

const INT_DOT_SEED: u64 = 0x141_B002_0000_u64;
const FP16_ONE_BITS: u16 = 0x3C00;
const FP16_HALF_BITS: u16 = 0x3800;

/// Structure-aware `Autarkie` test input covering block contents for integer dot products.
#[derive(Debug, Clone)]
pub struct IntDotFuzzCase {
    /// 32 signed activation bytes.
    pub qs: Vec<u8>,
    /// 4 packed 32-bit weight words (32 nibbles).
    pub packed_u4: Vec<u32>,
    /// 12 bytes of packed 6-bit scales for `Q4_K`.
    pub scales_k4: Vec<u8>,
    /// 128 bytes of packed 4-bit nibbles for `Q4_K`.
    pub qs_k4: Vec<u8>,
    /// 16 bytes for `Q8_K` subsegment sums.
    pub bsums_k8: Vec<u8>,
}

impl Autarkie for IntDotFuzzCase {
    fn generate(cursor: &mut AutarkieCursor<'_>, _depth: usize) -> Self {
        let mut qs = Vec::with_capacity(32);
        for _ in 0..32 {
            qs.push(cursor.next_u8());
        }
        let mut packed_u4 = Vec::with_capacity(4);
        for _ in 0..4 {
            packed_u4.push(cursor.next_u32());
        }
        let mut scales_k4 = Vec::with_capacity(12);
        for _ in 0..12 {
            scales_k4.push(cursor.next_u8() & 0x3F);
        }
        let mut qs_k4 = Vec::with_capacity(128);
        for _ in 0..128 {
            qs_k4.push(cursor.next_u8());
        }
        let mut bsums_k8 = Vec::with_capacity(16);
        for _ in 0..16 {
            bsums_k8.push(cursor.next_u8());
        }
        Self {
            qs,
            packed_u4,
            scales_k4,
            qs_k4,
            bsums_k8,
        }
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, _depth: usize) {
        if !self.qs.is_empty() {
            let idx = cursor.next_index(self.qs.len());
            if let Some(slot) = self.qs.get_mut(idx) {
                *slot = slot.wrapping_add(cursor.next_u8() | 1);
            }
        }
        if !self.packed_u4.is_empty() {
            let idx = cursor.next_index(self.packed_u4.len());
            if let Some(slot) = self.packed_u4.get_mut(idx) {
                *slot ^= cursor.next_u32() | 1;
            }
        }
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        for i in 0..32 {
            out.push(match self.qs.get(i) {
                Some(&val) => val,
                None => 0,
            });
        }
        for i in 0..4 {
            let word = match self.packed_u4.get(i) {
                Some(&val) => val,
                None => 0,
            };
            out.extend_from_slice(&word.to_le_bytes());
        }
        for i in 0..12 {
            out.push(
                (match self.scales_k4.get(i) {
                    Some(&val) => val,
                    None => 0,
                }) & 0x3F,
            );
        }
        for i in 0..128 {
            out.push(match self.qs_k4.get(i) {
                Some(&val) => val,
                None => 0,
            });
        }
        for i in 0..16 {
            out.push(match self.bsums_k8.get(i) {
                Some(&val) => val,
                None => 0,
            });
        }
    }
}

/// Report summarizing outcomes of the `int_dot_fuzz` harness.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntDotFuzzReport {
    /// Total fuzz iterations executed.
    pub iterations: usize,
    /// Total number of bit-exact integer partial sum matches across tiers.
    pub bit_exact_matches: usize,
    /// Total number of Gate R offset correction drop verifications.
    pub gate_r_verifications: usize,
    /// Covered `SanitizerCoverage` edges.
    pub covered_edges: usize,
}

struct IntDotVerifierCtx<'a> {
    scalar_table: &'a CpuKernelTable,
    supported: &'a [CpuKernelTier],
    detected: CpuFeatureSet,
    bit_exact_matches: &'a mut usize,
    gate_r_verifications: &'a mut usize,
    cov: &'a mut SanitizerCoverage,
    rec: &'a CoverageRecorder,
}

impl IntDotVerifierCtx<'_> {
    fn verify_q8_0_and_gate_r(&mut self, case: &IntDotFuzzCase, blk_q8_1: &BlockQ8_1, q_sum: i32) {
        let mut weights_q8_0 = [0i8; 32];
        for (slot, &b) in weights_q8_0.iter_mut().zip(case.qs.iter()) {
            *slot = b.wrapping_mul(7).cast_signed().clamp(-127, 127);
        }
        let blk_q8_0 = BlockQ8_0 {
            d: FP16_ONE_BITS,
            qs: weights_q8_0,
        };
        assert_eq!(blk_q8_0.d, FP16_ONE_BITS);

        let scalar_q8_0 = self
            .scalar_table
            .dot_q8_0_q8_1(&blk_q8_0.qs, &blk_q8_1.qs, q_sum);
        self.rec
            .record_value_bucket(2, u64::from(scalar_q8_0.unsigned_abs()));
        for &tier in self.supported {
            let table = CpuKernelTable::for_tier(tier);
            let tier_q8_0 = table.dot_q8_0_q8_1(&blk_q8_0.qs, &blk_q8_1.qs, q_sum);
            assert_eq!(tier_q8_0, scalar_q8_0);
            *self.bit_exact_matches = self.bit_exact_matches.saturating_add(1);
        }
        self.cov.record_edge(2);

        let q_sign_arm = match q_sum.cmp(&0) {
            std::cmp::Ordering::Less => 0,
            std::cmp::Ordering::Equal => 1,
            std::cmp::Ordering::Greater => 2,
        };
        self.rec.record_branch(3, q_sign_arm);

        if q_sum != 0 {
            if self.detected.supports_tier(CpuKernelTier::Avx512Vnni) {
                let raw_uncorrected = avx512_vnni_dot_q8_0_q8_1_raw(&blk_q8_0.qs, &blk_q8_1.qs);
                assert_ne!(raw_uncorrected, scalar_q8_0);
                assert_eq!(raw_uncorrected.wrapping_sub(scalar_q8_0), 128_i32 * q_sum);
                *self.gate_r_verifications = self.gate_r_verifications.saturating_add(1);
                self.cov.record_edge(3);
                self.rec.record_branch(4, 1);
            }
            if self.detected.supports_tier(CpuKernelTier::AvxVnni) {
                let raw_uncorrected = avx_vnni_dot_q8_0_q8_1_raw(&blk_q8_0.qs, &blk_q8_1.qs);
                assert_ne!(raw_uncorrected, scalar_q8_0);
                assert_eq!(raw_uncorrected.wrapping_sub(scalar_q8_0), 128_i32 * q_sum);
                *self.gate_r_verifications = self.gate_r_verifications.saturating_add(1);
                self.cov.record_edge(4);
                self.rec.record_branch(4, 2);
            }
        }
    }

    fn verify_iq4_nl_and_q4_k(&mut self, case: &IntDotFuzzCase, blk_q8_1: &BlockQ8_1, q_sum: i32) {
        let mut nibbles_iq4 = [0u8; 16];
        for (slot, &b) in nibbles_iq4.iter_mut().zip(case.qs.iter().take(16)) {
            *slot = b;
        }
        let blk_iq4 = BlockIQ4_NL {
            d: FP16_ONE_BITS,
            qs: nibbles_iq4,
        };
        let codes = blk_iq4.unpack_codebook_i8();
        let scalar_iq4 = self
            .scalar_table
            .dot_iq4_nl_q8_1(&codes, &blk_q8_1.qs, q_sum);
        self.rec
            .record_value_bucket(5, u64::from(scalar_iq4.unsigned_abs()));
        for &tier in self.supported {
            let table = CpuKernelTable::for_tier(tier);
            let tier_iq4 = table.dot_iq4_nl_q8_1(&codes, &blk_q8_1.qs, q_sum);
            assert_eq!(tier_iq4, scalar_iq4);
            *self.bit_exact_matches = self.bit_exact_matches.saturating_add(1);
        }
        self.cov.record_edge(5);

        let mut scales_k4 = [0u8; 12];
        for (slot, &b) in scales_k4.iter_mut().zip(case.scales_k4.iter()) {
            *slot = b & 0x3F;
        }
        let max_scale = match scales_k4.iter().copied().max().as_ref() {
            Some(&val) => val,
            None => 0,
        };
        self.rec.record_branch(6, usize::from(max_scale >> 3));

        let mut nibbles_q4k = [0u8; 128];
        for (slot, &b) in nibbles_q4k.iter_mut().zip(case.qs_k4.iter()) {
            *slot = b;
        }
        let blk_q4_k = BlockQ4_K {
            d: FP16_ONE_BITS,
            dmin: FP16_HALF_BITS,
            scales: scales_k4,
            qs: nibbles_q4k,
        };
        let mut act_256 = [0i8; 256];
        for (i, q) in act_256.iter_mut().enumerate() {
            *q = match blk_q8_1.qs.get(i % 32) {
                Some(&v) => v,
                None => 0,
            };
        }
        let mut bsums = [0i16; 16];
        for (i, bs) in bsums.iter_mut().enumerate() {
            let mut s = 0i16;
            for k in 0..16 {
                let val = match act_256.get(i * 16 + k) {
                    Some(&v) => v,
                    None => 0,
                };
                s = s.saturating_add(i16::from(val));
            }
            *bs = s;
        }
        let blk_q8_k = BlockQ8_K {
            d: 0.125,
            qs: act_256,
            bsums,
        };

        for j in 0..8 {
            let sub_packed = blk_q4_k.subblock_packed_u32(j);
            let q8_sub: &[i8] = match blk_q8_k.qs.get(j * 32..(j + 1) * 32) {
                Some(slice) => slice,
                None => &[],
            };
            let scalar_sub = self
                .scalar_table
                .dot_q4_k_q8_k_subblock(q8_sub, &sub_packed);
            self.rec.record_branch(7 + j, usize::from(scalar_sub >= 0));
            for &tier in self.supported {
                let table = CpuKernelTable::for_tier(tier);
                let tier_sub = table.dot_q4_k_q8_k_subblock(q8_sub, &sub_packed);
                assert_eq!(tier_sub, scalar_sub);
                *self.bit_exact_matches = self.bit_exact_matches.saturating_add(1);
            }
        }
        self.cov.record_edge(6);
    }
}

fn verify_int_dot_case(case: &IntDotFuzzCase, ctx: &mut IntDotVerifierCtx<'_>) {
    let mut act_i8 = [0i8; 32];
    for (slot, &b) in act_i8.iter_mut().zip(case.qs.iter()) {
        *slot = b.cast_signed().clamp(-127, 127);
    }
    let accum_i16: i16 = act_i8.iter().map(|&q| i16::from(q)).sum();
    let q_sum_f32 = f32::from(accum_i16);
    let q_sum = i32::from(accum_i16);
    ctx.rec
        .record_value_bucket(15, u64::from(q_sum.unsigned_abs()));
    let blk_q8_1 = BlockQ8_1 {
        d: 0.25,
        sum: 0.25 * q_sum_f32,
        qs: act_i8,
    };
    assert!(blk_q8_1.d > 0.0 && blk_q8_1.sum.is_finite());

    let mut packed_u4 = [0u32; 4];
    for (slot, &w) in packed_u4.iter_mut().zip(case.packed_u4.iter()) {
        *slot = w;
    }

    let scalar_affine = ctx.scalar_table.dot_affine4_q8_1(&blk_q8_1.qs, &packed_u4);
    ctx.rec
        .record_value_bucket(1, u64::from(scalar_affine.unsigned_abs()));
    for &tier in ctx.supported {
        let table = CpuKernelTable::for_tier(tier);
        let tier_affine = table.dot_affine4_q8_1(&blk_q8_1.qs, &packed_u4);
        assert_eq!(tier_affine, scalar_affine);
        *ctx.bit_exact_matches = ctx.bit_exact_matches.saturating_add(1);
    }
    ctx.cov.record_edge(1);

    ctx.verify_q8_0_and_gate_r(case, &blk_q8_1, q_sum);
    ctx.verify_iq4_nl_and_q4_k(case, &blk_q8_1, q_sum);
}

/// Run the coverage-guided `LibAFL` + `Autarkie` integer dot fuzz harness and return both
/// [`IntDotFuzzReport`] and [`CorpusGrowthReport`] (`L141.B.2`, `L182.A`).
///
/// # Panics
/// Panics if any SIMD integer dot-product tier diverges from scalar or if coverage map edges are zero.
#[must_use]
pub fn int_dot_fuzz_with_growth(iterations: usize) -> (IntDotFuzzReport, CorpusGrowthReport) {
    let scalar_table = CpuKernelTable::scalar();
    let supported = flm_quant::flm_cpu_kernels::supported_tiers();
    let detected = CpuFeatureSet::detect();

    let mut bit_exact_matches = 0usize;
    let mut gate_r_verifications = 0usize;
    let mut cov = SanitizerCoverage::new();

    let growth_res = run_coverage_guided_bytes_campaign(
        INT_DOT_SEED,
        vec![BytesInput::new(vec![0_u8; 32])],
        iterations.max(1),
        |input: &BytesInput, rec: &CoverageRecorder| {
            let decoded_input = AutarkieInput::<IntDotFuzzCase>::from_tape(input.as_ref());
            let mut case = decoded_input.value;
            let mut cursor = AutarkieCursor::new(input.as_ref());
            if cursor.next_bool() {
                case.autarkie_mutate(&mut cursor);
            }
            let mut ctx = IntDotVerifierCtx {
                scalar_table,
                supported: &supported,
                detected,
                bit_exact_matches: &mut bit_exact_matches,
                gate_r_verifications: &mut gate_r_verifications,
                cov: &mut cov,
                rec,
            };
            verify_int_dot_case(&case, &mut ctx);
            ExitKind::Ok
        },
    );
    let growth = match growth_res {
        Ok(g) => g,
        Err(err) => {
            tracing::error!(error = %err, "int_dot_fuzz LibAFL campaign failed");
            CorpusGrowthReport::default()
        }
    };
    {
        let _assert_guard = acquire_non_inproc_test_guard();
        assert!(growth.executions >= iterations.max(1));
        assert!(growth.nonzero_map_edges > 0);
        if iterations >= 16 {
            assert!(
                growth.corpus_grew(),
                "int_dot_fuzz must grow corpus under MaxMapFeedback: {growth:?}"
            );
        }
    }

    (
        IntDotFuzzReport {
            iterations: growth.executions,
            bit_exact_matches,
            gate_r_verifications,
            covered_edges: growth.nonzero_map_edges.max(cov.covered_edges()),
        },
        growth,
    )
}

/// Run the coverage-guided `LibAFL` + `Autarkie` structure-aware fuzz harness for integer dot kernels (`L141.B.2`, `L182.A`).
///
/// # Panics
/// Panics if any SIMD integer dot-product tier diverges from scalar or if coverage map edges are zero.
#[must_use]
pub fn int_dot_fuzz(iterations: usize) -> IntDotFuzzReport {
    int_dot_fuzz_with_growth(iterations).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_int_dot_fuzz_harness_runs() {
        let (report, growth) = int_dot_fuzz_with_growth(32);
        let _guard = acquire_non_inproc_test_guard();
        assert!(report.iterations >= 32);
        assert!(report.bit_exact_matches > 0);
        assert!(report.covered_edges > 0);
        assert!(growth.corpus_grew());
    }
}
