//! SIMD-accelerated and scalar single-head KDA gated delta-rule step plus decode scratch.

use crate::constants::KDA_HEAD_DIM;

const KDA_SIMD_LANES: usize = 8;
const KDA_MAX_SIMD_CHUNKS: usize = 16;
const _: () = assert!(KDA_MAX_SIMD_CHUNKS * KDA_SIMD_LANES == KDA_HEAD_DIM);

#[derive(Default)]
pub(super) struct KdaDecodeScratch {
    pub(super) q_raw: Vec<f32>,
    pub(super) k_raw: Vec<f32>,
    pub(super) v_raw: Vec<f32>,
    pub(super) q_conv: Vec<f32>,
    pub(super) k_conv: Vec<f32>,
    pub(super) v_conv: Vec<f32>,
    pub(super) decay: Vec<f32>,
    pub(super) gate: Vec<f32>,
    pub(super) y_heads: Vec<f32>,
    pub(super) beta: Vec<f32>,
}

impl KdaDecodeScratch {
    const EMPTY: Self = Self {
        q_raw: Vec::new(),
        k_raw: Vec::new(),
        v_raw: Vec::new(),
        q_conv: Vec::new(),
        k_conv: Vec::new(),
        v_conv: Vec::new(),
        decay: Vec::new(),
        gate: Vec::new(),
        y_heads: Vec::new(),
        beta: Vec::new(),
    };

    pub(super) fn reserve(&mut self, p_dim: usize, n_heads: usize) {
        for buf in [
            &mut self.q_raw,
            &mut self.k_raw,
            &mut self.v_raw,
            &mut self.q_conv,
            &mut self.k_conv,
            &mut self.v_conv,
            &mut self.decay,
            &mut self.gate,
            &mut self.y_heads,
        ] {
            if buf.len() < p_dim {
                buf.resize(p_dim, 0.0);
            }
        }
        if self.beta.len() < n_heads {
            self.beta.resize(n_heads, 0.0);
        }
    }
}

std::thread_local! {
    pub(super) static KDA_DECODE_SCRATCH: std::cell::Cell<KdaDecodeScratch> =
        const { std::cell::Cell::new(KdaDecodeScratch::EMPTY) };
}

#[derive(Clone, Copy)]
pub(super) struct KdaHeadStepInputs<'a> {
    pub(super) q: &'a [f32],
    pub(super) k: &'a [f32],
    pub(super) v: &'a [f32],
    pub(super) d: &'a [f32],
    pub(super) b_val: f32,
    pub(super) head_dim: usize,
}

#[inline]
pub(super) fn step_kda_head_f32(
    inp: KdaHeadStepInputs<'_>,
    state_head: &mut [f32],
    out_slice: &mut [f32],
) {
    use wide::{bytemuck::cast, f32x8};

    let KdaHeadStepInputs {
        q: q_slice,
        k: k_slice,
        v: v_slice,
        d: d_slice,
        b_val,
        head_dim,
    } = inp;

    if head_dim > 0 && head_dim <= KDA_HEAD_DIM && head_dim.is_multiple_of(KDA_SIMD_LANES) {
        let n_chunks = head_dim.div_euclid(KDA_SIMD_LANES);
        let mut q_vecs = [f32x8::ZERO; KDA_MAX_SIMD_CHUNKS];
        let mut k_vecs = [f32x8::ZERO; KDA_MAX_SIMD_CHUNKS];
        let mut decay_vecs = [f32x8::ZERO; KDA_MAX_SIMD_CHUNKS];
        let mut decayed_k_vecs = [f32x8::ZERO; KDA_MAX_SIMD_CHUNKS];
        for (((qv, kv), (dv, dkv)), ((&qc, &kc), &dc)) in q_vecs
            .iter_mut()
            .zip(&mut k_vecs)
            .zip(decay_vecs.iter_mut().zip(&mut decayed_k_vecs))
            .zip(
                q_slice
                    .as_chunks::<KDA_SIMD_LANES>()
                    .0
                    .iter()
                    .zip(k_slice.as_chunks::<KDA_SIMD_LANES>().0)
                    .zip(d_slice.as_chunks::<KDA_SIMD_LANES>().0),
            )
        {
            let q = cast::<[f32; KDA_SIMD_LANES], f32x8>(qc);
            let k = cast::<[f32; KDA_SIMD_LANES], f32x8>(kc);
            let d = cast::<[f32; KDA_SIMD_LANES], f32x8>(dc);
            *qv = q;
            *kv = k;
            *dv = d;
            *dkv = d * k;
        }
        if let (Some(q_active), Some(k_active), Some(decay_active), Some(decayed_k_active)) = (
            q_vecs.get(..n_chunks),
            k_vecs.get(..n_chunks),
            decay_vecs.get(..n_chunks),
            decayed_k_vecs.get(..n_chunks),
        ) {
            for ((out_acc_elem, &v_val), s_row) in out_slice
                .iter_mut()
                .zip(v_slice)
                .zip(state_head.chunks_exact_mut(head_dim))
            {
                let mut s_vecs = [f32x8::ZERO; KDA_MAX_SIMD_CHUNKS];
                let mut sum_vec = f32x8::ZERO;
                for ((sv, &sc), &dk) in s_vecs
                    .iter_mut()
                    .zip(s_row.as_chunks::<KDA_SIMD_LANES>().0)
                    .zip(decayed_k_active)
                {
                    let s = cast::<[f32; KDA_SIMD_LANES], f32x8>(sc);
                    *sv = s;
                    sum_vec += s * dk;
                }
                let sum = sum_vec.reduce_add();
                let v_old_val = if sum.is_nan() { 0.0 } else { sum };
                let v_clean = if v_val.is_nan() { 0.0 } else { v_val };
                let bv = f32x8::splat(b_val * (v_clean - v_old_val));

                let mut out_vec = f32x8::ZERO;
                if let Some(s_active) = s_vecs.get(..n_chunks) {
                    for (((sc_dst, &s), (&d, &k)), &q) in s_row
                        .as_chunks_mut::<KDA_SIMD_LANES>()
                        .0
                        .iter_mut()
                        .zip(s_active)
                        .zip(decay_active.iter().zip(k_active))
                        .zip(q_active)
                    {
                        let s_clean = s.is_nan().select(f32x8::ZERO, s);
                        let updated = s_clean * d + bv * k;
                        let clean = updated.is_nan().select(f32x8::ZERO, updated);
                        *sc_dst = cast::<f32x8, [f32; KDA_SIMD_LANES]>(clean);
                        out_vec += clean * q;
                    }
                }
                let out_acc = out_vec.reduce_add();
                *out_acc_elem = if out_acc.is_nan() { 0.0 } else { out_acc };
            }
            return;
        }
    }

    for ((out_acc_elem, &v_val), s_row) in out_slice
        .iter_mut()
        .zip(v_slice)
        .zip(state_head.chunks_exact_mut(head_dim))
    {
        let sum: f32 = s_row
            .iter()
            .zip(d_slice)
            .zip(k_slice)
            .map(|((&s, &d), &k)| s * d * k)
            .sum();
        let v_old_val = if sum.is_nan() { 0.0 } else { sum };
        let v_clean = if v_val.is_nan() { 0.0 } else { v_val };
        let bv = b_val * (v_clean - v_old_val);
        let mut out_acc = 0.0f32;
        for (s_elem, (&d_val, (&k_val, &q_val))) in s_row
            .iter_mut()
            .zip(d_slice.iter().zip(k_slice.iter().zip(q_slice)))
        {
            let s_clean = if s_elem.is_nan() { 0.0 } else { *s_elem };
            let updated_s = s_clean * d_val + bv * k_val;
            let clean_s = if updated_s.is_nan() { 0.0 } else { updated_s };
            *s_elem = clean_s;
            out_acc += clean_s * q_val;
        }
        *out_acc_elem = if out_acc.is_nan() { 0.0 } else { out_acc };
    }
}
