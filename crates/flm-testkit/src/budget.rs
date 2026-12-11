//! Memory budget definitions and regression verification per `docs/design/target_model.md` §2.7 and `docs/design/conformance_and_benchmarks.md` §9.8.

pub use flm_common::HARD_CEILING_BYTES;
use flm_common::{AttentionSpec, ModelSpec};

/// Bytes per expert bundle slice: 1,327,104 bytes (1.266 MiB).
pub const EXPERT_BUNDLE_BYTES: u64 = 1_327_104;

/// Default resident non-expert weights budget (~600 MB) including 4-bit embeddings and `lm_head`.
pub const BUDGET_RESIDENT_WEIGHTS_BYTES: u64 = 629_145_600;

/// Default activations, staging ring, and scratch budget (~100 MB).
pub const BUDGET_ACTIVATIONS_SCRATCH_BYTES: u64 = 104_857_600;

/// Default expert cache slot count (64 slots).
pub const DEFAULT_EXPERT_LRU_SLOTS: usize = 64;

/// Default context length (4096 tokens).
pub const DEFAULT_MAX_CONTEXT_LEN: usize = 4096;

/// Theoretical memory budget breakdown for an Flm model configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryBudget {
    /// Resident non-expert weights in bytes (including embeddings + `lm_head`).
    pub resident_weights_bytes: u64,
    /// Expert LRU cache allocation in bytes.
    pub expert_lru_bytes: u64,
    /// KDA recurrent states across all KDA layers (18 * 16 * 128 * 128 * 4 bytes).
    pub kda_recurrent_bytes: u64,
    /// KDA conv states across all KDA layers (18 * 3 * 2048 * 3 * 4 bytes).
    pub kda_conv_bytes: u64,
    /// MLA KV latent cache for context window (6 * 4096 * 576 * 4 bytes).
    pub mla_kv_latent_bytes: u64,
    /// Activations, staging ring, and scratch buffer allowance.
    pub activations_scratch_bytes: u64,
}

fn u64_to_f64(v: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
    let low = u32::from_le_bytes([b0, b1, b2, b3]);
    let high = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(high).mul_add(4_294_967_296.0, f64::from(low))
}

impl MemoryBudget {
    /// Compute the standard Flm-8B memory budget at default 4k context and 64 LRU slots.
    #[must_use]
    pub const fn edge0_8b_default() -> Self {
        // 18 KDA layers * 16 heads * 128 head_dim * 128 head_dim * 4 bytes (f32)
        let kda_recurrent = 18u64 * 16 * 128 * 128 * 4; // 18,874,368 bytes (~18 MB)
        // 18 KDA layers * 3 (q,k,v) * 2048 conv_dim * 3 (kernel_size - 1 frames) * 4 bytes
        let kda_conv = 18u64 * 3 * 2048 * 3 * 4; // 1,327,104 (~1.3 MB)
        // 6 MLA layers * 4096 tokens * 576 latent_dim * 4 bytes (f32)
        let mla_kv_latent = 6u64 * 4096 * 576 * 4; // 56,623,104 (~57 MB)
        // 64 slots * 1,327,104 bytes
        let expert_lru = 64u64 * EXPERT_BUNDLE_BYTES; // 84,934,656 (~81 MB)

        Self {
            resident_weights_bytes: BUDGET_RESIDENT_WEIGHTS_BYTES,
            expert_lru_bytes: expert_lru,
            kda_recurrent_bytes: kda_recurrent,
            kda_conv_bytes: kda_conv,
            mla_kv_latent_bytes: mla_kv_latent,
            activations_scratch_bytes: BUDGET_ACTIVATIONS_SCRATCH_BYTES,
        }
    }

    /// Compute theoretical budget from a model specification, max context length, and LRU slot count.
    #[must_use]
    pub fn for_spec(spec: &ModelSpec, max_context_len: usize, lru_slots: usize) -> Self {
        let mut kda_recurrent = 0u64;
        let mut kda_conv = 0u64;
        let mut mla_kv_latent = 0u64;

        for plan in &spec.layers {
            if let Some(attn_spec) = spec.attn_cfgs.get(plan.attn_cfg.get()) {
                match attn_spec {
                    AttentionSpec::Kda(kda) => {
                        let num_heads = kda.num_heads.get() as u64;
                        let head_dim = kda.head_dim as u64;
                        let rec_layer = num_heads
                            .saturating_mul(head_dim)
                            .saturating_mul(head_dim)
                            .saturating_mul(4);
                        kda_recurrent = kda_recurrent.saturating_add(rec_layer);

                        let conv_frames = kda.conv_kernel_size.saturating_sub(1).max(1) as u64;
                        let conv_dim = kda.conv_dim as u64;
                        let conv_layer = 3u64
                            .saturating_mul(conv_dim)
                            .saturating_mul(conv_frames)
                            .saturating_mul(4);
                        kda_conv = kda_conv.saturating_add(conv_layer);
                    }
                    AttentionSpec::Mla(mla) => {
                        let latent_dim =
                            mla.kv_lora_rank.saturating_add(mla.qk_rope_head_dim) as u64;
                        let mla_layer = (max_context_len as u64)
                            .saturating_mul(latent_dim)
                            .saturating_mul(4);
                        mla_kv_latent = mla_kv_latent.saturating_add(mla_layer);
                    }
                    AttentionSpec::Mamba2(m) => {
                        let d_inner = (m.num_heads.get() as u64).saturating_mul(m.head_dim as u64);
                        let rec_layer = d_inner.saturating_mul(m.d_state as u64).saturating_mul(4);
                        let conv_layer = (m.conv_kernel_size.saturating_sub(1) as u64)
                            .saturating_mul(d_inner)
                            .saturating_mul(4);
                        kda_recurrent = kda_recurrent.saturating_add(rec_layer);
                        kda_conv = kda_conv.saturating_add(conv_layer);
                    }
                    AttentionSpec::Rwkv7(r) => {
                        let channels = (r.num_heads.get() as u64).saturating_mul(r.head_dim as u64);
                        let rec_layer =
                            channels.saturating_mul(r.head_dim as u64).saturating_mul(4);
                        let shift_layer = channels.saturating_mul(2).saturating_mul(4);
                        kda_recurrent = kda_recurrent.saturating_add(rec_layer);
                        kda_conv = kda_conv.saturating_add(shift_layer);
                    }
                    AttentionSpec::Gqa(_) => {}
                }
            }
        }

        let expert_lru = (lru_slots as u64).saturating_mul(EXPERT_BUNDLE_BYTES);

        Self {
            resident_weights_bytes: BUDGET_RESIDENT_WEIGHTS_BYTES,
            expert_lru_bytes: expert_lru,
            kda_recurrent_bytes: kda_recurrent,
            kda_conv_bytes: kda_conv,
            mla_kv_latent_bytes: mla_kv_latent,
            activations_scratch_bytes: BUDGET_ACTIVATIONS_SCRATCH_BYTES,
        }
    }

    /// Calculate total peak budgeted bytes across all subsystems.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.resident_weights_bytes
            .saturating_add(self.expert_lru_bytes)
            .saturating_add(self.kda_recurrent_bytes)
            .saturating_add(self.kda_conv_bytes)
            .saturating_add(self.mla_kv_latent_bytes)
            .saturating_add(self.activations_scratch_bytes)
    }

    /// Total peak budgeted megabytes (in binary MiB or decimal MB).
    #[must_use]
    pub fn total_mb(&self) -> f64 {
        u64_to_f64(self.total_bytes()) / 1_000_000.0
    }

    /// Assert that the total budget is strictly within the hard ceiling of `docs/design/target_model.md` §2.7.
    ///
    /// # Panics
    /// Panics if total budget exceeds `HARD_CEILING_BYTES`.
    #[track_caller]
    pub fn assert_within_hard_ceiling(&self) {
        let total = self.total_bytes();
        assert!(
            total <= HARD_CEILING_BYTES,
            "Memory budget regression! Peak memory {total} bytes ({:.2} MB) exceeds hard ceiling {} bytes ({:.2} MB)",
            self.total_mb(),
            HARD_CEILING_BYTES,
            u64_to_f64(HARD_CEILING_BYTES) / 1_000_000.0
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_edge0_8b_default_budget_breakdown() {
        let budget = MemoryBudget::edge0_8b_default();

        // KDA recurrent state: 18 * 16 * 128 * 128 * 4 = 18,874,368 bytes (~18 MB)
        assert_eq!(budget.kda_recurrent_bytes, 18_874_368);
        // KDA conv state: 18 * 3 * 2048 * 3 * 4 = 1,327,104 (~1.3 MB)
        assert_eq!(budget.kda_conv_bytes, 1_327_104);
        // MLA KV latent cache: 6 * 4096 * 576 * 4 = 56,623,104 (~57 MB)
        assert_eq!(budget.mla_kv_latent_bytes, 56_623_104);
        // Expert LRU: 64 slots * 1.266 MiB = 84,934,656 (~81 MB)
        assert_eq!(budget.expert_lru_bytes, 84_934_656);

        // Sum matches the ~0.9 - 1.1 GB target
        let total = budget.total_bytes();
        assert!(total < HARD_CEILING_BYTES);
        budget.assert_within_hard_ceiling();
    }
}
