//! Global architecture constants and memory ceilings for Flm.

/// One kibibyte (KiB) in bytes (1,024).
pub const KIB: u64 = 1024;
/// One mebibyte (MiB) in bytes (1,048,576).
pub const MIB: u64 = 1024 * KIB;
/// One gibibyte (GiB) in bytes (1,073,741,824).
pub const GIB: u64 = 1024 * MIB;

/// Hard ceiling for peak memory allocation across all components for edge0-8b at 4k context.
/// Set to 1.1 GB (1,181,116,006 bytes) per `docs/design/target_model.md` §2.7.
pub const HARD_CEILING_BYTES: u64 = 1_181_116_006;

/// High-precision epsilon specifically assigned to the MoE router denominator sum.
/// Must only be used inside f32 accumulation logic, as 1e-20 flushes to 0 in f16!
pub const ROUTER_DENOM_EPS: f32 = 1e-20;

/// Number of bytes required to hold recurrent KDA state.
/// Pre-calculated as 20,643,840 bytes for 18 layers.
pub const KDA_STATE_BYTES: usize = 20_643_840;

/// Number of bytes generated per token into the MLA Latent KV Cache.
/// Calculated as 6,912 bytes per token.
pub const MLA_BYTES_PER_TOKEN: usize = 6_912;

/// Memory page size threshold for configuring Mla allocations.
/// Represents exactly 256 tokens * 6,912 bytes/token = 1,769,472 bytes per block.
pub const MLA_PAGE_BYTES: usize = 256 * MLA_BYTES_PER_TOKEN;
