//! Zero-overhead nerdy turn introspection statistics, per-layer latency breakdown, and MoE heatmap.
//!
//! Provides `TurnNerdStats`, 2D active MoE expert heatmap, per-layer timings, and disk streaming
//! counters shared between `flm-cli` and the Flutter UI (`flm-ffi`).

use serde::{Deserialize, Serialize};

pub use super::live_phase::{LiveInferencePhase, LivePhaseSnapshot};

/// Per-layer timing and MoE routing breakdown recorded at zero compute overhead.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerTimingBreakdown {
    /// 0-based decoder layer index.
    pub layer_index: u32,
    /// Microseconds spent in Attention (`MLA` or `KDA` recurrent state update).
    pub attention_us: u64,
    /// Microseconds spent in router gate + top-k selection.
    pub moe_routing_us: u64,
    /// Microseconds spent in `gather_qmv` / `swiglu` routed expert GEMV dispatch.
    pub moe_dispatch_us: u64,
    /// Microseconds spent waiting for synchronous slot repair I/O (0 if resident hit).
    pub repair_io_us: u64,
    /// Top-k routed expert indices activated in this layer on the most recent token.
    pub active_expert_ids: Vec<u32>,
}

impl LayerTimingBreakdown {
    /// Total microseconds elapsed for this layer.
    #[must_use]
    pub const fn total_us(&self) -> u64 {
        self.attention_us
            .saturating_add(self.moe_routing_us)
            .saturating_add(self.moe_dispatch_us)
            .saturating_add(self.repair_io_us)
    }
}

/// Comprehensive zero-overhead nerdy turn statistics, memory peaks, streaming I/O metrics,
/// 2D active MoE expert heatmap, and per-layer latency breakdown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnNerdStats {
    /// Canonical model identifier used for this turn (e.g., `"edge0-8b"` or `"edge0-35b"`).
    pub model_id: String,
    /// Quantization scheme and weight format (e.g., `"Q4_K_M affine group=64 (SafeTensors)"`).
    pub weights_format: String,
    /// Total parameter count in billions (`8.0` or `35.0`).
    pub total_params_b: f32,
    /// Active parameter count per token in billions (`1.1` or `3.0`).
    pub active_params_b: f32,
    /// Average decode throughput in tokens per second.
    pub tokens_per_sec: f32,
    /// Time to first token in milliseconds.
    pub ttft_ms: f32,
    /// Prompt token count.
    pub prompt_tokens: u32,
    /// Generated completion token count.
    pub completion_tokens: u32,
    /// Peak host RAM RSS (`VmHWM`) observed during the turn in bytes.
    pub peak_rss_bytes: u64,
    /// Peak GPU VRAM allocated across buffers/arenas in bytes.
    pub peak_vram_bytes: u64,
    /// KV cache + recurrent state footprint in bytes.
    pub kv_cache_bytes: u64,
    /// Number of non-resident MoE experts loaded from disk/OPFS via repair I/O during this turn.
    pub experts_loaded_from_disk_count: u32,
    /// Total bytes streamed from disk/OPFS for expert slot repair during this turn.
    pub bytes_streamed_from_disk: u64,
    /// Overall MoE expert slot residency hit rate (`0.0..=1.0`).
    pub expert_cache_hit_rate: f32,
    /// Number of decoder layers (`L`).
    pub num_layers: u32,
    /// Number of routed MoE experts per layer (`E`).
    pub num_experts: u32,
    /// Active top-k experts selected per token (`K`).
    pub top_k: u32,
    /// 2D activation frequency matrix (`[layer][expert]`) counting how many times each expert was routed.
    /// Accumulated in O(1) host memory at zero GPU compute cost.
    pub expert_activation_heatmap: Vec<Vec<u32>>,
    /// Per-layer execution timing breakdown (`attention_us`, `moe_routing_us`, `moe_dispatch_us`, `repair_io_us`).
    pub layer_timings: Vec<LayerTimingBreakdown>,
    /// Detailed TTFT phase breakdown (`L153.F.1`).
    #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
    pub ttft_breakdown: Option<flm_runtime::TtftBreakdown>,
}

impl TurnNerdStats {
    /// Creates a new zero-initialized `TurnNerdStats` sized for `(num_layers, num_experts)`.
    #[must_use]
    pub fn new(
        model_id: impl Into<String>,
        weights_format: impl Into<String>,
        total_params_b: f32,
        active_params_b: f32,
        num_layers: u32,
        num_experts: u32,
        top_k: u32,
    ) -> Self {
        let heatmap = vec![vec![0u32; num_experts as usize]; num_layers as usize];
        Self {
            model_id: model_id.into(),
            weights_format: weights_format.into(),
            total_params_b,
            active_params_b,
            tokens_per_sec: 0.0,
            ttft_ms: 0.0,
            prompt_tokens: 0,
            completion_tokens: 0,
            peak_rss_bytes: 0,
            peak_vram_bytes: 0,
            kv_cache_bytes: 0,
            experts_loaded_from_disk_count: 0,
            bytes_streamed_from_disk: 0,
            expert_cache_hit_rate: 0.0,
            num_layers,
            num_experts,
            top_k,
            expert_activation_heatmap: heatmap,
            layer_timings: Vec::with_capacity(num_layers as usize),
            #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
            ttft_breakdown: None,
        }
    }

    /// Record detailed time-to-first-token breakdown telemetry (`L153.F.1`).
    #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
    pub const fn record_ttft_breakdown(&mut self, breakdown: flm_runtime::TtftBreakdown) {
        if self.prompt_tokens == 0 {
            self.prompt_tokens = breakdown.prompt_tokens;
        }
        self.ttft_breakdown = Some(breakdown);
    }

    /// O(1) zero-compute-overhead host counter update recording the top-k expert IDs selected
    /// by the router for `layer`.
    pub fn record_routed_experts(&mut self, layer: usize, expert_ids: &[u32]) {
        if let Some(row) = self.expert_activation_heatmap.get_mut(layer) {
            for &eid in expert_ids {
                if let Some(cell) = row.get_mut(eid as usize) {
                    *cell = cell.saturating_add(1);
                }
            }
        }
    }

    /// Formats a rich CLI nerd statistics & ASCII heatmap table for `flm chat --nerd-stats`.
    #[must_use]
    pub fn format_cli_nerd_table(&self) -> String {
        let rss_gb = f64::from(
            match u32::try_from(self.peak_rss_bytes.div_euclid(1024 * 1024)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u32::MAX,
            },
        ) / 1024.0;
        let vram_gb = f64::from(
            match u32::try_from(self.peak_vram_bytes.div_euclid(1024 * 1024)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u32::MAX,
            },
        ) / 1024.0;
        let disk_mb = f64::from(
            match u32::try_from(self.bytes_streamed_from_disk.div_euclid(1024)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u32::MAX,
            },
        ) / 1024.0;
        let kv_mb = f64::from(
            match u32::try_from(self.kv_cache_bytes.div_euclid(1024)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u32::MAX,
            },
        ) / 1024.0;
        let hit_pct = self.expert_cache_hit_rate * 100.0;
        let mut out = format!(
            "=== Turn Introspection & Nerd Stats ({}) ===\n\
             Weights: {} | Params: {:.1}B total ({:.1}B active, top-{})\n\
             Speed: {:.1} tok/s | TTFT: {:.1} ms | Tokens: {} prompt + {} completion\n\
             Memory Peaks: Host RSS {:.2} GB | GPU VRAM {:.2} GB | KV Cache {:.1} MB\n\
             MoE Streaming: {} experts loaded from disk ({:.2} MB read) | Slot Hit Rate: {:.1}%\n",
            self.model_id,
            self.weights_format,
            self.total_params_b,
            self.active_params_b,
            self.top_k,
            self.tokens_per_sec,
            self.ttft_ms,
            self.prompt_tokens,
            self.completion_tokens,
            rss_gb,
            vram_gb,
            kv_mb,
            self.experts_loaded_from_disk_count,
            disk_mb,
            hit_pct
        );
        #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
        if let Some(ref b) = self.ttft_breakdown {
            use std::fmt::Write as _;
            if let Err(err) = writeln!(
                out,
                "TTFT Breakdown: prepare {:.1}ms | lookup {:.1}ms | restore {:.1}ms | prefill {:.1}ms | sample {:.1}ms (reused: {}/{}, {:?})",
                b.prepare.as_secs_f64() * 1000.0,
                b.prefix_lookup.as_secs_f64() * 1000.0,
                b.restore.as_secs_f64() * 1000.0,
                b.prefill.as_secs_f64() * 1000.0,
                b.first_sample.as_secs_f64() * 1000.0,
                b.reused_tokens,
                b.prompt_tokens,
                b.reuse_outcome
            ) {
                tracing::warn!(error = %err, "Failed to format ttft breakdown into nerd stats table");
            }
        }
        if !self.layer_timings.is_empty() {
            out.push_str("Layer Timings (top 3 slowest layers):\n");
            let mut sorted = self.layer_timings.clone();
            sorted.sort_by_key(|b| std::cmp::Reverse(b.total_us()));
            for item in sorted.iter().take(3) {
                let line = format!(
                    "  L{:02}: total {} us (attn {} us | route {} us | dispatch {} us | io {} us)\n",
                    item.layer_index,
                    item.total_us(),
                    item.attention_us,
                    item.moe_routing_us,
                    item.moe_dispatch_us,
                    item.repair_io_us
                );
                out.push_str(&line);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_overhead_turn_nerd_stats_heatmap_and_live_phase() {
        let phase = LiveInferencePhase::RoutingMoeExperts {
            layer: 7,
            total_layers: 28,
            repair_io_loads: 2,
        };
        assert_eq!(
            phase.format_status_line(),
            "Routing MoE layer 8/28 (2 expert slot repair I/O)..."
        );

        let mut stats = TurnNerdStats::new(
            "edge0-8b",
            "Q4_K_M affine group=64 (SafeTensors)",
            8.0,
            1.1,
            28,
            64,
            8,
        );
        stats.record_routed_experts(0, &[3, 12, 63]);
        stats.record_routed_experts(0, &[3, 7]);
        assert_eq!(stats.expert_activation_heatmap[0][3], 2);
        assert_eq!(stats.expert_activation_heatmap[0][12], 1);
        assert_eq!(stats.expert_activation_heatmap[0][63], 1);
        assert_eq!(stats.expert_activation_heatmap[0][0], 0);

        stats.peak_rss_bytes = 1_420_000_000;
        stats.peak_vram_bytes = 3_850_000_000;
        stats.experts_loaded_from_disk_count = 14;
        stats.bytes_streamed_from_disk = 18_500_000;
        let table = stats.format_cli_nerd_table();
        assert!(table.contains("edge0-8b"));
        assert!(table.contains("14 experts loaded from disk"));
    }

    #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
    #[test]
    fn test_record_ttft_breakdown_surfaces_in_cli_table() {
        let mut stats = TurnNerdStats::new(
            "edge0-8b",
            "Q4_K_M affine group=64 (SafeTensors)",
            8.0,
            1.1,
            28,
            64,
            8,
        );
        let breakdown = flm_runtime::TtftBreakdown {
            mount: std::time::Duration::from_millis(5),
            warm_up_wait: std::time::Duration::ZERO,
            prepare: std::time::Duration::from_millis(2),
            prefix_lookup: std::time::Duration::from_millis(1),
            restore: std::time::Duration::from_millis(3),
            prefill: std::time::Duration::from_millis(40),
            first_sample: std::time::Duration::from_millis(4),
            prompt_tokens: 128,
            reused_tokens: 64,
            reuse_outcome: flm_runtime::ReuseOutcome::Extension,
            pipeline_compiles: 0,
            host_syncs: 1,
            prefill_chunks: 1,
        };
        stats.record_ttft_breakdown(breakdown);
        let table = stats.format_cli_nerd_table();
        assert!(table.contains("TTFT Breakdown: prepare 2.0ms"));
        assert!(table.contains("reused: 64/128"));
    }
}
