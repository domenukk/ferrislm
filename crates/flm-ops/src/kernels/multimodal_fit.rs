//! Qwen3-VL `DeepStack` intermediate visual residual injection and Ollama 3-phase
//! `Fit -> Alloc -> Commit` worst-case graph / `mmproj` VRAM reservation (`L110.M.1`).

use std::ops::Range;

use flm_common::{Error, LayerIdx, Result};

/// Default `1 GiB` VRAM safety headroom when fitting `mmproj` on GPU (`ollama:llm/llama_server.go:706-745`).
pub const DEFAULT_MMPROJ_HEADROOM_BYTES: u64 = 1024 * 1024 * 1024;

/// Synthetic worst-case vision token count for a `2048x2048` image grid (`32x32` spatial stride = `4096` tokens).
pub const VISION_2048_SYNTHETIC_TOKENS: usize = 4096;

/// Error message for mismatched hidden state buffer length.
const ERR_HIDDEN_LEN_MISMATCH: &str =
    "DeepStack hidden_states length does not match total_tokens * hidden_size";
/// Error message for mismatched hidden dimension.
const ERR_HIDDEN_DIM_MISMATCH: &str =
    "DeepStack visual_embeds hidden_size does not match decoder hidden_size";
/// Error message for out-of-bounds vision token span.
const ERR_VISION_SPAN_OOB: &str =
    "DeepStack vision_token_span exceeds total_tokens in decoder batch";
/// Error message for mismatched per-layer visual feature map length.
const ERR_VISUAL_EMBED_LEN_MISMATCH: &str = "DeepStack per-layer visual feature map length does not match vision_token_span.len() * hidden_size";

/// Multi-level `ViT` feature maps (`deepstack_visual_embeds[layer_idx]`) injected into early
/// `Qwen3-VL` text decoder layers (`0..deepstack_layers`, `ollama:model/models/qwen3vl/model.go:132-158`).
#[derive(Debug, Clone, PartialEq)]
pub struct DeepStackVisualEmbeds {
    /// Per-layer visual residual embeddings `[deepstack_layers][num_vision_tokens * hidden_size]`.
    pub visual_embeds: Vec<Vec<f32>>,
    /// Contiguous or bounded token row span `[start..end)` occupied by vision patch tokens.
    pub vision_token_span: Range<usize>,
    /// Decoder hidden dimension `D`.
    pub hidden_size: usize,
}

impl DeepStackVisualEmbeds {
    /// Construct validated `DeepStack` multi-level visual feature maps for `vision_token_span`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if any layer feature map length differs from
    /// `vision_token_span.len() * hidden_size` or `hidden_size == 0`.
    pub fn new(
        visual_embeds: Vec<Vec<f32>>,
        vision_token_span: Range<usize>,
        hidden_size: usize,
    ) -> Result<Self> {
        if hidden_size == 0 {
            return Err(Error::Config(ERR_HIDDEN_DIM_MISMATCH.to_owned()));
        }
        let expected_len = vision_token_span.len().saturating_mul(hidden_size);
        for layer_map in &visual_embeds {
            if layer_map.len() != expected_len {
                return Err(Error::Config(ERR_VISUAL_EMBED_LEN_MISMATCH.to_owned()));
            }
        }
        Ok(Self {
            visual_embeds,
            vision_token_span,
            hidden_size,
        })
    }

    /// Number of early text decoder layers that receive `DeepStack` visual residual injection.
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.visual_embeds.len()
    }
}

/// Inject `deepstack_visual_embeds[layer_idx]` into `hidden_states` strictly on `vision_token_span`
/// after early text decoder layer `layer_idx` (`0..deepstack_layers`).
///
/// Returns `Ok(true)` if `layer_idx < deepstack.num_layers()` and visual residuals were added,
/// or `Ok(false)` if `layer_idx >= deepstack.num_layers()` (leaving `hidden_states` untouched).
///
/// # Errors
///
/// Returns [`Error::Config`] if dimensions or token spans are out of bounds.
pub fn inject_deepstack_visual_residual(
    hidden_states: &mut [f32],
    total_tokens: usize,
    hidden_size: usize,
    layer_idx: LayerIdx,
    deepstack: &DeepStackVisualEmbeds,
) -> Result<bool> {
    if hidden_states.len() != total_tokens.saturating_mul(hidden_size) {
        return Err(Error::Config(ERR_HIDDEN_LEN_MISMATCH.to_owned()));
    }
    if deepstack.hidden_size != hidden_size {
        return Err(Error::Config(ERR_HIDDEN_DIM_MISMATCH.to_owned()));
    }
    if deepstack.vision_token_span.start > deepstack.vision_token_span.end
        || deepstack.vision_token_span.end > total_tokens
    {
        return Err(Error::Config(ERR_VISION_SPAN_OOB.to_owned()));
    }

    let Some(layer_visual) = deepstack.visual_embeds.get(layer_idx.get()) else {
        return Ok(false);
    };
    let expected_len = deepstack
        .vision_token_span
        .len()
        .saturating_mul(hidden_size);
    if layer_visual.len() != expected_len {
        return Err(Error::Config(ERR_VISUAL_EMBED_LEN_MISMATCH.to_owned()));
    }

    let start_float = deepstack
        .vision_token_span
        .start
        .saturating_mul(hidden_size);
    let end_float = deepstack.vision_token_span.end.saturating_mul(hidden_size);
    let Some(target_slice) = hidden_states.get_mut(start_float..end_float) else {
        return Err(Error::Config(ERR_VISION_SPAN_OOB.to_owned()));
    };

    for (dst, &vis) in target_slice.iter_mut().zip(layer_visual.iter()) {
        *dst += vis;
    }

    Ok(true)
}

/// Lightweight `Qwen3Vl` text decoder stack runner verifying layerwise `DeepStack` residual injection (`L110.M.1`).
#[derive(Debug, Clone)]
pub struct Qwen3VlTextDecoder {
    /// Total number of decoder layers (`L`).
    pub num_layers: usize,
    /// Hidden size (`D`).
    pub hidden_size: usize,
    /// Per-layer residual scale (`1.0` for identity residual pass-through per decoder block).
    pub layer_scales: Vec<f32>,
}

impl Qwen3VlTextDecoder {
    /// Construct a `Qwen3Vl` text decoder stack with `num_layers` layers of dimension `hidden_size`.
    #[must_use]
    pub fn new(num_layers: usize, hidden_size: usize) -> Self {
        Self {
            num_layers,
            hidden_size,
            layer_scales: vec![1.0; num_layers],
        }
    }

    /// Execute all `num_layers` decoder layers in-place on `hidden_states` (`[total_tokens, hidden_size]`),
    /// injecting `deepstack.visual_embeds[l]` strictly into `deepstack.vision_token_span` after each layer
    /// `l < deepstack.num_layers()`.
    ///
    /// Returns the count of decoder layers that applied `DeepStack` visual residual injection.
    ///
    /// # Errors
    ///
    /// Returns an error if `hidden_states` dimensions or `deepstack` spans are invalid.
    pub fn forward_with_deepstack(
        &self,
        hidden_states: &mut [f32],
        total_tokens: usize,
        deepstack: Option<&DeepStackVisualEmbeds>,
    ) -> Result<usize> {
        if hidden_states.len() != total_tokens.saturating_mul(self.hidden_size) {
            return Err(Error::Config(ERR_HIDDEN_LEN_MISMATCH.to_owned()));
        }
        let mut injected_layers = 0usize;
        for (layer_idx, &scale) in self.layer_scales.iter().enumerate().take(self.num_layers) {
            if (scale - 1.0).abs() > f32::EPSILON {
                for val in hidden_states.iter_mut() {
                    *val *= scale;
                }
            }
            if let Some(ds) = deepstack
                && inject_deepstack_visual_residual(
                    hidden_states,
                    total_tokens,
                    self.hidden_size,
                    LayerIdx::new(layer_idx),
                    ds,
                )?
            {
                injected_layers += 1;
            }
        }
        Ok(injected_layers)
    }
}

/// Placement decision for multimodal projector (`mmproj`) weights during 3-phase `Fit -> Alloc -> Commit` (`L110.M.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmprojPlacement {
    /// Both LLM and `mmproj` weights + worst-case vision graph fit within free GPU VRAM.
    GpuResident,
    /// `Fit` detected a VRAM overflow with `mmproj` on GPU and automatically offloaded `mmproj` to CPU RAM.
    CpuOffload,
}

/// Phase in Ollama's 3-phase `Fit -> Alloc -> Commit` memory reservation protocol (`L110.M.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocationPhase {
    /// Phase 1: Dry-run worst-case graph and weight memory sizing before touching `vkAllocateMemory`.
    Fit,
    /// Phase 2: Worst-case compute graph & KV arena reservation.
    Alloc,
    /// Phase 3: Final weight commitment onto GPU / CPU placement.
    Commit,
}

/// Specification for a 3-phase `Fit -> Alloc -> Commit` dry-run memory reservation (`L110.M.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorstCaseGraphSpec {
    /// Available free GPU VRAM in bytes.
    pub free_vram_bytes: u64,
    /// LLM backbone weight footprint in bytes.
    pub llm_weight_bytes: u64,
    /// Multimodal projector (`mmproj`) weight footprint in bytes.
    pub mmproj_weight_bytes: u64,
    /// Worst-case compute graph + activation arena footprint (`prefill_batch_size` + `2048x2048` synthetic vision tokens + `parallel_decode_slots`).
    pub worst_case_graph_bytes: u64,
    /// Optional extra GPU VRAM safety headroom required when keeping `mmproj` on GPU.
    pub headroom_bytes: u64,
}

impl WorstCaseGraphSpec {
    /// Construct a 3-phase memory fit specification with explicit byte budgets.
    #[must_use]
    pub const fn new(
        free_vram_bytes: u64,
        llm_weight_bytes: u64,
        mmproj_weight_bytes: u64,
        worst_case_graph_bytes: u64,
    ) -> Self {
        Self {
            free_vram_bytes,
            llm_weight_bytes,
            mmproj_weight_bytes,
            worst_case_graph_bytes,
            headroom_bytes: 0,
        }
    }

    /// Attach an additional VRAM safety headroom requirement when `mmproj` is kept on GPU.
    #[must_use]
    pub const fn with_headroom_bytes(mut self, headroom_bytes: u64) -> Self {
        self.headroom_bytes = headroom_bytes;
        self
    }
}

/// Outcome of a successful 3-phase `Fit -> Alloc -> Commit` worst-case graph reservation (`L110.M.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorstCaseGraphReservation {
    /// Final completed phase (`AllocationPhase::Commit`).
    pub phase: AllocationPhase,
    /// Selected placement for the `mmproj` multimodal projector (`GpuResident` vs `CpuOffload`).
    pub mmproj_placement: MmprojPlacement,
    /// Total bytes committed on GPU (`llm_weight_bytes + worst_case_graph_bytes [+ mmproj_weight_bytes]`).
    pub gpu_committed_bytes: u64,
    /// Bytes offloaded to CPU RAM (`mmproj_weight_bytes` when `MmprojPlacement::CpuOffload`).
    pub cpu_offloaded_bytes: u64,
    /// Bytes of GPU VRAM overflow caught during the dry-run `Fit` phase before `vkAllocateMemory` OOM.
    pub gpu_overflow_avoided_bytes: u64,
    /// Reserved worst-case graph bytes on GPU.
    pub worst_case_graph_bytes: u64,
}

/// Error returned when even after `MmprojPlacement::CpuOffload` the LLM + worst-case graph exceeds free VRAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorstCaseGraphFitError {
    /// Phase in which reservation failed (`AllocationPhase::Fit`).
    pub phase: AllocationPhase,
    /// Minimum required GPU bytes after CPU offload fallback.
    pub required_gpu_bytes: u64,
    /// Available free GPU VRAM bytes.
    pub free_vram_bytes: u64,
}

impl std::fmt::Display for WorstCaseGraphFitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "worst-case graph Fit failed in {:?}: required {} bytes > free VRAM {} bytes",
            self.phase, self.required_gpu_bytes, self.free_vram_bytes
        )
    }
}

impl std::error::Error for WorstCaseGraphFitError {}

/// Run Ollama's 3-phase `Fit -> Alloc -> Commit` worst-case graph memory reservation (`L110.M.1`).
///
/// During Phase 1 (`Fit`), checks if `llm_weight_bytes + mmproj_weight_bytes + worst_case_graph_bytes + headroom_bytes`
/// fits within `free_vram_bytes`. If it overflows, catches the overflow **before** `vkAllocateMemory` OOMs
/// and automatically retries dry-run `Fit` with `MmprojPlacement::CpuOffload` (`llm_weight_bytes + worst_case_graph_bytes`).
///
/// # Errors
///
/// Returns [`WorstCaseGraphFitError`] if `llm_weight_bytes + worst_case_graph_bytes > free_vram_bytes`.
pub const fn reserve_worst_case_graph(
    spec: &WorstCaseGraphSpec,
) -> std::result::Result<WorstCaseGraphReservation, WorstCaseGraphFitError> {
    // Phase 1: Fit (try GpuResident first)
    let gpu_with_mmproj = spec
        .llm_weight_bytes
        .saturating_add(spec.mmproj_weight_bytes)
        .saturating_add(spec.worst_case_graph_bytes)
        .saturating_add(spec.headroom_bytes);

    if gpu_with_mmproj <= spec.free_vram_bytes {
        // Phase 2 (Alloc) -> Phase 3 (Commit) with GpuResident mmproj
        return Ok(WorstCaseGraphReservation {
            phase: AllocationPhase::Commit,
            mmproj_placement: MmprojPlacement::GpuResident,
            gpu_committed_bytes: spec
                .llm_weight_bytes
                .saturating_add(spec.mmproj_weight_bytes)
                .saturating_add(spec.worst_case_graph_bytes),
            cpu_offloaded_bytes: 0,
            gpu_overflow_avoided_bytes: 0,
            worst_case_graph_bytes: spec.worst_case_graph_bytes,
        });
    }

    let overflow_bytes = gpu_with_mmproj.saturating_sub(spec.free_vram_bytes);

    // Automatic dry-run Fit retry with MmprojPlacement::CpuOffload
    let gpu_without_mmproj = spec
        .llm_weight_bytes
        .saturating_add(spec.worst_case_graph_bytes);

    if gpu_without_mmproj <= spec.free_vram_bytes {
        // Phase 2 (Alloc) -> Phase 3 (Commit) with CpuOffload mmproj
        return Ok(WorstCaseGraphReservation {
            phase: AllocationPhase::Commit,
            mmproj_placement: MmprojPlacement::CpuOffload,
            gpu_committed_bytes: gpu_without_mmproj,
            cpu_offloaded_bytes: spec.mmproj_weight_bytes,
            gpu_overflow_avoided_bytes: overflow_bytes,
            worst_case_graph_bytes: spec.worst_case_graph_bytes,
        });
    }

    Err(WorstCaseGraphFitError {
        phase: AllocationPhase::Fit,
        required_gpu_bytes: gpu_without_mmproj,
        free_vram_bytes: spec.free_vram_bytes,
    })
}
