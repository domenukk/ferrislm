//! GPU tensor tap registry for intermediate activation capture and inspection (`docs/design/conformance_and_benchmarks.md` §9.10, I2).

use std::sync::{Arc, Mutex};

use flm_common::LayerIdx;
use gpu_compute::{Binding, CommandStream, ComputeDevice, TypedBuffer};
use serde::{Deserialize, Serialize};

/// Stage constant for pre-attention layernorm output.
pub const STAGE_INPUT_NORM: &str = "input_norm";
/// Stage constant for attention projection / mixer output.
pub const STAGE_ATTENTION: &str = "attention";
/// Stage constant for post-attention layernorm output.
pub const STAGE_POST_ATTN_NORM: &str = "post_attn_norm";
/// Stage constant for `MoE` router raw gating logits.
pub const STAGE_ROUTER_LOGITS: &str = "router_logits";
/// Stage constant for `MoE` router top-k selected expert indices.
pub const STAGE_ROUTER_TOPK: &str = "router_topk";
/// Stage constant for routed expert gate projections.
pub const STAGE_EXPERT_GATE: &str = "expert_gate";
/// Stage constant for routed expert up projections.
pub const STAGE_EXPERT_UP: &str = "expert_up";
/// Stage constant for routed expert down projections / outputs.
pub const STAGE_EXPERT_DOWN: &str = "expert_down";
/// Stage constant for MLP block combined output.
pub const STAGE_MLP_OUT: &str = "mlp_out";
/// Stage constant for post-layer residual output.
pub const STAGE_RESIDUAL: &str = "residual";
/// Stage constant for final pre-LM-head layernorm output.
pub const STAGE_FINAL_NORM: &str = "final_norm";
/// Stage constant for final vocabulary logits.
pub const STAGE_LOGITS: &str = "logits";

/// All recognized standard tap stage names in graph execution order.
pub const ALL_STAGE_NAMES: &[&str] = &[
    STAGE_INPUT_NORM,
    STAGE_ATTENTION,
    STAGE_POST_ATTN_NORM,
    STAGE_ROUTER_LOGITS,
    STAGE_ROUTER_TOPK,
    STAGE_EXPERT_GATE,
    STAGE_EXPERT_UP,
    STAGE_EXPERT_DOWN,
    STAGE_MLP_OUT,
    STAGE_RESIDUAL,
    STAGE_FINAL_NORM,
    STAGE_LOGITS,
];

/// A single recorded tap on a GPU tensor.
#[derive(Debug)]
pub struct TensorTapEntry {
    /// Layer index, or `None` for global stages (e.g. final norm, logits).
    pub layer: Option<LayerIdx>,
    /// Stage name matching one of the `STAGE_*` constants.
    pub stage: &'static str,
    /// Destination host-visible buffer.
    pub buffer: TypedBuffer<f32>,
    /// Number of elements in the tensor.
    pub num_elements: usize,
    /// Whether the tensor holds u32 values (e.g. top-k indices).
    pub is_u32: bool,
}

/// Host-side snapshot of a tapped tensor with summary statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TappedTensorSnapshot {
    /// Layer index, if layer-specific.
    pub layer: Option<usize>,
    /// Stage identifier.
    pub stage: String,
    /// Number of elements.
    pub num_elements: usize,
    /// Minimum value (NaN if empty).
    pub min: f64,
    /// Maximum value (NaN if empty).
    pub max: f64,
    /// Mean value.
    pub mean: f64,
    /// L2 norm of the tensor vector.
    pub l2_norm: f64,
    /// Raw f32 values.
    pub values: Vec<f32>,
}

/// Registry of tapped tensor stages on GPU forward execution passes (`docs/design/conformance_and_benchmarks.md` §9.10, I2).
pub struct TensorTapRegistry {
    context: Arc<dyn ComputeDevice>,
    enabled_stages: std::collections::HashSet<String>,
    enabled_layers: Option<std::collections::HashSet<usize>>,
    taps: Mutex<Vec<TensorTapEntry>>,
}

impl std::fmt::Debug for TensorTapRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TensorTapRegistry")
            .field("enabled_stages", &self.enabled_stages)
            .field("enabled_layers", &self.enabled_layers)
            .finish_non_exhaustive()
    }
}

impl TensorTapRegistry {
    /// Create a new empty tensor tap registry on the given context.
    #[must_use]
    pub fn new(context: Arc<dyn ComputeDevice>) -> Self {
        Self {
            context,
            enabled_stages: std::collections::HashSet::new(),
            enabled_layers: None,
            taps: Mutex::new(Vec::new()),
        }
    }

    /// Enable all standard named stages for all layers.
    pub fn enable_all(&mut self) {
        for &s in ALL_STAGE_NAMES {
            self.enabled_stages.insert(s.to_owned());
        }
        self.enabled_layers = None;
    }

    /// Enable a specific stage by name (e.g. [`STAGE_ATTENTION`]).
    pub fn enable_stage(&mut self, stage: impl Into<String>) {
        self.enabled_stages.insert(stage.into());
    }

    /// Filter taps to a specific layer index.
    pub fn enable_layer(&mut self, layer: usize) {
        self.enabled_layers
            .get_or_insert_with(std::collections::HashSet::new)
            .insert(layer);
    }

    /// Returns `true` if a tap is active for the given layer and stage.
    #[must_use]
    pub fn is_active(&self, layer: Option<LayerIdx>, stage: &str) -> bool {
        if !self.enabled_stages.contains(stage) {
            return false;
        }
        match (layer, &self.enabled_layers) {
            (Some(l), Some(layers)) => layers.contains(&l.get()),
            _ => true,
        }
    }

    /// Record a copy of the tapped GPU tensor into a host-visible readback buffer.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation or copy command recording fails.
    pub fn record(
        &self,
        cmd: &mut CommandStream,
        layer: Option<LayerIdx>,
        stage: &'static str,
        src: &dyn Binding,
        num_elements: usize,
    ) -> flm_common::Result<()> {
        if !self.is_active(layer, stage) || num_elements == 0 {
            return Ok(());
        }

        let dst_buf = TypedBuffer::<f32>::storage(&self.context, num_elements)
            .map_err(|e| flm_common::Error::Compute(format!("Tap allocation failed: {e}")))?;

        let size_bytes = (num_elements as u64).saturating_mul(4);
        cmd.barrier(gpu_compute::Stage::Compute, gpu_compute::Stage::Transfer)
            .map_err(|e| flm_common::Error::Compute(format!("Tap pre-copy barrier failed: {e}")))?;
        cmd.copy_buffer(src, &dst_buf, size_bytes)
            .map_err(|e| flm_common::Error::Compute(format!("Tap copy recording failed: {e}")))?;
        cmd.barrier(gpu_compute::Stage::Transfer, gpu_compute::Stage::Compute)
            .map_err(|e| {
                flm_common::Error::Compute(format!("Tap post-copy barrier failed: {e}"))
            })?;

        let is_u32 = stage == STAGE_ROUTER_TOPK;
        self.taps
            .lock()
            .map_err(|e| flm_common::Error::Compute(format!("Tap mutex poisoned: {e}")))?
            .push(TensorTapEntry {
                layer,
                stage,
                buffer: dst_buf,
                num_elements,
                is_u32,
            });

        Ok(())
    }

    /// Read all recorded tap tensors back to host memory and compute statistics.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if reading back GPU buffer memory fails.
    pub fn read_snapshots(&self) -> flm_common::Result<Vec<TappedTensorSnapshot>> {
        let guard = self
            .taps
            .lock()
            .map_err(|e| flm_common::Error::Compute(format!("Tap mutex poisoned: {e}")))?;

        let mut snapshots = Vec::with_capacity(guard.len());
        for entry in guard.iter() {
            let data = entry
                .buffer
                .read()
                .map_err(|e| flm_common::Error::Compute(format!("Tap read failed: {e}")))?;

            let (min, max, mean, l2_norm) = compute_stats(&data);
            snapshots.push(TappedTensorSnapshot {
                layer: entry.layer.map(LayerIdx::get),
                stage: entry.stage.to_owned(),
                num_elements: entry.num_elements,
                min,
                max,
                mean,
                l2_norm,
                values: data,
            });
        }
        drop(guard);
        Ok(snapshots)
    }

    /// Export all snapshots to a machine-diffable JSON string (`docs/design/conformance_and_benchmarks.md` §9.10).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if serialization fails.
    pub fn export_json(&self) -> flm_common::Result<String> {
        let snapshots = self.read_snapshots()?;
        serde_json::to_string_pretty(&snapshots)
            .map_err(|e| flm_common::Error::Config(format!("JSON serialization failed: {e}")))
    }

    /// Clear all recorded tap entries.
    pub fn clear(&self) {
        let mut guard = match self.taps.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.clear();
    }

    /// Enable graph recorder stages corresponding to all installed [`flm_quant::TapPoint`]s in `table` (`L74.B.3`).
    pub fn install_calibration_taps(&mut self, table: &flm_quant::CalibrationTapTable) {
        for point in table.taps.values() {
            self.enable_stage(point.stage.clone());
        }
    }

    /// Read all recorded GPU tap buffers and accumulate their activations into `table` (`X^T X` for GPTQ, `mean(|X|)` for AWQ) (`L74.B.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU buffer readback or accumulator shape validation fails.
    pub fn flush_to_calibration_table(
        &self,
        table: &mut flm_quant::CalibrationTapTable,
    ) -> flm_common::Result<usize> {
        let snapshots = self.read_snapshots()?;
        let mut total_updates = 0_usize;
        for snap in &snapshots {
            total_updates += table
                .record_stage_activation(&snap.stage, &snap.values)
                .map_err(flm_common::Error::from)?;
        }
        Ok(total_updates)
    }
}

fn compute_stats(data: &[f32]) -> (f64, f64, f64, f64) {
    if data.is_empty() {
        return (f64::NAN, f64::NAN, 0.0, 0.0);
    }
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;

    for &v in data {
        let vf = f64::from(v);
        if vf < min {
            min = vf;
        }
        if vf > max {
            max = vf;
        }
        sum += vf;
        sum_sq += vf * vf;
    }

    let n = match u32::try_from(data.len()) {
        Ok(len_u32) => f64::from(len_u32),
        Err(err) => {
            tracing::warn!(len = data.len(), error = %err, "data length exceeds u32 for stats; converting to f64");
            let [b0, b1, b2, b3, b4, b5, b6, b7] = (data.len() as u64).to_le_bytes();
            f64::from(u32::from_le_bytes([b4, b5, b6, b7])) * 4_294_967_296.0
                + f64::from(u32::from_le_bytes([b0, b1, b2, b3]))
        }
    };
    let mean = sum / n;
    let l2_norm = sum_sq.sqrt();
    (min, max, mean, l2_norm)
}
