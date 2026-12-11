//! Student distillation and pretraining playground (`L119.B.4`).

/// Sliding-window dataset (`OptDataset` / `PretrainCorpus`) and BPE tokenization.
pub mod dataset;
/// Two-phase Teacher-to-Student sparse-KL distillation playground.
pub mod distil;

pub use dataset::*;
pub use distil::*;

pub use crate::pretrain::{
    PretrainArchPreset, PretrainJobReceipt, PretrainJobRequest, PretrainLayer, PretrainModelState,
    PretrainMoeExpert, accumulate_causal_prefix_grad, causal_prefix_context, plan_pretrain_job,
    run_pretrain_job,
};

#[cfg(test)]
mod tests;
