//! Session-cached [`flm_ops::registry::MatmulPlan`] resolution per `(layer, projection, M bucket)`
//! and vocabulary logits buffer validation (`L140.A.1`).

use std::{
    collections::HashMap,
    sync::{Arc, OnceLock, RwLock},
};

use flm_model::model::{AttentionModule, MlpModule, Model};
use flm_ops::registry::{
    CachedMatmulPlanTable, KernelRegistry, MatmulMBucket, MatmulPlan, MatmulProjectionKind,
};

use super::{GpuDecodeState, SessionState};

type SessionPlanMap = RwLock<HashMap<u64, Arc<CachedMatmulPlanTable>>>;

static SESSION_MATMUL_PLANS: OnceLock<SessionPlanMap> = OnceLock::new();

fn session_plan_registry() -> &'static SessionPlanMap {
    SESSION_MATMUL_PLANS.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Validates that `model.config.vocab_size`, `model.lm_head.out_features`, and `gpu.out_logits_buf.len()`
/// all match the full vocabulary size (`L140.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error::InvalidShape`] if the vocabulary size is zero or any logits dimension mismatches.
pub fn validate_full_vocab_out_logits_buf(
    model: &Model,
    gpu: &GpuDecodeState,
) -> flm_common::Result<()> {
    let vocab_size = model.config.vocab_size;
    if vocab_size == 0 {
        return Err(flm_common::Error::InvalidShape(
            "ensure_gpu_capacity requires model.config.vocab_size > 0".to_owned(),
        ));
    }
    if model.lm_head.out_features != vocab_size {
        return Err(flm_common::Error::InvalidShape(format!(
            "lm_head.out_features ({}) does not match model.config.vocab_size ({vocab_size})",
            model.lm_head.out_features
        )));
    }
    if gpu.out_logits_buf.len() != vocab_size {
        return Err(flm_common::Error::InvalidShape(format!(
            "gpu.out_logits_buf.len() ({}) does not match full vocabulary size ({vocab_size})",
            gpu.out_logits_buf.len()
        )));
    }
    Ok(())
}

/// Resolves [`MatmulPlan`]s once per `(layer, projection, M bucket)` and `(None, LmHead, M bucket)` (`L140.A.1`).
#[must_use]
pub fn resolve_model_matmul_plans(
    model: &Model,
    kernels: &KernelRegistry,
) -> CachedMatmulPlanTable {
    let mut table = CachedMatmulPlanTable::new();
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let attn_scheme = match &layer.attention {
            AttentionModule::Gqa(gqa) => gqa.q_proj.weight_scheme(),
            AttentionModule::Mla(mla) => mla.q_b_proj.weight_scheme(),
            AttentionModule::Kda(kda) => kda.q_proj.weight_scheme(),
            AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {
                flm_common::WeightScheme::Affine4 {
                    group: flm_model::constants::QUANT_GROUP_SIZE,
                }
            }
        };
        for bucket in MatmulMBucket::ALL {
            let plan = kernels.matmul_plan(bucket.representative_m(), attn_scheme);
            table.insert(
                Some(layer_idx),
                MatmulProjectionKind::Attention,
                bucket,
                plan,
            );
        }

        match &layer.mlp {
            MlpModule::Dense(dense) => {
                let mlp_scheme = dense.gate_proj.weight_scheme();
                for bucket in MatmulMBucket::ALL {
                    let plan = kernels.matmul_plan(bucket.representative_m(), mlp_scheme);
                    table.insert(Some(layer_idx), MatmulProjectionKind::Mlp, bucket, plan);
                }
            }
            MlpModule::Moe(moe) => {
                let mlp_scheme = if moe.shared_gate_proj.group_size > 0
                    || moe.shared_gate_proj.repacked_tile_4x8().is_some()
                {
                    moe.shared_gate_proj.weight_scheme()
                } else {
                    flm_common::WeightScheme::Affine4 {
                        group: flm_model::constants::QUANT_GROUP_SIZE,
                    }
                };
                let expert_scheme = moe.experts.first().map_or(
                    flm_common::WeightScheme::Affine4 {
                        group: flm_model::constants::QUANT_GROUP_SIZE,
                    },
                    |e| e.gate_proj.weight_scheme(),
                );
                for bucket in MatmulMBucket::ALL {
                    let mlp_plan = kernels.matmul_plan(bucket.representative_m(), mlp_scheme);
                    table.insert(Some(layer_idx), MatmulProjectionKind::Mlp, bucket, mlp_plan);
                    let expert_plan = kernels.matmul_plan(bucket.representative_m(), expert_scheme);
                    table.insert(
                        Some(layer_idx),
                        MatmulProjectionKind::Expert,
                        bucket,
                        expert_plan,
                    );
                }
            }
        }
    }

    let default_scheme = flm_common::WeightScheme::Affine4 {
        group: flm_model::constants::QUANT_GROUP_SIZE,
    };
    let head_scheme = model.lm_head.weight_scheme();
    for bucket in MatmulMBucket::ALL {
        let rep_m = bucket.representative_m();
        let default_plan = kernels.matmul_plan(rep_m, default_scheme);
        table.insert(None, MatmulProjectionKind::Attention, bucket, default_plan);
        table.insert(None, MatmulProjectionKind::Mlp, bucket, default_plan);
        table.insert(None, MatmulProjectionKind::Expert, bucket, default_plan);

        let head_plan = kernels.matmul_plan(rep_m, head_scheme);
        table.insert(None, MatmulProjectionKind::LmHead, bucket, head_plan);
    }

    table
}

impl SessionState {
    /// Ensures `(layer, projection, M bucket)` [`MatmulPlan`]s are resolved once and cached on this session (`L140.A.1`).
    pub fn ensure_cached_matmul_plans(
        &self,
        model: &Model,
        kernels: &KernelRegistry,
    ) -> Arc<CachedMatmulPlanTable> {
        if let Some(existing) = self
            .cached_matmul_plans()
            .or_else(|| kernels.cached_matmul_plans())
        {
            match session_plan_registry().write() {
                Ok(mut guard) => {
                    guard
                        .entry(self.session_pin_id)
                        .or_insert_with(|| Arc::clone(&existing));
                }
                Err(poisoned) => {
                    poisoned
                        .into_inner()
                        .entry(self.session_pin_id)
                        .or_insert_with(|| Arc::clone(&existing));
                }
            }
            kernels.set_cached_matmul_plans(Arc::clone(&existing));
            return existing;
        }
        let resolved = Arc::new(resolve_model_matmul_plans(model, kernels));
        match session_plan_registry().write() {
            Ok(mut guard) => {
                guard.insert(self.session_pin_id, Arc::clone(&resolved));
            }
            Err(poisoned) => {
                poisoned
                    .into_inner()
                    .insert(self.session_pin_id, Arc::clone(&resolved));
            }
        }
        kernels.set_cached_matmul_plans(Arc::clone(&resolved));
        resolved
    }

    /// Returns the session-cached [`CachedMatmulPlanTable`] resolved during [`Self::ensure_gpu_capacity`] (`L140.A.1`).
    #[must_use]
    pub fn cached_matmul_plans(&self) -> Option<Arc<CachedMatmulPlanTable>> {
        let found = match session_plan_registry().read() {
            Ok(guard) => guard.get(&self.session_pin_id).cloned(),
            Err(poisoned) => poisoned.into_inner().get(&self.session_pin_id).cloned(),
        };
        if found.is_some() {
            return found;
        }
        self.gpu_state
            .as_ref()
            .and_then(|gpu| gpu.kernels.cached_matmul_plans())
    }

    /// Looks up the cached [`MatmulPlan`] for `(layer_idx, kind, m_tokens)` on this session (`L140.A.1`).
    #[must_use]
    pub fn matmul_plan_for(
        &self,
        layer_idx: Option<usize>,
        kind: MatmulProjectionKind,
        m_tokens: usize,
    ) -> Option<MatmulPlan> {
        self.cached_matmul_plans()
            .and_then(|table| table.get_for_m(layer_idx, kind, m_tokens))
    }

    /// Clears the cached [`CachedMatmulPlanTable`] for this session when device state is detached (`L140.A.1`).
    pub(super) fn clear_cached_matmul_plans(&self) {
        match session_plan_registry().write() {
            Ok(mut guard) => {
                guard.remove(&self.session_pin_id);
            }
            Err(poisoned) => {
                poisoned.into_inner().remove(&self.session_pin_id);
            }
        }
    }

    /// Canonical `19.265 MiB` (`20,200,960 B`) KDA recurrent + conv state footprint per branch (`L112.A.1`).
    pub const KDA_F32_RECURRENT_STATE_BYTES: usize = 20_200_960;

    /// Returns `true` if every sealed `Arc<MlaKvPage>` across all MLA layers is shared via
    /// `Arc::ptr_eq` with `other` (`Rule CoW-1`, `L112.A.1`).
    #[must_use]
    pub fn mla_sealed_pages_ptr_eq(&self, other: &Self) -> bool {
        if self.model_state.layers.len() != other.model_state.layers.len() {
            return false;
        }
        let mut saw_sealed_page = false;
        for (lhs, rhs) in self
            .model_state
            .layers
            .iter()
            .zip(other.model_state.layers.iter())
        {
            if let (flm_model::model::LayerState::Mla(a), flm_model::model::LayerState::Mla(b)) =
                (lhs, rhs)
            {
                let min_pages = a.prefix_pages().len().min(b.prefix_pages().len());
                for idx in 0..min_pages {
                    saw_sealed_page = true;
                    let (Some(pa), Some(pb)) =
                        (a.prefix_pages().get(idx), b.prefix_pages().get(idx))
                    else {
                        return false;
                    };
                    if !Arc::ptr_eq(pa, pb) {
                        return false;
                    }
                }
            }
        }
        saw_sealed_page
    }

    /// Returns `true` if every KDA recurrent accumulator (`s_state`) and conv buffer (`conv_state`)
    /// is isolated (`!std::ptr::eq`) from `other` (`L112.A.1`).
    #[must_use]
    pub fn kda_recurrent_states_isolated(&self, other: &Self) -> bool {
        if self.model_state.layers.len() != other.model_state.layers.len() {
            return false;
        }
        let mut saw_kda = false;
        for (lhs, rhs) in self
            .model_state
            .layers
            .iter()
            .zip(other.model_state.layers.iter())
        {
            if let (
                flm_model::model::LayerState::Kda {
                    conv_q: cqa,
                    conv_k: cka,
                    conv_v: cva,
                    ssm: sa,
                },
                flm_model::model::LayerState::Kda {
                    conv_q: cqb,
                    conv_k: ckb,
                    conv_v: cvb,
                    ssm: sb,
                },
            ) = (lhs, rhs)
            {
                saw_kda = true;
                if std::ptr::eq(cqa.buffer.as_ptr(), cqb.buffer.as_ptr())
                    || std::ptr::eq(cka.buffer.as_ptr(), ckb.buffer.as_ptr())
                    || std::ptr::eq(cva.buffer.as_ptr(), cvb.buffer.as_ptr())
                    || std::ptr::eq(sa.state.as_ptr(), sb.state.as_ptr())
                {
                    return false;
                }
            }
        }
        saw_kda
    }

    /// Total heap bytes allocated across KDA recurrent (`state`) and conv (`buffer`) state tensors (`L112.A.1`).
    #[must_use]
    pub fn kda_recurrent_state_bytes(&self) -> usize {
        self.model_state
            .layers
            .iter()
            .map(|layer| match layer {
                flm_model::model::LayerState::Kda {
                    conv_q,
                    conv_k,
                    conv_v,
                    ssm,
                } => conv_q
                    .buffer
                    .len()
                    .saturating_add(conv_k.buffer.len())
                    .saturating_add(conv_v.buffer.len())
                    .saturating_add(ssm.state.len())
                    .saturating_mul(size_of::<f32>()),
                _ => 0,
            })
            .sum()
    }
}
