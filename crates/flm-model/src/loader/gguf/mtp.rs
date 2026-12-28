//! GGUF `nextn` Multi-Token Prediction (`blk.{L + k}.nextn.*`) loader and sparse GGUF tests.

use std::sync::Arc;

use flm_common::{
    ActKind, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Error, LayerIdx, LayerPlan,
    MlpKind, MlpSpec, ModelSpec, Result,
};
use flm_safetensors::{GgufMappedStore, GgufMetadataValue};
use gpu_compute::ComputeDevice;

use super::{load_gguf_decoder_layer, load_quant_lin_deferred, load_rmsnorm, missing_gguf_tensor};
use crate::{
    arch::TensorNamer,
    loader::ActiveLayerMask,
    modules::mtp::{MtpFlavor, NativeMtpModule},
};

const MAX_GGUF_MTP_LAYERS: usize = 16;
const MTP_FUSION_FACTOR: usize = 2;
const KEY_NEXTN_LAYERS: &str = "nextn_predict_layers";

fn find_first_tensor<'a>(store: &'a GgufMappedStore, candidates: &[String]) -> Option<&'a str> {
    candidates.iter().find_map(|cand| {
        store
            .tensors()
            .get_key_value(cand.as_str())
            .map(|(k, _)| k.as_str())
    })
}

/// Counts contiguous trailing `blk.{k}.nextn.*` MTP blocks counted inside GGUF `block_count`
/// (e.g. `Qwen3.8-27B` `qwen35.block_count = 65` where `blk.64` holds `nextn.*` MTP tensors).
///
/// Some files keep the header of the original model but drop its MTP block. A trailing block without
/// any tensor therefore also counts if `{arch}.nextn_predict_layers` declares it.
#[must_use]
pub fn count_trailing_gguf_nextn_blocks(store: &GgufMappedStore, block_count: usize) -> usize {
    let declared = declared_nextn_blocks(store);
    let mut trailing = 0usize;
    while trailing < MAX_GGUF_MTP_LAYERS && trailing.saturating_add(1) < block_count {
        let candidate = block_count.saturating_sub(trailing.saturating_add(1));
        if has_any_gguf_nextn_tensor(store, candidate)
            || (trailing < declared && !has_any_block_tensor(store, candidate))
        {
            trailing = trailing.saturating_add(1);
        } else {
            break;
        }
    }
    trailing
}

/// MTP blocks that `{arch}.nextn_predict_layers` declares, or 0 without that key.
fn declared_nextn_blocks(store: &GgufMappedStore) -> usize {
    let value = store
        .architecture()
        .and_then(|arch| store.metadata().get(&format!("{arch}.{KEY_NEXTN_LAYERS}")));
    let Some(GgufMetadataValue::U32(count)) = value else {
        return 0;
    };
    match usize::try_from(*count) {
        Ok(count) => count,
        Err(err) => {
            tracing::warn!(error = %err, count, "GGUF nextn layer count does not fit usize");
            0
        }
    }
}

fn has_any_block_tensor(store: &GgufMappedStore, blk_idx: usize) -> bool {
    let prefix = format!("blk.{blk_idx}.");
    store.tensors().keys().any(|name| name.starts_with(&prefix))
}

fn has_any_gguf_nextn_tensor(store: &GgufMappedStore, blk_idx: usize) -> bool {
    let nextn_pfx = format!("blk.{blk_idx}.nextn.");
    if store
        .tensors()
        .keys()
        .any(|name| name.starts_with(&nextn_pfx))
    {
        return true;
    }
    for sfx in [
        "enorm.weight",
        "hnorm.weight",
        "eh_proj.weight",
        "shared_head_norm.weight",
        "shared_head.norm.weight",
    ] {
        if store
            .tensors()
            .contains_key(&format!("blk.{blk_idx}.{sfx}"))
        {
            return true;
        }
    }
    false
}

fn build_gguf_mtp_layer_spec(
    store: &GgufMappedStore,
    base_spec: &ModelSpec,
    blk_idx: usize,
) -> Result<(ModelSpec, LayerPlan)> {
    let mut mtp_spec = base_spec.clone();
    let has_mla = store
        .tensors()
        .contains_key(&format!("blk.{blk_idx}.attn_q_a.weight"))
        || store
            .tensors()
            .contains_key(&format!("blk.{blk_idx}.q_a_proj.weight"));

    let (attention, attn_cfg_idx) = if has_mla {
        let pos = mtp_spec
            .attn_cfgs
            .iter()
            .position(|c| matches!(c, AttentionSpec::Mla(_)))
            .ok_or_else(|| {
                Error::Config(format!(
                    "GGUF MTP layer blk.{blk_idx} uses MLA but ModelSpec has no AttentionSpec::Mla"
                ))
            })?;
        (AttentionKind::Mla, pos)
    } else {
        let pos = mtp_spec
            .attn_cfgs
            .iter()
            .position(|c| matches!(c, AttentionSpec::Gqa(_)))
            .ok_or_else(|| {
                Error::Config(format!(
                    "GGUF MTP layer blk.{blk_idx} uses GQA but ModelSpec has no AttentionSpec::Gqa"
                ))
            })?;
        (AttentionKind::Gqa, pos)
    };

    let has_moe = store
        .tensors()
        .contains_key(&format!("blk.{blk_idx}.ffn_gate_inp.weight"));
    let (mlp, mlp_cfg_idx) = if has_moe {
        let pos = mtp_spec
            .mlp_cfgs
            .iter()
            .position(|c| matches!(c, MlpSpec::Moe(_)))
            .ok_or_else(|| {
                Error::Config(format!(
                    "GGUF MTP layer blk.{blk_idx} uses MoE but ModelSpec has no MlpSpec::Moe"
                ))
            })?;
        (MlpKind::Moe, pos)
    } else {
        let ffn_gate_name = format!("blk.{blk_idx}.ffn_gate.weight");
        let desc = store
            .tensors()
            .get(&ffn_gate_name)
            .ok_or_else(|| missing_gguf_tensor(&ffn_gate_name))?;
        let inter_u64 = desc
            .dimensions
            .get(1)
            .copied()
            .ok_or_else(|| Error::Tensor(format!("GGUF '{ffn_gate_name}' must be 2D")))?;
        let intermediate = usize::try_from(inter_u64)
            .map_err(|err| Error::Tensor(format!("GGUF '{ffn_gate_name}' dim overflow: {err}")))?;
        let pos = if let Some(existing) = mtp_spec
            .mlp_cfgs
            .iter()
            .position(|c| matches!(c, MlpSpec::Dense(d) if d.intermediate == intermediate))
        {
            existing
        } else {
            let idx = mtp_spec.mlp_cfgs.len();
            mtp_spec.mlp_cfgs.push(MlpSpec::Dense(DenseMlpSpec {
                intermediate,
                act: ActKind::Silu,
            }));
            idx
        };
        (MlpKind::Dense, pos)
    };

    let attn_u16 = u16::try_from(attn_cfg_idx)
        .map_err(|err| Error::Config(format!("GGUF MTP attn_cfg overflow: {err}")))?;
    let mlp_u16 = u16::try_from(mlp_cfg_idx)
        .map_err(|err| Error::Config(format!("GGUF MTP mlp_cfg overflow: {err}")))?;
    let plan = LayerPlan {
        layer_idx: LayerIdx::new(blk_idx),
        attention,
        attn_cfg: CfgIdx::new(attn_u16),
        mlp,
        mlp_cfg: CfgIdx::new(mlp_u16),
    };
    Ok((mtp_spec, plan))
}

/// Loads all present GGUF `blk.{L + k}.nextn.*` Multi-Token Prediction modules when
/// `mask.includes_mtp()` is `true`.
pub(super) fn load_gguf_mtp_modules(
    store: &Arc<GgufMappedStore>,
    context: &Arc<dyn ComputeDevice>,
    namer: &dyn TensorNamer,
    spec: &ModelSpec,
    eps: f32,
    mask: ActiveLayerMask,
    hadamard: Option<&flm_quant::PrismHadamardMetadata>,
) -> Result<Vec<NativeMtpModule>> {
    if !mask.includes_mtp() {
        return Ok(Vec::new());
    }
    let base_layers = spec.layers.len();
    let hidden = spec.dims.hidden_size;
    let vocab = spec.dims.vocab_size;
    let norm_kind = spec.norm.kind;
    let mut modules = Vec::new();

    for k in 0..MAX_GGUF_MTP_LAYERS {
        let blk_idx = base_layers.saturating_add(k);
        if !has_any_gguf_nextn_tensor(store, blk_idx) {
            break;
        }
        let enorm_cands = [
            format!("blk.{blk_idx}.nextn.enorm.weight"),
            format!("blk.{blk_idx}.enorm.weight"),
        ];
        let hnorm_cands = [
            format!("blk.{blk_idx}.nextn.hnorm.weight"),
            format!("blk.{blk_idx}.hnorm.weight"),
        ];
        let eh_cands = [
            format!("blk.{blk_idx}.nextn.eh_proj.weight"),
            format!("blk.{blk_idx}.eh_proj.weight"),
        ];
        let sh_norm_cands = [
            format!("blk.{blk_idx}.nextn.shared_head_norm.weight"),
            format!("blk.{blk_idx}.nextn.shared_head.norm.weight"),
            format!("blk.{blk_idx}.shared_head_norm.weight"),
            format!("blk.{blk_idx}.shared_head.norm.weight"),
        ];
        let sh_head_cands = [
            format!("blk.{blk_idx}.nextn.shared_head_head.weight"),
            format!("blk.{blk_idx}.nextn.shared_head.head.weight"),
            format!("blk.{blk_idx}.shared_head_head.weight"),
            format!("blk.{blk_idx}.shared_head.head.weight"),
        ];

        let enorm_name = find_first_tensor(store, &enorm_cands)
            .ok_or_else(|| missing_gguf_tensor(&format!("blk.{blk_idx}.nextn.enorm.weight")))?;
        let hnorm_name = find_first_tensor(store, &hnorm_cands)
            .ok_or_else(|| missing_gguf_tensor(&format!("blk.{blk_idx}.nextn.hnorm.weight")))?;
        let eh_name = find_first_tensor(store, &eh_cands)
            .ok_or_else(|| missing_gguf_tensor(&format!("blk.{blk_idx}.nextn.eh_proj.weight")))?;
        let head_norm_name = find_first_tensor(store, &sh_norm_cands).ok_or_else(|| {
            missing_gguf_tensor(&format!("blk.{blk_idx}.nextn.shared_head_norm.weight"))
        })?;

        let enorm = load_rmsnorm(store, enorm_name, hidden, eps, norm_kind)?;
        let hnorm = load_rmsnorm(store, hnorm_name, hidden, eps, norm_kind)?;
        let eh_proj = load_quant_lin_deferred(
            store,
            eh_name,
            (hidden.saturating_mul(MTP_FUSION_FACTOR), hidden),
            Some(context),
            hadamard,
        )?;
        let head_norm = load_rmsnorm(store, head_norm_name, hidden, eps, norm_kind)?;
        let shared_head = match find_first_tensor(store, &sh_head_cands) {
            Some(head_nm) => Some(load_quant_lin_deferred(
                store,
                head_nm,
                (hidden, vocab),
                Some(context),
                hadamard,
            )?),
            None => None,
        };

        let (mtp_spec, plan) = build_gguf_mtp_layer_spec(store, spec, blk_idx)?;
        let decoder_layer =
            load_gguf_decoder_layer(store, context, namer, &mtp_spec, &plan, eps, hadamard)?;
        modules.push(NativeMtpModule {
            flavor: MtpFlavor::GgufNextN,
            predictor_index: k,
            enorm,
            hnorm,
            eh_proj,
            decoder_layer,
            extra_decoder_layers: Vec::new(),
            head_norm,
            shared_head,
        });
    }

    if !modules.is_empty() {
        tracing::info!(
            mtp_layers = modules.len(),
            base_layers,
            "Loaded native GGUF nextn MTP predictor module(s)"
        );
    }
    Ok(modules)
}

#[cfg(test)]
mod sparse_split_tests {
    use std::path::Path;

    use flm_common::{Dims, policy::GIB_BYTES};
    use flm_safetensors::{GGUF_DEFAULT_ALIGNMENT, build_gguf_v3_bytes};

    use super::{
        super::{
            GT, LoadBudget, META_ARCH, MV, TranscodePlan, admit_gguf_fit_plan_for_budget,
            build_gguf_model_spec, cerr, load_model_from_gguf_file,
            load_model_from_gguf_file_with_mask,
        },
        *,
    };
    use crate::{
        Model,
        arch::ArchRegistry,
        model::{LayerState, layers::LayerTokenScratch},
    };

    const L_TBL: &str = "attn_norm:32 ffn_norm:32 attn_q_norm:16 attn_k_norm:16 \
        attn_q:32x32 attn_k:32x32 attn_v:32x32 attn_output:32x32 ffn_gate:32x64 ffn_up:32x64 ffn_down:64x32";
    const MTP_TBL: &str =
        "nextn.enorm:32 nextn.hnorm:32 nextn.eh_proj:64x32 nextn.shared_head_norm:32";
    const Q_KV: &str = "block_count:4 embedding_length:32 feed_forward_length:64 \
        attention.head_count:2 attention.head_count_kv:2 attention.key_length:16 context_length:128 vocab_size:32";
    const DS_KV: &str = "attention.head_count:128 attention.q_lora_rank:1536 attention.kv_lora_rank:512 \
        attention.qk_nope_head_dim:128 attention.qk_rope_head_dim:64 attention.v_head_dim:128 feed_forward_length:18432 \
        leading_dense_block_count:3 expert_count:256 expert_used_count:8 expert_feed_forward_length:2048 expert_shared_feed_forward_length:2048";

    fn f32_b(s: usize, n: usize) -> Vec<u8> {
        (0..n)
            .flat_map(|i| {
                let rem = (i * 7 + s * 13).rem_euclid(19);
                let rem_u8 = u8::try_from(rem).expect("rem < 19");
                (f32::from(rem_u8) * 0.02 - 0.17).to_le_bytes()
            })
            .collect()
    }
    fn kvs(a: &str, s: &str) -> Vec<(String, MV)> {
        s.split_whitespace()
            .filter_map(|e| e.split_once(':'))
            .map(|(k, v)| (format!("{a}.{k}"), MV::U32(v.parse().expect("v"))))
            .collect()
    }
    fn mts(pfx: &str, s: &str, s0: usize) -> Vec<(String, Vec<u64>, Vec<u8>)> {
        let mut out = Vec::new();
        for (k, (n, ds)) in s
            .split_whitespace()
            .filter_map(|e| e.split_once(':'))
            .enumerate()
        {
            let d: Vec<u64> = ds.split('x').map(|x| x.parse().expect("d")).collect();
            let nel_u64 = d.iter().product::<u64>();
            let nel = usize::try_from(nel_u64).expect("numel fits usize");
            out.push((format!("{pfx}{n}.weight"), d, f32_b(s0 + k, nel)));
        }
        out
    }
    fn run_l2(m: &Model) -> Result<Vec<f32>> {
        let mut h: Vec<f32> = (0_u8..32).map(|i| f32::from(i) * 0.05 - 0.7).collect();
        let (mut h_norm, mut h_attn) = ([0.0; 32], [0.0; 32]);
        let (mut m_in, mut h_mlp) = ([0.0; 32], [0.0; 32]);
        let layer2 = m.layers.get(2).expect("layer 2");
        let mut ls = LayerState::for_layer(layer2);
        let mut sc = LayerTokenScratch {
            h_norm: &mut h_norm,
            h_attn: &mut h_attn,
            m_in: &mut m_in,
            h_mlp: &mut h_mlp,
        };
        layer2.forward_token(&mut h, &mut ls, None, &mut sc)?;
        Ok(h)
    }
    fn write_shard(
        p: &Path,
        idx: u16,
        count: u16,
        mut m: Vec<(String, MV)>,
        ts: &[(String, Vec<u64>, Vec<u8>)],
    ) -> Result<()> {
        if count > 1 {
            m.extend([
                ("split.no".into(), MV::U16(idx)),
                ("split.count".into(), MV::U16(count)),
            ]);
        }
        let mr: Vec<_> = m.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        let tr: Vec<_> = ts
            .iter()
            .map(|t| (t.0.as_str(), t.1.as_slice(), GT::F32, t.2.as_slice()))
            .collect();
        Ok(std::fs::write(
            p,
            build_gguf_v3_bytes(&mr, &tr, GGUF_DEFAULT_ALIGNMENT)?,
        )?)
    }

    #[test]
    fn partial_split_gguf_worker_forward_mmproj_gate_and_61_layer_fit() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let sh = |i: u16| dir.path().join(format!("m-{i:05}-of-00004.gguf"));
        let mut m1 = kvs("qwen3", Q_KV);
        m1.push((META_ARCH.into(), MV::String("qwen3".into())));
        m1.push((
            "tokenizer.ggml.tokens".into(),
            MV::StringArray((0..32).map(|i| format!("t{i}")).collect()),
        ));
        let mut t1 = mts("", "token_embd:32x32", 1);
        t1.extend(mts("blk.0.", L_TBL, 10));
        let mut t4 = mts("blk.3.", L_TBL, 70);
        t4.extend(mts("", "output_norm:32 output:32x32", 90));
        write_shard(&sh(1), 0, 4, m1, &t1)?;
        write_shard(&sh(2), 1, 4, vec![], &mts("blk.1.", L_TBL, 30))?;
        write_shard(&sh(3), 2, 4, vec![], &mts("blk.2.", L_TBL, 50))?;
        write_shard(&sh(4), 3, 4, vec![], &t4)?;
        let cpu: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let ref_h = run_l2(&load_model_from_gguf_file(Arc::clone(&cpu), sh(1), None)?)?;
        let (wm, cm) = (
            ActiveLayerMask::for_worker_range(2, 3),
            ActiveLayerMask::for_coordinator_only(),
        );
        std::fs::remove_file(sh(2))?;
        std::fs::remove_file(sh(4))?;
        std::fs::write(dir.path().join("mmproj-F16.gguf"), b"BAD_MMPROJ")?;
        let w = load_model_from_gguf_file_with_mask(Arc::clone(&cpu), sh(1), None, wm)?;
        assert!(
            w.layers
                .get(2)
                .is_some_and(crate::model::layers::DecoderLayer::is_active)
                && w.layers.first().is_some_and(|l| !l.is_active())
                && w.word_embeddings.out_features == 0
                && !w.has_mtp()
        );
        assert_eq!(run_l2(&w)?, ref_h);
        let ld = |m| load_model_from_gguf_file_with_mask(Arc::clone(&cpu), sh(1), None, m);
        assert!(matches!(ld(cm), Err(Error::Tensor(_))));
        std::fs::remove_file(sh(3))?;
        let msg = ld(wm).expect_err("no 00003").to_string();
        assert!(msg.contains("blk.2.") && msg.contains("split .gguf"));
        let d = Dims {
            hidden_size: 7168,
            vocab_size: 129_280,
            num_hidden_layers: 61,
            max_position_embeddings: 163_840,
            tie_word_embeddings: false,
        };
        let ad = ArchRegistry::resolve_gguf("deepseek2").map_err(cerr)?;
        let ds = build_gguf_model_spec(
            ad,
            "deepseek2",
            &d,
            &kvs("deepseek2", DS_KV).into_iter().collect(),
        )?;
        let fit = |b, m| {
            let budget = LoadBudget {
                available_bytes: b,
                shares_host_memory: true,
            };
            admit_gguf_fit_plan_for_budget(budget, &ds, m, &TranscodePlan::default())
        };
        for (b, m) in [(12 * GIB_BYTES, ActiveLayerMask::All), (64 << 20, cm)] {
            assert!(matches!(
                fit(b, m),
                Err(Error::FeasibilityFloorExceeded { .. })
            ));
        }
        for m in [
            ActiveLayerMask::for_worker_range(12, 15),
            ActiveLayerMask::for_head_range(0, 3),
            cm,
        ] {
            fit(12 * GIB_BYTES, m)?;
        }
        Ok(())
    }

    #[test]
    fn gguf_nextn_mtp_loads_on_head_skips_deleted_mtp_shard_on_worker_and_drafts() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let sh = |i: u16| dir.path().join(format!("mtp-{i:05}-of-00003.gguf"));
        let mut m1 = kvs("qwen3", Q_KV);
        m1.push((META_ARCH.into(), MV::String("qwen3".into())));
        m1.push((
            "tokenizer.ggml.tokens".into(),
            MV::StringArray((0..32).map(|i| format!("t{i}")).collect()),
        ));
        let mut t1 = mts("", "token_embd:32x32 output_norm:32 output:32x32", 1);
        t1.extend(mts("blk.0.", L_TBL, 10));
        t1.extend(mts("blk.1.", L_TBL, 25));
        let mut t2 = mts("blk.2.", L_TBL, 40);
        t2.extend(mts("blk.3.", L_TBL, 55));
        // Shard 3 holds strictly MTP `blk.4.nextn.*` + `blk.4.{attn,ffn}_*`.
        let mut t3 = mts("blk.4.", L_TBL, 70);
        t3.extend(mts("blk.4.", MTP_TBL, 90));

        write_shard(&sh(1), 0, 3, m1, &t1)?;
        write_shard(&sh(2), 1, 3, vec![], &t2)?;
        write_shard(&sh(3), 2, 3, vec![], &t3)?;

        let cpu: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let full = load_model_from_gguf_file(Arc::clone(&cpu), sh(1), None)?;
        assert!(full.has_mtp());
        assert_eq!(full.mtp_layer_count(), 1);
        assert_eq!(
            full.mtp_layers.first().map(|m| m.flavor),
            Some(MtpFlavor::GgufNextN)
        );
        assert!(full.mtp_host_bytes() > 0);

        // Head coordinator loads shard 1 + shard 3 with shard 2 (worker layers 2..4) deleted!
        let head_dir = tempfile::tempdir()?;
        for i in [1_u16, 3] {
            std::fs::copy(
                sh(i),
                head_dir.path().join(format!("mtp-{i:05}-of-00003.gguf")),
            )?;
        }
        let head = load_model_from_gguf_file_with_mask(
            Arc::clone(&cpu),
            head_dir.path().join("mtp-00001-of-00003.gguf"),
            None,
            ActiveLayerMask::for_head_range(0, 2),
        )?;
        assert_eq!(head.mtp_layer_count(), 1);

        // Prefill + multi-step draft parity between full model and sparse head model!
        let prompt = [2_u32, 5, 9];
        let prompt_h: Vec<f32> = (0_u8..96).map(|i| f32::from(i) * 0.01 - 0.4).collect();
        let mut full_state = full.new_mtp_state();
        let mut head_state = head.new_mtp_state();
        let fh = full.prefill_mtp_teacher_forced(&prompt, &prompt_h, &mut full_state)?;
        let hh = head.prefill_mtp_teacher_forced(&prompt, &prompt_h, &mut head_state)?;
        assert_eq!(full_state.committed_pos(), 2);
        assert_eq!(head_state.committed_pos(), 2);
        let full_drafts = full.draft_mtp_tokens(11, &fh, &mut full_state, 3)?;
        let head_drafts = head.draft_mtp_tokens(11, &hh, &mut head_state, 3)?;
        assert_eq!(full_drafts.len(), 3);
        assert_eq!(full_drafts, head_drafts);
        // Tentative draft positions rolled back cleanly to committed_pos == 2!
        assert_eq!(full_state.committed_pos(), 2);
        assert!(full_state.host_bytes() > 0);
        // Re-running draft produces bit-identical tokens (proving exact rollback)!
        let repeat_drafts = head.draft_mtp_tokens(11, &hh, &mut head_state, 3)?;
        assert_eq!(repeat_drafts, head_drafts);

        // Worker loads shard 1 + shard 2 with shard 3 (MTP shard) physically deleted!
        std::fs::remove_file(sh(3))?;
        let worker = load_model_from_gguf_file_with_mask(
            Arc::clone(&cpu),
            sh(1),
            None,
            ActiveLayerMask::for_worker_range(2, 4),
        )?;
        assert!(!worker.has_mtp());
        assert_eq!(worker.mtp_host_bytes(), 0);

        // Head with `.with_mtp(false)` also succeeds with shard 3 deleted!
        let head_no_mtp = load_model_from_gguf_file_with_mask(
            cpu,
            sh(1),
            None,
            ActiveLayerMask::for_head_range(0, 2).with_mtp(false),
        )?;
        assert!(!head_no_mtp.has_mtp());
        Ok(())
    }
}
