// verification-level: V5
//! A mixture of experts that would not fit after its experts are expanded is refused before loading.
//!
//! This is the only test in the binary because it overrides the available memory of the process.

use std::sync::Arc;

use flm_common::{Error, Result, sys_mem::set_simulated_mem_available};
use flm_model::loader::load_model_from_gguf_store;
use flm_quant::GgufTranscode;
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMappedStore, GgufMetadataValue as MV, GgufTensorType as GT,
    build_gguf_v3_bytes,
};
use gpu_compute::ComputeDevice;

const HIDDEN: u32 = 256;
const EXPERTS: u32 = 4;
const EXPERT_TYPE: GT = GT::Iq3Xxs;
const ROOMY_BYTES: u64 = 64 << 30;

/// A checkpoint with nothing but its experts, so that loading any other tensor fails.
fn experts_only_store() -> Result<(Arc<GgufMappedStore>, usize)> {
    let dims = [HIDDEN, HIDDEN, EXPERTS].map(u64::from);
    let weights = usize::try_from(dims.iter().product::<u64>())
        .map_err(|err| Error::InvalidShape(err.to_string()))?;
    let payload = vec![0_u8; EXPERT_TYPE.byte_len_for_numel(weights)?];
    let tensors = [
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_up_exps.weight",
        "blk.0.ffn_down_exps.weight",
    ]
    .map(|name| (name, dims.as_slice(), EXPERT_TYPE, payload.as_slice()));
    let metadata = [
        ("general.architecture", MV::String("qwen3moe".to_owned())),
        ("qwen3moe.block_count", MV::U32(1)),
        ("qwen3moe.embedding_length", MV::U32(HIDDEN)),
        ("qwen3moe.context_length", MV::U32(128)),
        ("qwen3moe.vocab_size", MV::U32(32)),
        ("qwen3moe.feed_forward_length", MV::U32(HIDDEN)),
        ("qwen3moe.attention.head_count", MV::U32(4)),
        ("qwen3moe.attention.head_count_kv", MV::U32(4)),
        ("qwen3moe.expert_count", MV::U32(EXPERTS)),
        ("qwen3moe.expert_used_count", MV::U32(2)),
        ("qwen3moe.expert_feed_forward_length", MV::U32(HIDDEN)),
    ];
    let raw = build_gguf_v3_bytes(&metadata, &tensors, GGUF_DEFAULT_ALIGNMENT)?;
    Ok((
        Arc::new(GgufMappedStore::from_vec(raw)?),
        weights * tensors.len(),
    ))
}

#[test]
fn over_budget_moe_is_refused_before_any_tensor_is_loaded() -> Result<()> {
    let (store, weights) = experts_only_store()?;
    let expanded = GgufTranscode::for_type(EXPERT_TYPE)
        .ok_or_else(|| Error::Config("the expert type is not transcoded".to_owned()))?
        .resident_bytes(weights)?;
    let expanded = u64::try_from(expanded).map_err(|err| Error::Config(err.to_string()))?;
    let load = |available_bytes| {
        set_simulated_mem_available(Some(available_bytes));
        let device: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let outcome = load_model_from_gguf_store(device, &store, None, None);
        set_simulated_mem_available(None);
        match outcome {
            Ok(_model) => Err(Error::Config("an incomplete file must not load".to_owned())),
            Err(err) => Ok(err),
        }
    };

    // With enough memory the load gets as far as the tensors and finds one missing.
    let roomy = load(ROOMY_BYTES)?;
    assert!(
        roomy.to_string().contains("missing required GGUF tensor"),
        "{roomy}"
    );

    // The free-RAM check alone would let these budgets pass; the plan has to refuse them.
    for available_bytes in [expanded, expanded + 1] {
        let refused = load(available_bytes)?;
        let Error::FeasibilityFloorExceeded {
            required_bytes,
            available_bytes: reported,
            ..
        } = &refused
        else {
            return Err(Error::Config(format!("expected a memory error: {refused}")));
        };
        assert!(*required_bytes > expanded, "{refused}");
        assert!(*reported <= available_bytes, "{refused}");
    }
    Ok(())
}
