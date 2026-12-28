//! `Nanbeige4.3` adapter (`Nanbeige/Nanbeige4.3-3B`): a Llama-style dense GQA stack whose layers
//! run `num_loops` times per token with shared weights and one KV cache per pass.
//!
//! Reference: `modeling_nanbeige.py` in the model repository. The final norm is applied after every
//! pass unless `skip_loop_final_norm` is set, in which case only the last pass is normalized.

use flm_common::{
    ArchId, ModelSpec,
    spec::{LoopBoundary, StackLoopSpec},
};
use serde_json::{Map, Value};

use super::{
    helpers::{get_bool_opt, parse_positive_usize_any, parse_usize_opt},
    llama::{adapter::parse_llama_spec, namer::LLAMA_NAMER},
    namer::TensorNamer,
    registry::{
        ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
    },
};

/// `Nanbeige` GGUF metadata suffix and `config.json` key holding the pass count.
pub(crate) const KEY_NUM_LOOPS: &str = "num_loops";
/// `Nanbeige` GGUF metadata suffix and `config.json` key disabling the norm between passes.
pub(crate) const KEY_SKIP_LOOP_FINAL_NORM: &str = "skip_loop_final_norm";
const HF_ARCHITECTURE: &str = "NanbeigeForCausalLM";
const KEY_LOOP_LOSS_WEIGHTS: &str = "loop_loss_weights";
const KEY_KV_CHANNELS: &str = "kv_channels";
/// Keys this adapter interprets itself; everything else goes through the strict Llama parser.
const LOOP_KEYS: [&str; 4] = [
    KEY_NUM_LOOPS,
    KEY_SKIP_LOOP_FINAL_NORM,
    KEY_LOOP_LOSS_WEIGHTS,
    KEY_KV_CHANNELS,
];
/// Keys without any effect on inference: remote-code locations and training-time dropout.
const INERT_KEYS: [&str; 4] = ["auto_map", "embd_pdrop", "resid_pdrop", "max_length"];
const SINGLE_PASS: usize = 1;

/// `Nanbeige4.3` looped dense GQA adapter.
#[derive(Debug, Clone, Copy, Default)]
pub struct NanbeigeArch;

/// Attach the whole-stack loop to a freshly parsed spec that lists physical layers only.
pub(crate) fn attach_full_stack_loop(
    spec: &mut ModelSpec,
    num_loops: usize,
    skip_loop_final_norm: bool,
) -> flm_common::Result<()> {
    let stack = StackLoopSpec {
        num_physical_layers: spec.layers.len(),
        core_start: 0,
        core_end: spec.layers.len(),
        num_loops,
        boundary: if skip_loop_final_norm {
            LoopBoundary::PassThrough
        } else {
            LoopBoundary::FinalNorm
        },
    };
    stack.validate()?;
    spec.quirks.extensions_mut().stack_loop = Some(stack);
    Ok(())
}

/// `_get_num_loops` of the reference: non-empty `loop_loss_weights` take precedence.
fn parse_num_loops(map: &Map<String, Value>) -> Result<usize, ArchError> {
    if let Some(weights) = map.get(KEY_LOOP_LOSS_WEIGHTS).and_then(Value::as_array)
        && !weights.is_empty()
    {
        return Ok(weights.len().saturating_add(SINGLE_PASS));
    }
    Ok(parse_positive_usize_any(map, &[KEY_NUM_LOOPS], ArchId::NANBEIGE)?.unwrap_or(SINGLE_PASS))
}

impl Architecture for NanbeigeArch {
    fn id(&self) -> ArchId {
        ArchId::NANBEIGE
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let Some(map) = config_json.as_object() else {
            return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
        };
        let has_architecture = map
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(Value::as_array)
            .is_some_and(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .any(|s| s == HF_ARCHITECTURE)
            });
        let has_model_type = map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(Value::as_str)
            .is_some_and(|m| m == self.id().as_str());
        if has_architecture || has_model_type {
            Detection::Claim(Confidence::Exact)
        } else {
            Detection::Reject(RejectReason::MismatchedArchitecture(format!(
                "Missing '{HF_ARCHITECTURE}' in architectures array"
            )))
        }
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let arch = self.id();
        let map = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;
        let base: Map<String, Value> = map
            .iter()
            .filter(|(k, _)| !LOOP_KEYS.contains(&k.as_str()) && !INERT_KEYS.contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let mut spec = parse_llama_spec(arch, &Value::Object(base), false)?;
        if let Some(kv_channels) = parse_usize_opt(map, KEY_KV_CHANNELS)
            && spec.attn_cfgs.iter().any(
                |a| !matches!(a, flm_common::AttentionSpec::Gqa(g) if g.head_dim == kv_channels),
            )
        {
            return Err(ArchError::UnsupportedFeature {
                arch,
                feature: KEY_KV_CHANNELS.to_owned(),
                value: kv_channels.to_string(),
            });
        }
        attach_full_stack_loop(
            &mut spec,
            parse_num_loops(map)?,
            get_bool_opt(map, KEY_SKIP_LOOP_FINAL_NORM, false),
        )
        .map_err(|err| ArchError::ParseError {
            arch,
            err: err.to_string(),
        })?;
        Ok(spec)
    }

    fn namer(&self) -> &dyn TensorNamer {
        &LLAMA_NAMER
    }
}
