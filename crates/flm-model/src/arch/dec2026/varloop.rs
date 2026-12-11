//! Variable-depth and fixed-pass looped transformer architecture adapter (`Track L208.C`).
//!
//! Covers `ByteDance/Ouro`, `tomg-group-umd/huginn-0125` (`huginn_raven`), and generic
//! `varloop` checkpoints wired end-to-end into [`crate::Model`] via
//! [`crate::modules::looped_core::generic_loop::ModelLoopedRuntime`].

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims,
    GqaRopeMode, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind, MlpSpec, ModelSpec, NormKind,
    NormSpec, ResidencyPolicy, RopeStyle,
    sampling::f64_to_f32_lossy,
    spec::{LoopedModelSpec, parse_hf_rope},
};
use serde_json::{Map, Value};

use crate::{
    arch::{
        helpers::{
            extract_max_position_embeddings, extract_quant_scheme, get_bool_opt, get_f64_opt,
            parse_positive_usize_any, parse_usize_opt, require_positive_usize_any,
        },
        llama::namer::LLAMA_NAMER,
        namer::TensorNamer,
        registry::{
            ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
        },
    },
    modules::looped_core::generic_loop::DEFAULT_VARLOOP_HALT_EPSILON,
};

const DEFAULT_VARLOOP_ROPE_THETA: f64 = 1_000_000.0;
const DEFAULT_VARLOOP_RMS_EPS: f64 = 1e-6;
const DEFAULT_VARLOOP_MAX_POS: usize = 4096;

/// Architecture adapter for `Ouro`, `Huginn` (`huginn_raven`), and generic `varloop` checkpoints.
#[derive(Debug, Clone, Copy, Default)]
pub struct VarloopArch;

fn parse_loop_range(
    map: &Map<String, Value>,
    num_physical_layers: usize,
    arch: ArchId,
) -> Result<(usize, usize, usize, usize), ArchError> {
    if let Some(arr) = map.get("loop_range").and_then(Value::as_array) {
        if arr.len() != 2 {
            return Err(ArchError::ParseError {
                arch,
                err: format!("'loop_range' must have length 2 [start, end], got {arr:?}"),
            });
        }
        let raw_s = arr
            .first()
            .and_then(Value::as_u64)
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: "invalid 'loop_range[0]'".to_owned(),
            })?;
        let s = usize::try_from(raw_s).map_err(|err| ArchError::ParseError {
            arch,
            err: format!("'loop_range[0]' overflow: {err}"),
        })?;
        let raw_e = arr
            .get(1)
            .and_then(Value::as_u64)
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: "invalid 'loop_range[1]'".to_owned(),
            })?;
        let e = usize::try_from(raw_e).map_err(|err| ArchError::ParseError {
            arch,
            err: format!("'loop_range[1]' overflow: {err}"),
        })?;
        if s >= e || e > num_physical_layers {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'loop_range' [{s}, {e}] out of bounds for num_physical_layers={num_physical_layers}"
                ),
            });
        }
        return Ok((s, s, e, num_physical_layers.saturating_sub(e)));
    }
    let prelude = parse_usize_opt(map, "prelude_layers")
        .or_else(|| parse_usize_opt(map, "n_layers_in_prelude"))
        .unwrap_or(0);
    let coda = parse_usize_opt(map, "coda_layers")
        .or_else(|| parse_usize_opt(map, "n_layers_in_coda"))
        .unwrap_or(0);
    let core_end = if let Some(core_len) = parse_usize_opt(map, "n_layers_in_recurrent_block") {
        prelude.saturating_add(core_len).min(num_physical_layers)
    } else {
        num_physical_layers.saturating_sub(coda)
    };
    if prelude >= core_end || core_end > num_physical_layers {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "invalid looped core bounds {prelude}..{core_end} for num_physical_layers={num_physical_layers}"
            ),
        });
    }
    Ok((
        prelude,
        prelude,
        core_end,
        num_physical_layers.saturating_sub(core_end),
    ))
}

impl Architecture for VarloopArch {
    fn id(&self) -> ArchId {
        ArchId::VARLOOP
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let Some(map) = config_json.as_object() else {
            return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
        };
        if let Some(archs) = map
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(Value::as_array)
            && archs.iter().filter_map(Value::as_str).any(|a| {
                a.eq_ignore_ascii_case("OuroForCausalLM")
                    || a.eq_ignore_ascii_case("RavenForCausalLM")
                    || a.eq_ignore_ascii_case("VarloopForCausalLM")
            })
        {
            return Detection::Claim(Confidence::Exact);
        }
        if map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(Value::as_str)
            .is_some_and(|mt| {
                mt.eq_ignore_ascii_case("ouro")
                    || mt.eq_ignore_ascii_case("huginn_raven")
                    || mt.eq_ignore_ascii_case("varloop")
            })
        {
            return Detection::Claim(Confidence::Exact);
        }
        Detection::Reject(RejectReason::MismatchedArchitecture(
            "Not an Ouro/Huginn/varloop config".to_owned(),
        ))
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let arch = self.id();
        let map = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;
        let hidden_size =
            require_positive_usize_any(map, &[flm_common::FIELD_HIDDEN_SIZE, "n_embd"], arch)?;
        let num_physical_layers = require_positive_usize_any(
            map,
            &[flm_common::FIELD_NUM_HIDDEN_LAYERS, "n_layers"],
            arch,
        )?;
        let vocab_size = require_positive_usize_any(
            map,
            &[flm_common::FIELD_VOCAB_SIZE, "padded_vocab_size"],
            arch,
        )?;
        let max_position_embeddings = match extract_max_position_embeddings(map, None, arch) {
            Ok(v) => v,
            Err(_missing) => parse_positive_usize_any(map, &["block_size"], arch)?
                .unwrap_or(DEFAULT_VARLOOP_MAX_POS),
        };
        let tie_word_embeddings = get_bool_opt(
            map,
            flm_common::FIELD_TIE_WORD_EMBEDDINGS,
            get_bool_opt(map, "tie_embeddings", false),
        );
        let q_heads = require_positive_usize_any(
            map,
            &[flm_common::FIELD_NUM_ATTENTION_HEADS, "n_heads"],
            arch,
        )?;
        let kv_heads =
            parse_positive_usize_any(map, &[flm_common::FIELD_NUM_KEY_VALUE_HEADS], arch)?
                .unwrap_or(q_heads);
        let head_dim = parse_positive_usize_any(map, &[flm_common::FIELD_HEAD_DIM], arch)?
            .unwrap_or_else(|| hidden_size.div_euclid(q_heads.max(1)));
        if !q_heads.is_multiple_of(kv_heads) || head_dim == 0 {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "Varloop invalid heads q={q_heads}, kv={kv_heads}, head_dim={head_dim}"
                ),
            });
        }
        let intermediate_size =
            require_positive_usize_any(map, &[flm_common::FIELD_INTERMEDIATE_SIZE], arch)?;
        let (prelude_layers, core_start, core_end, coda_layers) =
            parse_loop_range(map, num_physical_layers, arch)?;
        let num_loop_steps = parse_positive_usize_any(
            map,
            &["num_loop_steps", "total_ut_steps", "mean_recurrence"],
            arch,
        )?
        .unwrap_or(1);
        let min_loop_steps =
            parse_positive_usize_any(map, &["min_loop_steps", "min_passes"], arch)?.unwrap_or(1);
        let max_loop_steps =
            parse_positive_usize_any(map, &["max_loop_steps", "max_passes"], arch)?
                .unwrap_or(num_loop_steps)
                .max(num_loop_steps);
        let is_varloop = get_bool_opt(
            map,
            "is_varloop",
            min_loop_steps < max_loop_steps
                || map.contains_key("early_exit_threshold")
                || map.contains_key("exit_threshold")
                || map.contains_key("halt_epsilon"),
        );
        let halt_epsilon = if let Some(thresh) = map
            .get("early_exit_threshold")
            .or_else(|| map.get("exit_threshold"))
            .and_then(Value::as_f64)
        {
            f64_to_f32_lossy(1.0_f64 - thresh, DEFAULT_VARLOOP_HALT_EPSILON)
                .clamp(0.0_f32, 0.99_f32)
        } else {
            f64_to_f32_lossy(
                get_f64_opt(map, "halt_epsilon", f64::from(DEFAULT_VARLOOP_HALT_EPSILON)),
                DEFAULT_VARLOOP_HALT_EPSILON,
            )
        };
        let accumulate_weighted_hidden = get_bool_opt(map, "accumulate_weighted_hidden", false);

        let default_theta = map
            .get("rope_base")
            .and_then(Value::as_f64)
            .unwrap_or(DEFAULT_VARLOOP_ROPE_THETA);
        let rope = parse_hf_rope(
            map,
            RopeStyle::Neox,
            max_position_embeddings,
            Some(default_theta),
        )
        .map_err(|err| ArchError::ParseError {
            arch,
            err: err.to_string(),
        })?;
        let eps = map
            .get(flm_common::FIELD_RMS_NORM_EPS)
            .or_else(|| map.get("norm_eps"))
            .and_then(Value::as_f64)
            .unwrap_or(DEFAULT_VARLOOP_RMS_EPS);

        let mut quirks = ArchQuirks::for_arch(arch);
        quirks.extensions_mut().looped_model = Some(LoopedModelSpec {
            num_physical_layers,
            prelude_layers,
            core_start,
            core_end,
            coda_layers,
            num_loop_steps,
            min_loop_steps: min_loop_steps.min(max_loop_steps),
            max_loop_steps,
            is_varloop,
            halt_epsilon,
            accumulate_weighted_hidden,
            mhc_streams: None,
            mhc_sinkhorn_iters: None,
            mhc_pre_scale: None,
        });

        let layers = (0..num_physical_layers)
            .map(|l| {
                LayerPlan::new(
                    LayerIdx::new(l),
                    AttentionKind::Gqa,
                    CfgIdx::new(0),
                    MlpKind::Dense,
                    CfgIdx::new(0),
                )
            })
            .collect();
        Ok(ModelSpec {
            arch,
            dims: Dims {
                hidden_size,
                vocab_size,
                num_hidden_layers: num_physical_layers,
                max_position_embeddings,
                tie_word_embeddings,
            },
            layers,
            attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
                q_heads: HeadCount::new(q_heads),
                kv_heads: HeadCount::new(kv_heads),
                head_dim,
                qkv_bias: get_bool_opt(map, "attention_bias", get_bool_opt(map, "qk_bias", false)),
                qk_norm: get_bool_opt(map, "qk_norm", false).then_some(NormKind::RmsNorm),
                sliding_window: None,
                logit_softcap: None,
                attn_output_gate: false,
                rope_mode: GqaRopeMode::Rotary,
            })],
            mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
                intermediate: intermediate_size,
                act: ActKind::Swiglu,
            })],
            rope,
            norm: NormSpec {
                eps,
                kind: NormKind::RmsNorm,
            },
            quant: extract_quant_scheme(config_json),
            residency: ResidencyPolicy::Resident,
            quirks,
        })
    }

    fn namer(&self) -> &dyn TensorNamer {
        &LLAMA_NAMER
    }
}
