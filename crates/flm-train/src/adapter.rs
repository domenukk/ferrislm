//! PEFT-compatible adapter I/O (`adapter_model.safetensors` + `adapter_config.json`) (`L74.D.3`).
//!
//! Implements per-adapter `alpha / r` scaling (`LORA_SCALE` reported only as legacy default),
//! `flm adapter convert` (`AtomicFileSafeTensorsWriter`), and `quantize`-class adapter merge
//! gated by the `L74.B.2` streaming quality gate (`docs/design/training_and_quant.md` §4.7).

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

use flm_common::{DType, Shape};
use flm_model::{constants::LORA_SCALE, modules::lora::LoraDelta};
use flm_quant::{
    GROUP_SIZE, LoadedMatrix, QuantizationPolicyTable, TinyCheckpointModel, quantize_affine4,
    quantize_affine8, verify_quantized_checkpoint,
};
use flm_safetensors::{
    AtomicFileSafeTensorsWriter, DeclaredTensor, SafeTensors, WriterProvenance, WriterReceipt,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    eval::{StreamingEvalReport, StreamingLogitModel, evaluate_streaming_ppl_and_kl},
    trainer::usize_to_f32_bounded,
};

/// Canonical PEFT adapter weights filename (`docs/design/training_and_quant.md` §4.7).
pub const PEFT_ADAPTER_WEIGHTS_FILENAME: &str = "adapter_model.safetensors";

/// Canonical PEFT adapter configuration filename (`docs/design/training_and_quant.md` §4.7).
pub const PEFT_ADAPTER_CONFIG_FILENAME: &str = "adapter_config.json";

/// Default maximum KL-divergence (`KL(P_unmerged_adapter || Q_merged_quantized)`) allowed by the merge quality gate (`5e-2`).
pub const DEFAULT_MERGE_MAX_KL: f64 = 5e-2;

/// Error code prefix when adapter I/O or merge fails.
pub const ERR_ADAPTER_IO: &str = "ERR_ADAPTER_IO";

/// Error code prefix when a merged checkpoint fails the `L74.B.2` streaming KL gate.
pub const ERR_MERGE_QUALITY_GATE_FAILED: &str = "ERR_MERGE_QUALITY_GATE_FAILED";

/// PEFT-compatible `adapter_config.json` schema (`L74.D.3`, `docs/design/training_and_quant.md` §4.7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdapterConfig {
    /// PEFT adapter type (`"LORA"`).
    #[serde(default = "default_peft_type")]
    pub peft_type: String,
    /// `LoRA` bottleneck rank (`r`).
    pub r: usize,
    /// `LoRA` scaling numerator (`lora_alpha`).
    pub lora_alpha: f32,
    /// Target module names or suffixes (`q_proj`, `gate_proj`, `up_proj`, `down_proj`, etc.).
    #[serde(default)]
    pub target_modules: Vec<String>,
    /// Optional base model identifier or path.
    #[serde(default)]
    pub base_model_name_or_path: Option<String>,
    /// Optional SHA-256 digest of the base checkpoint this adapter was trained against.
    #[serde(default)]
    pub base_digest_sha256: Option<String>,
    /// Bias mode (`"none"`).
    #[serde(default = "default_bias_mode")]
    pub bias: String,
}

fn default_peft_type() -> String {
    "LORA".to_owned()
}

fn default_bias_mode() -> String {
    "none".to_owned()
}

impl AdapterConfig {
    /// Compute the effective per-adapter `LoRA` scaling factor `lora_alpha / r` (`docs/design/training_and_quant.md` §4.7).
    ///
    /// # Errors
    /// Returns an error if `r == 0` or `lora_alpha` is non-finite.
    pub fn scale(&self) -> Result<f32, String> {
        if self.r == 0 {
            return Err(format!("{ERR_ADAPTER_IO}: adapter_config.json has r == 0"));
        }
        if !self.lora_alpha.is_finite() {
            return Err(format!(
                "{ERR_ADAPTER_IO}: adapter_config.json has non-finite lora_alpha {}",
                self.lora_alpha
            ));
        }
        Ok(self.lora_alpha / usize_to_f32_bounded(self.r))
    }
}

/// Closed enum recording where an adapter's scaling factor (`scale`) came from (`L74.D.3`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AdapterScaleSource {
    /// Derived dynamically from `adapter_config.json` (`scale = lora_alpha / r`).
    FromAdapterConfig {
        /// `LoRA` rank `r`.
        r: u32,
        /// `LoRA` `lora_alpha`.
        lora_alpha: f32,
        /// Computed `lora_alpha / r`.
        scale: f32,
    },
    /// Fallback to the compile-time `flm_model::constants::LORA_SCALE` (`2.0`) used **only** for legacy files without `adapter_config.json`.
    LegacyCompileTimeDefault {
        /// Default legacy rank (`16`).
        default_r: u32,
        /// Default legacy alpha (`32.0`).
        default_alpha: f32,
        /// Compile-time `LORA_SCALE` (`2.0`).
        scale: f32,
    },
}

impl AdapterScaleSource {
    /// Return the effective scaling factor `s` for `y += s * B(Ax)`.
    #[must_use]
    pub const fn scale(&self) -> f32 {
        match self {
            Self::FromAdapterConfig { scale, .. }
            | Self::LegacyCompileTimeDefault { scale, .. } => *scale,
        }
    }

    /// Returns `true` if and only if this adapter fell back to the legacy compile-time `LORA_SCALE`.
    #[must_use]
    pub const fn is_legacy_default(&self) -> bool {
        matches!(self, Self::LegacyCompileTimeDefault { .. })
    }
}

/// On-disk layout kind detected by [`LoadedAdapterBundle::load`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdapterLayoutKind {
    /// PEFT layout (`adapter_model.safetensors` with `.lora_A.weight` / `.lora_B.weight` + `adapter_config.json`).
    Peft,
    /// Legacy FLM single-file layout (`lora_{tier}.safetensors` with `.lora_A` / `.lora_B`).
    LegacyFlm,
}

/// In-memory loaded `LoRA` adapter bundle supporting both PEFT and legacy layouts (`L74.D.3`).
#[derive(Debug, Clone)]
pub struct LoadedAdapterBundle {
    /// Detected layout kind (`Peft` or `LegacyFlm`).
    pub layout: AdapterLayoutKind,
    /// Provenance of the scaling factor `s = alpha / r` vs `LORA_SCALE`.
    pub scale_source: AdapterScaleSource,
    /// Parsed `adapter_config.json` if present.
    pub config: Option<AdapterConfig>,
    /// Loaded [`LoraDelta`] modules keyed by canonical module path (e.g. `model.layers.0.self_attn.q_proj`).
    pub deltas: BTreeMap<String, LoraDelta>,
    /// SHA-256 identity digest of the adapter weights and scale.
    pub digest_sha256: String,
}

fn decode_adapter_f32(bytes: &[u8], dtype: DType, name: &str) -> Result<Vec<f32>, String> {
    match dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(bytes.len() >> 2);
            for &chunk in bytes.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(chunk));
            }
            Ok(out)
        }
        DType::BF16 => {
            let mut out = Vec::with_capacity(bytes.len() >> 1);
            for &chunk in bytes.as_chunks::<2>().0 {
                out.push(half::bf16::from_le_bytes(chunk).to_f32());
            }
            Ok(out)
        }
        DType::F16 => {
            let mut out = Vec::with_capacity(bytes.len() >> 1);
            for &chunk in bytes.as_chunks::<2>().0 {
                out.push(half::f16::from_le_bytes(chunk).to_f32());
            }
            Ok(out)
        }
        other => Err(format!(
            "{ERR_ADAPTER_IO}: unsupported dtype {other:?} in adapter tensor '{name}'"
        )),
    }
}

fn normalize_adapter_target_key(raw_key: &str) -> Option<(String, bool)> {
    let (without_suffix, is_a) = if let Some(s) = raw_key.strip_suffix(".lora_A.weight") {
        (s, true)
    } else if let Some(s) = raw_key.strip_suffix(".lora_B.weight") {
        (s, false)
    } else if let Some(s) = raw_key.strip_suffix(".lora_A") {
        (s, true)
    } else {
        let s = raw_key.strip_suffix(".lora_B")?;
        (s, false)
    };

    let canonical = without_suffix
        .strip_prefix("base_model.model.")
        .or_else(|| without_suffix.strip_prefix("language_model."))
        .unwrap_or(without_suffix);
    Some((canonical.to_owned(), is_a))
}

fn resolve_adapter_config_and_scale(
    config_path: Option<PathBuf>,
) -> Result<(Option<AdapterConfig>, AdapterScaleSource), String> {
    if let Some(cfg_p) = config_path.filter(|p| p.is_file()) {
        let raw_json = std::fs::read_to_string(&cfg_p)
            .map_err(|e| format!("{ERR_ADAPTER_IO}: read {}: {e}", cfg_p.display()))?;
        let parsed: AdapterConfig = serde_json::from_str(&raw_json)
            .map_err(|e| format!("{ERR_ADAPTER_IO}: parse {}: {e}", cfg_p.display()))?;
        let scale = parsed.scale()?;
        let r_u32 = u32::try_from(parsed.r).unwrap_or(16);
        let lora_alpha = parsed.lora_alpha;
        Ok((
            Some(parsed),
            AdapterScaleSource::FromAdapterConfig {
                r: r_u32,
                lora_alpha,
                scale,
            },
        ))
    } else {
        Ok((
            None,
            AdapterScaleSource::LegacyCompileTimeDefault {
                default_r: 16,
                default_alpha: 32.0,
                scale: LORA_SCALE,
            },
        ))
    }
}

impl LoadedAdapterBundle {
    /// Load a `LoRA` adapter from a PEFT directory or a single `.safetensors` file.
    ///
    /// Supports both PEFT (`adapter_model.safetensors` + `adapter_config.json`) and legacy `lora_{tier}.safetensors`.
    ///
    /// # Errors
    /// Returns an error prefixed with [`ERR_ADAPTER_IO`] if files are missing, malformed, or dimensions mismatch.
    pub fn load(path: &Path) -> Result<Self, String> {
        let (weights_path, config_path) = if path.is_dir() {
            (
                path.join(PEFT_ADAPTER_WEIGHTS_FILENAME),
                Some(path.join(PEFT_ADAPTER_CONFIG_FILENAME)),
            )
        } else {
            let sibling_cfg = path.parent().map(|p| p.join(PEFT_ADAPTER_CONFIG_FILENAME));
            let existing_cfg = sibling_cfg.filter(|p| p.is_file());
            (path.to_path_buf(), existing_cfg)
        };

        let (config, scale_source) = resolve_adapter_config_and_scale(config_path)?;
        let st = SafeTensors::open(&weights_path)
            .map_err(|e| format!("{ERR_ADAPTER_IO}: open {}: {e}", weights_path.display()))?;

        let mut a_tensors: BTreeMap<String, (Vec<f32>, usize, usize)> = BTreeMap::new();
        let mut b_tensors: BTreeMap<String, (Vec<f32>, usize, usize)> = BTreeMap::new();
        let mut saw_peft_weight_suffix = false;

        for name in st.tensor_names() {
            if name.ends_with(".weight") {
                saw_peft_weight_suffix = true;
            }
            let Some((target, is_a)) = normalize_adapter_target_key(name) else {
                continue;
            };
            let desc = st
                .desc(name)
                .ok_or_else(|| format!("{ERR_ADAPTER_IO}: missing desc for '{name}'"))?;
            let &[dim0, dim1] = desc.shape.as_slice() else {
                return Err(format!(
                    "{ERR_ADAPTER_IO}: expected 2D LoRA matrix for '{name}', got {:?}",
                    desc.shape.as_slice()
                ));
            };
            let raw = st
                .tensor_bytes(name)
                .map_err(|e| format!("{ERR_ADAPTER_IO}: read bytes '{name}': {e}"))?;
            let vals = decode_adapter_f32(&raw, desc.dtype, name)?;
            if is_a {
                a_tensors.insert(target, (vals, dim0, dim1));
            } else {
                b_tensors.insert(target, (vals, dim0, dim1));
            }
        }

        let layout = if config.is_some() || saw_peft_weight_suffix {
            AdapterLayoutKind::Peft
        } else {
            AdapterLayoutKind::LegacyFlm
        };

        let scale = scale_source.scale();
        let mut deltas = BTreeMap::new();
        let mut hasher = Sha256::new();
        hasher.update(scale.to_le_bytes());

        for (target, (lora_a, rank_a, in_features)) in a_tensors {
            let (lora_b, out_features, rank_b) = b_tensors.remove(&target).ok_or_else(|| {
                format!("{ERR_ADAPTER_IO}: missing matching lora_B for target '{target}'")
            })?;
            if rank_a != rank_b {
                return Err(format!(
                    "{ERR_ADAPTER_IO}: rank mismatch for '{target}': A has r={rank_a}, B has r={rank_b}"
                ));
            }
            hasher.update(target.as_bytes());
            hasher.update(bytemuck::cast_slice::<f32, u8>(&lora_a));
            hasher.update(bytemuck::cast_slice::<f32, u8>(&lora_b));
            let delta = LoraDelta::new_with_scale(
                target.clone(),
                in_features,
                out_features,
                scale,
                lora_a,
                lora_b,
            )
            .map_err(|e| format!("{ERR_ADAPTER_IO}: invalid LoraDelta for '{target}': {e}"))?;
            deltas.insert(target, delta);
        }
        if let Some(orphan_target) = b_tensors.keys().next() {
            return Err(format!(
                "{ERR_ADAPTER_IO}: missing matching lora_A for target '{orphan_target}'"
            ));
        }
        if deltas.is_empty() {
            return Err(format!(
                "{ERR_ADAPTER_IO}: no LoRA tensor pairs found in {}",
                weights_path.display()
            ));
        }
        Ok(Self {
            layout,
            scale_source,
            config,
            deltas,
            digest_sha256: hex::encode(hasher.finalize()),
        })
    }
}

/// Receipt returned by [`convert_legacy_adapter_to_peft`] (`flm adapter convert`, `L74.D.3`).
#[derive(Debug, Clone)]
pub struct AdapterConversionReceipt {
    /// Path to the written `adapter_model.safetensors`.
    pub weights_path: PathBuf,
    /// Path to the written `adapter_config.json`.
    pub config_path: PathBuf,
    /// Underlying `AtomicFileSafeTensorsWriter` receipt.
    pub writer_receipt: WriterReceipt,
    /// Number of converted target projections.
    pub converted_targets: usize,
    /// Resolved `AdapterConfig` written to `adapter_config.json`.
    pub adapter_config: AdapterConfig,
}

fn declare_peft_conversion_tensors(
    bundle: &LoadedAdapterBundle,
) -> Result<(Vec<String>, Vec<DeclaredTensor>), String> {
    let mut target_modules_set = BTreeSet::new();
    let mut declared = Vec::with_capacity(bundle.deltas.len() * 2);
    for (target, delta) in &bundle.deltas {
        let short_name = target.rsplit('.').next().unwrap_or(target.as_str());
        target_modules_set.insert(short_name.to_owned());

        let a_name = format!("base_model.model.{target}.lora_A.weight");
        let b_name = format!("base_model.model.{target}.lora_B.weight");
        declared.push(
            DeclaredTensor::new(
                a_name,
                DType::F32,
                Shape::from([delta.rank, delta.in_features]),
            )
            .map_err(|e| format!("{ERR_ADAPTER_IO}: declare A: {e}"))?,
        );
        declared.push(
            DeclaredTensor::new(
                b_name,
                DType::F32,
                Shape::from([delta.out_features, delta.rank]),
            )
            .map_err(|e| format!("{ERR_ADAPTER_IO}: declare B: {e}"))?,
        );
    }
    Ok((target_modules_set.into_iter().collect(), declared))
}

/// Convert a legacy FLM `lora_{tier}.safetensors` file into a PEFT directory (`L74.D.3`).
///
/// Writes `adapter_model.safetensors` + `adapter_config.json` via the `L74.A.1`
/// [`AtomicFileSafeTensorsWriter`] (`docs/design/training_and_quant.md` §4.7).
///
/// # Errors
/// Returns an error prefixed with [`ERR_ADAPTER_IO`] if loading or writing fails.
pub fn convert_legacy_adapter_to_peft(
    legacy_path: &Path,
    out_dir: &Path,
    lora_alpha_override: Option<f32>,
    base_digest_sha256: Option<String>,
) -> Result<AdapterConversionReceipt, String> {
    let bundle = LoadedAdapterBundle::load(legacy_path)?;
    std::fs::create_dir_all(out_dir).map_err(|e| {
        format!(
            "{ERR_ADAPTER_IO}: create out_dir {}: {e}",
            out_dir.display()
        )
    })?;

    let first_delta = bundle
        .deltas
        .values()
        .next()
        .ok_or_else(|| format!("{ERR_ADAPTER_IO}: empty adapter bundle"))?;
    let rank = first_delta.rank;
    let default_alpha = bundle.scale_source.scale() * usize_to_f32_bounded(rank);
    let lora_alpha = lora_alpha_override.unwrap_or(default_alpha);
    let (target_modules, declared) = declare_peft_conversion_tensors(&bundle)?;

    let weights_path = out_dir.join(PEFT_ADAPTER_WEIGHTS_FILENAME);
    let config_path = out_dir.join(PEFT_ADAPTER_CONFIG_FILENAME);

    let prov = WriterProvenance {
        source_digests: vec![bundle.digest_sha256.clone()],
        source_scheme: "LegacyFlm".to_owned(),
        target_scheme: "PEFT(F32)".to_owned(),
        group_size: 64,
        estimator: "Exact".to_owned(),
        calibration_digest: None,
        writer_version: env!("CARGO_PKG_VERSION").to_owned(),
        command_line: format!(
            "flm adapter convert {} {}",
            legacy_path.display(),
            out_dir.display()
        ),
    };
    let mut meta = prov.to_metadata_map();
    meta.insert("r".to_owned(), rank.to_string());
    meta.insert("lora_alpha".to_owned(), lora_alpha.to_string());

    let mut writer = AtomicFileSafeTensorsWriter::create(&weights_path, declared.clone(), meta)
        .map_err(|e| format!("{ERR_ADAPTER_IO}: create writer: {e}"))?;

    for (target, delta) in &bundle.deltas {
        let a_name = format!("base_model.model.{target}.lora_A.weight");
        let b_name = format!("base_model.model.{target}.lora_B.weight");
        writer
            .write_tensor(&a_name, bytemuck::cast_slice(&delta.lora_a))
            .map_err(|e| format!("{ERR_ADAPTER_IO}: write {a_name}: {e}"))?;
        writer
            .write_tensor(&b_name, bytemuck::cast_slice(&delta.lora_b))
            .map_err(|e| format!("{ERR_ADAPTER_IO}: write {b_name}: {e}"))?;
    }
    let writer_receipt = writer
        .finish()
        .map_err(|e| format!("{ERR_ADAPTER_IO}: finish writer: {e}"))?;

    verify_quantized_checkpoint(&weights_path, &declared)
        .map_err(|e| format!("{ERR_ADAPTER_IO}: verify PEFT weights: {e}"))?;

    let adapter_config = AdapterConfig {
        peft_type: "LORA".to_owned(),
        r: rank,
        lora_alpha,
        target_modules,
        base_model_name_or_path: None,
        base_digest_sha256,
        bias: "none".to_owned(),
    };
    let cfg_json = serde_json::to_string_pretty(&adapter_config)
        .map_err(|e| format!("{ERR_ADAPTER_IO}: serialize adapter_config.json: {e}"))?;
    std::fs::write(&config_path, cfg_json)
        .map_err(|e| format!("{ERR_ADAPTER_IO}: write {}: {e}", config_path.display()))?;

    Ok(AdapterConversionReceipt {
        weights_path,
        config_path,
        writer_receipt,
        converted_targets: bundle.deltas.len(),
        adapter_config,
    })
}

/// Wrapper combining a [`TinyCheckpointModel`] and an unmerged [`LoadedAdapterBundle`] (`y = Wx + (alpha/r)B(Ax)`).
#[derive(Debug, Clone)]
pub struct TinyAdapterModel {
    /// Underlying base model (`Plain`, `Affine4`, or `Affine8`).
    pub base: TinyCheckpointModel,
    /// Active unmerged `LoRA` adapter bundle.
    pub adapter: LoadedAdapterBundle,
}

fn rmsnorm_slice(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let d = usize_to_f32_bounded(x.len()).max(1.0);
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / d;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    for ((out_i, &x_i), &w_i) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *out_i = x_i * inv_rms * w_i;
    }
}

impl TinyAdapterModel {
    fn forward_proj_with_lora(
        &self,
        mat: &LoadedMatrix,
        target_name: &str,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        mat.forward_vec(x, out).map_err(|e| e.to_string())?;
        if let Some(delta) = self.adapter.deltas.get(target_name) {
            delta.apply(x, out);
        }
        Ok(())
    }

    /// Compute next-token logits (`[vocab_size]`) for `token_id` with the unmerged `LoRA` adapter applied (`y = Wx + (alpha/r)B(Ax)`).
    ///
    /// # Errors
    /// Returns an error if any matrix or adapter projection fails.
    pub fn forward_token_logits(
        &self,
        token_id: u32,
        out_logits: &mut [f32],
    ) -> Result<(), String> {
        let h = self.base.hidden_size;
        let inter = self.base.intermediate_size;
        let vocab_size = self.base.vocab_size.max(1);
        let tok = usize::try_from(token_id)
            .map_err(|err| format!("token id {token_id} does not fit usize: {err}"))?;
        if tok >= vocab_size {
            return Err(format!(
                "token id {tok} outside base vocab_size {vocab_size}"
            ));
        }

        let mut x = vec![0.0_f32; h];
        self.base
            .embed_tokens
            .lookup_row(tok, &mut x)
            .map_err(|e| e.to_string())?;

        let mut x_norm1 = vec![0.0_f32; h];
        rmsnorm_slice(&x, &self.base.input_layernorm, 1e-5, &mut x_norm1);

        let mut attn_out = vec![0.0_f32; h];
        self.forward_proj_with_lora(
            &self.base.attn_proj,
            "model.layers.0.self_attn.q_proj",
            &x_norm1,
            &mut attn_out,
        )?;

        let mut h_mid = vec![0.0_f32; h];
        for ((hm_i, &x_i), &ao_i) in h_mid.iter_mut().zip(x.iter()).zip(attn_out.iter()) {
            *hm_i = x_i + ao_i;
        }

        let mut x_norm2 = vec![0.0_f32; h];
        rmsnorm_slice(
            &h_mid,
            &self.base.post_attention_layernorm,
            1e-5,
            &mut x_norm2,
        );

        let mut gate = vec![0.0_f32; inter];
        let mut up = vec![0.0_f32; inter];
        self.forward_proj_with_lora(
            &self.base.gate_proj,
            "model.layers.0.mlp.gate_proj",
            &x_norm2,
            &mut gate,
        )?;
        self.forward_proj_with_lora(
            &self.base.up_proj,
            "model.layers.0.mlp.up_proj",
            &x_norm2,
            &mut up,
        )?;

        let mut swiglu = vec![0.0_f32; inter];
        for ((sw_i, &g), &u_i) in swiglu.iter_mut().zip(gate.iter()).zip(up.iter()) {
            let silu = g / (1.0 + (-g).exp());
            *sw_i = silu * u_i;
        }

        let mut mlp_out = vec![0.0_f32; h];
        self.forward_proj_with_lora(
            &self.base.down_proj,
            "model.layers.0.mlp.down_proj",
            &swiglu,
            &mut mlp_out,
        )?;

        let mut h_final_in = vec![0.0_f32; h];
        for ((hf_i, &hm_i), &mo_i) in h_final_in.iter_mut().zip(h_mid.iter()).zip(mlp_out.iter()) {
            *hf_i = hm_i + mo_i;
        }

        let mut h_final = vec![0.0_f32; h];
        rmsnorm_slice(&h_final_in, &self.base.final_norm, 1e-5, &mut h_final);

        self.forward_proj_with_lora(&self.base.lm_head, "lm_head", &h_final, out_logits)?;
        Ok(())
    }
}

impl StreamingLogitModel for TinyAdapterModel {
    fn vocab_size(&self) -> usize {
        self.base.vocab_size
    }

    fn reset_state(&mut self) {}

    fn step_next_token_logits(
        &mut self,
        _pos: usize,
        token_id: u32,
        out_logits: &mut [f32],
    ) -> Result<(), String> {
        self.forward_token_logits(token_id, out_logits)
    }
}

/// Request parameters for [`merge_adapter_into_quantized_checkpoint`] (`flm adapter merge`, `L74.D.3`).
#[derive(Debug, Clone)]
pub struct AdapterMergeRequest {
    /// Source checkpoint (`Plain`, `Affine4`, or `Affine8`).
    pub base_checkpoint_path: PathBuf,
    /// Adapter directory (`PEFT`) or legacy `.safetensors` file.
    pub adapter_path: PathBuf,
    /// Output merged & re-quantized checkpoint path.
    pub dst_checkpoint_path: PathBuf,
    /// Per-tensor quantization policy table.
    pub policy: QuantizationPolicyTable,
    /// Evaluation corpus tokens used by the `L74.B.2` quality gate.
    pub eval_corpus_tokens: Vec<u32>,
    /// Maximum allowed mean KL divergence (`KL(P_unmerged || Q_merged)`).
    pub max_allowed_kl: f64,
}

/// Receipt returned by [`merge_adapter_into_quantized_checkpoint`] (`L74.D.3`).
#[derive(Debug, Clone)]
pub struct AdapterMergeReceipt {
    /// Writer receipt for the merged safetensors file.
    pub writer_receipt: WriterReceipt,
    /// Number of projections into which a `LoRA` delta was merged (`dequant(W) + s * B * A`).
    pub merged_projection_count: usize,
    /// Effective scale `s = alpha / r` applied during the merge.
    pub applied_scale: f32,
    /// Streaming quality gate report (`L74.B.2`) comparing merged quantized output against unmerged `dequant(W) + s * B * A`.
    pub eval_report: StreamingEvalReport,
}

fn declare_merged_tensors(
    norm_entries: &[(&str, &[f32])],
    matrix_entries: &[(&str, &LoadedMatrix)],
    policy: &QuantizationPolicyTable,
) -> Result<Vec<DeclaredTensor>, String> {
    let mut declared = Vec::new();
    for (name, vals) in norm_entries {
        declared.push(
            DeclaredTensor::new((*name).to_owned(), DType::F32, Shape::from([vals.len()]))
                .map_err(|e| e.to_string())?,
        );
    }
    for (name, mat) in matrix_entries {
        let (out_f, in_f) = mat.dimensions();
        let decision = policy.resolve_tensor(name, &[out_f, in_f]);
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        match decision.scheme {
            flm_quant::PolicyWeightScheme::Plain => {
                declared.push(
                    DeclaredTensor::new((*name).to_owned(), DType::F32, Shape::from([out_f, in_f]))
                        .map_err(|e| e.to_string())?,
                );
            }
            flm_quant::PolicyWeightScheme::Affine4 { .. } => {
                declared.push(
                    DeclaredTensor::new(
                        (*name).to_owned(),
                        DType::U32,
                        Shape::from([out_f, in_f.div_euclid(8)]),
                    )
                    .map_err(|e| e.to_string())?,
                );
                declared.push(
                    DeclaredTensor::new(
                        format!("{stem}.scales"),
                        DType::F32,
                        Shape::from([out_f, in_f.div_euclid(GROUP_SIZE)]),
                    )
                    .map_err(|e| e.to_string())?,
                );
                declared.push(
                    DeclaredTensor::new(
                        format!("{stem}.biases"),
                        DType::F32,
                        Shape::from([out_f, in_f.div_euclid(GROUP_SIZE)]),
                    )
                    .map_err(|e| e.to_string())?,
                );
            }
            flm_quant::PolicyWeightScheme::Affine8 { .. } => {
                declared.push(
                    DeclaredTensor::new(
                        (*name).to_owned(),
                        DType::U32,
                        Shape::from([out_f, in_f.div_euclid(4)]),
                    )
                    .map_err(|e| e.to_string())?,
                );
                declared.push(
                    DeclaredTensor::new(
                        format!("{stem}.scales"),
                        DType::F32,
                        Shape::from([out_f, in_f.div_euclid(GROUP_SIZE)]),
                    )
                    .map_err(|e| e.to_string())?,
                );
                declared.push(
                    DeclaredTensor::new(
                        format!("{stem}.biases"),
                        DType::F32,
                        Shape::from([out_f, in_f.div_euclid(GROUP_SIZE)]),
                    )
                    .map_err(|e| e.to_string())?,
                );
            }
            other => {
                return Err(format!(
                    "{ERR_ADAPTER_IO}: scheme {other:?} not supported in merge"
                ));
            }
        }
    }
    Ok(declared)
}

fn write_merged_matrix_tensor(
    writer: &mut AtomicFileSafeTensorsWriter,
    name: &str,
    mat: &LoadedMatrix,
    adapter: &LoadedAdapterBundle,
    applied_scale: f32,
    policy: &QuantizationPolicyTable,
) -> Result<bool, String> {
    let (out_f, in_f) = mat.dimensions();
    let mut merged_f32 = mat.dequantize_to_f32_vec().map_err(|e| e.to_string())?;
    let stem = name.strip_suffix(".weight").unwrap_or(name);

    let mut was_merged = false;
    if let Some(delta) = adapter.deltas.get(stem) {
        let r_rank = delta.rank;
        if delta.out_features != out_f
            || delta.in_features != in_f
            || delta.lora_a.len() != r_rank * in_f
            || delta.lora_b.len() != out_f * r_rank
        {
            return Err(format!(
                "{ERR_ADAPTER_IO}: adapter dimension mismatch for '{stem}': expected [{out_f}, {in_f}] with rank {r_rank}, got [{}, {}]",
                delta.out_features, delta.in_features
            ));
        }
        was_merged = true;
        if r_rank > 0 && in_f > 0 {
            for (b_row, w_row) in delta
                .lora_b
                .chunks_exact(r_rank)
                .zip(merged_f32.chunks_exact_mut(in_f))
            {
                for (&b_ik, a_row) in b_row.iter().zip(delta.lora_a.chunks_exact(in_f)) {
                    let b_val = applied_scale * b_ik;
                    for (w_c, &a_c) in w_row.iter_mut().zip(a_row.iter()) {
                        *w_c += b_val * a_c;
                    }
                }
            }
        }
    }

    let decision = policy.resolve_tensor(name, &[out_f, in_f]);
    match decision.scheme {
        flm_quant::PolicyWeightScheme::Plain => {
            writer
                .write_tensor(name, bytemuck::cast_slice(&merged_f32))
                .map_err(|e| e.to_string())?;
        }
        flm_quant::PolicyWeightScheme::Affine4 { .. } => {
            let q = quantize_affine4(&merged_f32, out_f, in_f, GROUP_SIZE, decision.estimator)
                .map_err(|e| e.to_string())?;
            writer
                .write_tensor(name, bytemuck::cast_slice(&q.w_q))
                .map_err(|e| e.to_string())?;
            writer
                .write_tensor(&format!("{stem}.scales"), bytemuck::cast_slice(&q.scales))
                .map_err(|e| e.to_string())?;
            writer
                .write_tensor(&format!("{stem}.biases"), bytemuck::cast_slice(&q.biases))
                .map_err(|e| e.to_string())?;
        }
        flm_quant::PolicyWeightScheme::Affine8 { .. } => {
            let q = quantize_affine8(&merged_f32, out_f, in_f, GROUP_SIZE, decision.estimator)
                .map_err(|e| e.to_string())?;
            writer
                .write_tensor(name, bytemuck::cast_slice(&q.w_q))
                .map_err(|e| e.to_string())?;
            writer
                .write_tensor(&format!("{stem}.scales"), bytemuck::cast_slice(&q.scales))
                .map_err(|e| e.to_string())?;
            writer
                .write_tensor(&format!("{stem}.biases"), bytemuck::cast_slice(&q.biases))
                .map_err(|e| e.to_string())?;
        }
        other => {
            return Err(format!("{ERR_ADAPTER_IO}: unsupported scheme {other:?}"));
        }
    }
    Ok(was_merged)
}

/// Merge a `LoRA` adapter (`W' = dequant(W) + (alpha / r) * B * A`) into `base_checkpoint_path`.
///
/// Re-quantizes via `L74.B.1` and enforces the `L74.B.2` streaming KL quality gate (`L74.D.3`, `docs/design/training_and_quant.md` §4.7).
///
/// # Errors
/// Returns an error if loading fails, quantization fails, or `eval_report.mean_kl > req.max_allowed_kl`.
pub fn merge_adapter_into_quantized_checkpoint(
    req: &AdapterMergeRequest,
) -> Result<AdapterMergeReceipt, String> {
    let base_model = TinyCheckpointModel::load_from_safetensors(&req.base_checkpoint_path)
        .map_err(|e| format!("{ERR_ADAPTER_IO}: load base checkpoint: {e}"))?;
    let adapter = LoadedAdapterBundle::load(&req.adapter_path)?;
    let applied_scale = adapter.scale_source.scale();

    let matrix_entries: [(&str, &LoadedMatrix); 6] = [
        ("model.embed_tokens.weight", &base_model.embed_tokens),
        (
            "model.layers.0.self_attn.q_proj.weight",
            &base_model.attn_proj,
        ),
        ("model.layers.0.mlp.gate_proj.weight", &base_model.gate_proj),
        ("model.layers.0.mlp.up_proj.weight", &base_model.up_proj),
        ("model.layers.0.mlp.down_proj.weight", &base_model.down_proj),
        ("lm_head.weight", &base_model.lm_head),
    ];
    let norm_entries: [(&str, &[f32]); 3] = [
        (
            "model.layers.0.input_layernorm.weight",
            &base_model.input_layernorm,
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            &base_model.post_attention_layernorm,
        ),
        ("model.norm.weight", &base_model.final_norm),
    ];

    let declared = declare_merged_tensors(&norm_entries, &matrix_entries, &req.policy)?;

    let prov = WriterProvenance {
        source_digests: vec![adapter.digest_sha256.clone()],
        source_scheme: "Quantized+LoRA".to_owned(),
        target_scheme: format!("{:?}", req.policy.default_projection_scheme),
        group_size: 64,
        estimator: format!("{:?}", req.policy.default_estimator),
        calibration_digest: None,
        writer_version: env!("CARGO_PKG_VERSION").to_owned(),
        command_line: format!(
            "flm adapter merge {} {}",
            req.base_checkpoint_path.display(),
            req.adapter_path.display()
        ),
    };
    let mut writer = AtomicFileSafeTensorsWriter::create(
        &req.dst_checkpoint_path,
        declared.clone(),
        prov.to_metadata_map(),
    )
    .map_err(|e| format!("{ERR_ADAPTER_IO}: create writer: {e}"))?;

    for (name, vals) in &norm_entries {
        writer
            .write_tensor(name, bytemuck::cast_slice(vals))
            .map_err(|e| e.to_string())?;
    }

    let mut merged_projection_count = 0_usize;
    for (name, mat) in &matrix_entries {
        if write_merged_matrix_tensor(&mut writer, name, mat, &adapter, applied_scale, &req.policy)?
        {
            merged_projection_count += 1;
        }
    }

    let writer_receipt = writer.finish().map_err(|e| e.to_string())?;
    verify_quantized_checkpoint(&req.dst_checkpoint_path, &declared).map_err(|e| e.to_string())?;

    // Run L74.B.2 streaming evaluation gate comparing merged quantized checkpoint against unmerged TinyAdapterModel
    let mut merged_model = TinyCheckpointModel::load_from_safetensors(&req.dst_checkpoint_path)
        .map_err(|e| e.to_string())?;
    let mut unmerged_ref = TinyAdapterModel {
        base: base_model,
        adapter,
    };
    let eval_report = evaluate_streaming_ppl_and_kl(
        &mut merged_model,
        Some(&mut unmerged_ref),
        &req.eval_corpus_tokens,
    )?;
    let mean_kl = eval_report.mean_kl.unwrap_or(0.0);
    if mean_kl > req.max_allowed_kl {
        return Err(format!(
            "{ERR_MERGE_QUALITY_GATE_FAILED}: merged checkpoint mean KL {mean_kl:.6} exceeds max_allowed_kl {:.6}",
            req.max_allowed_kl
        ));
    }

    Ok(AdapterMergeReceipt {
        writer_receipt,
        merged_projection_count,
        applied_scale,
        eval_report,
    })
}
