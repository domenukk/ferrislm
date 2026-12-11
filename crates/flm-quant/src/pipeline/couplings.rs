//! Policy-resolver couplings for `flm quantize` (`L74.I.2`, `docs/design/training_and_quant.md` §3.4).
//!
//! 1. **(a) Tied `lm_head` detection** from `config.json` / checkpoint metadata and mixed-scheme refusal (`QuantError::TiedEmbeddingSchemeMismatch`).
//! 2. **(b) Prerouter staleness tracking** (`META_PREROUTER_STALE`) when a co-located `prerouter*.safetensors` has a `base_digest_sha256` that mismatches the quantized checkpoint, disabling speculative routing until `flm train-head` (`L74.E.1`) refits it.
//! 3. **(c) Destination filesystem capacity** as a fourth plan term (`estimate_quantized_output_bytes` + `fs4::available_space` pre-flight check), refusing with `ByteShortfall` and leaving zero partial files behind.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use flm_safetensors::{Header, SafeTensors, TENSOR_PAYLOAD_ALIGNMENT};

use crate::{
    error::QuantError,
    format::{GROUP_SIZE, packed_affine8_row_words, packed_row_words},
    policy::{PolicyDecision, WeightScheme},
};

/// Metadata key recording whether a co-located prerouter head is stale (`docs/design/training_and_quant.md` §3.4).
pub const META_PREROUTER_STALE: &str = "flm.prerouter_stale";

/// Metadata key recording why a co-located prerouter head was marked stale.
pub const META_PREROUTER_STALE_REASON: &str = "flm.prerouter_stale_reason";

/// Metadata key recording the base checkpoint digest that the co-located prerouter head was trained against.
pub const META_PREROUTER_TRAINED_BASE_DIGEST: &str = "flm.prerouter_trained_base_digest";

/// Metadata key recording the SHA-256 identity digest of a quantized checkpoint.
pub const META_BASE_DIGEST_SHA256: &str = "flm.base_digest_sha256";

/// Canonical `config.json` filename inspected for `tie_word_embeddings`.
pub const CONFIG_JSON_FILENAME: &str = "config.json";

/// Inspection result governing whether speculative prerouting is permitted for a checkpoint (`L74.I.2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrerouterSpeculationPolicy {
    /// Whether speculative lookahead prerouting may be used (`false` if stale or absent).
    pub speculation_enabled: bool,
    /// Whether the co-located prerouter head is stale relative to the base checkpoint.
    pub is_stale: bool,
    /// Human-readable staleness explanation, if stale.
    pub stale_reason: Option<String>,
    /// Base digest recorded in the quantized checkpoint.
    pub checkpoint_base_digest: Option<String>,
    /// Base digest that the co-located prerouter head was trained against.
    pub prerouter_trained_base_digest: Option<String>,
}

/// Detect whether `lm_head` is tied to `embed_tokens` (`L74.I.2` coupling (a)).
///
/// Inspects:
/// 1. Explicit `explicit_flag` (`QuantizeJobRequest::tie_word_embeddings`),
/// 2. Checkpoint `__metadata__` (`"tie_word_embeddings": "true"` or `"flm.tie_word_embeddings": "true"`),
/// 3. Co-located `config.json` in `src_path.parent` (`"tie_word_embeddings": true`).
#[must_use]
pub fn detect_tied_word_embeddings(
    src_path: &Path,
    parsed_header: &Header,
    explicit_flag: bool,
) -> bool {
    if explicit_flag {
        return true;
    }
    if parsed_header
        .metadata
        .get("tie_word_embeddings")
        .is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1")
        || parsed_header
            .metadata
            .get("flm.tie_word_embeddings")
            .is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1")
    {
        return true;
    }
    if let Some(parent) = src_path.parent() {
        let cfg_path = parent.join(CONFIG_JSON_FILENAME);
        if cfg_path.is_file()
            && let Ok(raw_json) = std::fs::read_to_string(&cfg_path)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw_json)
            && val
                .get("tie_word_embeddings")
                .and_then(serde_json::Value::as_bool)
                == Some(true)
        {
            return true;
        }
    }
    false
}

/// Discover a co-located `prerouter*.safetensors` file in `dir`, if one exists.
#[must_use]
pub fn find_colocated_prerouter(dir: &Path) -> Option<PathBuf> {
    let exact = dir.join("prerouter.safetensors");
    if exact.is_file() {
        return Some(exact);
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) => {
            tracing::warn!(
                error = %err,
                dir = %dir.display(),
                "cannot enumerate directory while looking for a co-located prerouter"
            );
            return None;
        }
    };
    let mut candidates: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name().and_then(|n| n.to_str()).is_some_and(|name| {
                    name.starts_with("prerouter") && name.ends_with(".safetensors")
                })
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

/// Evaluate prerouter staleness when quantizing `src_path -> dst_path` (`L74.I.2` coupling (b)).
///
/// If a co-located `prerouter*.safetensors` exists in `src_path.parent` or `dst_path.parent`,
/// reads its recorded `base_digest_sha256` (or `flm.base_digest_sha256` / `source_md5`). Whenever
/// that digest does not match `new_base_digest`, marks `META_PREROUTER_STALE = "true"` and
/// `META_PREROUTER_STALE_REASON` in `custom_meta` so the loader falls back to non-speculative routing.
///
/// # Errors
/// Returns [`QuantError::Io`] if a discovered prerouter safetensors file is unreadable.
pub fn evaluate_prerouter_staleness(
    src_path: &Path,
    dst_path: &Path,
    new_base_digest: &str,
    custom_meta: &mut BTreeMap<String, String>,
) -> Result<PrerouterSpeculationPolicy, QuantError> {
    custom_meta.insert(
        META_BASE_DIGEST_SHA256.to_owned(),
        new_base_digest.to_owned(),
    );

    let prerouter_path = dst_path
        .parent()
        .and_then(find_colocated_prerouter)
        .or_else(|| src_path.parent().and_then(find_colocated_prerouter));

    let Some(prerouter_file) = prerouter_path else {
        return Ok(PrerouterSpeculationPolicy {
            speculation_enabled: false,
            is_stale: false,
            stale_reason: None,
            checkpoint_base_digest: Some(new_base_digest.to_owned()),
            prerouter_trained_base_digest: None,
        });
    };

    let prerouter_st = SafeTensors::open(&prerouter_file).map_err(|e| {
        QuantError::Io(format!(
            "open co-located prerouter {}: {e}",
            prerouter_file.display()
        ))
    })?;
    let meta = prerouter_st.metadata();
    let trained_base_digest = meta
        .get("base_digest_sha256")
        .or_else(|| meta.get(META_BASE_DIGEST_SHA256))
        .or_else(|| meta.get("source_md5"))
        .cloned()
        .unwrap_or_else(|| "unrecorded_legacy_base".to_owned());

    custom_meta.insert(
        META_PREROUTER_TRAINED_BASE_DIGEST.to_owned(),
        trained_base_digest.clone(),
    );

    if trained_base_digest == new_base_digest {
        custom_meta.insert(META_PREROUTER_STALE.to_owned(), "false".to_owned());
        Ok(PrerouterSpeculationPolicy {
            speculation_enabled: true,
            is_stale: false,
            stale_reason: None,
            checkpoint_base_digest: Some(new_base_digest.to_owned()),
            prerouter_trained_base_digest: Some(trained_base_digest),
        })
    } else {
        let reason = format!(
            "co-located prerouter '{}' was trained against base digest '{}' != quantized base digest '{}'; speculative routing disabled until `flm train-head` refits head",
            prerouter_file
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("prerouter.safetensors"),
            trained_base_digest,
            new_base_digest
        );
        custom_meta.insert(META_PREROUTER_STALE.to_owned(), "true".to_owned());
        custom_meta.insert(META_PREROUTER_STALE_REASON.to_owned(), reason.clone());
        Ok(PrerouterSpeculationPolicy {
            speculation_enabled: false,
            is_stale: true,
            stale_reason: Some(reason),
            checkpoint_base_digest: Some(new_base_digest.to_owned()),
            prerouter_trained_base_digest: Some(trained_base_digest),
        })
    }
}

/// Inspect a checkpoint and any co-located `prerouter*.safetensors` to determine whether speculative prerouting is allowed (`L74.I.2`).
///
/// Disables speculation (`speculation_enabled = false`, `is_stale = true`) whenever:
/// - The checkpoint metadata carries `flm.prerouter_stale == "true"`, OR
/// - A co-located `prerouter*.safetensors` has a `base_digest_sha256` that mismatches the checkpoint's `flm.base_digest_sha256`.
///
/// # Errors
/// Returns [`QuantError::Io`] if opening `checkpoint_path` fails.
pub fn inspect_prerouter_speculation_policy(
    checkpoint_path: &Path,
) -> Result<PrerouterSpeculationPolicy, QuantError> {
    let st = SafeTensors::open(checkpoint_path)
        .map_err(|e| QuantError::Io(format!("open {}: {e}", checkpoint_path.display())))?;
    let meta = st.metadata();

    let checkpoint_base_digest = meta.get(META_BASE_DIGEST_SHA256).cloned();
    let trained_digest_meta = meta.get(META_PREROUTER_TRAINED_BASE_DIGEST).cloned();
    let marked_stale = meta
        .get(META_PREROUTER_STALE)
        .is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1");
    let stale_reason = meta.get(META_PREROUTER_STALE_REASON).cloned();

    if marked_stale {
        return Ok(PrerouterSpeculationPolicy {
            speculation_enabled: false,
            is_stale: true,
            stale_reason,
            checkpoint_base_digest,
            prerouter_trained_base_digest: trained_digest_meta,
        });
    }

    if let Some(parent) = checkpoint_path.parent()
        && let Some(prerouter_file) = find_colocated_prerouter(parent)
        && let Ok(prerouter_st) = SafeTensors::open(&prerouter_file)
    {
        let p_meta = prerouter_st.metadata();
        let prerouter_digest = p_meta
            .get("base_digest_sha256")
            .or_else(|| p_meta.get(META_BASE_DIGEST_SHA256))
            .or_else(|| p_meta.get("source_md5"))
            .cloned();
        if let (Some(ckpt_d), Some(pre_d)) = (&checkpoint_base_digest, &prerouter_digest)
            && ckpt_d != pre_d
        {
            return Ok(PrerouterSpeculationPolicy {
                speculation_enabled: false,
                is_stale: true,
                stale_reason: Some(format!(
                    "prerouter base digest '{pre_d}' mismatches checkpoint digest '{ckpt_d}'"
                )),
                checkpoint_base_digest,
                prerouter_trained_base_digest: prerouter_digest,
            });
        }
        return Ok(PrerouterSpeculationPolicy {
            speculation_enabled: true,
            is_stale: false,
            stale_reason: None,
            checkpoint_base_digest,
            prerouter_trained_base_digest: prerouter_digest,
        });
    }

    Ok(PrerouterSpeculationPolicy {
        speculation_enabled: false,
        is_stale: false,
        stale_reason: None,
        checkpoint_base_digest,
        prerouter_trained_base_digest: trained_digest_meta,
    })
}

const fn align_up_4096(val: u64) -> u64 {
    let rem = val % TENSOR_PAYLOAD_ALIGNMENT;
    if rem == 0 {
        val
    } else {
        val.saturating_add(TENSOR_PAYLOAD_ALIGNMENT - rem)
    }
}

/// Bytes per element of a `Plain` (`F32`) output tensor.
const PLAIN_OUTPUT_BYTES_PER_ELEM: u64 = 4;
/// Bytes per element assumed for schemes this estimator does not model (`BF16`-sized).
const HALF_PRECISION_OUTPUT_BYTES_PER_ELEM: u64 = 2;
/// Bytes per packed `u32` weight word and per `f32` scale / bias entry.
const OUTPUT_WORD_BYTES: u64 = 4;

/// Raw (pre-alignment) payload bytes of a dense tensor with `dims` elements of `bytes_per_elem` each.
fn dense_payload_bytes(dims: &[usize], bytes_per_elem: u64) -> u64 {
    let elems: usize = dims.iter().product();
    (elems as u64).saturating_mul(bytes_per_elem)
}

/// Append the three 4096-aligned payloads (`weight`, `scales`, `biases`) of a grouped affine tensor
/// with `words_per_row` packed words per row.
const fn add_grouped_affine_payloads(
    total_bytes: u64,
    out_f: usize,
    in_f: usize,
    words_per_row: usize,
) -> u64 {
    let groups_per_row = in_f.div_ceil(GROUP_SIZE);
    let w_bytes = ((out_f * words_per_row) as u64).saturating_mul(OUTPUT_WORD_BYTES);
    let sb_bytes = ((out_f * groups_per_row) as u64).saturating_mul(OUTPUT_WORD_BYTES);
    let mut total = align_up_4096(total_bytes.saturating_add(w_bytes));
    total = align_up_4096(total.saturating_add(sb_bytes));
    align_up_4096(total.saturating_add(sb_bytes))
}

/// Estimate the exact output `.safetensors` file size (fourth plan term, `L74.I.2` coupling (c)).
///
/// Computed from the parsed header and per-tensor [`PolicyDecision`]s, including 4096-byte alignment padding.
#[must_use]
pub fn estimate_quantized_output_bytes(
    parsed_header: &Header,
    decisions: &[PolicyDecision],
) -> u64 {
    let mut total_bytes =
        align_up_4096(parsed_header.payload_base_u64.max(TENSOR_PAYLOAD_ALIGNMENT));
    for decision in decisions {
        let Some(desc) = parsed_header.tensors.get(&decision.tensor_name) else {
            continue;
        };
        let dims = desc.shape.as_slice();
        total_bytes = match (decision.scheme, dims) {
            (WeightScheme::Affine4 { .. }, &[out_f, in_f, ..]) => {
                add_grouped_affine_payloads(total_bytes, out_f, in_f, packed_row_words(in_f))
            }
            (WeightScheme::Affine8 { .. }, &[out_f, in_f, ..]) => add_grouped_affine_payloads(
                total_bytes,
                out_f,
                in_f,
                packed_affine8_row_words(in_f),
            ),
            (WeightScheme::Q4K | WeightScheme::Iq4Nl, &[out_f, in_f, ..]) => {
                let blocks_per_row = in_f.div_ceil(decision.scheme.block_elems());
                let row_bytes = blocks_per_row * decision.scheme.bytes_per_block();
                let w_bytes = (out_f * row_bytes) as u64;
                align_up_4096(total_bytes.saturating_add(w_bytes))
            }
            // A grouped scheme on a rank-<2 tensor cannot be packed; the policy resolver never
            // emits it, so fall back to the conservative dense `F32` estimate.
            (
                WeightScheme::Plain
                | WeightScheme::Affine4 { .. }
                | WeightScheme::Affine8 { .. }
                | WeightScheme::Q4K
                | WeightScheme::Iq4Nl,
                _,
            ) => align_up_4096(
                total_bytes.saturating_add(dense_payload_bytes(dims, PLAIN_OUTPUT_BYTES_PER_ELEM)),
            ),
            (
                WeightScheme::Gptq4 { .. }
                | WeightScheme::Awq4 { .. }
                | WeightScheme::Mxfp4
                | WeightScheme::Fp8E4m3 { .. }
                | WeightScheme::Q6K
                | WeightScheme::Q5K
                | WeightScheme::Q3K
                | WeightScheme::Q2K
                | WeightScheme::Iq4Xs,
                _,
            ) => align_up_4096(total_bytes.saturating_add(dense_payload_bytes(
                dims,
                HALF_PRECISION_OUTPUT_BYTES_PER_ELEM,
            ))),
        };
    }
    total_bytes
}

#[cfg(not(target_arch = "wasm32"))]
fn nearest_existing_ancestor(path: &Path) -> &Path {
    let mut cur = Some(path);
    while let Some(candidate) = cur {
        if candidate.exists() {
            return candidate;
        }
        cur = candidate.parent();
    }
    Path::new(".")
}

/// Free bytes on the filesystem holding `dst_path` (`fs4::available_space` on its nearest existing ancestor).
#[cfg(not(target_arch = "wasm32"))]
fn destination_filesystem_free_bytes(dst_path: &Path) -> Result<u64, QuantError> {
    let probe = nearest_existing_ancestor(dst_path);
    fs4::available_space(probe).map_err(|e| {
        QuantError::Io(format!(
            "cannot determine free disk space for '{}': {e}",
            probe.display()
        ))
    })
}

/// `wasm32` has no filesystem capacity probe: report an unbounded filesystem so the caller budget wins.
#[cfg(target_arch = "wasm32")]
fn destination_filesystem_free_bytes(dst_path: &Path) -> Result<u64, QuantError> {
    if dst_path.as_os_str().is_empty() {
        return Err(QuantError::Io(
            "destination path cannot be empty".to_owned(),
        ));
    }
    tracing::debug!(
        dst = %dst_path.display(),
        "wasm32 target has no filesystem capacity probe; using the caller budget only"
    );
    Ok(u64::MAX)
}

/// Query free bytes on the destination filesystem via `fs4::available_space` (`statvfs`, matching `flm-get`)
/// and take the minimum with `caller_budget_bytes` (`L74.I.2` coupling (c)).
///
/// # Errors
/// Returns [`QuantError::Io`] if querying filesystem capacity fails.
pub fn query_destination_free_bytes(
    dst_path: &Path,
    caller_budget_bytes: u64,
) -> Result<u64, QuantError> {
    let fs_free = destination_filesystem_free_bytes(dst_path)?;
    Ok(fs_free.min(caller_budget_bytes))
}
