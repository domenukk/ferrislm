//! Native layer-scoped `StrataPack` shard slicing for `flm pull --layers <START..END> --shard-role <ROLE>`.
//!
//! Handles both local `StrataPack` directories (`slice_local_strata_pack`) and remote HTTP/HTTPS
//! `StrataPack` URLs over HTTP `206 Partial Content` `Range` requests
//! (`slice_remote_strata_pack_from_sources`) so phones pull only their `~3.5 GiB` shard slice.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_common::{Error, Result};
use flm_get::{
    HubSource, ShardLayerFilter, ShardRole,
    http_range_source::{
        DEFAULT_HTTP_RANGE_BLOB_CACHE_BYTES, DEFAULT_HTTP_RANGE_CACHE_BYTES, RemoteHttpPackClient,
    },
};
use flm_model::strata::{
    StrataRemoteSliceSources, StrataShardSliceOptions, StrataShardSliceReceipt,
    config::NATIVE_EXPERTS_MAGIC_PREFIX, session::StrataEngine, slice_local_strata_pack,
    slice_remote_strata_pack_from_sources,
};
use flm_safetensors::ByteSource;

use super::{DownloadArgs, is_direct_safetensors_http_url, validate_folder_override};
use crate::cmd::strata_remote::is_http_pack_url;

const DEFAULT_SHARD_FOLDER_NAME: &str = "strata-shard";
const BYTES_PER_MIB: u64 = 1_024 * 1_024;
const TENTHS_SCALE: u64 = 10;

const REL_MODEL_JSON: &str = "model.json";
const REL_NATIVE_EXPERTS: &str = "native_experts.txt";
const REL_LABELS_BIN: &str = "labels.bin";
const REL_SKELETON_GGUF: &str = "model-skeleton.gguf";
const REL_EXPERTS_BIN: &str = "experts.bin";
const REL_DU_Q4: &str = "latent_dense_q4.bin";
const REL_DU_Q8: &str = "latent_dense_q8.bin";
const REL_PLE_GGUF: &str = "ple-fp8.gguf";
const REL_FIRST_SCALE: &str = "scales/l0.f32";

const TOKENIZER_CANDIDATES: &[&str] = &[
    "tokenizer/tokenizer.json",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/token_type.json",
    "tokenizer/chat_template.jinja",
    "tokenizer/tokenizer_config.json",
    "tokenizer.json",
];

fn format_mib(bytes: u64) -> String {
    let whole = bytes.div_euclid(BYTES_PER_MIB);
    let tenths = (bytes % BYTES_PER_MIB)
        .saturating_mul(TENTHS_SCALE)
        .div_euclid(BYTES_PER_MIB);
    format!("{whole}.{tenths} MiB")
}

fn join_url(base: &str, rel: &str) -> String {
    format!("{}/{rel}", base.trim_end_matches('/'))
}

fn count_expert_layers(native_experts_bytes: &[u8]) -> usize {
    let text = match std::str::from_utf8(native_experts_bytes) {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(error = %err, "non-UTF-8 remote native_experts.txt during layer count");
            return 0;
        }
    };
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .count()
}

fn resolve_target_dir(
    models_dir: &Path,
    folder_arg: Option<&str>,
    default_name: &str,
) -> Result<PathBuf> {
    let name = match folder_arg {
        Some(explicit) => validate_folder_override(explicit)?,
        None => validate_folder_override(default_name)?,
    };
    Ok(models_dir.join(name))
}

const fn build_slice_options(filter: ShardLayerFilter) -> StrataShardSliceOptions {
    let include_head_io = matches!(
        filter.role,
        ShardRole::Head | ShardRole::CoordinatorOnly | ShardRole::Full
    );
    let include_ple = include_head_io;
    StrataShardSliceOptions::for_role(filter.start..filter.end, include_head_io, include_ple)
}

fn emit_slice_receipt(receipt: &StrataShardSliceReceipt, role: ShardRole, json_output: bool) {
    if json_output {
        match serde_json::to_string(receipt) {
            Ok(line) => crate::out_println!("{line}"),
            Err(err) => {
                tracing::warn!(error = %err, "Failed serializing StrataShardSliceReceipt JSON");
            }
        }
        return;
    }
    crate::out_println!(
        "Sliced StrataPack shard [{}..{}, role={role}, head_io={}, ple={}] into {} ({} total: skeleton {}, experts {}, du {}, ple {}, {} tensors)",
        receipt.layer_range.start,
        receipt.layer_range.end,
        receipt.include_head_io,
        receipt.include_ple,
        receipt.output_dir.display(),
        format_mib(receipt.total_bytes),
        format_mib(receipt.skeleton_bytes),
        format_mib(receipt.experts_bytes),
        format_mib(receipt.du_bytes),
        format_mib(receipt.ple_bytes),
        receipt.kept_tensors
    );
}

fn slice_remote_http_strata_blocking(
    base_url: &str,
    target_dir: &Path,
    opts: &StrataShardSliceOptions,
) -> Result<Option<StrataShardSliceReceipt>> {
    let client = RemoteHttpPackClient::new()?;
    let trimmed = base_url.trim_end_matches('/');
    let native_opt = match client.fetch_optional_bytes(&join_url(trimmed, REL_NATIVE_EXPERTS)) {
        Ok(opt) => opt,
        Err(err) => {
            if HubSource::parse(base_url).is_ok() {
                tracing::debug!(
                    url = base_url,
                    error = %err,
                    "skipping remote StrataPack probe for Hub-parseable URL"
                );
                return Ok(None);
            }
            return Err(err);
        }
    };
    let Some(native_experts_txt) = native_opt else {
        return Ok(None);
    };
    if !native_experts_txt.starts_with(NATIVE_EXPERTS_MAGIC_PREFIX.as_bytes()) {
        return Ok(None);
    }

    let labels_bin = client
        .fetch_optional_bytes(&join_url(trimmed, REL_LABELS_BIN))?
        .ok_or_else(|| {
            Error::Config(format!(
                "Remote StrataPack '{trimmed}' missing required {REL_LABELS_BIN}"
            ))
        })?;
    let model_json = client.fetch_optional_bytes(&join_url(trimmed, REL_MODEL_JSON))?;

    let n_layers = count_expert_layers(&native_experts_txt);
    let mut scales_f32 = BTreeMap::new();
    if n_layers > 0
        && let Some(first_scale) =
            client.fetch_optional_bytes(&join_url(trimmed, REL_FIRST_SCALE))?
    {
        scales_f32.insert(0, first_scale);
        for layer_idx in 1..n_layers {
            let rel = format!("scales/l{layer_idx}.f32");
            let bytes = client
                .fetch_optional_bytes(&join_url(trimmed, &rel))?
                .ok_or_else(|| Error::Config(format!("Remote StrataPack missing {rel}")))?;
            scales_f32.insert(layer_idx, bytes);
        }
    }

    let mut tokenizer_files = BTreeMap::new();
    for &rel in TOKENIZER_CANDIDATES {
        if rel == "tokenizer.json" && tokenizer_files.contains_key("tokenizer/tokenizer.json") {
            continue;
        }
        if let Some(bytes) = client.fetch_optional_bytes(&join_url(trimmed, rel))? {
            tokenizer_files.insert(rel.to_owned(), bytes);
        }
    }

    let skeleton = client
        .open_range_source_with_cache(
            &join_url(trimmed, REL_SKELETON_GGUF),
            DEFAULT_HTTP_RANGE_CACHE_BYTES,
            DEFAULT_HTTP_RANGE_BLOB_CACHE_BYTES,
        )?
        .ok_or_else(|| {
            Error::Config(format!(
                "Remote StrataPack '{trimmed}' missing {REL_SKELETON_GGUF}"
            ))
        })?;
    let experts = client
        .open_range_source_with_cache(
            &join_url(trimmed, REL_EXPERTS_BIN),
            DEFAULT_HTTP_RANGE_CACHE_BYTES,
            DEFAULT_HTTP_RANGE_BLOB_CACHE_BYTES,
        )?
        .ok_or_else(|| {
            Error::Config(format!(
                "Remote StrataPack '{trimmed}' missing {REL_EXPERTS_BIN}"
            ))
        })?;

    let (latent_dense, latent_dense_is_q4) = if let Some(q4) = client.open_range_source_with_cache(
        &join_url(trimmed, REL_DU_Q4),
        DEFAULT_HTTP_RANGE_CACHE_BYTES,
        DEFAULT_HTTP_RANGE_BLOB_CACHE_BYTES,
    )? {
        (q4, true)
    } else if let Some(q8) = client.open_range_source_with_cache(
        &join_url(trimmed, REL_DU_Q8),
        DEFAULT_HTTP_RANGE_CACHE_BYTES,
        DEFAULT_HTTP_RANGE_BLOB_CACHE_BYTES,
    )? {
        (q8, false)
    } else {
        return Err(Error::Config(format!(
            "Remote StrataPack '{trimmed}' missing {REL_DU_Q4} and {REL_DU_Q8}"
        )));
    };

    let ple_gguf: Option<Arc<dyn ByteSource>> = if opts.include_ple {
        client
            .open_range_source_with_cache(
                &join_url(trimmed, REL_PLE_GGUF),
                DEFAULT_HTTP_RANGE_CACHE_BYTES,
                DEFAULT_HTTP_RANGE_BLOB_CACHE_BYTES,
            )?
            .map(|src| {
                let dyn_src: Arc<dyn ByteSource> = src;
                dyn_src
            })
    } else {
        None
    };

    let skeleton_dyn: Arc<dyn ByteSource> = skeleton;
    let experts_dyn: Arc<dyn ByteSource> = experts;
    let latent_dyn: Arc<dyn ByteSource> = latent_dense;
    let remote_sources = StrataRemoteSliceSources {
        skeleton_gguf: skeleton_dyn,
        experts_bin: experts_dyn,
        latent_dense: latent_dyn,
        latent_dense_is_q4,
        ple_gguf,
        model_json,
        native_experts_txt,
        labels_bin,
        scales_f32,
        tokenizer_files,
    };
    let receipt = slice_remote_strata_pack_from_sources(&remote_sources, target_dir, opts)?;
    Ok(Some(receipt))
}

/// Intercepts `flm pull <STRATA_DIR_OR_HTTP_URL> --layers <START..END> --shard-role <ROLE>` and
/// materializes a self-contained layer-sliced `StrataPack` shard directory.
///
/// Returns `Ok(None)` when `args.source` is not a local or remote HTTP `StrataPack`, allowing the
/// caller to proceed with normal Hub / `SafeTensors` / GGUF downloading.
pub(super) async fn try_slice_strata_pack_async(
    args: &DownloadArgs<'_>,
    filter: ShardLayerFilter,
) -> Result<Option<PathBuf>> {
    let src_path = Path::new(args.source);
    let opts = build_slice_options(filter);

    if src_path.is_dir() && StrataEngine::is_strata_pack_dir(src_path) {
        let default_name = src_path
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_SHARD_FOLDER_NAME);
        let target_dir = resolve_target_dir(args.models_dir, args.folder, default_name)?;
        let src_owned = src_path.to_path_buf();
        if !args.json_output {
            crate::out_println!(
                "Slicing local StrataPack {} (layers {}..{}, role={}) into {}...",
                src_path.display(),
                filter.start,
                filter.end,
                filter.role,
                target_dir.display()
            );
        }
        let receipt = tokio::task::spawn_blocking(move || {
            slice_local_strata_pack(&src_owned, &target_dir, &opts)
        })
        .await
        .map_err(|err| Error::Compute(format!("local StrataPack slice task panicked: {err}")))??;
        emit_slice_receipt(&receipt, filter.role, args.json_output);
        return Ok(Some(receipt.output_dir));
    }

    if is_http_pack_url(src_path) && !is_direct_safetensors_http_url(args.source) {
        let trimmed = args.source.trim_end_matches('/');
        let default_name = trimmed
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_SHARD_FOLDER_NAME);
        let target_dir = resolve_target_dir(args.models_dir, args.folder, default_name)?;
        let url_owned = args.source.to_owned();
        let maybe_receipt = tokio::task::spawn_blocking(move || {
            slice_remote_http_strata_blocking(&url_owned, &target_dir, &opts)
        })
        .await
        .map_err(|err| Error::Compute(format!("remote StrataPack slice task panicked: {err}")))??;
        if let Some(receipt) = maybe_receipt {
            emit_slice_receipt(&receipt, filter.role, args.json_output);
            return Ok(Some(receipt.output_dir));
        }
    }

    Ok(None)
}
