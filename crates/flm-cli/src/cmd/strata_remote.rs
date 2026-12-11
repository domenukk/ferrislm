//! Zero-disk remote HTTP `Range` (`206 Partial Content`) Strata pack loader (`flm run/bench/serve http://...`).

use std::{collections::BTreeMap, path::Path, sync::Arc};

use flm_common::{Error, Result, memory_budget::StrataResidencyMode};
use flm_engine::strata_exec::{
    StrataByteSources, StrataEngine, StrataLatentDenseFormat, StrataLoadOptions,
};
use flm_get::http_range_source::{
    DEFAULT_HTTP_RANGE_CACHE_BYTES, HttpRangeByteSource, RemoteHttpPackClient,
};
use flm_safetensors::ByteSource;
use flm_serve::StrataBackend;

const HTTP_PREFIX: &str = "http://";
const HTTPS_PREFIX: &str = "https://";
const BYTES_PER_MIB: u64 = 1_024 * 1_024;
const BYTES_PER_MIB_USIZE: usize = 1_024 * 1_024;
const HTTP_BLOB_CACHE_MEM_NUM_HEAD: u64 = 65;
const HTTP_BLOB_CACHE_MEM_NUM_WORKER: u64 = 45;
const HTTP_BLOB_CACHE_MEM_DEN: u64 = 100;
const HTTP_BLOB_CACHE_MAX_MIB_HEAD: u64 = 6_000;
const HTTP_BLOB_CACHE_MAX_MIB_WORKER: u64 = 4_000;
const HTTP_BLOB_CACHE_MIN_FREE_MIB: u64 = 1_536;
const HTTP_BLOB_SHARE_SKELETON_PCT_HEAD: u64 = 50;
const HTTP_BLOB_SHARE_LATENT_PCT_HEAD: u64 = 12;
const HTTP_BLOB_SHARE_SKELETON_PCT_WORKER: u64 = 35;
const HTTP_BLOB_SHARE_LATENT_PCT_WORKER: u64 = 15;
const HTTP_BLOB_SHARE_DEN: u64 = 100;

/// Optional environment variable overriding total in-RAM HTTP `206` Range shard blob cache
/// budget (in MiB) across `model-skeleton.gguf`, `latent_dense`, and `experts.bin` (`0` disables).
pub const STRATA_HTTP_CACHE_MIB_ENV: &str = "FLM_STRATA_HTTP_CACHE_MIB";

/// Pipeline role governing automatic HTTP `206` Range blob LRU cache sizing and file shares
/// (`Track L199.D`).
///
/// Pipeline heads and single-node runners hold `output.weight` (~1.43 GiB on `120B` Strata packs)
/// in addition to stage-0 layers inside `model-skeleton.gguf`, so [`Self::HeadOrSingle`] allocates
/// a larger memory fraction (`65%`, capped at `6,000 MiB`) and biases `50%` toward the skeleton.
/// [`Self::Worker`] omits `output.weight`, using `45%` (capped at `4,000 MiB`) with `50%` dedicated
/// to hot `experts.bin` slices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrataHttpCacheRole {
    /// Pipeline head or standalone single-node runner (includes `output.weight` LM head).
    HeadOrSingle,
    /// Disjoint remote layer-range worker (no `output.weight` LM head).
    Worker,
}

impl StrataHttpCacheRole {
    /// Stable log label for this cache role.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HeadOrSingle => "head_or_single",
            Self::Worker => "worker",
        }
    }
}

/// Per-file in-RAM large-range blob LRU cache budgets for remote HTTP `206` Range Strata packs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StrataHttpCacheBudgets {
    /// Budget in bytes for `model-skeleton.gguf` trunk layer blobs.
    pub skeleton_bytes: usize,
    /// Budget in bytes for `latent_dense_q{4,8}.bin` blobs.
    pub latent_dense_bytes: usize,
    /// Budget in bytes for `experts.bin` hot expert slices.
    pub experts_bytes: usize,
}

/// Splits `total_bytes` across `skeleton`, `latent_dense`, and `experts` according to `role`.
#[must_use]
pub fn split_strata_http_blob_cache_bytes_for_role(
    total_bytes: u64,
    role: StrataHttpCacheRole,
) -> StrataHttpCacheBudgets {
    if total_bytes == 0 {
        return StrataHttpCacheBudgets {
            skeleton_bytes: 0,
            latent_dense_bytes: 0,
            experts_bytes: 0,
        };
    }
    let (skel_pct, latent_pct) = match role {
        StrataHttpCacheRole::HeadOrSingle => (
            HTTP_BLOB_SHARE_SKELETON_PCT_HEAD,
            HTTP_BLOB_SHARE_LATENT_PCT_HEAD,
        ),
        StrataHttpCacheRole::Worker => (
            HTTP_BLOB_SHARE_SKELETON_PCT_WORKER,
            HTTP_BLOB_SHARE_LATENT_PCT_WORKER,
        ),
    };
    let skel = total_bytes
        .saturating_mul(skel_pct)
        .div_euclid(HTTP_BLOB_SHARE_DEN);
    let latent = total_bytes
        .saturating_mul(latent_pct)
        .div_euclid(HTTP_BLOB_SHARE_DEN);
    let experts = total_bytes.saturating_sub(skel.saturating_add(latent));
    let to_usize = |v: u64| match usize::try_from(v) {
        Ok(n) => n,
        Err(err) => {
            tracing::debug!(error = %err, bytes = v, "HTTP blob cache budget clamped to usize::MAX");
            usize::MAX
        }
    };
    StrataHttpCacheBudgets {
        skeleton_bytes: to_usize(skel),
        latent_dense_bytes: to_usize(latent),
        experts_bytes: to_usize(experts),
    }
}

/// Computes the automatic total HTTP `206` Range blob cache budget from live `available_bytes`
/// and `role` when [`STRATA_HTTP_CACHE_MIB_ENV`] is unset.
#[must_use]
pub const fn auto_strata_http_blob_cache_total_bytes(
    available_bytes: u64,
    role: StrataHttpCacheRole,
) -> u64 {
    if available_bytes < HTTP_BLOB_CACHE_MIN_FREE_MIB.saturating_mul(BYTES_PER_MIB) {
        return 0;
    }
    let (mem_num, max_mib) = match role {
        StrataHttpCacheRole::HeadOrSingle => {
            (HTTP_BLOB_CACHE_MEM_NUM_HEAD, HTTP_BLOB_CACHE_MAX_MIB_HEAD)
        }
        StrataHttpCacheRole::Worker => (
            HTTP_BLOB_CACHE_MEM_NUM_WORKER,
            HTTP_BLOB_CACHE_MAX_MIB_WORKER,
        ),
    };
    let scaled = available_bytes
        .saturating_mul(mem_num)
        .div_euclid(HTTP_BLOB_CACHE_MEM_DEN);
    let cap = max_mib.saturating_mul(BYTES_PER_MIB);
    if scaled < cap { scaled } else { cap }
}

/// Splits `total_bytes` across `skeleton`, `latent_dense`, and `experts` using the
/// [`StrataHttpCacheRole::HeadOrSingle`] (`50%` / `12%` / `38%`) profile.
#[must_use]
pub fn split_strata_http_blob_cache_bytes(total_bytes: u64) -> StrataHttpCacheBudgets {
    split_strata_http_blob_cache_bytes_for_role(total_bytes, StrataHttpCacheRole::HeadOrSingle)
}

/// Resolves per-file HTTP `206` Range blob LRU cache budgets for `role`.
///
/// Honors [`STRATA_HTTP_CACHE_MIB_ENV`] when set (failing loudly on invalid values), or sizes from
/// live available RAM (`65%` capped at `6,000 MiB` for [`StrataHttpCacheRole::HeadOrSingle`],
/// `45%` capped at `4,000 MiB` for [`StrataHttpCacheRole::Worker`]).
///
/// # Errors
/// Returns [`Error::Config`] if [`STRATA_HTTP_CACHE_MIB_ENV`] is set to a non-UTF-8 or non-integer value.
pub fn resolve_strata_http_blob_cache_budgets_for_role(
    role: StrataHttpCacheRole,
) -> Result<StrataHttpCacheBudgets> {
    let total_bytes = match std::env::var(STRATA_HTTP_CACHE_MIB_ENV) {
        Ok(raw) => {
            let trimmed = raw.trim();
            let mib = trimmed.parse::<u64>().map_err(|err| {
                Error::Config(format!(
                    "Invalid {STRATA_HTTP_CACHE_MIB_ENV}='{raw}': expected integer MiB >= 0 ({err})"
                ))
            })?;
            mib.saturating_mul(BYTES_PER_MIB)
        }
        Err(std::env::VarError::NotPresent) => {
            let avail =
                flm_common::sys_mem::probe_host_memory().map_or(0, |mem| mem.available_bytes);
            auto_strata_http_blob_cache_total_bytes(avail, role)
        }
        Err(std::env::VarError::NotUnicode(raw)) => {
            return Err(Error::Config(format!(
                "Invalid non-UTF-8 {STRATA_HTTP_CACHE_MIB_ENV}: {}",
                raw.display()
            )));
        }
    };
    Ok(split_strata_http_blob_cache_bytes_for_role(
        total_bytes,
        role,
    ))
}

/// Resolves per-file HTTP `206` Range blob LRU cache budgets using
/// [`StrataHttpCacheRole::HeadOrSingle`].
///
/// # Errors
/// Returns [`Error::Config`] if [`STRATA_HTTP_CACHE_MIB_ENV`] is invalid.
pub fn resolve_strata_http_blob_cache_budgets() -> Result<StrataHttpCacheBudgets> {
    resolve_strata_http_blob_cache_budgets_for_role(StrataHttpCacheRole::HeadOrSingle)
}

const REL_MODEL_JSON: &str = "model.json";
const REL_INDEX_TXT: &str = "index.txt";
const REL_NATIVE_EXPERTS: &str = "native_experts.txt";
const REL_LABELS_BIN: &str = "labels.bin";
const REL_SKELETON_GGUF: &str = "model-skeleton.gguf";
const REL_EXPERTS_BIN: &str = "experts.bin";
const REL_DU_Q4: &str = "latent_dense_q4.bin";
const REL_DU_Q8: &str = "latent_dense_q8.bin";
const REL_PLE_GGUF: &str = "ple-fp8.gguf";

const TOKENIZER_CANDIDATES: &[&str] = &[
    "tokenizer/tokenizer.json",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/token_type.json",
    "tokenizer/chat_template.jinja",
    "tokenizer/tokenizer_config.json",
    "tokenizer.json",
];

/// Returns `true` when `path` is an `http://` or `https://` URL string.
#[must_use]
pub fn is_http_pack_url(path: &Path) -> bool {
    let raw = path.to_string_lossy();
    raw.starts_with(HTTP_PREFIX) || raw.starts_with(HTTPS_PREFIX)
}

fn join_url(base: &str, rel: &str) -> String {
    format!("{}/{rel}", base.trim_end_matches('/'))
}

fn count_expert_layers(native_experts_bytes: &[u8]) -> usize {
    let Ok(text) = std::str::from_utf8(native_experts_bytes) else {
        return 0;
    };
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .count()
}

/// Telemetry handle tracking all remote HTTP `Range` sources attached to a streamed Strata pack.
#[derive(Debug, Clone)]
pub struct RemoteStrataRangeHandles {
    /// Remote `model-skeleton.gguf` source.
    pub skeleton: Arc<HttpRangeByteSource>,
    /// Remote `experts.bin` source.
    pub experts: Arc<HttpRangeByteSource>,
    /// Remote `latent_dense_q{4,8}.bin` source.
    pub latent_dense: Arc<HttpRangeByteSource>,
    /// Optional remote `ple-fp8.gguf` source.
    pub ple: Option<Arc<HttpRangeByteSource>>,
}

impl RemoteStrataRangeHandles {
    /// Total `(range_requests, bytes_fetched, page_cache_hits)` summed across all remote files.
    #[must_use]
    pub fn aggregate_stats(&self) -> (u64, u64, u64) {
        let mut reqs = 0u64;
        let mut bytes = 0u64;
        let mut hits = 0u64;
        for src in [
            Some(&self.skeleton),
            Some(&self.experts),
            Some(&self.latent_dense),
            self.ple.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            let st = src.stats();
            reqs = reqs.saturating_add(st.range_requests);
            bytes = bytes.saturating_add(st.bytes_fetched);
            hits = hits.saturating_add(st.page_cache_hits);
        }
        (reqs, bytes, hits)
    }
}

/// Mount a remote HTTP/HTTPS Strata pack into [`StrataByteSources`] with zero local disk writes,
/// sizing in-RAM `BlobLruCache` budgets using [`StrataHttpCacheRole::HeadOrSingle`].
///
/// # Errors
/// Returns an error if required pack metadata or HTTP `Range` endpoints are missing or unreachable.
pub fn open_remote_http_strata_sources(
    base_url: &str,
) -> Result<(StrataByteSources, RemoteStrataRangeHandles)> {
    open_remote_http_strata_sources_for_role(base_url, StrataHttpCacheRole::HeadOrSingle)
}

/// Mount a remote HTTP/HTTPS Strata pack into [`StrataByteSources`] with role-aware
/// [`StrataHttpCacheRole`] `BlobLruCache` sizing (`Track L199.D`).
///
/// # Errors
/// Returns an error if required pack metadata or HTTP `Range` endpoints are missing or unreachable.
pub fn open_remote_http_strata_sources_for_role(
    base_url: &str,
    role: StrataHttpCacheRole,
) -> Result<(StrataByteSources, RemoteStrataRangeHandles)> {
    let client = RemoteHttpPackClient::new()?;
    let trimmed = base_url.trim_end_matches('/');
    let pack_name = trimmed
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("remote-strata-pack")
        .to_owned();

    let native_experts_txt = client
        .fetch_optional_bytes(&join_url(trimmed, REL_NATIVE_EXPERTS))?
        .ok_or_else(|| {
            Error::Config(format!(
                "Remote StrataPack '{trimmed}' missing required {REL_NATIVE_EXPERTS}"
            ))
        })?;
    let labels_bin = client
        .fetch_optional_bytes(&join_url(trimmed, REL_LABELS_BIN))?
        .ok_or_else(|| {
            Error::Config(format!(
                "Remote StrataPack '{trimmed}' missing required {REL_LABELS_BIN}"
            ))
        })?;
    let model_json = client.fetch_optional_bytes(&join_url(trimmed, REL_MODEL_JSON))?;
    let index_txt = client.fetch_optional_bytes(&join_url(trimmed, REL_INDEX_TXT))?;

    let n_layers = count_expert_layers(&native_experts_txt);
    let mut scales_f32 = BTreeMap::new();
    if n_layers > 0
        && let Some(first_scale) =
            client.fetch_optional_bytes(&join_url(trimmed, "scales/l0.f32"))?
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

    let cache_budgets = resolve_strata_http_blob_cache_budgets_for_role(role)?;
    tracing::info!(
        cache_role = role.as_str(),
        skeleton_cache_mib = cache_budgets.skeleton_bytes.div_euclid(BYTES_PER_MIB_USIZE),
        latent_dense_cache_mib = cache_budgets
            .latent_dense_bytes
            .div_euclid(BYTES_PER_MIB_USIZE),
        experts_cache_mib = cache_budgets.experts_bytes.div_euclid(BYTES_PER_MIB_USIZE),
        "Configured in-RAM HTTP Range shard blob LRU cache budgets"
    );

    let skeleton = client
        .open_range_source_with_cache(
            &join_url(trimmed, REL_SKELETON_GGUF),
            DEFAULT_HTTP_RANGE_CACHE_BYTES,
            cache_budgets.skeleton_bytes,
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
            cache_budgets.experts_bytes,
        )?
        .ok_or_else(|| {
            Error::Config(format!(
                "Remote StrataPack '{trimmed}' missing {REL_EXPERTS_BIN}"
            ))
        })?;

    let (latent_dense, latent_dense_format) = if let Some(q4) = client
        .open_range_source_with_cache(
            &join_url(trimmed, REL_DU_Q4),
            DEFAULT_HTTP_RANGE_CACHE_BYTES,
            cache_budgets.latent_dense_bytes,
        )? {
        (q4, StrataLatentDenseFormat::Q4_0)
    } else if let Some(q8) = client.open_range_source_with_cache(
        &join_url(trimmed, REL_DU_Q8),
        DEFAULT_HTTP_RANGE_CACHE_BYTES,
        cache_budgets.latent_dense_bytes,
    )? {
        (q8, StrataLatentDenseFormat::Q8_0)
    } else {
        return Err(Error::Config(format!(
            "Remote StrataPack '{trimmed}' missing {REL_DU_Q4} and {REL_DU_Q8}"
        )));
    };

    let ple = client.open_range_source(&join_url(trimmed, REL_PLE_GGUF))?;
    let handles = RemoteStrataRangeHandles {
        skeleton: Arc::clone(&skeleton),
        experts: Arc::clone(&experts),
        latent_dense: Arc::clone(&latent_dense),
        ple: ple.clone(),
    };

    let skeleton_dyn: Arc<dyn ByteSource> = skeleton;
    let experts_dyn: Arc<dyn ByteSource> = experts;
    let latent_dyn: Arc<dyn ByteSource> = latent_dense;
    let ple_dyn: Option<Arc<dyn ByteSource>> = match ple {
        Some(p) => {
            let d: Arc<dyn ByteSource> = p;
            Some(d)
        }
        None => None,
    };

    let sources = StrataByteSources {
        pack_name,
        skeleton_gguf: skeleton_dyn,
        experts_bin: experts_dyn,
        latent_dense: latent_dyn,
        latent_dense_format,
        alt_latent_dense: None,
        ple_gguf: ple_dyn,
        model_json,
        index_txt,
        native_experts_txt,
        labels_bin,
        scales_f32,
        tokenizer_files,
    };
    Ok((sources, handles))
}

/// Load a [`StrataEngine`] directly over HTTP `Range` without writing to local storage.
///
/// # Errors
/// Propagates HTTP `Range` or model validation errors.
pub fn load_remote_strata_engine(
    base_url: &str,
    opts: StrataLoadOptions,
) -> Result<(StrataEngine, RemoteStrataRangeHandles)> {
    load_remote_strata_engine_for_role(base_url, opts, StrataHttpCacheRole::HeadOrSingle)
}

/// Load a [`StrataEngine`] directly over HTTP `Range` with role-aware `BlobLruCache` sizing
/// (`Track L199.D`).
///
/// # Errors
/// Propagates HTTP `Range` or model validation errors.
pub fn load_remote_strata_engine_for_role(
    base_url: &str,
    mut opts: StrataLoadOptions,
    role: StrataHttpCacheRole,
) -> Result<(StrataEngine, RemoteStrataRangeHandles)> {
    opts.residency_mode = StrataResidencyMode::LowRamStream;
    let (sources, handles) = open_remote_http_strata_sources_for_role(base_url, role)?;
    let engine = StrataEngine::from_byte_sources(sources, opts)?;
    Ok((engine, handles))
}

/// Load a [`StrataBackend`] directly over HTTP `Range` for `flm serve`, `flm chat`, or `flm agent`.
///
/// # Errors
/// Propagates HTTP `Range` or model validation errors.
pub fn load_remote_strata_backend(
    base_url: &str,
    mut opts: StrataLoadOptions,
) -> Result<Arc<StrataBackend>> {
    opts.residency_mode = StrataResidencyMode::LowRamStream;
    let (sources, _handles) = open_remote_http_strata_sources(base_url)?;
    let strata = StrataBackend::from_byte_sources(sources, opts)?;
    Ok(Arc::new(strata))
}

#[cfg(test)]
mod tests {
    use super::{
        BYTES_PER_MIB, BYTES_PER_MIB_USIZE, StrataHttpCacheBudgets, StrataHttpCacheRole,
        auto_strata_http_blob_cache_total_bytes, split_strata_http_blob_cache_bytes,
        split_strata_http_blob_cache_bytes_for_role,
    };

    #[test]
    fn test_split_strata_http_blob_cache_bytes_preserves_total_and_zero() {
        assert_eq!(
            split_strata_http_blob_cache_bytes(0),
            StrataHttpCacheBudgets {
                skeleton_bytes: 0,
                latent_dense_bytes: 0,
                experts_bytes: 0,
            }
        );
        let total = 2_000 * BYTES_PER_MIB;
        let head = split_strata_http_blob_cache_bytes(total);
        assert_eq!(head.skeleton_bytes as u64, 1_000 * BYTES_PER_MIB);
        assert_eq!(head.latent_dense_bytes as u64, 240 * BYTES_PER_MIB);
        assert_eq!(head.experts_bytes as u64, 760 * BYTES_PER_MIB);
        assert_eq!(
            (head.skeleton_bytes + head.latent_dense_bytes + head.experts_bytes) as u64,
            total
        );

        let worker =
            split_strata_http_blob_cache_bytes_for_role(total, StrataHttpCacheRole::Worker);
        assert_eq!(worker.skeleton_bytes as u64, 700 * BYTES_PER_MIB);
        assert_eq!(worker.latent_dense_bytes as u64, 300 * BYTES_PER_MIB);
        assert_eq!(worker.experts_bytes as u64, 1_000 * BYTES_PER_MIB);
        assert_eq!(
            (worker.skeleton_bytes + worker.latent_dense_bytes + worker.experts_bytes) as u64,
            total
        );
    }

    #[test]
    fn test_auto_head_budget_covers_lm_head_and_stage0_on_12gb_phone() {
        let avail_phone = 6_960 * BYTES_PER_MIB;
        let head_total =
            auto_strata_http_blob_cache_total_bytes(avail_phone, StrataHttpCacheRole::HeadOrSingle);
        let head_split = split_strata_http_blob_cache_bytes_for_role(
            head_total,
            StrataHttpCacheRole::HeadOrSingle,
        );
        // Must hold ~786 MiB stage-0 layers + ~1,430 MiB output.weight LM head (>= 2,216 MiB).
        assert!(
            head_split.skeleton_bytes as u64 >= 2_216 * BYTES_PER_MIB,
            "head auto skeleton cache too small: {} MiB",
            head_split.skeleton_bytes.div_euclid(BYTES_PER_MIB_USIZE)
        );
        let worker_total =
            auto_strata_http_blob_cache_total_bytes(avail_phone, StrataHttpCacheRole::Worker);
        assert!(worker_total < head_total);
        assert_eq!(
            auto_strata_http_blob_cache_total_bytes(
                1_024 * BYTES_PER_MIB,
                StrataHttpCacheRole::HeadOrSingle
            ),
            0
        );
        // Caps hold on large workstation hosts (128 GiB free).
        let huge = 128 * 1_024 * BYTES_PER_MIB;
        assert_eq!(
            auto_strata_http_blob_cache_total_bytes(huge, StrataHttpCacheRole::HeadOrSingle),
            6_000 * BYTES_PER_MIB
        );
        assert_eq!(
            auto_strata_http_blob_cache_total_bytes(huge, StrataHttpCacheRole::Worker),
            4_000 * BYTES_PER_MIB
        );
    }

    #[test]
    fn test_resolve_auto_uses_os_probe_when_env_unset_and_no_host_override() {
        if std::env::var_os(super::STRATA_HTTP_CACHE_MIB_ENV).is_some() {
            return;
        }
        flm_common::sys_mem::set_host_reported_memory(0, 0);
        let Some(probed) = flm_common::sys_mem::probe_host_memory() else {
            return;
        };
        if probed.available_bytes < super::HTTP_BLOB_CACHE_MIN_FREE_MIB * BYTES_PER_MIB {
            return;
        }
        let budgets =
            super::resolve_strata_http_blob_cache_budgets_for_role(StrataHttpCacheRole::Worker)
                .expect("auto cache budget should resolve from OS memory probe");
        assert!(
            budgets.skeleton_bytes > 0 && budgets.experts_bytes > 0,
            "expected non-zero auto HTTP Range blob cache when OS reports {} MiB available, got {budgets:?}",
            probed.available_bytes.div_euclid(BYTES_PER_MIB)
        );
    }
}
