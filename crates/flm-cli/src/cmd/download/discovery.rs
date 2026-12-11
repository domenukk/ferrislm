//! Hugging Face Hub discovery and formatted CLI search tables for `flm download` / `flm pull`.

use std::path::PathBuf;

use flm_common::Result;
use flm_get::{HubModelSummary, HubSearchQuery, HubSortOrder, ModelSizeBucket};

use super::{
    DownloadArgs, DownloadCliArgs, build_hub_client, execute_download_async,
    execute_stream_transpose_download_async, hub_error,
};

const HUB_TABLE_MIN_REPO_WIDTH: usize = 38;
const HUB_TABLE_MAX_REPO_WIDTH: usize = 60;
const HUB_TABLE_FIXED_COLS_WIDTH: usize = 141;
const EMPTY_CELL: &str = "-";
const COL_RANK: &str = "Rank";
const COL_SCORE: &str = "Score";
const COL_REPO_ID: &str = "Repo ID";
const COL_PARAMS: &str = "Params";
const COL_QUANT: &str = "Quant";
const COL_SIZE: &str = "Size";
const COL_FIT: &str = "Fit";
const COL_CONTEXT: &str = "Context";
const COL_ARCH: &str = "Arch";
const COL_MODALITY: &str = "Modality";
const COL_LICENSE: &str = "License";
const COL_AGE: &str = "Age";
const COL_DOWNLOADS: &str = "Downloads";
const COL_LIKES: &str = "Likes";

/// Runs a Hugging Face Hub model search (`flm models search` / `flm pull --search`).
///
/// # Errors
/// Returns [`flm_common::Error`] if query filters are invalid or Hub search fails.
pub fn run_search(
    query: Option<&str>,
    sort: &str,
    modality: &str,
    size: &str,
    limit: usize,
    json_output: bool,
) -> Result<()> {
    let cli_args = DownloadCliArgs {
        source: None,
        models_dir: PathBuf::from("./models"),
        folder: None,
        revision: None,
        token_env: None,
        token: None,
        mirror: None,
        stream_transpose: false,
        layers: None,
        shard_role: None,
        search: query.map(str::to_owned),
        size: Some(size.to_owned()),
        modality: Some(modality.to_owned()),
        sort: Some(sort.to_owned()),
        ram_budget: None,
        cluster_nodes: flm_get::DEFAULT_CLUSTER_NODE_COUNT,
        trending: sort.eq_ignore_ascii_case("trending"),
        latest: sort.eq_ignore_ascii_case("latest") || sort.eq_ignore_ascii_case("new"),
        limit: limit.max(1),
        install_first: false,
    };
    let downloaded_path = super::run_download_cli(&cli_args, json_output)?;
    tracing::trace!(path = ?downloaded_path, "completed model search/download");
    Ok(())
}

fn resolve_rank_context(cli_args: &DownloadCliArgs) -> Result<flm_get::OptimalRankContext> {
    if cli_args.cluster_nodes == 0 {
        return Err(flm_common::Error::Config(
            "--cluster-nodes must be >= 1".to_owned(),
        ));
    }
    if let Some(raw) = cli_args.ram_budget.as_deref() {
        let bytes = flm_get::parse_ram_budget_bytes(raw).map_err(|e| hub_error(&e))?;
        Ok(flm_get::OptimalRankContext::for_ram_budget(
            Some(bytes),
            cli_args.cluster_nodes,
        ))
    } else {
        let mut ctx = flm_get::OptimalRankContext::from_probed_device();
        ctx.cluster_node_count = cli_args.cluster_nodes;
        if cli_args.cluster_nodes > flm_get::DEFAULT_CLUSTER_NODE_COUNT
            && let Some(per_node) = ctx.target_ram_bytes
        {
            ctx.target_ram_bytes = Some(per_node.saturating_mul(u64::from(cli_args.cluster_nodes)));
        }
        Ok(ctx)
    }
}

fn build_discovery_search_query(cli_args: &DownloadCliArgs) -> Result<HubSearchQuery> {
    let size_bucket = match &cli_args.size {
        Some(raw_size) => ModelSizeBucket::from_cli_str(raw_size).map_err(|e| hub_error(&e))?,
        None => ModelSizeBucket::All,
    };
    let modality_filter = match &cli_args.modality {
        Some(raw_mod) => {
            flm_get::HubModalityFilter::from_cli_str(raw_mod).map_err(|e| hub_error(&e))?
        }
        None => flm_get::HubModalityFilter::All,
    };
    let sort = if cli_args.trending {
        HubSortOrder::Trending
    } else if cli_args.latest {
        HubSortOrder::CreatedAt
    } else if let Some(raw_sort) = &cli_args.sort {
        HubSortOrder::from_cli_str(raw_sort).map_err(|e| hub_error(&e))?
    } else {
        HubSortOrder::Trending
    };
    let search_term = cli_args
        .search
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            cli_args
                .source
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        });

    Ok(HubSearchQuery {
        search: search_term,
        author: None,
        size_bucket,
        modality_filter,
        sort,
        limit: cli_args.limit.max(1),
        pipeline_tag: None,
        filter_tags: Vec::new(),
        compatible_only: true,
        include_pinned: true,
    })
}

pub(super) async fn execute_discovery_async(
    cli_args: &DownloadCliArgs,
    json_output: bool,
) -> Result<Option<PathBuf>> {
    let query = build_discovery_search_query(cli_args)?;
    let rank_ctx = resolve_rank_context(cli_args)?;
    let client = build_hub_client(&DownloadArgs {
        source: "",
        models_dir: &cli_args.models_dir,
        folder: cli_args.folder.as_deref(),
        revision: cli_args.revision.as_deref(),
        json_output,
        token_env: cli_args.token_env.as_deref(),
        token: cli_args.token.as_deref(),
        mirror: cli_args.mirror.as_deref(),
        stream_transpose: cli_args.stream_transpose,
        layers: cli_args.layers.as_deref(),
        shard_role: cli_args.shard_role.as_deref(),
        ple_layers: None,
        peer_cache: None,
    })?;

    let mut models = client
        .search_models_with_rank_context(&query, &rank_ctx)
        .await
        .map_err(|e| hub_error(&e))?;
    if !models.is_empty() {
        client
            .enrich_summaries(
                &mut models,
                flm_get::model_card::DEFAULT_SUMMARY_ENRICH_LIMIT,
            )
            .await;
        if query.compatible_only {
            models.retain(|m| m.compatibility.is_compatible());
        }
        flm_get::sort_summaries_with_rank_context(&mut models, query.sort, &rank_ctx);
    }

    if !cli_args.install_first {
        if json_output {
            crate::out_json!(&models);
        } else {
            let table = format_hub_discovery_table_with_budget(
                &models,
                rank_ctx.target_ram_bytes,
                rank_ctx.now_epoch_secs,
            );
            crate::out_println!("{table}");
        }
        return Ok(None);
    }

    let first = models
        .iter()
        .find(|m| m.compatibility.is_compatible())
        .ok_or_else(|| {
            flm_common::Error::Config(
                "no compatible matching models found on Hugging Face Hub".to_owned(),
            )
        })?;

    if !json_output {
        let table = format_hub_discovery_table_with_budget(
            &models,
            rank_ctx.target_ram_bytes,
            rank_ctx.now_epoch_secs,
        );
        crate::out_println!("{table}");
        crate::out_println!(
            "Installing #1 matching model: {} ({})...",
            first.repo_id,
            first.formatted_params
        );
    }

    let dl_args = DownloadArgs {
        source: &first.repo_id,
        models_dir: &cli_args.models_dir,
        folder: cli_args.folder.as_deref(),
        revision: cli_args.revision.as_deref(),
        json_output,
        token_env: cli_args.token_env.as_deref(),
        token: cli_args.token.as_deref(),
        mirror: cli_args.mirror.as_deref(),
        stream_transpose: cli_args.stream_transpose,
        layers: cli_args.layers.as_deref(),
        shard_role: cli_args.shard_role.as_deref(),
        ple_layers: None,
        peer_cache: None,
    };
    let downloaded = if cli_args.stream_transpose {
        execute_stream_transpose_download_async(&dl_args).await?
    } else {
        execute_download_async(&dl_args).await?
    };
    Ok(Some(downloaded))
}

fn format_compact_count(count: u64) -> String {
    if count >= 1_000_000 {
        let tenths = count.saturating_add(50_000).div_euclid(100_000);
        format!("{}.{}M", tenths.div_euclid(10), tenths.rem_euclid(10))
    } else if count >= 1_000 {
        let tenths = count.saturating_add(50).div_euclid(100);
        format!("{}.{}K", tenths.div_euclid(10), tenths.rem_euclid(10))
    } else {
        count.to_string()
    }
}

pub(super) fn truncate_column(raw: &str, max_chars: usize) -> String {
    let char_count = raw.chars().count();
    if char_count <= max_chars || max_chars == 0 {
        return raw.to_owned();
    }
    let keep = max_chars.saturating_sub(1);
    let mut truncated: String = raw.chars().take(keep).collect();
    truncated.push('…');
    truncated
}

#[must_use]
/// Formats a slice of [`HubModelSummary`] items as an aligned CLI discovery table (`L98.B.1`, `L198.F`).
pub fn format_hub_discovery_table(models: &[HubModelSummary]) -> String {
    let ctx = flm_get::OptimalRankContext::from_probed_device();
    format_hub_discovery_table_with_budget(models, ctx.target_ram_bytes, ctx.now_epoch_secs)
}

#[must_use]
/// Formats a slice of [`HubModelSummary`] items with explicit RAM budget and reference epoch clock (`L198.F`).
pub fn format_hub_discovery_table_with_budget(
    models: &[HubModelSummary],
    target_ram_bytes: Option<u64>,
    now_epoch_secs: i64,
) -> String {
    let repo_width = models
        .iter()
        .map(|m| m.repo_id.chars().count())
        .max()
        .unwrap_or(HUB_TABLE_MIN_REPO_WIDTH)
        .clamp(HUB_TABLE_MIN_REPO_WIDTH, HUB_TABLE_MAX_REPO_WIDTH);
    let mut out = String::new();
    if let Err(err) = std::fmt::Write::write_fmt(
        &mut out,
        format_args!(
            "{COL_RANK:<4} {COL_SCORE:<6} {COL_REPO_ID:<repo_width$} {COL_PARAMS:<16} {COL_QUANT:<10} {COL_SIZE:<9} {COL_FIT:<11} {COL_CONTEXT:<9} {COL_ARCH:<14} {COL_MODALITY:<12} {COL_LICENSE:<12} {COL_AGE:<6} {COL_DOWNLOADS:<9} {COL_LIKES:<7}\n",
        ),
    ) {
        tracing::trace!(error = %err, "hub table header String fmt write");
    }
    out.push_str(&"-".repeat(repo_width.saturating_add(HUB_TABLE_FIXED_COLS_WIDTH)));
    out.push('\n');

    for (idx, m) in models.iter().enumerate() {
        let rank = format!("#{}", idx + 1);
        let score_str = m.optimal_rank.map_or_else(
            || EMPTY_CELL.to_owned(),
            |breakdown| format!("{:.1}", breakdown.total_score),
        );
        let repo_cell = truncate_column(&m.repo_id, repo_width);
        let params_str = m.formatted_params_with_active();
        let quant_str = m
            .formatted_quantization()
            .unwrap_or_else(|| EMPTY_CELL.to_owned());
        let size_str = m
            .formatted_disk_size()
            .unwrap_or_else(|| EMPTY_CELL.to_owned());
        let fit_str = flm_get::format_compact_fit_label(m, target_ram_bytes);
        let ctx_str = m
            .formatted_context_length()
            .unwrap_or_else(|| EMPTY_CELL.to_owned());
        let arch_str = m
            .architecture_label()
            .unwrap_or_else(|| EMPTY_CELL.to_owned());
        let modality_str = m.modality_label();
        let license_str = m.license().unwrap_or_else(|| EMPTY_CELL.to_owned());
        let age_str = m
            .short_age_label(now_epoch_secs)
            .unwrap_or_else(|| EMPTY_CELL.to_owned());
        let dl_str = format_compact_count(m.downloads);
        let likes_str = format_compact_count(m.likes);
        if let Err(err) = std::fmt::Write::write_fmt(
            &mut out,
            format_args!(
                "{rank:<4} {score_str:<6} {repo_cell:<repo_width$} {params_str:<16} {quant_str:<10} {size_str:<9} {fit_str:<11} {ctx_str:<9} {arch_str:<14} {modality_str:<12} {license_str:<12} {age_str:<6} {dl_str:<9} {likes_str:<7}\n",
            ),
        ) {
            tracing::trace!(error = %err, "hub table row String fmt write");
        }
        if let Some(desc) = m.card_summary()
            && let Err(err) = std::fmt::Write::write_fmt(&mut out, format_args!("     {desc}\n"))
        {
            tracing::trace!(error = %err, "hub table summary String fmt write");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_cli_args(sort: Option<&str>, ram_budget: Option<&str>) -> DownloadCliArgs {
        DownloadCliArgs {
            source: None,
            search: None,
            size: None,
            modality: None,
            sort: sort.map(str::to_owned),
            ram_budget: ram_budget.map(str::to_owned),
            cluster_nodes: flm_get::DEFAULT_CLUSTER_NODE_COUNT,
            trending: false,
            latest: false,
            limit: 10,
            install_first: false,
            stream_transpose: false,
            models_dir: PathBuf::from("models"),
            folder: None,
            revision: None,
            token_env: None,
            token: None,
            mirror: None,
            layers: None,
            shard_role: None,
        }
    }

    #[test]
    fn cli_optimal_sort_and_ram_budget_validation() -> Result<()> {
        let valid = sample_cli_args(Some(flm_get::SORT_KEY_OPTIMAL), Some("40.8G"));
        let query = build_discovery_search_query(&valid)?;
        assert_eq!(query.sort, HubSortOrder::Optimal);
        let ctx = resolve_rank_context(&valid)?;
        assert_eq!(ctx.target_ram_bytes, Some(43_808_666_419));

        for bad in ["", "0G", "-12G", "40.8X", "not-bytes"] {
            let invalid = sample_cli_args(Some(flm_get::SORT_KEY_OPTIMAL), Some(bad));
            assert!(
                resolve_rank_context(&invalid).is_err(),
                "malformed --ram-budget '{bad}' must fail loudly"
            );
        }
        Ok(())
    }

    #[test]
    fn discovery_table_includes_score_age_and_fit_and_json_has_optimal_rank() -> Result<()> {
        const NOW_EPOCH: i64 = 1_796_169_600;
        const BUDGET_71_4_GIB: u64 = 76_665_166_234;
        let payload = br#"[{
            "id": "org-a/cluster-128B-A12B-4bit",
            "author": "org-a",
            "downloads": 85000,
            "likes": 910,
            "trendingScore": 145.0,
            "createdAt": "2026-11-23T00:00:00Z",
            "lastModified": "2026-11-30T00:00:00Z",
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "4-bit", "moe"],
            "usedStorage": 64424509440,
            "config": {"model_type": "qwen3_moe", "max_position_embeddings": 131072},
            "siblings": [{"rfilename": "model.safetensors", "size": 64424509440}]
        }]"#;
        let query = HubSearchQuery {
            sort: HubSortOrder::Optimal,
            include_pinned: false,
            ..HubSearchQuery::default()
        };
        let ctx = flm_get::OptimalRankContext::new(Some(BUDGET_71_4_GIB), 6, NOW_EPOCH);
        let models = flm_get::parse_hub_models_search_json_with_rank_context(payload, &query, &ctx)
            .map_err(|e| hub_error(&e))?;
        let table =
            format_hub_discovery_table_with_budget(&models, Some(BUDGET_71_4_GIB), NOW_EPOCH);
        assert!(table.contains(COL_SCORE), "missing Score header: {table}");
        assert!(table.contains(COL_FIT), "missing Fit header: {table}");
        assert!(table.contains(COL_AGE), "missing Age header: {table}");
        assert!(
            table.contains("84% fit"),
            "missing compact Fit cell: {table}"
        );
        assert!(table.contains("9d"), "missing compact Age cell: {table}");
        let json = serde_json::to_string(&models)
            .map_err(|e| flm_common::Error::Config(format!("json encode failed: {e}")))?;
        assert!(
            json.contains("\"optimal_rank\""),
            "missing optimal_rank in JSON: {json}"
        );
        assert!(
            json.contains("\"total_score\""),
            "missing total_score in JSON: {json}"
        );
        Ok(())
    }
}
