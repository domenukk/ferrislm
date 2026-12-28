#![doc = include_str!("../README.md")]

pub mod alias;
pub mod bridge;
#[cfg(not(target_arch = "wasm32"))]
pub mod bundle_ingest;
pub mod cancel;
pub mod client;
pub mod companion_sidecars;
pub mod config;
pub mod constants;
pub(crate) mod enrich_cache;
pub mod error;
pub mod gguf_header;
pub mod http_date;
pub mod http_range_source;
pub mod hub;
mod hub_pull;
pub mod modality;
pub mod model_card;
pub mod model_meta;
pub mod ollama;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod ollama_pull_io;
pub mod progress_types;
pub mod ranking;
pub mod search;
pub mod search_catalog;
pub mod search_wire;
pub mod shard_filter;
mod sidecar;
pub mod sizing;
pub mod sparse;
pub mod strata_pack;
pub mod transport;
pub mod types;
pub mod uri;
pub mod verify;

pub use alias::{candidate_folder_names, resolve_dynamic_repo_id, resolve_short_alias};
pub use bridge::{
    BoxFuture, BrowserDownloadBridge, ChunkSink, HTTP_STATUS_OK, HTTP_STATUS_PARTIAL_CONTENT,
    HubTransport, ROLLING_SHA256_CHUNK_BYTES, RangeRequestHeaders, RangeResponseMeta, RangeStatus,
    ResponseMetaSink, RollingSha256Verifier, StorageBackend, StorageQuotaReport, part_file_path,
};
#[cfg(not(target_arch = "wasm32"))]
pub use bundle_ingest::{
    BundleIngestReceipt, DEFAULT_STRIP_WINDOW_BYTES, INITIAL_HEADER_PROBE_BYTES,
    REPACK_CURSOR_BYTES, REPACK_CURSOR_MAGIC, REPACK_CURSOR_SUFFIX, RepackCursor, RepackWalCursor,
    RepackWalCursorWire, StreamingBundleIngestor,
};
pub use cancel::{DownloadCancel, DownloadSignal};
#[cfg(not(target_arch = "wasm32"))]
pub use client::ReqwestHubTransport;
#[cfg(target_arch = "wasm32")]
pub use client::UnboundHubTransport;
pub use client::{HubClient, HubClientConfig, TransferTimer};
pub use companion_sidecars::*;
pub use config::{
    DEFAULT_CHUNK_IDLE_TIMEOUT_MS, DEFAULT_LOW_SPEED_LIMIT_BYTES_PER_SEC,
    DEFAULT_LOW_SPEED_TIME_MS, DEFAULT_MAX_RETRY_DURATION_MS, StreamTransposePolicy,
    validate_endpoint_url,
};
pub use constants::{
    DEFAULT_PART_HARD_RETRY_BUDGET, LFS_DEDUP_MANIFEST_TRUST_MIN_BYTES, LFS_SHA256_HEX_LEN,
    MAX_MULTIPART_PARTS, MAX_PARALLEL_FILE_DOWNLOADS, MAX_PART_STALL_RECONNECTS,
    MAX_SAFETENSORS_HEADER_BYTES, MIN_MULTIPART_PART_BYTES, MULTIPART_THRESHOLD_BYTES,
    STRATA_AUTO_LOW_RAM_THRESHOLD_BYTES,
};
pub use error::{
    CorruptShardError, DigestMismatchError, GetError, HubError, NetworkUnreachableError,
    OfflineError, Result, format_human_bytes, format_insufficient_storage_message,
};
pub use flm_common::hf_manifest::is_required_model_file;
pub use flm_safetensors::{Header as SafetensorsHeader, Header};
pub use http_date::{compute_retry_after_delay_ms, parse_rfc9110_http_date_epoch_ms};
pub use hub::{
    CANONICAL_QUANT_TAGS, SelectedGguf, extract_quant_tag, extract_shard_index,
    is_auxiliary_gguf_sidecar, is_gguf_file, is_mmproj_file, resolve_hf_quant,
    resolve_model_source_uri, select_gguf_candidates, strip_shard_suffix,
};
pub use modality::{
    DeviceFitSummary, HardwareFitProfile, HubModalityFilter, ModelModalityCapabilities,
    STRATA_PACK_RESIDENT_MB, is_strata_pack_metadata,
};
pub use model_card::{
    MODEL_CARD_FILE, MODEL_CARD_SUMMARY_MAX_CHARS, decode_html_entities, extract_model_card_summary,
};
pub use model_meta::{
    TAG_PREFIX_BASE_MODEL, TAG_PREFIX_CARD_SUMMARY, TAG_PREFIX_CONTEXT_LEN, TAG_PREFIX_LANGUAGES,
    TAG_PREFIX_SHARD_COUNT, format_context_length, format_disk_bytes, parse_custom_size_range,
};
pub use ollama::{
    OllamaDownloadedLayer, OllamaLayerDescriptor, OllamaLayerKind, OllamaManifest, OllamaModelRef,
    OllamaPullOptions, PulledOllamaModel, fetch_ollama_manifest, is_valid_sha256_hex,
    parse_ollama_params, pull_ollama_model, pull_ollama_model_with_options,
    resolve_ollama_model_source,
};
pub use ranking::{
    COMPAT_MULTIPLIER_INSPECT_REQUIRED, COMPAT_MULTIPLIER_SUPPORTED, COMPAT_MULTIPLIER_UNSUPPORTED,
    DEFAULT_CLUSTER_NODE_COUNT, EFFICIENCY_QUANT_SHARE, FIT_OPTIMAL_UTIL_MAX, FIT_OPTIMAL_UTIL_MIN,
    FRESHNESS_HALF_LIFE_DAYS, OptimalRankBreakdown, OptimalRankContext, SCORE_SCALE_MAX,
    SCORE_SCALE_MIN, SORT_KEY_OPTIMAL, SORT_LABEL_OPTIMAL, STRATA_PACK_RESIDENT_BYTES,
    WEIGHT_COMMUNITY, WEIGHT_EFFICIENCY, WEIGHT_FIT, WEIGHT_FRESHNESS, WEIGHT_TRENDING,
    attach_optimal_rank_scores, current_unix_epoch_secs, estimated_model_ram_bytes,
    format_compact_fit_label, format_compact_fit_label_for_context, format_short_age_from_epoch,
    is_sparse_moe_summary, is_strata_pack_summary, parse_iso8601_epoch_secs,
    parse_ram_budget_bytes, rank_hub_models_optimal, score_model_optimal,
};
pub use search::{
    BUCKET_1B_TO_3B_MAX_PARAMS, BUCKET_3B_TO_5B_MAX_PARAMS, BUCKET_7B_TO_10B_MAX_PARAMS,
    BUCKET_7B_TO_10B_MIN_PARAMS, BUCKET_10B_TO_20B_MAX_PARAMS, BUCKET_SUB1B_MAX_PARAMS,
    DEFAULT_HUB_SEARCH_LIMIT, FlmCompatibilityVerdict, HubGatedAccess, HubModelSummary,
    HubRepoAccessMetadata, HubRepoFilePresence, HubSearchQuery, HubSortOrder, ModelSizeBucket,
    ModelSizeBucketDescriptor, PinnedModelCatalog, build_hub_search_url, compute_breakout_velocity,
    format_parameter_count, merge_and_dedup_multimodal_summaries,
    merge_and_dedup_multimodal_summaries_with_rank_context, normalize_short_model_key,
    parse_hub_model_single_json, parse_hub_models_search_json,
    parse_hub_models_search_json_with_rank_context, sort_summaries_with_rank_context,
    suggested_size_tag_from_weight_bytes,
};
pub use search_wire::{
    DeclaredArchNames, declared_arch_names, enrich_summary_from_config_json, normalize_arch_token,
    parse_param_token_from_text,
};
pub use shard_filter::{
    INITIAL_GGUF_HEADER_PROBE_BYTES, MAX_GGUF_HEADER_PROBE_BYTES, ShardLayerFilter, ShardRole,
    filter_repo_entries_for_shard, filter_repo_files_for_shard, is_split_gguf_entry_set,
    select_split_gguf_shards,
};
pub use strata_pack::{
    CheckpointPackKind, GGML_MXFP4_BLOCK_BYTES, GGML_MXFP4_BLOCK_ELEMS, GGML_TYPE_MXFP4,
    GgufHeaderSummary, STRATA_DIR_MTP_PREFIX, STRATA_DIR_SCALES_PREFIX,
    STRATA_DIR_TOKENIZER_PREFIX, STRATA_FILE_DENSE_BIN, STRATA_FILE_EXPERTS_BIN,
    STRATA_FILE_INDEX_TXT, STRATA_FILE_LABELS_BIN, STRATA_FILE_LATENT_DENSE_Q4,
    STRATA_FILE_LATENT_DENSE_Q8, STRATA_FILE_MODEL_JSON, STRATA_FILE_NATIVE_EXPERTS_TXT,
    STRATA_FILE_PLE_FP8_GGUF, STRATA_FILE_PROFILE_BIN, STRATA_FILE_SKELETON_GGUF,
    StrataDownloadProfile, StrataPackExpertBuild, StrataPackFileRole, StrataPackManifestSummary,
    classify_local_checkpoint_kind, classify_repo_checkpoint_kind, classify_strata_pack_file,
    filter_strata_repo_files, filter_strata_repo_files_for_ram, ggml_mxfp4_byte_len,
    ggml_quant_code_label, infer_strata_expert_build, inspect_gguf_header_summary,
    inspect_local_strata_pack, is_strata_pack_dir, is_strata_repo_tree,
};
#[cfg(not(target_arch = "wasm32"))]
pub use transport::SlidingStallWatchdog;
pub use transport::{get_default_transport, set_default_transport};
pub use types::{
    ArtefactDigest, HubDownloadProgress, HubProvider, HubSource, HubToken, LfsPointer, PullOptions,
    RepoId, RepoTreeEntry, Revision, RevisionApiResponse, TreeEntryType, VerifiedFileRecord,
    VerifiedManifest, parse_repo_tree_or_revision_json, validate_relative_path,
};
pub use uri::ModelSourceUri;
pub use verify::{
    GitBlobSha1Hasher, MultipartPartMeta, MultipartTransferMeta, PartTransferMeta, ResumableSha256,
    StreamDigestVerifier, compute_git_blob_sha1_hex, compute_sha256_hex, plan_multipart_ranges,
};
#[cfg(not(target_arch = "wasm32"))]
pub use verify::{
    part_meta_sidecar_path, read_multipart_meta_sidecar, read_part_meta_sidecar,
    remove_part_meta_sidecar, write_multipart_meta_sidecar, write_part_meta_sidecar,
};
