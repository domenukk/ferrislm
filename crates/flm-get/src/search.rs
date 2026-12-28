//! Dynamic Hugging Face Hub `/api/models` discovery, `ModelSizeBucket` filtering,
//! `HubSortOrder` ranking (`trendingScore`, `downloads`, `likes`), and `PinnedModelCatalog` (`L98.A.1`).
#![forbid(unsafe_code)]

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::{
    error::{HubError, Result},
    types::HubProvider,
};

/// Default maximum number of models returned by [`HubSearchQuery`].
pub const DEFAULT_HUB_SEARCH_LIMIT: usize = 20;
/// Minimum fetch limit requested from `/api/models` when client-side size bucket filtering is active.
const MIN_FILTERED_API_FETCH_LIMIT: usize = 40;
/// Maximum fetch limit requested from `/api/models` in a single discovery query.
const MAX_API_FETCH_LIMIT: usize = 60;
/// Parameter count per billion (`1_000_000_000`).
pub(crate) const PARAMS_PER_BILLION: u64 = 1_000_000_000;
/// Parameter count per million (`1_000_000`).
pub(crate) const PARAMS_PER_MILLION: u64 = 1_000_000;
/// Upper bound for `<1B` bucket (`1.2B` parameters).
pub const BUCKET_SUB1B_MAX_PARAMS: u64 = 1_200_000_000;
/// Upper bound for `1B–3B` bucket (`3.2B` parameters).
pub const BUCKET_1B_TO_3B_MAX_PARAMS: u64 = 3_200_000_000;
/// Upper bound for `4B (3B–5B)` bucket (`6.0B` parameters).
pub const BUCKET_3B_TO_5B_MAX_PARAMS: u64 = 6_000_000_000;
/// Lower bound for `8B (7B–10B)` bucket (`6.0B + 1` parameters).
pub const BUCKET_7B_TO_10B_MIN_PARAMS: u64 = 6_000_000_001;
/// Upper bound for `8B (7B–10B)` bucket (`10.5B` parameters).
pub const BUCKET_7B_TO_10B_MAX_PARAMS: u64 = 10_500_000_000;
/// Upper bound for `10B–20B` bucket (`20.5B` parameters).
pub const BUCKET_10B_TO_20B_MAX_PARAMS: u64 = 20_500_000_000;
/// Numerator for 4-bit safetensors disk footprint estimation (`0.55` bytes per parameter).
pub(crate) const QUANT_4BIT_BYTES_NUM: u64 = 55;
/// Numerator for 8-bit safetensors disk footprint estimation (`1.05` bytes per parameter).
pub(crate) const QUANT_8BIT_BYTES_NUM: u64 = 105;
/// Denominator for quantized disk footprint estimation (`100`).
pub(crate) const QUANT_BYTES_DENOM: u64 = 100;
/// Bytes per parameter for FP16/BF16 unquantized checkpoints.
pub(crate) const FP16_BYTES_PER_PARAM: u64 = 2;

use crate::{
    modality::{DeviceFitSummary, HubModalityFilter, ModelModalityCapabilities},
    ranking::{OptimalRankBreakdown, SORT_KEY_OPTIMAL, SORT_LABEL_OPTIMAL},
};

/// Sort order for Hugging Face Hub `/api/models` discovery queries (`L98.A.1`, `L115.A.1`, `L198.F`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HubSortOrder {
    /// Composite pure-Rust ranking combining trending, freshness, community, efficiency, RAM fit, and compatibility (`L198.F`).
    Optimal,
    /// Sort by Hugging Face `trendingScore` descending.
    #[default]
    Trending,
    /// Sort by total download count (`downloads`) descending.
    Downloads,
    /// Sort by community likes / stars (`likes`) descending.
    Likes,
    /// Sort by most recent modification timestamp (`lastModified`) descending.
    LastModified,
    /// Sort by model creation / release date (`createdAt`) descending (`Novelty`).
    CreatedAt,
    /// Client-side breakout velocity (`likes / max(1.0, age_days)^0.8`) over recent/trending candidates (`L115.A.1`).
    BreakoutVelocity,
    /// Sort by estimated weight footprint / parameter count ascending (`Smallest`).
    SizeAsc,
    /// Sort by estimated weight footprint / parameter count descending (`Largest`).
    SizeDesc,
}

impl HubSortOrder {
    /// Returns the query parameter value expected by Hugging Face `/api/models?sort=...`.
    #[must_use]
    pub const fn as_api_param(&self) -> &'static str {
        match self {
            Self::Optimal | Self::Trending | Self::SizeAsc | Self::SizeDesc => "trendingScore",
            Self::Downloads => "downloads",
            Self::Likes => "likes",
            Self::LastModified => "lastModified",
            Self::CreatedAt | Self::BreakoutVelocity => "createdAt",
        }
    }

    /// Returns a concise human-readable label for CLI and UI sort controls.
    #[must_use]
    pub const fn display_label(&self) -> &'static str {
        match self {
            Self::Optimal => SORT_LABEL_OPTIMAL,
            Self::Trending => "Trending",
            Self::CreatedAt => "Latest",
            Self::LastModified => "Updated",
            Self::Downloads => "Downloads",
            Self::Likes => "Likes",
            Self::BreakoutVelocity => "Rising",
            Self::SizeAsc => "Smallest",
            Self::SizeDesc => "Largest",
        }
    }

    /// Parses a CLI or UI sort order string (`L98.A.1`, `L115.A.1`, `L198.F`).
    ///
    /// # Errors
    /// Returns [`HubError::InvalidSearchFilter`] if `s` is not a recognized sort key.
    pub fn from_cli_str(s: &str) -> Result<Self> {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            SORT_KEY_OPTIMAL => Ok(Self::Optimal),
            "trending" | "trending_score" | "trendingscore" | "hot" => Ok(Self::Trending),
            "downloads" | "download" | "popular" => Ok(Self::Downloads),
            "likes" | "like" | "stars" | "star" => Ok(Self::Likes),
            "updated" | "recent" | "last_modified" | "lastmodified" => Ok(Self::LastModified),
            "latest" | "new" | "novelty" | "newest" | "created" | "created_at" | "createdat" => {
                Ok(Self::CreatedAt)
            }
            "rising" | "velocity" | "breakout" | "breakout_velocity" | "breakoutvelocity" => {
                Ok(Self::BreakoutVelocity)
            }
            "smallest" | "size" | "size_asc" | "size-asc" => Ok(Self::SizeAsc),
            "largest" | "size_desc" | "size-desc" => Ok(Self::SizeDesc),
            _ => Err(HubError::InvalidSearchFilter {
                filter: "sort order",
                input: s.to_owned(),
                reason: "expected optimal, trending, latest, updated, downloads, likes, rising, smallest, or largest",
            }),
        }
    }
}

impl fmt::Display for HubSortOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_api_param())
    }
}

/// Parameter count size bucket for filtering Hugging Face Hub models (`L98.A.1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelSizeBucket {
    /// All model sizes (`0..=u64::MAX`).
    #[default]
    All,
    /// Sub-1B models (`0..=1.2B`).
    Sub1B,
    /// 1B–3B models (`1.2B..=3.2B`).
    B1To3,
    /// 4B (3B–5B) models (`3.2B..=5.5B`) — canonical bucket for trending 4B models.
    B3To5,
    /// 8B (7B–10B) models (`6.5B..=10.5B`).
    B7To10,
    /// 10B–20B models (`10.5B..=20.5B`).
    B10To20,
    /// 20B+ models (`20.5B..=u64::MAX`).
    Over20B,
    /// Custom parameter count range (`min_params..=max_params`).
    Custom {
        /// Minimum parameter count (inclusive).
        min_params: u64,
        /// Maximum parameter count (inclusive).
        max_params: u64,
    },
}

/// Static metadata descriptor for a [`ModelSizeBucket`] chip in CLI and Flutter UI (`L98.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSizeBucketDescriptor {
    /// Strongly typed size bucket enum value.
    pub bucket: ModelSizeBucket,
    /// Canonical CLI identifier (`"all"`, `"<1b"`, `"1b-3b"`, `"4b"`, `"8b"`, `"10b-20b"`, `"20b+"`).
    pub id: &'static str,
    /// Full human-readable label (e.g. `"4B (3B–5B)"`).
    pub label: &'static str,
    /// Compact chip label (e.g. `"4B"`).
    pub short_label: &'static str,
    /// Inclusive lower parameter count bound.
    pub min_params: u64,
    /// Inclusive upper parameter count bound.
    pub max_params: u64,
    /// Recommended minimum device RAM / VRAM in GiB for 4-bit execution.
    pub recommended_vram_gb: u32,
}

const ALL_SIZE_BUCKET_DESCRIPTORS: [ModelSizeBucketDescriptor; 7] = [
    ModelSizeBucketDescriptor {
        bucket: ModelSizeBucket::All,
        id: "all",
        label: "All Sizes",
        short_label: "All",
        min_params: 0,
        max_params: u64::MAX,
        recommended_vram_gb: 2,
    },
    ModelSizeBucketDescriptor {
        bucket: ModelSizeBucket::Sub1B,
        id: "<1b",
        label: "<1B (Sub-1B)",
        short_label: "<1B",
        min_params: 0,
        max_params: BUCKET_SUB1B_MAX_PARAMS,
        recommended_vram_gb: 2,
    },
    ModelSizeBucketDescriptor {
        bucket: ModelSizeBucket::B1To3,
        id: "1b-3b",
        label: "1B–3B",
        short_label: "1B–3B",
        min_params: BUCKET_SUB1B_MAX_PARAMS,
        max_params: BUCKET_1B_TO_3B_MAX_PARAMS,
        recommended_vram_gb: 4,
    },
    ModelSizeBucketDescriptor {
        bucket: ModelSizeBucket::B3To5,
        id: "4b",
        label: "4B (3B–5B)",
        short_label: "4B",
        min_params: BUCKET_1B_TO_3B_MAX_PARAMS,
        max_params: BUCKET_3B_TO_5B_MAX_PARAMS,
        recommended_vram_gb: 6,
    },
    ModelSizeBucketDescriptor {
        bucket: ModelSizeBucket::B7To10,
        id: "8b",
        label: "8B (7B–10B)",
        short_label: "8B",
        min_params: BUCKET_7B_TO_10B_MIN_PARAMS,
        max_params: BUCKET_7B_TO_10B_MAX_PARAMS,
        recommended_vram_gb: 8,
    },
    ModelSizeBucketDescriptor {
        bucket: ModelSizeBucket::B10To20,
        id: "10b-20b",
        label: "10B–20B",
        short_label: "10B–20B",
        min_params: BUCKET_7B_TO_10B_MAX_PARAMS,
        max_params: BUCKET_10B_TO_20B_MAX_PARAMS,
        recommended_vram_gb: 16,
    },
    ModelSizeBucketDescriptor {
        bucket: ModelSizeBucket::Over20B,
        id: "20b+",
        label: "20B+",
        short_label: "20B+",
        min_params: BUCKET_10B_TO_20B_MAX_PARAMS,
        max_params: u64::MAX,
        recommended_vram_gb: 24,
    },
];

/// Returns the canonical human-readable weight-size tag for `weight_bytes`.
#[must_use]
pub const fn suggested_size_tag_from_weight_bytes(weight_bytes: u64) -> &'static str {
    match ModelSizeBucket::from_weight_bytes(weight_bytes) {
        ModelSizeBucket::Sub1B => "<1B · Tiny (<1.2 GB)",
        ModelSizeBucket::B1To3 => "1B–3B · Small (1–2 GB)",
        ModelSizeBucket::B3To5 => "4B · Small (2–4 GB)",
        ModelSizeBucket::B7To10 => "8B · Medium (4–7 GB)",
        ModelSizeBucket::B10To20 => "10B–20B · Large (7–12 GB)",
        ModelSizeBucket::Over20B | ModelSizeBucket::All | ModelSizeBucket::Custom { .. } => {
            "20B+ · XLarge (12+ GB)"
        }
    }
}

impl ModelSizeBucket {
    /// Returns the static slice of all standard [`ModelSizeBucketDescriptor`] entries.
    #[must_use]
    pub const fn all_descriptors() -> &'static [ModelSizeBucketDescriptor] {
        &ALL_SIZE_BUCKET_DESCRIPTORS
    }

    /// Returns the inclusive `(min_params, max_params)` range for this bucket.
    #[must_use]
    pub const fn param_bounds(&self) -> (u64, u64) {
        match self {
            Self::All => (0, u64::MAX),
            Self::Sub1B => (0, BUCKET_SUB1B_MAX_PARAMS),
            Self::B1To3 => (BUCKET_SUB1B_MAX_PARAMS, BUCKET_1B_TO_3B_MAX_PARAMS),
            Self::B3To5 => (BUCKET_1B_TO_3B_MAX_PARAMS, BUCKET_3B_TO_5B_MAX_PARAMS),
            Self::B7To10 => (BUCKET_7B_TO_10B_MIN_PARAMS, BUCKET_7B_TO_10B_MAX_PARAMS),
            Self::B10To20 => (BUCKET_7B_TO_10B_MAX_PARAMS, BUCKET_10B_TO_20B_MAX_PARAMS),
            Self::Over20B => (BUCKET_10B_TO_20B_MAX_PARAMS, u64::MAX),
            Self::Custom {
                min_params,
                max_params,
            } => (*min_params, *max_params),
        }
    }

    /// Parses a size bucket specification from a CLI flag or UI filter chip string.
    ///
    /// # Errors
    /// Returns [`HubError::InvalidSearchFilter`] if the bucket specifier is unrecognized.
    pub fn from_cli_str(s: &str) -> Result<Self> {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "all" | "*" | "" => Ok(Self::All),
            "<1b" | "sub1b" | "0.5b" | "0.8b" | "1b" | "tiny" => Ok(Self::Sub1B),
            "1b-3b" | "1-3b" | "2b" | "3b" | "b1to3" | "small" => Ok(Self::B1To3),
            "4b" | "3b-5b" | "3-5b" | "~4b" | "b3to5" => Ok(Self::B3To5),
            "8b" | "7b" | "7b-10b" | "7-10b" | "7-9b" | "7b-9b" | "9b" | "b7to10" | "medium" => {
                Ok(Self::B7To10)
            }
            "10b-20b" | "10-20b" | "14b" | "16b" | "b10to20" | "large" => Ok(Self::B10To20),
            "20b+" | ">20b" | "32b" | "32b+" | "35b" | "35b+" | "over20b" | "xl" | "xlarge" => {
                Ok(Self::Over20B)
            }
            _ => crate::model_meta::parse_custom_size_range(&lower).ok_or_else(|| {
                HubError::InvalidSearchFilter {
                    filter: "size bucket",
                    input: s.to_owned(),
                    reason: "expected all, <1b, 1b-3b, 4b, 8b, 10b-20b, 20b+, or range like 1b..8b / <=4b / >=30b",
                }
            }),
        }
    }

    /// Returns `true` if `param_count` falls within this bucket's parameter bounds.
    #[must_use]
    pub const fn matches(&self, param_count: Option<u64>) -> bool {
        if matches!(self, Self::All) {
            return true;
        }
        let Some(params) = param_count else {
            return false;
        };
        let (min_params, max_params) = self.param_bounds();
        params >= min_params && params <= max_params
    }

    /// Classifies a logical parameter count into a [`ModelSizeBucket`].
    #[must_use]
    pub const fn from_param_count(params: u64) -> Self {
        if params <= BUCKET_SUB1B_MAX_PARAMS {
            Self::Sub1B
        } else if params <= BUCKET_1B_TO_3B_MAX_PARAMS {
            Self::B1To3
        } else if params <= BUCKET_3B_TO_5B_MAX_PARAMS {
            Self::B3To5
        } else if params <= BUCKET_7B_TO_10B_MAX_PARAMS {
            Self::B7To10
        } else if params <= BUCKET_10B_TO_20B_MAX_PARAMS {
            Self::B10To20
        } else {
            Self::Over20B
        }
    }

    /// Classifies model weight size in bytes into a [`ModelSizeBucket`].
    #[must_use]
    pub const fn from_weight_bytes(weight_bytes: u64) -> Self {
        match weight_bytes {
            0..=1_288_490_188 => Self::Sub1B,
            1_288_490_189..=2_362_232_012 => Self::B1To3,
            2_362_232_013..=4_080_218_931 => Self::B3To5,
            4_080_218_932..=7_301_444_403 => Self::B7To10,
            7_301_444_404..=12_884_901_888 => Self::B10To20,
            _ => Self::Over20B,
        }
    }

    /// Returns a short human-readable label for this bucket.
    #[must_use]
    pub const fn short_label(&self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Sub1B => "<1B",
            Self::B1To3 => "1B–3B",
            Self::B3To5 => "4B",
            Self::B7To10 => "8B",
            Self::B10To20 => "10B–20B",
            Self::Over20B => "20B+",
            Self::Custom { .. } => "Custom",
        }
    }

    /// Returns canonical parameter-token search hints for supplemental Hub discovery queries
    /// when filtering by a specific size band (supports both named buckets and `Custom` ranges).
    #[must_use]
    pub const fn search_hints(&self) -> &'static [&'static str] {
        let (min_params, max_params) = self.param_bounds();
        if min_params == 0 && max_params == u64::MAX {
            &[]
        } else if max_params <= BUCKET_SUB1B_MAX_PARAMS {
            &["0.8B", "0.6B"]
        } else if max_params <= BUCKET_1B_TO_3B_MAX_PARAMS {
            &["2B", "3B"]
        } else if max_params <= BUCKET_3B_TO_5B_MAX_PARAMS {
            &["4B"]
        } else if max_params <= BUCKET_7B_TO_10B_MAX_PARAMS {
            &["8B", "9B"]
        } else if max_params <= BUCKET_10B_TO_20B_MAX_PARAMS {
            &["14B"]
        } else if min_params >= 20_000_000_000 {
            &["35B", "32B"]
        } else {
            &[]
        }
    }
}

/// Static compatibility verdict assessing whether a Hub repository can be executed directly by `flm` (`L98.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum FlmCompatibilityVerdict {
    /// Supported architecture in unquantized (`BF16`/`FP16`/`F32`) safetensors format.
    Supported {
        /// Canonical `flm` architecture family name (`"qwen3"`, `"gemma3"`, `"llama"`, etc.).
        arch: String,
    },
    /// Supported architecture with pre-quantized weights (`4-bit` or `8-bit` safetensors).
    SupportedQuantized {
        /// Canonical `flm` architecture family name.
        arch: String,
        /// Quantization bit-width (`4` or `8`).
        bits: u8,
    },
    /// Repository may be compatible after downloading and inspecting `config.json`.
    InspectRequired,
    /// Repository uses an unsupported weight container or architecture.
    Unsupported {
        /// Diagnostic incompatibility reason.
        reason: String,
    },
}

impl FlmCompatibilityVerdict {
    /// Returns `true` unless the model is explicitly marked [`Self::Unsupported`].
    #[must_use]
    pub const fn is_compatible(&self) -> bool {
        !matches!(self, Self::Unsupported { .. })
    }

    /// Numeric priority tier for ranking discovery results (`Supported = 2 > InspectRequired = 1 > Unsupported = 0`).
    #[must_use]
    pub const fn rank_priority(&self) -> u8 {
        match self {
            Self::Supported { .. } | Self::SupportedQuantized { .. } => 2,
            Self::InspectRequired => 1,
            Self::Unsupported { .. } => 0,
        }
    }

    /// Returns a compact human-readable badge string for CLI tables and UI cards.
    #[must_use]
    pub fn badge(&self) -> String {
        match self {
            Self::Supported { arch } => format!("Supported ({arch})"),
            Self::SupportedQuantized { arch, bits } => format!("Supported ({arch}, {bits}-bit)"),
            Self::InspectRequired => "InspectRequired".to_owned(),
            Self::Unsupported { reason } => format!("Unsupported ({reason})"),
        }
    }
}

impl fmt::Display for FlmCompatibilityVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = self.badge();
        f.write_str(&s)
    }
}

/// Query specification for dynamic Hugging Face Hub `/api/models` discovery (`L98.A.1`, `L115.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubSearchQuery {
    /// Optional free-text search substring (`&search=...`).
    pub search: Option<String>,
    /// Optional author/organization filter (`&author=...`).
    pub author: Option<String>,
    /// Target model parameter count bucket (`All`, `B3To5` for `4B`, etc.).
    pub size_bucket: ModelSizeBucket,
    /// Modality filter (`All`, `MultimodalAny`, `Vision`, `Audio`, `Video`, `Omni`, `TextOnly`, `Reasoning`, `Tools`).
    #[serde(default)]
    pub modality_filter: HubModalityFilter,
    /// Primary sort key (`Trending`, `Downloads`, `Likes`, `LastModified`, `CreatedAt`, `BreakoutVelocity`).
    pub sort: HubSortOrder,
    /// Maximum number of models to return after filtering (`20` by default).
    pub limit: usize,
    /// Optional pipeline tag filter (e.g. `"text-generation"`, `"image-text-to-text"`).
    pub pipeline_tag: Option<String>,
    /// Additional tag filters (`&filter=...`).
    pub filter_tags: Vec<String>,
    /// When `true`, filters out [`FlmCompatibilityVerdict::Unsupported`] repositories.
    pub compatible_only: bool,
    /// When `true`, merges matching official repositories from [`PinnedModelCatalog`].
    pub include_pinned: bool,
}

impl Default for HubSearchQuery {
    fn default() -> Self {
        Self {
            search: None,
            author: None,
            size_bucket: ModelSizeBucket::All,
            modality_filter: HubModalityFilter::All,
            sort: HubSortOrder::Trending,
            limit: DEFAULT_HUB_SEARCH_LIMIT,
            pipeline_tag: None,
            filter_tags: Vec::new(),
            compatible_only: false,
            include_pinned: true,
        }
    }
}

impl HubSearchQuery {
    /// Creates a default search query (`Trending`, `All` sizes, `limit: 20`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a preset query for discovering trending `4B` (`3B–5B`) models.
    #[must_use]
    pub fn trending_4b() -> Self {
        Self {
            size_bucket: ModelSizeBucket::B3To5,
            sort: HubSortOrder::Trending,
            ..Self::default()
        }
    }
}

/// Presence state of a root repository file observed from `/api/models?expand[]=siblings`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HubRepoFilePresence {
    /// Sibling listing was omitted or empty in the Hub response.
    #[default]
    Unknown,
    /// Root file was confirmed present in `siblings`.
    Present,
    /// `siblings` was populated and did not contain this root file.
    Absent,
}

impl HubRepoFilePresence {
    /// Returns `true` when `siblings` proved the file does not exist at the repository root.
    #[must_use]
    pub const fn is_known_absent(self) -> bool {
        matches!(self, Self::Absent)
    }
}

/// Access gating mode reported by Hugging Face `/api/models?expand[]=gated`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HubGatedAccess {
    /// Public repository (or gating status not reported).
    #[default]
    Public,
    /// Gated repository with automatic approval (`"auto"`).
    Auto,
    /// Gated repository with manual approval (`"manual"`).
    Manual,
    /// Gated repository (`true` or another non-false gating mode).
    Gated,
}

impl HubGatedAccess {
    /// Returns `true` when the repository requires gated access / authentication.
    #[must_use]
    pub const fn is_gated(self) -> bool {
        matches!(self, Self::Auto | Self::Manual | Self::Gated)
    }
}

/// Repository file-presence (`config.json`, `README.md`) and access gating signals observed
/// during `/api/models` discovery.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HubRepoAccessMetadata {
    /// Whether root `config.json` was observed in `siblings`.
    #[serde(default)]
    pub config_json: HubRepoFilePresence,
    /// Whether root `README.md` was observed in `siblings`.
    #[serde(default)]
    pub readme_md: HubRepoFilePresence,
    /// Repository access gating mode from `expand[]=gated`.
    #[serde(default)]
    pub gated: HubGatedAccess,
}

/// Enriched metadata summary for a single model repository discovered on Hugging Face Hub (`L98.A.1`, `L115.A.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HubModelSummary {
    /// Canonical repository identifier (`"owner/name"`).
    pub repo_id: String,
    /// Repository owner / organization (`"owner"`).
    pub author: String,
    /// Repository short model name (`"name"`).
    pub model_name: String,
    /// Total download count reported by Hub.
    pub downloads: u64,
    /// Total community likes reported by Hub.
    pub likes: u64,
    /// Activity / trending score reported by Hub (`trendingScore`).
    pub trending_score: f64,
    /// Total parameter count resolved from `safetensors` metadata or repository tags.
    pub parameter_count: Option<u64>,
    /// Human-readable parameter count label (e.g. `"4.0B"`, `"8.0B"`, `"35.0B"`).
    pub formatted_params: String,
    /// Estimated total disk footprint in bytes for all weight shards.
    pub estimated_disk_bytes: Option<u64>,
    /// Inferred quantization format hint (`"4bit"`, `"8bit"`, `"bf16"`, `"fp16"`).
    pub quantization_hint: Option<String>,
    /// Primary Hub pipeline tag (e.g. `"text-generation"`).
    pub pipeline_tag: Option<String>,
    /// Repository tags returned by `/api/models`.
    pub tags: Vec<String>,
    /// ISO-8601 timestamp of the most recent repository commit.
    pub last_modified: Option<String>,
    /// ISO-8601 timestamp when the repository was first created (`createdAt`, `L115.A.1`).
    #[serde(default)]
    pub created_at: Option<String>,
    /// Strongly-typed multimodal and reasoning capabilities (`L115.A.1`).
    #[serde(default)]
    pub modalities: ModelModalityCapabilities,
    /// Hardware RAM/VRAM execution fit estimate (`ClassADenseResident`, `ClassSStreamedMoe`, `ExceedsBudget`) (`L115.A.1`).
    #[serde(default)]
    pub device_fit: Option<DeviceFitSummary>,
    /// `true` if this repository is an official curated entry in [`PinnedModelCatalog`].
    pub is_pinned_official: bool,
    /// Static compatibility verdict for `flm` execution.
    pub compatibility: FlmCompatibilityVerdict,
    /// Composite pure-Rust `Optimal` ranking breakdown computed for the active RAM budget (`L198.F`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimal_rank: Option<OptimalRankBreakdown>,
    /// Repository file-presence (`config.json`, `README.md`) and gating metadata from `/api/models`.
    #[serde(default)]
    pub repo_access: HubRepoAccessMetadata,
}

impl HubModelSummary {
    /// Returns `true` when the repository is gated on Hugging Face Hub (`expand[]=gated`).
    #[must_use]
    pub const fn is_gated(&self) -> bool {
        self.repo_access.gated.is_gated()
    }
    /// Returns all compatible `DFlash` / `DSpark` / `MTP` speculative companion sidecars for this model (`L120.G.3`).
    #[must_use]
    pub fn recommended_speculative_companions(
        &self,
    ) -> Vec<crate::companion_sidecars::SpeculativeCompanionDescriptor> {
        crate::companion_sidecars::discover_companion_sidecars_for_model(&self.repo_id)
    }

    /// Returns the active per-token parameter count for Mixture-of-Experts models (e.g. `42B` for `"Muse-Spark-Open-816B-A42B"`, `3B` for `"Edge0-35B-A3B"`).
    #[must_use]
    pub fn active_parameter_count(&self) -> Option<u64> {
        parse_active_param_token_from_text(&self.repo_id).or_else(|| {
            self.tags
                .iter()
                .find_map(|t| parse_active_param_token_from_text(t))
        })
    }

    /// Returns the formatted active MoE parameter label (e.g. `"A42.0B"`, `"A3.0B"`), if present.
    #[must_use]
    pub fn formatted_active_params(&self) -> Option<String> {
        self.active_parameter_count()
            .map(|p| format!("A{}", format_parameter_count(Some(p))))
    }

    /// Returns the multi-dtype tensor breakdown (e.g. `["BF16", "F32", "F8_E4M3", "I8"]`) from `safetensors.parameters` or tags.
    #[must_use]
    pub fn tensor_dtypes(&self) -> Vec<String> {
        if let Some(tag) = self
            .tags
            .iter()
            .find_map(|t| t.strip_prefix("safetensors_dtypes:"))
        {
            return tag
                .split('\u{00B7}')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
        }
        crate::search_wire::extract_safetensors_dtypes(None, &self.tags)
    }

    /// Returns the joined human-readable tensor dtype breakdown (e.g. `"BF16 · F32 · F8_E4M3 · I8"`).
    #[must_use]
    pub fn formatted_tensor_dtypes(&self) -> Option<String> {
        let dtypes = self.tensor_dtypes();
        (!dtypes.is_empty()).then(|| dtypes.join(" \u{00B7} "))
    }

    /// Returns the SPDX license identifier extracted from `tags` (e.g. `"mit"`, `"apache-2.0"`).
    #[must_use]
    pub fn license(&self) -> Option<String> {
        extract_license_from_tags(&self.tags)
    }

    /// Returns the raw `config.model_type` tag (e.g. `"deepseek_v41"`, `"qwen3_moe"`), if present.
    #[must_use]
    pub fn model_type(&self) -> Option<String> {
        self.tags
            .iter()
            .find_map(|t| t.strip_prefix("model_type:"))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    }

    /// Returns a concise relative update age label (`"Updated 6d ago"`, `"Updated today"`), if `last_modified` or `created_at` is present.
    #[must_use]
    pub fn relative_updated_label(&self) -> Option<String> {
        self.last_modified
            .as_deref()
            .or(self.created_at.as_deref())
            .and_then(format_relative_age_label)
    }

    /// Returns a compact human age (`"today"`, `"9d"`, `"3mo"`, `"1y"`) relative to `now_epoch_secs`.
    #[must_use]
    pub fn short_age_label(&self, now_epoch_secs: i64) -> Option<String> {
        self.created_at
            .as_deref()
            .or(self.last_modified.as_deref())
            .and_then(|ts| crate::ranking::format_short_age_from_epoch(ts, now_epoch_secs))
    }

    /// Returns `true` if the repository is a base pretrain checkpoint (`-Base`, `base`) rather than an instruct/chat model.
    #[must_use]
    pub fn is_base_checkpoint(&self) -> bool {
        let lower = self.repo_id.to_ascii_lowercase();
        let has_base = lower.ends_with("-base")
            || lower.contains("-base-")
            || lower.contains("_base")
            || self.tags.iter().any(|t| t.eq_ignore_ascii_case("base"));
        let has_instruct = lower.contains("instruct")
            || lower.contains("-it")
            || lower.contains("chat")
            || self
                .tags
                .iter()
                .any(|t| t.eq_ignore_ascii_case("conversational"));
        has_base && !has_instruct
    }
}

impl HubProvider {
    /// Constructs the Hugging Face `OpenAPI` `/api/models` search URL with full metadata expansion (`L98.A.1`, `L102.E.1`, `L115.A.1`).
    #[must_use]
    pub fn api_models_search_url(&self, query: &HubSearchQuery) -> String {
        build_hub_search_url(self, query)
    }
}

/// Constructs the Hugging Face `OpenAPI` `/api/models` search URL with full metadata expansion
/// across `SafeTensors`, MLX, and GGUF repositories (`L102.E.1`, `L115.A.1`, `L190.A`).
#[must_use]
pub fn build_hub_search_url(provider: &HubProvider, query: &HubSearchQuery) -> String {
    let base = provider.base_url().trim_end_matches('/');
    let sort_param = query.sort.as_api_param();
    let requested_limit = query.limit.max(1);
    let fetch_limit = if query.size_bucket == ModelSizeBucket::All
        && query.modality_filter == HubModalityFilter::All
        && !query.compatible_only
        && query.sort != HubSortOrder::Optimal
    {
        requested_limit.min(MAX_API_FETCH_LIMIT)
    } else {
        requested_limit
            .saturating_mul(4)
            .clamp(MIN_FILTERED_API_FETCH_LIMIT, MAX_API_FETCH_LIMIT)
    };

    let mut url = format!(
        "{base}/api/models?sort={sort_param}&direction=-1&limit={fetch_limit}&expand[]=safetensors&expand[]=likes&expand[]=downloads&expand[]=trendingScore&expand[]=siblings&expand[]=tags&expand[]=pipeline_tag&expand[]=config&expand[]=cardData&expand[]=lastModified&expand[]=createdAt&expand[]=gated&expand[]=gguf"
    );

    if let Some(search) = &query.search {
        let trimmed = search.trim();
        if !trimmed.is_empty() {
            url.push_str("&search=");
            url.push_str(&percent_encode_query_value(trimmed));
        }
    }
    if let Some(author) = &query.author {
        let trimmed = author.trim();
        if !trimmed.is_empty() {
            url.push_str("&author=");
            url.push_str(&percent_encode_query_value(trimmed));
        }
    }
    let effective_pipeline = query
        .pipeline_tag
        .as_deref()
        .or_else(|| query.modality_filter.primary_pipeline_tag());
    if let Some(pipeline_tag) = effective_pipeline {
        let trimmed = pipeline_tag.trim();
        if !trimmed.is_empty() {
            url.push_str("&pipeline_tag=");
            url.push_str(&percent_encode_query_value(trimmed));
        }
    }
    let mut emitted_filters: Vec<String> = Vec::new();
    if let Some(mod_tag) = query.modality_filter.extra_filter_tag() {
        let trimmed = mod_tag.trim();
        if !trimmed.is_empty() {
            url.push_str("&filter=");
            url.push_str(&percent_encode_query_value(trimmed));
            emitted_filters.push(trimmed.to_ascii_lowercase());
        }
    }
    for tag in &query.filter_tags {
        let trimmed = tag.trim();
        let lower = trimmed.to_ascii_lowercase();
        if !trimmed.is_empty() && !emitted_filters.contains(&lower) {
            url.push_str("&filter=");
            url.push_str(&percent_encode_query_value(trimmed));
            emitted_filters.push(lower);
        }
    }
    url
}

fn percent_encode_query_value(input: &str) -> String {
    let mut encoded = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            encoded.push(char::from(byte));
        } else if byte == b' ' {
            encoded.push_str("%20");
        } else {
            let hi = char::from_digit(u32::from(byte >> 4), 16)
                .unwrap_or('0')
                .to_ascii_uppercase();
            let lo = char::from_digit(u32::from(byte & 0x0F), 16)
                .unwrap_or('0')
                .to_ascii_uppercase();
            encoded.push('%');
            encoded.push(hi);
            encoded.push(lo);
        }
    }
    encoded
}

/// Runtime cache of discovered Hugging Face Hub models (`L98.A.1`).
pub use crate::search_catalog::{PinnedModelCatalog, normalize_short_model_key};
pub use crate::search_wire::{
    DeclaredArchNames, compute_breakout_velocity, declared_arch_names, extract_license_from_tags,
    format_parameter_count, format_relative_age_label, merge_and_dedup_multimodal_summaries,
    merge_and_dedup_multimodal_summaries_with_rank_context, normalize_arch_token,
    parse_active_param_token_from_text, parse_hub_model_single_json, parse_hub_models_search_json,
    parse_hub_models_search_json_with_rank_context, sort_summaries_with_rank_context,
};
