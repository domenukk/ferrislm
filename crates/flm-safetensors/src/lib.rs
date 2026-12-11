#![doc = include_str!("../README.md")]
// Safe abstractions over memory-mapped and streamed safetensors files.
// Only memmap2 mapping requires an unsafe block with documented invariants.
#![deny(unsafe_code)]

pub mod advise;
pub mod delta_overlay;
pub mod file;
pub mod file_filtered;
pub mod gguf;
pub mod header;
pub mod imatrix;
pub mod page_cache_bypass;
pub mod pread_stats;
pub mod repack_in_place;
pub mod repack_readers;
pub mod rss;
pub mod source;
pub mod writer;

pub use advise::{
    Advice, MlockError, PAGE_SIZE, coalesce_advice_ranges, coalesce_advise_ranges, system_page_size,
};
#[cfg(not(target_arch = "wasm32"))]
pub use advise::{advise_coalesced_ranges, advise_range, lock_slice, warm_range};
pub use delta_overlay::{
    DELTA_OVERLAY_EXTENSION, DELTA_OVERLAY_PAGE_ALIGNMENT, DELTA_OVERLAY_PAGE_BYTES,
    DELTA_OVERLAY_VERSION, DeltaAffine4Payload, DeltaAlignedTensorSlot, DeltaOverlayReceipt,
    FlmDeltaOverlay, META_DELTA_BASE_DIGEST, META_DELTA_LAYER_COUNT, META_DELTA_PAGE_ALIGNMENT,
    META_DELTA_SCALE_DTYPE_PREFIX, META_DELTA_VERSION, SCALE_DTYPE_BF16_LABEL,
    SCALE_DTYPE_F16_LABEL, align_up_16kib, is_16kib_aligned, scale_dtype_label,
    verify_delta_overlay_16kib_alignment,
};
pub use file::{FILE_MODEL_SAFETENSORS, FILE_SAFETENSORS_INDEX, SafeTensors, ShardedSafeTensors};
pub use file_filtered::{SelectedSafetensorsShards, select_safetensors_shards};
pub use flm_common::{SAFETENSORS_HEADER_LEN_PREFIX_BYTES, SafetensorsHeaderPrefix};
pub use gguf::{
    GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_V3, GgufMappedStore, GgufMetadataValue,
    GgufMetadataValueType, GgufTensorDesc, GgufTensorType, GgufWireHeader, ModelfileSpec,
    build_gguf_v3_bytes, parse_gguf_tensor_names_from_prefix, parse_split_gguf_filename,
};
pub use header::{
    CANONICAL_EXPERTS_SUBSTR, Header, MAX_HEADER_BYTES, MLX_SWITCH_MLP_SUBSTR, TensorInfo,
};
pub use imatrix::{ImportanceMatrix, ImportanceRow};
pub use page_cache_bypass::{BulkLoadPageCacheBypass, post_pool_pread_cache_budget_bytes};
pub use pread_stats::{PreadIoStats, pread_io_snapshot, take_pread_io_delta};
pub use repack_in_place::{
    COMPONENT_SUFFIXES_UP_FIRST, EXPERT_BUNDLE_ALIGNMENT, EXPERT_BUNDLE_COMPONENT_COUNT,
    ExpertBundleLayerPlan, ExpertBundleRepackPlan, ExpertComponentSpec, META_BUNDLE_LAYOUT_KEY,
    META_BUNDLE_LAYOUT_KEY as METADATA_LAYOUT_KEY, META_BUNDLE_LAYOUT_PACKED,
    META_BUNDLE_LAYOUT_PACKED as METADATA_LAYOUT_EXPERT_BUNDLE_PACKED, PACKED_EXPERT_TENSOR_SUFFIX,
    PackedBundleDirectReader, PassthroughTensorPlan, REPACK_WAL_MAGIC, REPACK_WAL_SUFFIX,
    RepackInPlaceOptions, RepackInPlaceReceipt, ResidentScaleVectoredReader,
    VECTORED_WEIGHT_SLICE_COUNT, VectoredReadReport, build_expert_bundle_packed_plan,
    repack_safetensors_in_place, repack_safetensors_in_place_with_options,
};
pub use rss::current_peak_rss_bytes;
pub use source::{
    ALIGNED_ZERO_COPY_BORROWS, AlignedPage, BufferSource, ByteSource, ShardedSource, SliceSource,
    UNALIGNED_HEAP_FALLBACKS, alignment_telemetry, cast_slice_aligned, reset_alignment_telemetry,
};
#[cfg(not(target_arch = "wasm32"))]
pub use source::{FilePreadSource, MmapSource, default_pread_cache_budget_bytes, open_file_source};
pub use writer::{
    AtomicFileSafeTensorsWriter, CACHE_LINE_ALIGNMENT, DeclaredTensor, GgufTensorEntry, GgufWriter,
    GgufWriterReceipt, META_CALIBRATION_DIGEST, META_COMMAND_LINE, META_ESTIMATOR, META_GROUP_SIZE,
    META_SOURCE_DIGESTS, META_SOURCE_SCHEME, META_TARGET_SCHEME, META_WRITER_VERSION,
    METADATA_HEADER_KEY, STREAM_CHUNK_BYTES, SafeTensorsWriter, ShardedSafeTensorsWriter,
    TENSOR_PAYLOAD_ALIGNMENT, WriterProvenance, WriterReceipt, align_up_u64,
    verify_gguf_tensor_alignment,
};
