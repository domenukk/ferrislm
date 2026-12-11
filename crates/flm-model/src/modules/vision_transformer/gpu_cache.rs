//! Re-exported multimodal GPU weight-cache and submission telemetry helpers (`L180.E`).

pub use super::device_cache::{
    multimodal_gpu_submit_count, multimodal_gpu_weight_cache_hits,
    multimodal_gpu_weight_upload_count, prune_and_count_multimodal_weight_caches,
    reset_multimodal_gpu_telemetry,
};
