#![forbid(unsafe_code)]
//! `L182.A` Harness (b) — `safetensors_gguf_header_fuzz`: `SafeTensors` and `GGUF` header fuzzer.
//!
//! Combines `#[derive(Autarkie)]` typed synthetic/mutated headers + `LibAFL` `HavocScheduledMutator`
//! byte mutations against `flm-safetensors` (`Header`, `SafeTensors`, and `GgufMappedStore`).
//!
//! Verifies clean `Err(...)` rejection on malformed inputs, zero panics, and strictly `< 64 MiB`
//! RSS allocation growth per malformed header (`u64::MAX` offsets, inverted `data_offsets`,
//! overlapping spans, huge GGUF array/string lengths, invalid `ggml_type` / KV types).

use std::sync::Arc;

use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_V3, GgufMappedStore, GgufMetadataValue,
    GgufTensorType, Header, SafeTensors, SliceSource, build_gguf_v3_bytes, current_peak_rss_bytes,
};
use libafl::{executors::ExitKind, inputs::BytesInput};
use serde::{Deserialize, Serialize};

use crate::{
    autarkie::{Autarkie, run_autarkie_campaign},
    coverage::{
        CorpusGrowthReport, CoverageRecorder, acquire_non_inproc_test_guard,
        run_coverage_guided_bytes_campaign,
    },
};

/// Maximum permitted resident memory growth (`64 MiB`) across any malformed header parse.
pub const MAX_MALFORMED_PARSE_RSS_DELTA_BYTES: u64 = 64 * 1024 * 1024;

/// `#[derive(Autarkie)]` mutation mode for synthetic `SafeTensors` headers (`L182.A`).
#[derive(Autarkie, Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SafeTensorsAnomalyKind {
    /// Well-formed `F32` tensor with matching byte payload.
    ValidF32,
    /// `data_offsets[0] > data_offsets[1]` (inverted span).
    InvertedOffsets {
        /// Start offset.
        begin: u32,
        /// End offset (`< begin`).
        delta: u16,
    },
    /// Huge 64-bit offset (`u64::MAX - margin`) probing overflow / OOM.
    HugeU64Offsets {
        /// Margin subtracted from `u64::MAX`.
        margin: u16,
    },
    /// Unknown / invalid `dtype` string (`"F128"`, `""`, `"INT3"`).
    InvalidDtype {
        /// Selector for malformed dtype string.
        sel: u8,
    },
    /// Declared `shape` product does not match `end - begin`.
    ShapeByteMismatch {
        /// Declared element count.
        dim: u16,
    },
    /// Two tensors with overlapping non-empty `data_offsets`.
    OverlappingTensors,
    /// Non-string value inside `__metadata__` JSON object.
    InvalidMetadataType,
    /// Declared 8-byte header length prefix vastly larger than buffer (`0xFFFF_FFFF_FFFF_FFFF` or `200 MiB`).
    HugeLengthPrefix {
        /// Selector for prefix corruption.
        mode: u8,
    },
}

/// `#[derive(Autarkie)]` synthetic `SafeTensors` test case (`L182.A`).
#[derive(Autarkie, Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AutarkieSafeTensorsHeaderSpec {
    /// Selected header anomaly or valid baseline.
    pub anomaly: SafeTensorsAnomalyKind,
    /// Extra payload tail length (`0..=64` bytes).
    pub payload_pad: u8,
}

/// `#[derive(Autarkie)]` mutation mode for synthetic `GGUF` v2/v3 headers (`L182.A`).
#[derive(Autarkie, Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GgufAnomalyKind {
    /// Well-formed GGUF v3 single-tensor checkpoint.
    ValidV3,
    /// Unsupported GGUF specification version (`0`, `1`, `2`, `99`).
    UnsupportedVersion {
        /// Version selector.
        ver_sel: u8,
    },
    /// Huge `tensor_count_le` (`u64::MAX` / `10_000_000`) in a tiny buffer probing preallocation OOM.
    HugeTensorCount {
        /// Raw count selector.
        count_hi: u32,
    },
    /// Huge `metadata_kv_count_le` probing KV vector OOM.
    HugeKvCount {
        /// Raw KV count selector.
        count_hi: u32,
    },
    /// Overflowing length-prefixed UTF-8 string (`len = u64::MAX` or `1 GiB`) inside metadata key.
    OverflowingStringLength {
        /// String length low bits.
        len_sel: u32,
    },
    /// Deeply nested `GgufMetadataValueType::Array` exceeding `MAX_GGUF_ARRAY_NESTING_DEPTH` (`> 4`).
    ExcessiveArrayNesting {
        /// Nesting depth (`5..=12`).
        depth: u8,
    },
    /// Invalid `GgufMetadataValueType` discriminant (`13..=255`).
    InvalidKvValueType {
        /// Raw invalid discriminant offset.
        bad_code: u8,
    },
    /// Invalid `GgufTensorType` (`ggml_type`) or out-of-bounds `rel_offset`.
    InvalidTensorTypeOrOffset {
        /// Selector between bad `ggml_type` vs huge `rel_offset`.
        bad_offset: bool,
    },
}

/// `#[derive(Autarkie)]` synthetic `GGUF` header test case (`L182.A`).
#[derive(Autarkie, Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AutarkieGgufHeaderSpec {
    /// Selected GGUF anomaly or valid v3 baseline.
    pub anomaly: GgufAnomalyKind,
    /// Truncation selector (`0` = full buffer, non-zero = truncate mid-header).
    pub truncate_sel: u8,
}

#[derive(Autarkie, Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
enum CombinedHeaderSpec {
    SafeTensors(AutarkieSafeTensorsHeaderSpec),
    Gguf(AutarkieGgufHeaderSpec),
}

/// Summary report returned by [`run_safetensors_gguf_header_fuzz`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsGgufFuzzReport {
    /// Coverage-guided corpus growth telemetry for the `Autarkie` typed header stage.
    pub autarkie_growth: CorpusGrowthReport,
    /// Coverage-guided corpus growth telemetry for the `Havoc` raw-byte stage.
    pub havoc_growth: CorpusGrowthReport,
    /// Total malformed `SafeTensors` / `GGUF` inputs cleanly rejected with `Err(...)`.
    pub malformed_headers_rejected: usize,
    /// Total valid `SafeTensors` / `GGUF` inputs parsed and verified.
    pub valid_headers_parsed: usize,
    /// Maximum resident set delta observed across single malformed parses (must be `< 64 MiB`).
    pub max_observed_rss_delta_bytes: u64,
}

fn frame_safetensors_json(json_header: &str, payload: &[u8]) -> Vec<u8> {
    let header_bytes = json_header.as_bytes();
    let len_u64 = match u64::try_from(header_bytes.len()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&len_u64.to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.extend_from_slice(payload);
    out
}

fn encode_safetensors_spec(spec: &AutarkieSafeTensorsHeaderSpec) -> (Vec<u8>, bool) {
    let pad_len = usize::from(spec.payload_pad % 32);
    match &spec.anomaly {
        SafeTensorsAnomalyKind::ValidF32 => {
            let mut payload = vec![0_u8; 16 + pad_len];
            payload.truncate(16);
            let json = r#"{"__metadata__":{"format":"pt"},"weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
            (frame_safetensors_json(json, &payload), true)
        }
        SafeTensorsAnomalyKind::InvertedOffsets { begin, delta } => {
            let b = u64::from(*begin).saturating_add(16);
            let e = b.saturating_sub(u64::from(*delta).saturating_add(1));
            let json =
                format!(r#"{{"w":{{"dtype":"F32","shape":[2,2],"data_offsets":[{b},{e}]}}}}"#);
            (frame_safetensors_json(&json, &[0_u8; 32]), false)
        }
        SafeTensorsAnomalyKind::HugeU64Offsets { margin } => {
            let end = u64::MAX.saturating_sub(u64::from(*margin));
            let begin = end.saturating_sub(16);
            let json = format!(
                r#"{{"w":{{"dtype":"F32","shape":[2,2],"data_offsets":[{begin},{end}]}}}}"#
            );
            (frame_safetensors_json(&json, &[0_u8; 16]), false)
        }
        SafeTensorsAnomalyKind::InvalidDtype { sel } => {
            let bad = match sel % 3 {
                0 => "F128",
                1 => "",
                _ => "Q99_UNKNOWN",
            };
            let json = format!(r#"{{"w":{{"dtype":"{bad}","shape":[4],"data_offsets":[0,16]}}}}"#);
            (frame_safetensors_json(&json, &[0_u8; 16]), false)
        }
        SafeTensorsAnomalyKind::ShapeByteMismatch { dim } => {
            let d = usize::from(*dim).saturating_add(5);
            let json =
                format!(r#"{{"w":{{"dtype":"F32","shape":[{d},4],"data_offsets":[0,16]}}}}"#);
            (frame_safetensors_json(&json, &[0_u8; 16]), false)
        }
        SafeTensorsAnomalyKind::OverlappingTensors => {
            let json = r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[4],"data_offsets":[8,24]}}"#;
            (frame_safetensors_json(json, &[0_u8; 32]), false)
        }
        SafeTensorsAnomalyKind::InvalidMetadataType => {
            let json = r#"{"__metadata__":{"bad_num":12345},"bad_tensor":12345}"#;
            (frame_safetensors_json(json, &[0_u8; 16]), false)
        }
        SafeTensorsAnomalyKind::HugeLengthPrefix { mode } => {
            let mut raw = Vec::with_capacity(24);
            let bogus_len: u64 = if mode.is_multiple_of(2) {
                u64::MAX
            } else {
                250 * 1024 * 1024
            };
            raw.extend_from_slice(&bogus_len.to_le_bytes());
            raw.extend_from_slice(b"{}");
            (raw, false)
        }
    }
}

fn build_valid_gguf_seed() -> Vec<u8> {
    let payload = [0_u8; 16];
    let dims = [4_u64];
    let metadata = [
        (
            "general.architecture",
            GgufMetadataValue::String("llama".to_owned()),
        ),
        ("llama.block_count", GgufMetadataValue::U32(1)),
    ];
    let tensors = [(
        "blk.0.attn_norm.weight",
        &dims[..],
        GgufTensorType::F32,
        &payload[..],
    )];
    build_gguf_v3_bytes(&metadata, &tensors, GGUF_DEFAULT_ALIGNMENT)
        .unwrap_or_else(|_err| Vec::new())
}

fn encode_gguf_spec(spec: &AutarkieGgufHeaderSpec) -> (Vec<u8>, bool) {
    let (mut buf, mut is_valid) = match &spec.anomaly {
        GgufAnomalyKind::ValidV3 => (build_valid_gguf_seed(), true),
        GgufAnomalyKind::UnsupportedVersion { ver_sel } => {
            let ver: u32 = match ver_sel % 4 {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => 99,
            };
            let mut b = Vec::with_capacity(24);
            b.extend_from_slice(GGUF_MAGIC);
            b.extend_from_slice(&ver.to_le_bytes());
            b.extend_from_slice(&0_u64.to_le_bytes());
            b.extend_from_slice(&0_u64.to_le_bytes());
            (b, false)
        }
        GgufAnomalyKind::HugeTensorCount { count_hi } => {
            let huge = (u64::from(*count_hi).saturating_add(1)) << 32;
            let mut b = Vec::with_capacity(32);
            b.extend_from_slice(GGUF_MAGIC);
            b.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
            b.extend_from_slice(&huge.to_le_bytes());
            b.extend_from_slice(&0_u64.to_le_bytes());
            (b, false)
        }
        GgufAnomalyKind::HugeKvCount { count_hi } => {
            let huge = (u64::from(*count_hi).saturating_add(1)) << 30;
            let mut b = Vec::with_capacity(32);
            b.extend_from_slice(GGUF_MAGIC);
            b.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
            b.extend_from_slice(&0_u64.to_le_bytes());
            b.extend_from_slice(&huge.to_le_bytes());
            (b, false)
        }
        GgufAnomalyKind::OverflowingStringLength { len_sel } => {
            let str_len = u64::MAX.saturating_sub(u64::from(*len_sel));
            let mut b = Vec::with_capacity(40);
            b.extend_from_slice(GGUF_MAGIC);
            b.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
            b.extend_from_slice(&0_u64.to_le_bytes());
            b.extend_from_slice(&1_u64.to_le_bytes());
            b.extend_from_slice(&str_len.to_le_bytes());
            b.extend_from_slice(b"general");
            (b, false)
        }
        GgufAnomalyKind::ExcessiveArrayNesting { depth } => {
            let nest = usize::from((*depth % 6) + 6);
            let mut b = Vec::with_capacity(32 + nest * 12);
            b.extend_from_slice(GGUF_MAGIC);
            b.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
            b.extend_from_slice(&0_u64.to_le_bytes());
            b.extend_from_slice(&1_u64.to_le_bytes());
            b.extend_from_slice(&3_u64.to_le_bytes());
            b.extend_from_slice(b"arr");
            for _ in 0..nest {
                b.extend_from_slice(&9_u32.to_le_bytes());
                b.extend_from_slice(&1_u64.to_le_bytes());
            }
            b.extend_from_slice(&0_u32.to_le_bytes());
            b.push(1);
            (b, false)
        }
        GgufAnomalyKind::InvalidKvValueType { bad_code } => {
            let invalid_type = 13_u32.saturating_add(u32::from(*bad_code));
            let mut b = Vec::with_capacity(40);
            b.extend_from_slice(GGUF_MAGIC);
            b.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
            b.extend_from_slice(&0_u64.to_le_bytes());
            b.extend_from_slice(&1_u64.to_le_bytes());
            b.extend_from_slice(&3_u64.to_le_bytes());
            b.extend_from_slice(b"bad");
            b.extend_from_slice(&invalid_type.to_le_bytes());
            (b, false)
        }
        GgufAnomalyKind::InvalidTensorTypeOrOffset { bad_offset } => {
            let mut b = Vec::with_capacity(64);
            b.extend_from_slice(GGUF_MAGIC);
            b.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
            b.extend_from_slice(&1_u64.to_le_bytes());
            b.extend_from_slice(&0_u64.to_le_bytes());
            b.extend_from_slice(&2_u64.to_le_bytes());
            b.extend_from_slice(b"w0");
            b.extend_from_slice(&1_u32.to_le_bytes());
            b.extend_from_slice(&4_u64.to_le_bytes());
            if *bad_offset {
                b.extend_from_slice(&0_u32.to_le_bytes());
                b.extend_from_slice(&(u64::MAX - 7).to_le_bytes());
            } else {
                b.extend_from_slice(&999_u32.to_le_bytes());
                b.extend_from_slice(&0_u64.to_le_bytes());
            }
            (b, false)
        }
    };
    if spec.truncate_sel % 5 == 1 && buf.len() > 6 {
        let cut = usize::from(spec.truncate_sel) % buf.len();
        buf.truncate(cut);
        is_valid = false;
    }
    (buf, is_valid)
}

fn classify_error_bucket(msg: &str) -> usize {
    if msg.contains("Header length") || msg.contains("smaller than 8") {
        1
    } else if msg.contains("offset") || msg.contains("bounds") || msg.contains("exceeds") {
        2
    } else if msg.contains("overlap") {
        3
    } else if msg.contains("dtype") || msg.contains("ggml_type") || msg.contains("value type") {
        4
    } else if msg.contains("version") || msg.contains("magic") {
        5
    } else if msg.contains("nesting") || msg.contains("capacity") {
        6
    } else {
        7
    }
}

fn evaluate_safetensors_bytes(
    bytes: &[u8],
    expect_valid: Option<bool>,
    malformed_rejected: &mut usize,
    valid_parsed: &mut usize,
    max_rss_delta: &mut u64,
    cov: &CoverageRecorder,
) {
    let rss_before = current_peak_rss_bytes();
    let header_res = Header::parse(bytes, bytes.len());
    let st_res = SafeTensors::from_bytes(bytes);
    let rss_after = current_peak_rss_bytes();
    let delta = rss_after.saturating_sub(rss_before);
    *max_rss_delta = (*max_rss_delta).max(delta);
    assert!(
        delta < MAX_MALFORMED_PARSE_RSS_DELTA_BYTES,
        "SafeTensors header parse RSS delta {delta} B exceeded 64 MiB bound"
    );

    match (header_res, st_res) {
        (Ok(hdr), Ok(st)) => {
            cov.record_branch(1, 0);
            cov.record_value_bucket(
                2,
                match u64::try_from(hdr.tensor_infos.len()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                },
            );
            assert_eq!(st.header().tensor_infos.len(), hdr.tensor_infos.len());
            if let Some(expected) = expect_valid {
                assert!(
                    expected,
                    "malformed SafeTensors spec unexpectedly parsed as valid"
                );
            }
            *valid_parsed = valid_parsed.saturating_add(1);
        }
        (Err(err), _) | (_, Err(err)) => {
            let bucket = classify_error_bucket(&err.to_string());
            cov.record_branch(1, bucket);
            if let Some(expected) = expect_valid {
                assert!(!expected, "valid SafeTensors baseline failed: {err}");
            }
            *malformed_rejected = malformed_rejected.saturating_add(1);
        }
    }
}

fn evaluate_gguf_bytes(
    bytes: &[u8],
    expect_valid: Option<bool>,
    malformed_rejected: &mut usize,
    valid_parsed: &mut usize,
    max_rss_delta: &mut u64,
    cov: &CoverageRecorder,
) {
    let rss_before = current_peak_rss_bytes();
    let source = Arc::new(SliceSource::from_slice(bytes));
    let gguf_res = GgufMappedStore::from_source(source);
    let rss_after = current_peak_rss_bytes();
    let delta = rss_after.saturating_sub(rss_before);
    *max_rss_delta = (*max_rss_delta).max(delta);
    assert!(
        delta < MAX_MALFORMED_PARSE_RSS_DELTA_BYTES,
        "GGUF header parse RSS delta {delta} B exceeded 64 MiB bound"
    );

    match gguf_res {
        Ok(_store) => {
            cov.record_branch(10, 0);
            if let Some(expected) = expect_valid {
                assert!(expected, "malformed GGUF spec unexpectedly parsed as valid");
            }
            *valid_parsed = valid_parsed.saturating_add(1);
        }
        Err(err) => {
            let bucket = classify_error_bucket(&err.to_string());
            cov.record_branch(10, bucket);
            if let Some(expected) = expect_valid {
                assert!(!expected, "valid GGUF v3 baseline failed: {err}");
            }
            *malformed_rejected = malformed_rejected.saturating_add(1);
        }
    }
}

/// Run the `safetensors_gguf_header_fuzz` campaign (`Autarkie` typed header mutations + `Havoc`
/// byte mutations + `MaxMapFeedback`).
///
/// # Errors
/// Returns an error if `LibAFL` campaign initialization or execution fails.
///
/// # Panics
/// Panics if any malformed header panics, allocates `>= 64 MiB`, or violates validation bounds.
pub fn run_safetensors_gguf_header_fuzz(
    seed: u64,
    iterations: usize,
) -> Result<SafetensorsGgufFuzzReport, Box<dyn std::error::Error>> {
    let half_iters = iterations.div_euclid(2).max(16);
    let second_iters = iterations.saturating_sub(half_iters).max(16);

    let mut malformed_headers_rejected = 0usize;
    let mut valid_headers_parsed = 0usize;
    let mut max_observed_rss_delta_bytes = 0_u64;

    let autarkie_growth = run_autarkie_campaign::<CombinedHeaderSpec, _>(
        seed,
        half_iters,
        |spec: &CombinedHeaderSpec, cov: &CoverageRecorder| {
            match spec {
                CombinedHeaderSpec::SafeTensors(st_spec) => {
                    let (bytes, is_valid) = encode_safetensors_spec(st_spec);
                    evaluate_safetensors_bytes(
                        &bytes,
                        Some(is_valid),
                        &mut malformed_headers_rejected,
                        &mut valid_headers_parsed,
                        &mut max_observed_rss_delta_bytes,
                        cov,
                    );
                }
                CombinedHeaderSpec::Gguf(gguf_spec) => {
                    let (bytes, is_valid) = encode_gguf_spec(gguf_spec);
                    evaluate_gguf_bytes(
                        &bytes,
                        Some(is_valid),
                        &mut malformed_headers_rejected,
                        &mut valid_headers_parsed,
                        &mut max_observed_rss_delta_bytes,
                        cov,
                    );
                }
            }
            ExitKind::Ok
        },
    )?;

    let (valid_st_seed, _) = encode_safetensors_spec(&AutarkieSafeTensorsHeaderSpec {
        anomaly: SafeTensorsAnomalyKind::ValidF32,
        payload_pad: 0,
    });
    let valid_gguf_seed = build_valid_gguf_seed();

    let havoc_growth = run_coverage_guided_bytes_campaign(
        seed ^ 0x5AFE_660F_182A_u64,
        vec![
            BytesInput::new(valid_st_seed),
            BytesInput::new(valid_gguf_seed),
        ],
        second_iters,
        |input: &BytesInput, cov: &CoverageRecorder| {
            let raw = input.as_ref();
            evaluate_safetensors_bytes(
                raw,
                None,
                &mut malformed_headers_rejected,
                &mut valid_headers_parsed,
                &mut max_observed_rss_delta_bytes,
                cov,
            );
            evaluate_gguf_bytes(
                raw,
                None,
                &mut malformed_headers_rejected,
                &mut valid_headers_parsed,
                &mut max_observed_rss_delta_bytes,
                cov,
            );
            ExitKind::Ok
        },
    )?;

    {
        let _assert_guard = acquire_non_inproc_test_guard();
        assert!(autarkie_growth.nonzero_map_edges > 0);
        assert!(havoc_growth.nonzero_map_edges > 0);
        assert!(
            autarkie_growth.corpus_grew(),
            "Autarkie header campaign must grow corpus: {autarkie_growth:?}"
        );
        assert!(
            havoc_growth.corpus_grew(),
            "Havoc header campaign must grow corpus: {havoc_growth:?}"
        );
        assert!(malformed_headers_rejected > 0);
        assert!(valid_headers_parsed > 0);
        assert!(max_observed_rss_delta_bytes < MAX_MALFORMED_PARSE_RSS_DELTA_BYTES);
    }

    Ok(SafetensorsGgufFuzzReport {
        autarkie_growth,
        havoc_growth,
        malformed_headers_rejected,
        valid_headers_parsed,
        max_observed_rss_delta_bytes,
    })
}
