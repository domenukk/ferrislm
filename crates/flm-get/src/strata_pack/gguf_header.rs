//! Zero-`mmap` GGUF v2/v3 header metadata and tensor-geometry inspector (`L191.A`, `L194.C`).

use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    fs::File,
    io::{BufReader, Read, Seek},
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::SystemTime,
};

use serde::{Deserialize, Serialize};

const GGUF_HDR_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_HDR_MIN_VER: u32 = 2;
const GGUF_HDR_MAX_VER: u32 = 3;
const GGUF_HDR_BUF_BYTES: usize = 64 * 1024;
const GGUF_HDR_MAX_TENSORS: u64 = 1_048_576;
const GGUF_HDR_MAX_KVS: u64 = 262_144;
const GGUF_HDR_MAX_STR_BYTES: u64 = 16 * 1024 * 1024;
const GGUF_HDR_MAX_ARR_LEN: u64 = 4_194_304;
const GGUF_HDR_MAX_DIMS: u32 = 4;
const MAX_GGUF_HEADER_CACHE_ENTRIES: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct GgufHeaderCacheKey {
    path: PathBuf,
    file_len: u64,
    modified: Option<SystemTime>,
}

#[derive(Debug, Default)]
struct BoundedGgufHeaderCache {
    order: VecDeque<GgufHeaderCacheKey>,
    entries: HashMap<GgufHeaderCacheKey, Option<GgufHeaderSummary>>,
}

enum GgufHeaderCacheLookup {
    Hit(Option<GgufHeaderSummary>),
    Miss,
}

impl BoundedGgufHeaderCache {
    fn get(&self, key: &GgufHeaderCacheKey) -> GgufHeaderCacheLookup {
        match self.entries.get(key) {
            Some(entry) => GgufHeaderCacheLookup::Hit(entry.clone()),
            None => GgufHeaderCacheLookup::Miss,
        }
    }

    fn insert(&mut self, key: GgufHeaderCacheKey, value: Option<GgufHeaderSummary>) {
        if let Some(existing) = self.entries.get_mut(&key) {
            *existing = value;
            return;
        }
        while self.order.len() >= MAX_GGUF_HEADER_CACHE_ENTRIES {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            let removed = self.entries.remove(&oldest);
            tracing::trace!(
                evicted = removed.is_some(),
                "evicted oldest GGUF header cache entry"
            );
        }
        self.order.push_back(key.clone());
        let prev = self.entries.insert(key, value);
        tracing::trace!(replaced = prev.is_some(), "cached GGUF header summary");
    }
}

fn gguf_header_cache() -> &'static Mutex<BoundedGgufHeaderCache> {
    static CACHE: OnceLock<Mutex<BoundedGgufHeaderCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BoundedGgufHeaderCache::default()))
}

#[cfg(test)]
static TEST_GGUF_HEADER_PARSE_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Lightweight structural metadata extracted from a GGUF v2/v3 file header without `mmap` (`L191.A`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufHeaderSummary {
    /// `general.architecture` metadata string (e.g. `"qwen4exp"`, `"llama"`, `"gemma4"`).
    pub architecture: Option<String>,
    /// `<arch>.block_count` transformer layer count.
    pub layers: Option<usize>,
    /// `<arch>.context_length` maximum trained context length.
    pub max_context: Option<usize>,
    /// `<arch>.embedding_length` hidden size.
    pub n_embd: Option<usize>,
    /// `<arch>.expert_count` routed expert count per layer.
    pub n_experts: Option<usize>,
    /// `<arch>.expert_used_count` active routed experts per token.
    pub n_experts_active: Option<usize>,
    /// `<arch>.expert_feed_forward_length` routed expert intermediate size.
    pub expert_ff: Option<usize>,
    /// Sum of tensor element counts declared in the GGUF tensor table.
    pub params_total: u64,
    /// Active tensor element count per token (`< params_total` when MoE expert tensors exist).
    pub params_active: u64,
    /// Dominant tensor quantization label (e.g. `"Q4_K"`, `"Q8_0"`, `"Q3_K"`, `"BF16"`).
    pub dominant_quant: Option<String>,
}

#[derive(Debug, Clone)]
enum LightGgufMeta {
    Str(String),
    U64(u64),
    Ignored,
}

fn read_le_arr<const N: usize, R: Read>(r: &mut R) -> Option<[u8; N]> {
    let mut b = [0u8; N];
    if let Err(err) = r.read_exact(&mut b) {
        tracing::trace!(error = %err, "short read while probing GGUF header");
        return None;
    }
    Some(b)
}

fn read_gguf_str<R: Read>(r: &mut R) -> Option<String> {
    let len = u64::from_le_bytes(read_le_arr::<8, _>(r)?);
    let Ok(len_usize) = usize::try_from(len) else {
        return None;
    };
    if len > GGUF_HDR_MAX_STR_BYTES {
        return None;
    }
    let mut buf = vec![0u8; len_usize];
    if let Err(err) = r.read_exact(&mut buf) {
        tracing::trace!(error = %err, "short read on GGUF string");
        return None;
    }
    match String::from_utf8(buf) {
        Ok(s) => Some(s),
        Err(err) => {
            tracing::trace!(error = %err, "non-UTF8 string in GGUF header");
            None
        }
    }
}

const fn gguf_scalar_bytes(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn seek_forward<R: Read + Seek>(r: &mut BufReader<R>, bytes: u64) -> Option<()> {
    let Ok(delta) = i64::try_from(bytes) else {
        return None;
    };
    if let Err(err) = r.seek_relative(delta) {
        tracing::trace!(error = %err, "seek_relative failed while probing GGUF header");
        return None;
    }
    Some(())
}

fn skip_gguf_val<R: Read + Seek>(r: &mut BufReader<R>, vtype: u32, depth: u32) -> Option<()> {
    if depth > 4 {
        return None;
    }
    if let Some(sz) = gguf_scalar_bytes(vtype) {
        return seek_forward(r, sz);
    }
    match vtype {
        8 => {
            let len = u64::from_le_bytes(read_le_arr::<8, _>(r)?);
            (len <= GGUF_HDR_MAX_STR_BYTES).then_some(())?;
            seek_forward(r, len)
        }
        9 => {
            let elem_t = u32::from_le_bytes(read_le_arr::<4, _>(r)?);
            let count = u64::from_le_bytes(read_le_arr::<8, _>(r)?);
            (count <= GGUF_HDR_MAX_ARR_LEN).then_some(())?;
            if let Some(esz) = gguf_scalar_bytes(elem_t) {
                seek_forward(r, count.checked_mul(esz)?)
            } else {
                for _ in 0..count {
                    skip_gguf_val(r, elem_t, depth + 1)?;
                }
                Some(())
            }
        }
        _ => None,
    }
}

fn read_gguf_meta<R: Read + Seek>(r: &mut BufReader<R>, vtype: u32) -> Option<LightGgufMeta> {
    if vtype == 8 {
        return Some(LightGgufMeta::Str(read_gguf_str(r)?));
    }
    if matches!(vtype, 6 | 7 | 9 | 12) {
        return skip_gguf_val(r, vtype, 0).map(|()| LightGgufMeta::Ignored);
    }
    let mut raw = [0u8; 8];
    let (width, signed) = match vtype {
        0 => (1usize, false),
        1 => (1, true),
        2 => (2, false),
        3 => (2, true),
        4 => (4, false),
        5 => (4, true),
        10 => (8, false),
        11 => (8, true),
        _ => return None,
    };
    if let Err(err) = r.read_exact(raw.get_mut(..width)?) {
        tracing::trace!(error = %err, "short read on GGUF scalar metadata");
        return None;
    }
    let mag = u64::from_le_bytes(raw);
    if signed && (mag & (1u64 << (width * 8 - 1))) != 0 {
        Some(LightGgufMeta::Ignored)
    } else {
        Some(LightGgufMeta::U64(mag))
    }
}

/// `GGML` quantization type discriminant for OCP Microscaling 4-bit FP (`MXFP4`, `32` elements
/// per `17`-byte block = `4.25` bits/weight).
pub const GGML_TYPE_MXFP4: u32 = 39;
/// Element count per `GGML_TYPE_MXFP4` block (`32` E2M1 nibbles sharing one E8M0 scale byte).
pub const GGML_MXFP4_BLOCK_ELEMS: u64 = 32;
/// Encoded byte width per `GGML_TYPE_MXFP4` block (`1` E8M0 scale byte + `16` packed bytes = `17` bytes).
pub const GGML_MXFP4_BLOCK_BYTES: u64 = 17;

const GGML_QUANT_CODES_WS: &str = "0:F32 1:F16 2:Q4_0 3:Q4_1 6:Q5_0 7:Q5_1 8:Q8_0 9:Q8_1 \
    10:Q2_K 11:Q3_K 12:Q4_K 13:Q5_K 14:Q6_K 16:IQ2_XXS 17:IQ2_XS 18:IQ3_XXS 19:IQ1_S \
    20:IQ4_NL 21:IQ3_S 22:IQ2_S 23:IQ4_XS 24:FP8 30:BF16 34:TQ1_0 35:TQ2_0 39:MXFP4 40:NVFP4";

/// Maps a raw `ggml_type` discriminant to its canonical quantization label (e.g. `39` -> `"MXFP4"`).
#[must_use]
pub fn ggml_quant_code_label(ggml_type: u32) -> Option<&'static str> {
    let target = ggml_type.to_string();
    GGML_QUANT_CODES_WS
        .split_ascii_whitespace()
        .find_map(|pair| {
            let (code, label) = pair.split_once(':')?;
            (code == target).then_some(label)
        })
}

/// Computes the exact byte footprint for `numel` weights stored as `GGML_TYPE_MXFP4` (`4.25` bpw).
#[must_use]
pub const fn ggml_mxfp4_byte_len(numel: u64) -> u64 {
    numel
        .div_ceil(GGML_MXFP4_BLOCK_ELEMS)
        .saturating_mul(GGML_MXFP4_BLOCK_BYTES)
}

/// Inspect a local `.gguf` file header without `mmap` (`L191.A`, `L194.C`).
///
/// Extracts architecture, layer/context geometry, parameter counts, and dominant quantization,
/// caching results by `(path, file_len, mtime)` in a bounded process-wide table.
#[must_use]
pub fn inspect_gguf_header_summary(path: &Path) -> Option<GgufHeaderSummary> {
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "gguf metadata unavailable");
            return None;
        }
    };
    let modified = match meta.modified() {
        Ok(ts) => Some(ts),
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "gguf mtime unavailable");
            None
        }
    };
    let cache_key = GgufHeaderCacheKey {
        path: path.to_path_buf(),
        file_len: meta.len(),
        modified,
    };
    {
        let guard = gguf_header_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let GgufHeaderCacheLookup::Hit(cached) = guard.get(&cache_key) {
            return cached;
        }
    }
    let parsed = parse_gguf_header_summary(path);
    {
        let mut guard = gguf_header_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(cache_key, parsed.clone());
    }
    parsed
}

fn parse_gguf_header_summary(path: &Path) -> Option<GgufHeaderSummary> {
    #[cfg(test)]
    TEST_GGUF_HEADER_PARSE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let Ok(file) = File::open(path) else {
        return None;
    };
    let mut r = BufReader::with_capacity(GGUF_HDR_BUF_BYTES, file);
    if &read_le_arr::<4, _>(&mut r)? != GGUF_HDR_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(read_le_arr::<4, _>(&mut r)?);
    if !(GGUF_HDR_MIN_VER..=GGUF_HDR_MAX_VER).contains(&version) {
        return None;
    }
    let n_tensors = u64::from_le_bytes(read_le_arr::<8, _>(&mut r)?);
    let n_kv = u64::from_le_bytes(read_le_arr::<8, _>(&mut r)?);
    if n_tensors > GGUF_HDR_MAX_TENSORS || n_kv > GGUF_HDR_MAX_KVS {
        return None;
    }

    let mut kv_map: BTreeMap<String, LightGgufMeta> = BTreeMap::new();
    for _ in 0..n_kv {
        let key = read_gguf_str(&mut r)?;
        let vtype = u32::from_le_bytes(read_le_arr::<4, _>(&mut r)?);
        let val = read_gguf_meta(&mut r, vtype)?;
        if !matches!(val, LightGgufMeta::Ignored) {
            kv_map.insert(key, val);
        }
    }

    let mut non_expert_elems = 0u64;
    let mut expert_elems = 0u64;
    let mut elems_by_type: BTreeMap<u32, u64> = BTreeMap::new();
    for _ in 0..n_tensors {
        let name = read_gguf_str(&mut r)?;
        let n_dims = u32::from_le_bytes(read_le_arr::<4, _>(&mut r)?);
        if n_dims == 0 || n_dims > GGUF_HDR_MAX_DIMS {
            return None;
        }
        let mut numel = 1u64;
        for _ in 0..n_dims {
            numel = numel.saturating_mul(u64::from_le_bytes(read_le_arr::<8, _>(&mut r)?));
        }
        let ggml_type = u32::from_le_bytes(read_le_arr::<4, _>(&mut r)?);
        let _rel_offset = u64::from_le_bytes(read_le_arr::<8, _>(&mut r)?);
        if name.contains("ffn_gate_exps")
            || name.contains("ffn_up_exps")
            || name.contains("ffn_down_exps")
            || name.contains(".experts.")
        {
            expert_elems = expert_elems.saturating_add(numel);
        } else {
            non_expert_elems = non_expert_elems.saturating_add(numel);
        }
        if n_dims >= 2 {
            let acc = elems_by_type.entry(ggml_type).or_insert(0);
            *acc = acc.saturating_add(numel);
        }
    }

    let architecture = match kv_map.get("general.architecture") {
        Some(LightGgufMeta::Str(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
        _ => None,
    };
    let get_arch_usize = |suffix: &str| -> Option<usize> {
        let arch = architecture.as_deref()?;
        let Some(LightGgufMeta::U64(v)) = kv_map.get(&format!("{arch}.{suffix}")) else {
            return None;
        };
        let Ok(n) = usize::try_from(*v) else {
            return None;
        };
        (n > 0).then_some(n)
    };

    let layers = get_arch_usize("block_count");
    let max_context = get_arch_usize("context_length");
    let n_embd = get_arch_usize("embedding_length");
    let n_experts = get_arch_usize("expert_count");
    let n_experts_active = get_arch_usize("expert_used_count");
    let expert_ff = get_arch_usize("expert_feed_forward_length");

    let params_total = non_expert_elems.saturating_add(expert_elems);
    let params_active = if expert_elems > 0 {
        let n_exp = n_experts.unwrap_or(8).max(1) as u64;
        let top_k = n_experts_active.unwrap_or(2).max(1) as u64;
        non_expert_elems.saturating_add(
            expert_elems
                .saturating_mul(top_k.min(n_exp))
                .div_euclid(n_exp),
        )
    } else {
        params_total
    };
    let dominant_quant = elems_by_type
        .into_iter()
        .filter_map(|(t, cnt)| ggml_quant_code_label(t).map(|lbl| (lbl, cnt)))
        .max_by_key(|&(_, cnt)| cnt)
        .map(|(lbl, _)| lbl.to_owned());

    Some(GgufHeaderSummary {
        architecture,
        layers,
        max_context,
        n_embd,
        n_experts,
        n_experts_active,
        expert_ff,
        params_total,
        params_active,
        dominant_quant,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::*;

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_synthetic_gguf_v3_with_type(
        layers: u32,
        vocab_tokens: usize,
        ggml_type: u32,
        trailing_pad: usize,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_HDR_MAGIC);
        buf.extend_from_slice(&3_u32.to_le_bytes());
        // 1 tensor, 4 KV pairs
        buf.extend_from_slice(&1_u64.to_le_bytes());
        buf.extend_from_slice(&4_u64.to_le_bytes());

        // KV 1: general.architecture = "llama" (vtype 8 = string)
        push_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8_u32.to_le_bytes());
        push_gguf_str(&mut buf, "llama");

        // KV 2: tokenizer.ggml.tokens = string array (vtype 9 = array, elem_t 8 = string)
        push_gguf_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9_u32.to_le_bytes());
        buf.extend_from_slice(&8_u32.to_le_bytes());
        buf.extend_from_slice(&(vocab_tokens as u64).to_le_bytes());
        for idx in 0..vocab_tokens {
            let tok = format!("tok_{idx:05}");
            push_gguf_str(&mut buf, &tok);
        }

        // KV 3: llama.block_count = layers (vtype 4 = u32)
        push_gguf_str(&mut buf, "llama.block_count");
        buf.extend_from_slice(&4_u32.to_le_bytes());
        buf.extend_from_slice(&layers.to_le_bytes());

        // KV 4: llama.context_length = 8192 (vtype 4 = u32)
        push_gguf_str(&mut buf, "llama.context_length");
        buf.extend_from_slice(&4_u32.to_le_bytes());
        buf.extend_from_slice(&8_192_u32.to_le_bytes());

        // Tensor 1: blk.0.attn_q.weight [128, 128], requested ggml_type
        push_gguf_str(&mut buf, "blk.0.attn_q.weight");
        buf.extend_from_slice(&2_u32.to_le_bytes());
        buf.extend_from_slice(&128_u64.to_le_bytes());
        buf.extend_from_slice(&128_u64.to_le_bytes());
        buf.extend_from_slice(&ggml_type.to_le_bytes());
        buf.extend_from_slice(&0_u64.to_le_bytes());

        buf.resize(buf.len().saturating_add(trailing_pad), 0);
        buf
    }

    fn build_synthetic_gguf_v3(layers: u32, vocab_tokens: usize, trailing_pad: usize) -> Vec<u8> {
        build_synthetic_gguf_v3_with_type(layers, vocab_tokens, 12, trailing_pad)
    }

    #[test]
    fn test_gguf_header_seek_relative_cache_hit_and_invalidation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gguf_path = dir.path().join("cached_probe.gguf");

        let bytes_v1 = build_synthetic_gguf_v3(32, 4_096, 0);
        std::fs::write(&gguf_path, &bytes_v1).expect("write v1 gguf");

        let parses_before = TEST_GGUF_HEADER_PARSE_COUNT.load(Ordering::Relaxed);
        let first = inspect_gguf_header_summary(&gguf_path).expect("parse v1 gguf");
        let parses_after_first = TEST_GGUF_HEADER_PARSE_COUNT.load(Ordering::Relaxed);
        assert_eq!(first.architecture.as_deref(), Some("llama"));
        assert_eq!(first.layers, Some(32));
        assert_eq!(first.max_context, Some(8_192));
        assert_eq!(first.params_total, 16_384);
        assert_eq!(first.dominant_quant.as_deref(), Some("Q4_K"));
        assert_eq!(parses_after_first, parses_before + 1);

        // Second call on unmodified file MUST hit the bounded cache without re-parsing!
        let second = inspect_gguf_header_summary(&gguf_path).expect("cached v1 gguf");
        let parses_after_second = TEST_GGUF_HEADER_PARSE_COUNT.load(Ordering::Relaxed);
        assert_eq!(second, first);
        assert_eq!(
            parses_after_second, parses_after_first,
            "second inspect_gguf_header_summary on identical (path, len, mtime) must hit cache"
        );

        // Changing file length + metadata MUST invalidate cache and return updated summary.
        let bytes_v2 = build_synthetic_gguf_v3(48, 4_096, 64);
        assert_ne!(bytes_v1.len(), bytes_v2.len());
        std::fs::write(&gguf_path, &bytes_v2).expect("write v2 gguf");

        let updated = inspect_gguf_header_summary(&gguf_path).expect("parse v2 gguf");
        let parses_after_update = TEST_GGUF_HEADER_PARSE_COUNT.load(Ordering::Relaxed);
        assert_eq!(updated.layers, Some(48));
        assert_eq!(
            parses_after_update,
            parses_after_second + 1,
            "file len/mtime change must invalidate cached GGUF header summary"
        );
    }

    #[test]
    fn test_gguf_header_cache_enforces_bounded_capacity() {
        let mut cache = BoundedGgufHeaderCache::default();
        for idx in 0..(MAX_GGUF_HEADER_CACHE_ENTRIES + 32) {
            let key = GgufHeaderCacheKey {
                path: PathBuf::from(format!("synthetic_model_{idx}.gguf")),
                file_len: idx as u64,
                modified: None,
            };
            cache.insert(key, None);
        }
        assert_eq!(cache.entries.len(), MAX_GGUF_HEADER_CACHE_ENTRIES);
        assert_eq!(cache.order.len(), MAX_GGUF_HEADER_CACHE_ENTRIES);
    }

    #[test]
    fn test_gguf_header_recognizes_ggml_type_mxfp4_39_and_block_geometry() {
        assert_eq!(GGML_TYPE_MXFP4, 39);
        assert_eq!(GGML_MXFP4_BLOCK_ELEMS, 32);
        assert_eq!(GGML_MXFP4_BLOCK_BYTES, 17);
        assert_eq!(ggml_quant_code_label(GGML_TYPE_MXFP4), Some("MXFP4"));
        assert_eq!(ggml_mxfp4_byte_len(32), 17);
        assert_eq!(ggml_mxfp4_byte_len(16_384), 8_704);

        let dir = tempfile::tempdir().expect("tempdir");
        let gguf_path = dir.path().join("gpt_oss_mxfp4.gguf");
        let bytes = build_synthetic_gguf_v3_with_type(24, 64, GGML_TYPE_MXFP4, 0);
        std::fs::write(&gguf_path, &bytes).expect("write mxfp4 gguf");

        let summary = inspect_gguf_header_summary(&gguf_path).expect("parse mxfp4 gguf");
        assert_eq!(summary.dominant_quant.as_deref(), Some("MXFP4"));
        assert_eq!(summary.layers, Some(24));
        assert_eq!(summary.params_total, 16_384);
    }
}
