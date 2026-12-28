//! Hardened safetensors header parsing and bounds checking.

use std::collections::{BTreeMap, BTreeSet};

use flm_common::{DType, Error, Result, Shape, TensorDesc};
use serde::Deserialize;

/// Maximum allowed header size in bytes to prevent denial-of-service on untrusted files.
pub const MAX_HEADER_BYTES: usize = 100 * 1024 * 1024; // 100 MiB

/// Prefix used in multimodal/conditional generation models (e.g. `Qwen3_5MoeForConditionalGeneration`)
/// that wrap language model weights inside `language_model.model.*`.
pub const MULTIMODAL_LANGUAGE_MODEL_PREFIX: &str = "language_model.";

/// Prefix used in upstream `HuggingFace` multimodal checkpoints (e.g. `Qwen3.5-VL`, `Qwen3.8`,
/// `Gemma-4`) that nest language model weights inside `model.language_model.*`.
pub const HF_MODEL_LANGUAGE_MODEL_PREFIX: &str = "model.language_model.";

/// Prefix used in `HuggingFace` `SmolVLM2` / `Idefics3` multimodal checkpoints that nest
/// language model weights inside `model.text_model.*`.
pub const HF_MODEL_TEXT_MODEL_PREFIX: &str = "model.text_model.";

/// Canonical language model tensor prefix (`model.`).
pub const CANONICAL_MODEL_PREFIX: &str = "model.";

/// MLX `switch_mlp` expert module name substring.
pub const MLX_SWITCH_MLP_SUBSTR: &str = ".mlp.switch_mlp.";

/// Canonical `HuggingFace` MoE expert module name substring.
pub const CANONICAL_EXPERTS_SUBSTR: &str = ".mlp.experts.";

/// Top-level Safetensors JSON header metadata key.
pub const HEADER_METADATA_KEY: &str = "__metadata__";

/// Raw tensor metadata deserialized from JSON.
#[derive(Debug, Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: (u64, u64),
}

/// 64-bit tensor metadata descriptor supporting multi-gigabyte checkpoints (`>= 4 GiB`) on 32-bit `wasm32` targets.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct TensorInfo {
    /// Name of the tensor (e.g. `model.layers.1.mlp.experts.gate_proj.weight`).
    pub name: String,
    /// Element data type.
    pub dtype: DType,
    /// Dimensions of the tensor.
    pub shape: Shape,
    /// 64-bit byte offsets `[begin, end)` within the payload or virtual shard space.
    pub data_offsets: (u64, u64),
}

impl TensorInfo {
    /// Create a new 64-bit tensor metadata descriptor.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        dtype: DType,
        shape: Shape,
        data_offsets: (u64, u64),
    ) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape,
            data_offsets,
        }
    }

    /// Returns the 64-bit byte length of the tensor payload slice (`end - begin`).
    #[must_use]
    pub const fn byte_size_u64(&self) -> u64 {
        self.data_offsets.1.saturating_sub(self.data_offsets.0)
    }

    /// Returns the byte length of the tensor payload slice as `usize`.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the individual tensor's byte length exceeds `usize`.
    pub fn byte_size(&self) -> Result<usize> {
        usize::try_from(self.byte_size_u64()).map_err(|err| {
            Error::Tensor(format!(
                "Tensor '{}' byte size {} exceeds host usize: {err}",
                self.name,
                self.byte_size_u64()
            ))
        })
    }

    /// Returns the 64-bit byte range `[begin..end)` of this tensor within the payload.
    #[must_use]
    pub const fn data_range_u64(&self) -> std::ops::Range<u64> {
        self.data_offsets.0..self.data_offsets.1
    }

    /// Convert to a `TensorDesc` (clamping offsets above `usize::MAX` on 32-bit targets while
    /// preserving exact `(usize, usize)` offsets on 64-bit targets or `< 4 GiB` ranges).
    #[must_use]
    pub fn to_tensor_desc(&self) -> TensorDesc {
        let begin_usize = match usize::try_from(self.data_offsets.0) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, offset = self.data_offsets.0, "tensor begin offset exceeds usize::MAX; clamping");
                usize::MAX
            }
        };
        let end_usize = match usize::try_from(self.data_offsets.1) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, offset = self.data_offsets.1, "tensor end offset exceeds usize::MAX; clamping");
                usize::MAX
            }
        };
        TensorDesc::new(
            self.name.clone(),
            self.dtype,
            self.shape,
            (begin_usize, end_usize),
        )
    }
}

/// Parsed and hardened safetensors header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    /// Optional metadata key-value pairs (`__metadata__`).
    pub metadata: BTreeMap<String, String>,
    /// Tensor descriptors indexed by tensor name.
    pub tensors: BTreeMap<String, TensorDesc>,
    /// 64-bit tensor descriptors indexed by tensor name (`>= 4 GiB` safe on `wasm32`).
    pub tensor_infos: BTreeMap<String, TensorInfo>,
    /// Length of the header JSON in bytes.
    pub header_len: usize,
    /// Byte offset in the file where tensor payload starts (8 + `header_len`).
    pub payload_base: usize,
    /// 64-bit byte offset in the file where tensor payload starts (8 + `header_len`).
    pub payload_base_u64: u64,
    /// Names in `tensors` / `tensor_infos` that the file does not declare (see [`Self::is_alias`]).
    pub(crate) aliases: BTreeSet<String>,
}

impl Header {
    /// Parse and strictly validate a safetensors header from raw file bytes.
    ///
    /// # Arguments
    /// * `bytes` - The full file bytes (or a slice containing at least 8 + `header_len` bytes).
    /// * `total_file_len` - The total size of the file in bytes (for payload bounds checking).
    ///
    /// # Errors
    /// Returns `Error::Header` if:
    /// - File is smaller than 8 bytes.
    /// - Header length prefix exceeds file length or `MAX_HEADER_BYTES`.
    /// - Header JSON is invalid or contains unexpected structures.
    /// - Any tensor's `data_offsets` exceeds total file length or has `begin > end`.
    /// - Any tensor's declared byte size doesn't match `shape.numel * dtype.size_bytes`.
    /// - Any non-empty tensor byte ranges overlap.
    pub fn parse(bytes: &[u8], total_file_len: usize) -> Result<Self> {
        let len_u64 = u64::try_from(total_file_len)
            .map_err(|err| Error::Header(format!("File length conversion failed: {err}")))?;
        Self::parse_with_u64_len(bytes, len_u64)
    }

    /// Parse and strictly validate a safetensors header from raw file bytes using a 64-bit `total_file_len`.
    ///
    /// # Errors
    /// Returns `Error::Header` if validation fails.
    /// Parse and strictly validate a safetensors header from raw file bytes using a 64-bit `total_file_len`.
    ///
    /// # Errors
    /// Returns `Error::Header` if validation fails.
    pub fn parse_with_u64_len(bytes: &[u8], total_file_len: u64) -> Result<Self> {
        let (_header_len, payload_base, _payload_base_u64) =
            Self::parse_header_bounds(bytes, total_file_len)?;

        let header_json_bytes = bytes
            .get(8..payload_base)
            .ok_or_else(|| Error::Header("Payload base out of bounds".to_owned()))?;

        Self::from_raw_header_bytes(header_json_bytes, Some(total_file_len))
    }

    /// Parse and strictly validate a safetensors header from raw JSON bytes (without the 8-byte prefix).
    ///
    /// If `file_len` is provided (`Some`), offsets are checked against the total file size.
    ///
    /// # Errors
    /// Returns `Error::Header` if:
    /// - Header length exceeds `MAX_HEADER_BYTES`.
    /// - Payload base exceeds `file_len`.
    /// - Header JSON is invalid or contains unexpected structures.
    /// - Any tensor's `data_offsets` exceeds total file length or has `begin > end`.
    /// - Any tensor's declared byte size doesn't match `shape.numel * dtype.size_bytes`.
    /// - Any non-empty tensor byte ranges overlap.
    pub fn from_raw_header_bytes(raw_json: &[u8], file_len: Option<u64>) -> Result<Self> {
        let header_len = raw_json.len();
        if header_len > MAX_HEADER_BYTES {
            return Err(Error::Header(format!(
                "Header length {header_len} exceeds maximum allowed size {MAX_HEADER_BYTES}"
            )));
        }

        let payload_base = 8usize
            .checked_add(header_len)
            .ok_or_else(|| Error::Header("Header length causes offset overflow".to_owned()))?;
        let payload_base_u64 = u64::try_from(payload_base)
            .map_err(|err| Error::Header(format!("Payload base conversion failed: {err}")))?;

        if let Some(total_len) = file_len
            && payload_base_u64 > total_len
        {
            return Err(Error::Header(format!(
                "Header extends beyond file: header ends at {payload_base}, file size is {total_len}"
            )));
        }

        let raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(raw_json)
            .map_err(|e| Error::Header(format!("Invalid safetensors JSON header: {e}")))?;

        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut tensor_infos = BTreeMap::new();
        let mut intervals: Vec<(u64, u64, String)> = Vec::with_capacity(raw_map.len());

        for (name, val) in raw_map {
            if name == HEADER_METADATA_KEY {
                Self::parse_metadata(val, &mut metadata);
                continue;
            }

            let info = Self::parse_tensor_entry(&name, val, payload_base_u64, file_len)?;
            let (begin, end) = info.data_offsets;
            if end > begin {
                intervals.push((begin, end, name.clone()));
            }
            let desc = info.to_tensor_desc();
            tensor_infos.insert(name.clone(), info);
            tensors.insert(name, desc);
        }

        Self::validate_non_overlapping(&mut intervals)?;
        let aliases = Self::populate_all_aliases(&mut tensors, &mut tensor_infos);

        Ok(Self {
            metadata,
            tensors,
            tensor_infos,
            header_len,
            payload_base,
            payload_base_u64,
            aliases,
        })
    }

    /// Returns `true` if `name` was synthesized from another tensor rather than declared in the file.
    ///
    /// Aliases are inferred from one header, so in a single shard they can shadow a tensor that
    /// lives in another shard. Anything combining shards must let declared tensors win.
    #[must_use]
    pub fn is_alias(&self, name: &str) -> bool {
        self.aliases.contains(name)
    }

    /// Adds every alias to both maps and returns the names that were added.
    pub(crate) fn populate_all_aliases(
        tensors: &mut BTreeMap<String, TensorDesc>,
        tensor_infos: &mut BTreeMap<String, TensorInfo>,
    ) -> BTreeSet<String> {
        let declared: BTreeSet<String> = tensor_infos.keys().cloned().collect();
        Self::populate_aliases(tensors);
        Self::populate_info_aliases(tensor_infos);
        tensor_infos
            .keys()
            .filter(|name| !declared.contains(*name))
            .cloned()
            .collect()
    }

    /// Returns `true` if the payload base and all tensor start offsets in the file are aligned to `alignment` bytes.
    #[must_use]
    pub fn is_aligned_to(&self, alignment: usize) -> bool {
        let Ok(align_u64) = u64::try_from(alignment) else {
            return false;
        };
        if align_u64 == 0 {
            return false;
        }
        if !self.payload_base_u64.is_multiple_of(align_u64) {
            return false;
        }
        for info in self.tensor_infos.values() {
            let Some(abs_start) = self.payload_base_u64.checked_add(info.data_offsets.0) else {
                return false;
            };
            if !abs_start.is_multiple_of(align_u64) {
                return false;
            }
        }
        true
    }

    /// Returns the absolute 64-bit file byte range `[payload_base + begin, payload_base + end)`
    /// for the given tensor name, or `None` if not found or if offset arithmetic overflows.
    #[must_use]
    pub fn tensor_file_range(&self, name: &str) -> Option<std::ops::Range<u64>> {
        let info = self.tensor_infos.get(name)?;
        let start = self.payload_base_u64.checked_add(info.data_offsets.0)?;
        let end = self.payload_base_u64.checked_add(info.data_offsets.1)?;
        Some(start..end)
    }

    fn collect_alias_names(name: &str) -> Vec<String> {
        let mut aliases = Vec::new();
        for nested_prefix in [HF_MODEL_LANGUAGE_MODEL_PREFIX, HF_MODEL_TEXT_MODEL_PREFIX] {
            if let Some(rest) = name.strip_prefix(nested_prefix) {
                let canonical = format!("{CANONICAL_MODEL_PREFIX}{rest}");
                if canonical.contains(MLX_SWITCH_MLP_SUBSTR) {
                    aliases
                        .push(canonical.replace(MLX_SWITCH_MLP_SUBSTR, CANONICAL_EXPERTS_SUBSTR));
                }
                aliases.push(canonical);
            }
        }
        if let Some(stripped) = name.strip_prefix(MULTIMODAL_LANGUAGE_MODEL_PREFIX) {
            aliases.push(stripped.to_owned());
            if stripped.contains(MLX_SWITCH_MLP_SUBSTR) {
                aliases.push(stripped.replace(MLX_SWITCH_MLP_SUBSTR, CANONICAL_EXPERTS_SUBSTR));
            }
        }
        if name.contains(MLX_SWITCH_MLP_SUBSTR) {
            aliases.push(name.replace(MLX_SWITCH_MLP_SUBSTR, CANONICAL_EXPERTS_SUBSTR));
        }
        aliases
    }

    /// Populate canonical aliases for multimodal (`model.language_model.*`, `model.text_model.*`,
    /// `language_model.*`) and MLX (`switch_mlp`) tensor names when the canonical name is not already present.
    pub fn populate_aliases(tensors: &mut BTreeMap<String, TensorDesc>) {
        let mut new_aliases = Vec::new();
        for (name, base_desc) in tensors.iter() {
            for alias in Self::collect_alias_names(name) {
                new_aliases.push((alias, base_desc.clone()));
            }
        }
        for (alias, mut desc) in new_aliases {
            tensors.entry(alias.clone()).or_insert_with(|| {
                desc.name = alias;
                desc
            });
        }
        Self::populate_kv_shared_aliases(tensors);
    }

    /// Populate canonical aliases for 64-bit [`TensorInfo`] descriptors.
    pub fn populate_info_aliases(tensor_infos: &mut BTreeMap<String, TensorInfo>) {
        let mut new_aliases = Vec::new();
        for (name, base_info) in tensor_infos.iter() {
            for alias in Self::collect_alias_names(name) {
                new_aliases.push((alias, base_info.clone()));
            }
        }
        for (alias, mut info) in new_aliases {
            tensor_infos.entry(alias.clone()).or_insert_with(|| {
                info.name = alias;
                info
            });
        }
        Self::populate_kv_shared_info_aliases(tensor_infos);
    }

    fn parse_self_attn_q_proj_layer(key: &str) -> Option<usize> {
        const LAYER_PREFIX: &str = "model.layers.";
        const Q_PROJ_SUFFIX: &str = ".self_attn.q_proj.weight";
        let rest = key.strip_prefix(LAYER_PREFIX)?;
        let layer_str = rest.strip_suffix(Q_PROJ_SUFFIX)?;
        match layer_str.parse::<usize>() {
            Ok(idx) => Some(idx),
            Err(err) => {
                tracing::trace!(key, error = %err, "ignoring non-numeric self_attn layer key");
                None
            }
        }
    }

    fn populate_kv_shared_map<V: Clone>(
        entries: &mut BTreeMap<String, V>,
        shape_of: impl Fn(&V) -> Shape,
        set_name: impl Fn(&mut V, &String),
    ) {
        const KV_SHARED_SUFFIXES: &[&str] = &[
            "k_proj.weight",
            "k_proj.scales",
            "k_proj.biases",
            "v_proj.weight",
            "v_proj.scales",
            "v_proj.biases",
            "k_norm.weight",
        ];
        let mut layers: Vec<usize> = entries
            .keys()
            .filter_map(|k| Self::parse_self_attn_q_proj_layer(k))
            .collect();
        layers.sort_unstable();
        layers.dedup();

        let mut donors: Vec<(usize, Shape)> = Vec::new();
        for l in layers {
            let q_key = format!("model.layers.{l}.self_attn.q_proj.weight");
            let k_key = format!("model.layers.{l}.self_attn.k_proj.weight");
            let Some(q_shape) = entries.get(&q_key).map(&shape_of) else {
                continue;
            };
            if entries.contains_key(&k_key) {
                donors.push((l, q_shape));
            } else if let Some(&(donor, _)) =
                donors.iter().rev().find(|(_, d_shape)| *d_shape == q_shape)
            {
                for suffix in KV_SHARED_SUFFIXES {
                    let donor_key = format!("model.layers.{donor}.self_attn.{suffix}");
                    if let Some(mut cloned) = entries.get(&donor_key).cloned() {
                        let target_key = format!("model.layers.{l}.self_attn.{suffix}");
                        set_name(&mut cloned, &target_key);
                        entries.entry(target_key).or_insert(cloned);
                    }
                }
            }
        }
    }

    fn populate_kv_shared_aliases(tensors: &mut BTreeMap<String, TensorDesc>) {
        Self::populate_kv_shared_map(tensors, |d| d.shape, |d, target| d.name.clone_from(target));
    }

    fn populate_kv_shared_info_aliases(tensor_infos: &mut BTreeMap<String, TensorInfo>) {
        Self::populate_kv_shared_map(
            tensor_infos,
            |info| info.shape,
            |info, target| info.name.clone_from(target),
        );
    }

    fn parse_header_bounds(bytes: &[u8], total_file_len: u64) -> Result<(usize, usize, u64)> {
        let header_len_u64 = crate::SafetensorsHeaderPrefix::parse_prefix(bytes)?.header_json_len();

        let header_len = usize::try_from(header_len_u64).map_err(|err| {
            Error::Header(format!(
                "Header length {header_len_u64} overflows usize: {err}"
            ))
        })?;

        if header_len > MAX_HEADER_BYTES {
            return Err(Error::Header(format!(
                "Header length {header_len} exceeds maximum allowed size {MAX_HEADER_BYTES}"
            )));
        }

        let payload_base = 8usize
            .checked_add(header_len)
            .ok_or_else(|| Error::Header("Header length causes offset overflow".to_owned()))?;
        let payload_base_u64 = u64::try_from(payload_base)
            .map_err(|err| Error::Header(format!("Payload base conversion failed: {err}")))?;

        if payload_base_u64 > total_file_len {
            return Err(Error::Header(format!(
                "Header extends beyond file: header ends at {payload_base}, file size is {total_file_len}"
            )));
        }

        if bytes.len() < payload_base {
            return Err(Error::Header(format!(
                "Provided buffer ({} bytes) does not contain the full header ({} bytes)",
                bytes.len(),
                payload_base
            )));
        }

        Ok((header_len, payload_base, payload_base_u64))
    }

    fn parse_metadata(val: serde_json::Value, metadata: &mut BTreeMap<String, String>) {
        if let serde_json::Value::Object(map) = val {
            for (k, v) in map {
                if let serde_json::Value::String(s) = v {
                    if k == HEADER_METADATA_KEY
                        && let Ok(serde_json::Value::Object(inner_map)) =
                            serde_json::from_str::<serde_json::Value>(&s)
                    {
                        for (ik, iv) in inner_map {
                            match iv {
                                serde_json::Value::String(is) => {
                                    metadata.entry(ik).or_insert(is);
                                }
                                other => {
                                    metadata.entry(ik).or_insert_with(|| other.to_string());
                                }
                            }
                        }
                    }
                    metadata.insert(k, s);
                } else {
                    metadata.insert(k, v.to_string());
                }
            }
        }
    }

    fn parse_tensor_entry(
        name: &str,
        val: serde_json::Value,
        payload_base_u64: u64,
        total_file_len: Option<u64>,
    ) -> Result<TensorInfo> {
        let entry: RawTensorEntry = serde_json::from_value(val)
            .map_err(|e| Error::Header(format!("Malformed tensor entry for '{name}': {e}")))?;

        let dtype = DType::from_safetensors_str(&entry.dtype).ok_or_else(|| {
            Error::Header(format!(
                "Unsupported dtype '{}' for tensor '{name}'",
                entry.dtype
            ))
        })?;

        let shape = Shape::new(&entry.shape)
            .map_err(|e| Error::Header(format!("Invalid shape for tensor '{name}': {e}")))?;

        let (begin, end) = entry.data_offsets;
        if begin > end {
            return Err(Error::Header(format!(
                "Invalid data_offsets [{begin}, {end}] for tensor '{name}': begin > end"
            )));
        }

        let byte_len_u64 = end - begin;
        let byte_len = usize::try_from(byte_len_u64).map_err(|err| {
            Error::Header(format!(
                "Tensor '{name}' slice byte length {byte_len_u64} exceeds host usize: {err}"
            ))
        })?;
        let expected_byte_len = shape
            .byte_size(dtype.size_bytes())
            .map_err(|err| Error::Header(format!("Tensor '{name}' byte size invalid: {err}")))?;

        if byte_len != expected_byte_len {
            return Err(Error::Header(format!(
                "Byte size mismatch for tensor '{name}': offsets span {byte_len} bytes, but shape {shape:?} and dtype {dtype:?} require {expected_byte_len} bytes"
            )));
        }

        if let Some(total_len) = total_file_len {
            let file_end_offset = payload_base_u64
                .checked_add(end)
                .ok_or_else(|| Error::Header(format!("Offset overflow for tensor '{name}'")))?;

            if file_end_offset > total_len {
                return Err(Error::Header(format!(
                    "Tensor '{name}' data_offsets [{begin}, {end}] extends beyond file bounds (payload_base {payload_base_u64}, total_file_len {total_len})"
                )));
            }
        }

        Ok(TensorInfo::new(name.to_owned(), dtype, shape, (begin, end)))
    }

    fn validate_non_overlapping(intervals: &mut [(u64, u64, String)]) -> Result<()> {
        intervals.sort_by_key(|(begin, _, _)| *begin);
        for pair in intervals.windows(2) {
            if let [
                (prev_begin, prev_end, prev_name),
                (curr_begin, _, curr_name),
            ] = pair
                && curr_begin < prev_end
            {
                return Err(Error::Header(format!(
                    "Overlapping tensor ranges: '{prev_name}' [{prev_begin}, {prev_end}) overlaps with '{curr_name}' [{curr_begin}, {prev_end})"
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_dummy_safetensors(header_json: &str, payload_size: usize) -> Vec<u8> {
        let mut data = Vec::new();
        let header_bytes = header_json.as_bytes();
        let header_len = header_bytes.len() as u64;
        data.extend_from_slice(&header_len.to_le_bytes());
        data.extend_from_slice(header_bytes);
        data.resize(data.len() + payload_size, 0);
        data
    }

    #[test]
    fn test_valid_header_parsing() {
        let json = r#"{
            "__metadata__": {"format": "pt"},
            "w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}
        }"#;
        let file_bytes = create_dummy_safetensors(json, 16);
        let header = Header::parse(&file_bytes, file_bytes.len()).unwrap();
        assert_eq!(header.metadata.get("format").unwrap(), "pt");
        assert_eq!(header.tensors.len(), 1);
        let w = header.tensors.get("w").unwrap();
        assert_eq!(w.dtype, DType::F32);
        assert_eq!(w.shape.as_slice(), &[2, 2]);
        assert_eq!(w.data_offsets, (0, 16));
    }

    #[test]
    fn test_reject_overlapping_ranges() {
        let json = r#"{
            "w1": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "w2": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}
        }"#;
        let file_bytes = create_dummy_safetensors(json, 16);
        let res = Header::parse(&file_bytes, file_bytes.len());
        assert!(res.is_err());
        assert!(res.unwrap_err().to_string().contains("Overlapping"));
    }

    #[test]
    fn test_reject_out_of_bounds() {
        let json = r#"{
            "w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}
        }"#;
        // File only has 4 bytes of payload, but tensor needs 8
        let file_bytes = create_dummy_safetensors(json, 4);
        let res = Header::parse(&file_bytes, file_bytes.len());
        assert!(res.is_err());
        assert!(
            res.unwrap_err()
                .to_string()
                .contains("extends beyond file bounds")
        );
    }

    #[test]
    fn test_reject_mismatched_size() {
        let json = r#"{
            "w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 8]}
        }"#;
        let file_bytes = create_dummy_safetensors(json, 16);
        let res = Header::parse(&file_bytes, file_bytes.len());
        assert!(res.is_err());
        assert!(res.unwrap_err().to_string().contains("Byte size mismatch"));
    }

    #[test]
    fn test_multimodal_and_mlx_alias_population() {
        let json = r#"{
            "language_model.model.embed_tokens.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [0, 32]},
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight": {"dtype": "U32", "shape": [2, 2], "data_offsets": [32, 48]}
        }"#;
        let file_bytes = create_dummy_safetensors(json, 48);
        let header = Header::parse(&file_bytes, file_bytes.len()).unwrap();
        assert!(header.tensors.contains_key("model.embed_tokens.weight"));
        assert!(
            header
                .tensors
                .contains_key("model.layers.0.mlp.experts.gate_proj.weight")
        );
        let embed_alias = header.tensors.get("model.embed_tokens.weight").unwrap();
        assert_eq!(embed_alias.data_offsets, (0, 32));
        let expert_alias = header
            .tensors
            .get("model.layers.0.mlp.experts.gate_proj.weight")
            .unwrap();
        assert_eq!(expert_alias.data_offsets, (32, 48));
    }

    #[test]
    fn test_from_raw_header_bytes_and_helpers() {
        let json = r#"{"weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}"#;
        let header = Header::from_raw_header_bytes(json.as_bytes(), None).unwrap();
        assert_eq!(header.header_len, json.len());
        assert_eq!(header.payload_base, 8 + json.len());
        assert_eq!(
            header.tensor_file_range("weight"),
            Some((header.payload_base_u64)..(header.payload_base_u64 + 16))
        );
        assert_eq!(header.tensor_file_range("nonexistent"), None);

        // Alignment check
        let is_aligned_1 = header.is_aligned_to(1);
        assert!(is_aligned_1);
        assert!(!header.is_aligned_to(0));

        // Test with file_len check
        let total_file_len = header.payload_base_u64 + 16;
        let header_bounded =
            Header::from_raw_header_bytes(json.as_bytes(), Some(total_file_len)).unwrap();
        assert_eq!(header_bounded.tensors.len(), 1);

        // File too small should error
        let err = Header::from_raw_header_bytes(json.as_bytes(), Some(total_file_len - 1));
        assert!(err.is_err());
    }

    #[test]
    fn test_fp8_and_integer_safetensors_dtypes_parse_cleanly() {
        let json = r#"{
            "w_e4m3": {"dtype": "F8_E4M3", "shape": [4, 4], "data_offsets": [0, 16]},
            "w_e5m2": {"dtype": "F8_E5M2", "shape": [4, 4], "data_offsets": [16, 32]},
            "w_i8": {"dtype": "I8", "shape": [8], "data_offsets": [32, 40]},
            "w_i16": {"dtype": "I16", "shape": [4], "data_offsets": [40, 48]},
            "w_u16": {"dtype": "U16", "shape": [4], "data_offsets": [48, 56]},
            "w_i64": {"dtype": "I64", "shape": [2], "data_offsets": [56, 72]}
        }"#;
        let file_bytes = create_dummy_safetensors(json, 72);
        let header = Header::parse(&file_bytes, file_bytes.len()).expect("parse FP8/int header");
        assert_eq!(header.tensors["w_e4m3"].dtype, DType::F8E4M3);
        assert_eq!(header.tensors["w_e5m2"].dtype, DType::F8E5M2);
        assert_eq!(header.tensors["w_i8"].dtype, DType::I8);
        assert_eq!(header.tensors["w_i16"].dtype, DType::I16);
        assert_eq!(header.tensors["w_u16"].dtype, DType::U16);
        assert_eq!(header.tensors["w_i64"].dtype, DType::I64);
        assert_eq!(header.tensor_infos["w_i64"].byte_size_u64(), 16);

        let bad_json = r#"{"bad_i64": {"dtype": "I64", "shape": [2], "data_offsets": [0, 8]}}"#;
        let bad_bytes = create_dummy_safetensors(bad_json, 16);
        let err =
            Header::parse(&bad_bytes, bad_bytes.len()).expect_err("wrong byte size must fail");
        assert!(err.to_string().contains("Byte size mismatch"));
    }

    #[test]
    fn test_hf_model_language_model_prefix_aliasing_without_clobber() {
        let json = r#"{
            "model.language_model.embed_tokens.weight": {"dtype": "F8_E4M3", "shape": [4, 4], "data_offsets": [0, 16]},
            "model.language_model.layers.0.self_attn.q_proj.weight": {"dtype": "F8_E4M3", "shape": [4, 4], "data_offsets": [16, 32]},
            "model.language_model.layers.0.mlp.switch_mlp.gate_proj.weight": {"dtype": "U32", "shape": [2, 2], "data_offsets": [32, 48]},
            "model.language_model.norm.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [48, 56]},
            "model.norm.weight": {"dtype": "F32", "shape": [4], "data_offsets": [56, 72]}
        }"#;
        let file_bytes = create_dummy_safetensors(json, 72);
        let header = Header::parse(&file_bytes, file_bytes.len())
            .expect("parse model.language_model header");

        // Canonical aliases are populated for tensors without explicit model.* entries
        let embed = header
            .tensors
            .get("model.embed_tokens.weight")
            .expect("model.embed_tokens.weight alias");
        assert_eq!(embed.dtype, DType::F8E4M3);
        assert_eq!(embed.data_offsets, (0, 16));
        assert_eq!(
            header.tensor_infos["model.embed_tokens.weight"].data_offsets,
            (0, 16)
        );

        let q_proj = header
            .tensors
            .get("model.layers.0.self_attn.q_proj.weight")
            .expect("model.layers.0.self_attn.q_proj.weight alias");
        assert_eq!(q_proj.data_offsets, (16, 32));

        let expert = header
            .tensors
            .get("model.layers.0.mlp.experts.gate_proj.weight")
            .expect("switch_mlp -> experts alias");
        assert_eq!(expert.data_offsets, (32, 48));

        // Explicit model.norm.weight MUST NOT be clobbered by model.language_model.norm.weight
        let explicit_norm = header
            .tensors
            .get("model.norm.weight")
            .expect("explicit model.norm.weight");
        assert_eq!(explicit_norm.dtype, DType::F32);
        assert_eq!(explicit_norm.data_offsets, (56, 72));
        assert_eq!(
            header.tensor_infos["model.norm.weight"].data_offsets,
            (56, 72)
        );
    }

    #[test]
    fn test_hf_model_text_model_prefix_aliasing_without_clobber() {
        let json = r#"{
            "model.text_model.embed_tokens.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [0, 32]},
            "model.text_model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [32, 64]},
            "model.text_model.layers.0.mlp.switch_mlp.gate_proj.weight": {"dtype": "U32", "shape": [2, 2], "data_offsets": [64, 80]},
            "model.text_model.norm.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [80, 88]},
            "model.norm.weight": {"dtype": "F32", "shape": [4], "data_offsets": [88, 104]}
        }"#;
        let file_bytes = create_dummy_safetensors(json, 104);
        let header =
            Header::parse(&file_bytes, file_bytes.len()).expect("parse model.text_model header");

        let embed = header
            .tensors
            .get("model.embed_tokens.weight")
            .expect("model.embed_tokens.weight alias");
        assert_eq!(embed.dtype, DType::F16);
        assert_eq!(embed.data_offsets, (0, 32));
        assert_eq!(
            header.tensor_infos["model.embed_tokens.weight"].data_offsets,
            (0, 32)
        );

        let q_proj = header
            .tensors
            .get("model.layers.0.self_attn.q_proj.weight")
            .expect("model.layers.0.self_attn.q_proj.weight alias");
        assert_eq!(q_proj.dtype, DType::BF16);
        assert_eq!(q_proj.data_offsets, (32, 64));

        let expert = header
            .tensors
            .get("model.layers.0.mlp.experts.gate_proj.weight")
            .expect("model.text_model switch_mlp -> experts alias");
        assert_eq!(expert.data_offsets, (64, 80));

        // Explicit model.norm.weight MUST NOT be clobbered by model.text_model.norm.weight
        let explicit_norm = header
            .tensors
            .get("model.norm.weight")
            .expect("explicit model.norm.weight");
        assert_eq!(explicit_norm.dtype, DType::F32);
        assert_eq!(explicit_norm.data_offsets, (88, 104));
        assert_eq!(
            header.tensor_infos["model.norm.weight"].data_offsets,
            (88, 104)
        );
    }
}
