//! `flm strip-vision`: remove unused vision-tower tensors from `SafeTensors` checkpoints and
//! recompute `metadata.total_size` (`L188.F(4)`, upstream `Edge0` PR `#117`).
//!
//! Supports both sharded checkpoints (`model.safetensors.index.json`) and single-shard
//! checkpoints (`model.safetensors`), streaming remaining tensor bytes directly to a temporary
//! file before atomic rename so multi-gigabyte shards never need to be buffered in RAM.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufReader, BufWriter, Read as _, Seek as _, SeekFrom, Write as _},
    path::{Path, PathBuf},
};

use clap::Args;
use flm_common::{Error, Result};
use serde::{Deserialize, Serialize};

const SAFETENSORS_INDEX_FILENAME: &str = "model.safetensors.index.json";
const SAFETENSORS_SINGLE_FILENAME: &str = "model.safetensors";
const SAFETENSORS_METADATA_KEY: &str = "__metadata__";
const METADATA_TOTAL_SIZE_KEY: &str = "total_size";
const BACKUP_SUFFIX_SHARD: &str = "safetensors.bak_vision";
const BACKUP_SUFFIX_INDEX: &str = "json.bak_vision";
const TEMP_SHARD_EXT: &str = "safetensors.strip_tmp";
const TEMP_INDEX_EXT: &str = "json.strip_tmp";
const HEADER_ALIGNMENT_BYTES: usize = 8;
const STREAM_COPY_CHUNK_BYTES: usize = 1024 * 1024;
const MAX_HEADER_BYTES: usize = 128 * 1024 * 1024;
const BYTES_PER_MIB_F64: f64 = 1_048_576.0;

/// Substrings/prefixes identifying vision-tower and multimodal projector tensors unused in
/// text-only inference.
const VISION_KEY_PREFIXES: &[&str] = &[
    "vision_tower.",
    "visual.",
    "vision_model.",
    "model.visual.",
    "model.vision_tower.",
    "model.vision_model.",
    "multi_modal_projector.",
    "mm_projector.",
    "model.multi_modal_projector.",
    "model.mm_projector.",
];

const VISION_KEY_SEGMENTS: &[&str] = &[".visual.", ".vision_tower.", ".vision_model."];

/// CLI arguments for `flm strip-vision`.
#[derive(Args, Debug, Clone)]
pub struct StripVisionCliArgs {
    /// Path to model directory containing `model.safetensors` or `model.safetensors.index.json`.
    pub model_dir: PathBuf,
    /// Skip writing `.bak_vision` backup copies of modified shards and index files.
    #[arg(long)]
    pub no_backup: bool,
    /// Inspect and report what would be stripped without modifying any files on disk.
    #[arg(long)]
    pub dry_run: bool,
}

/// Strongly-typed report emitted by [`run_strip_vision`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StripVisionReport {
    /// Model directory inspected or rewritten.
    pub model_dir: String,
    /// Number of `.safetensors` shard files modified (or that would be modified on `--dry-run`).
    pub shards_modified: usize,
    /// Number of vision tensor keys removed.
    pub tensors_removed: usize,
    /// Number of non-vision tensor keys retained.
    pub tensors_remaining: usize,
    /// Total tensor payload bytes removed across all shards.
    pub bytes_saved: u64,
    /// Recomputed `metadata.total_size` byte sum across all remaining tensors.
    pub new_total_size_bytes: u64,
    /// Whether `model.safetensors.index.json` was updated.
    pub index_updated: bool,
    /// Whether this invocation ran in `--dry-run` mode without modifying files.
    pub dry_run: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SafetensorsTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum SafetensorsHeaderEntry {
    Tensor(SafetensorsTensorEntry),
    Metadata(BTreeMap<String, String>),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct IndexMetadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    total_size: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    format: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SafetensorsIndexFile {
    #[serde(default)]
    metadata: IndexMetadata,
    weight_map: BTreeMap<String, String>,
}

struct ParsedShardHeader {
    tensors: BTreeMap<String, SafetensorsTensorEntry>,
    metadata: Option<BTreeMap<String, String>>,
    data_start: u64,
}

/// Returns `true` if `tensor_key` belongs to an unused vision encoder or multimodal projector.
#[must_use]
pub fn is_vision_tensor_key(tensor_key: &str) -> bool {
    let lower = tensor_key.to_ascii_lowercase();
    VISION_KEY_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
        || VISION_KEY_SEGMENTS.iter().any(|seg| lower.contains(seg))
}

fn read_shard_header(path: &Path) -> Result<ParsedShardHeader> {
    let mut file = File::open(path).map_err(|err| {
        Error::Config(format!(
            "failed to open safetensors shard {}: {err}",
            path.display()
        ))
    })?;
    let mut len_buf = [0_u8; 8];
    file.read_exact(&mut len_buf).map_err(|err| {
        Error::Config(format!(
            "failed to read header length from {}: {err}",
            path.display()
        ))
    })?;
    let raw_len = u64::from_le_bytes(len_buf);
    let header_len = usize::try_from(raw_len).map_err(|err| {
        Error::Config(format!(
            "safetensors header length overflow in {}: {err}",
            path.display()
        ))
    })?;
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(Error::Config(format!(
            "invalid safetensors header length {header_len} in {}",
            path.display()
        )));
    }
    let mut header_bytes = vec![0_u8; header_len];
    file.read_exact(&mut header_bytes).map_err(|err| {
        Error::Config(format!(
            "failed to read safetensors header from {}: {err}",
            path.display()
        ))
    })?;
    let raw_map: BTreeMap<String, SafetensorsHeaderEntry> = serde_json::from_slice(&header_bytes)
        .map_err(|err| {
        Error::Config(format!(
            "failed to parse safetensors header JSON in {}: {err}",
            path.display()
        ))
    })?;

    let mut tensors = BTreeMap::new();
    let mut metadata = None;
    for (key, entry) in raw_map {
        match entry {
            SafetensorsHeaderEntry::Tensor(meta) => {
                tensors.insert(key, meta);
            }
            SafetensorsHeaderEntry::Metadata(map) if key == SAFETENSORS_METADATA_KEY => {
                metadata = Some(map);
            }
            SafetensorsHeaderEntry::Metadata(_) => {}
        }
    }

    Ok(ParsedShardHeader {
        tensors,
        metadata,
        data_start: 8_u64.saturating_add(raw_len),
    })
}

fn tensor_byte_len(entry: &SafetensorsTensorEntry) -> Result<u64> {
    let [start, end] = entry.data_offsets;
    end.checked_sub(start).ok_or_else(|| {
        Error::Config(format!(
            "invalid safetensors data_offsets [{start}, {end}] (end < start)"
        ))
    })
}

fn copy_exact_bytes(
    reader: &mut BufReader<File>,
    writer: &mut BufWriter<File>,
    mut remaining: u64,
    scratch: &mut [u8],
) -> Result<()> {
    while remaining > 0 {
        let to_read = usize::try_from(remaining).map_or(scratch.len(), |n| n.min(scratch.len()));
        let slice = scratch
            .get_mut(..to_read)
            .ok_or_else(|| Error::Config("internal scratch slice bounds error".to_owned()))?;
        reader.read_exact(slice).map_err(|err| {
            Error::Config(format!("failed reading safetensors tensor bytes: {err}"))
        })?;
        writer.write_all(slice).map_err(|err| {
            Error::Config(format!("failed writing safetensors tensor bytes: {err}"))
        })?;
        remaining = remaining.saturating_sub(to_read as u64);
    }
    Ok(())
}

struct ShardStripOutcome {
    removed_count: usize,
    remaining_count: usize,
    bytes_saved: u64,
    remaining_bytes: u64,
}

fn strip_single_shard(
    path: &Path,
    drop_keys: &BTreeSet<String>,
    no_backup: bool,
    dry_run: bool,
) -> Result<ShardStripOutcome> {
    let parsed = read_shard_header(path)?;
    let mut kept_entries: Vec<(String, SafetensorsTensorEntry)> = Vec::new();
    let mut removed_count = 0usize;
    let mut bytes_saved = 0_u64;
    let mut remaining_bytes = 0_u64;

    for (key, entry) in parsed.tensors {
        let byte_len = tensor_byte_len(&entry)?;
        if drop_keys.contains(&key) {
            removed_count = removed_count.saturating_add(1);
            bytes_saved = bytes_saved.saturating_add(byte_len);
        } else {
            remaining_bytes = remaining_bytes.saturating_add(byte_len);
            kept_entries.push((key, entry));
        }
    }

    if removed_count == 0 || dry_run {
        return Ok(ShardStripOutcome {
            removed_count,
            remaining_count: kept_entries.len(),
            bytes_saved,
            remaining_bytes,
        });
    }

    kept_entries.sort_by_key(|(_, entry)| entry.data_offsets[0]);

    let mut new_header: BTreeMap<String, SafetensorsHeaderEntry> = BTreeMap::new();
    let mut next_offset = 0_u64;
    let mut copy_plan: Vec<(u64, u64)> = Vec::with_capacity(kept_entries.len());
    for (key, mut entry) in kept_entries {
        let orig_start = entry.data_offsets[0];
        let byte_len = tensor_byte_len(&entry)?;
        copy_plan.push((orig_start, byte_len));
        entry.data_offsets = [next_offset, next_offset.saturating_add(byte_len)];
        next_offset = next_offset.saturating_add(byte_len);
        new_header.insert(key, SafetensorsHeaderEntry::Tensor(entry));
    }

    if let Some(mut meta) = parsed.metadata {
        if meta.contains_key(METADATA_TOTAL_SIZE_KEY) {
            meta.insert(
                METADATA_TOTAL_SIZE_KEY.to_owned(),
                remaining_bytes.to_string(),
            );
        }
        new_header.insert(
            SAFETENSORS_METADATA_KEY.to_owned(),
            SafetensorsHeaderEntry::Metadata(meta),
        );
    }

    let mut header_bytes = serde_json::to_vec(&new_header).map_err(|err| {
        Error::Config(format!(
            "failed serializing stripped safetensors header for {}: {err}",
            path.display()
        ))
    })?;
    let pad = (HEADER_ALIGNMENT_BYTES - (header_bytes.len() % HEADER_ALIGNMENT_BYTES))
        % HEADER_ALIGNMENT_BYTES;
    header_bytes.resize(header_bytes.len().saturating_add(pad), b' ');
    let header_len_u64 = u64::try_from(header_bytes.len())
        .map_err(|err| Error::Config(format!("stripped header length u64 overflow: {err}")))?;

    let tmp_path = path.with_extension(TEMP_SHARD_EXT);
    let src_file = File::open(path).map_err(|err| {
        Error::Config(format!(
            "failed reopening shard {} for streaming copy: {err}",
            path.display()
        ))
    })?;
    let dst_file = File::create(&tmp_path).map_err(|err| {
        Error::Config(format!(
            "failed creating temp shard {}: {err}",
            tmp_path.display()
        ))
    })?;

    let mut reader = BufReader::new(src_file);
    let mut writer = BufWriter::new(dst_file);
    let write_res: Result<()> = (|| {
        writer
            .write_all(&header_len_u64.to_le_bytes())
            .and_then(|()| writer.write_all(&header_bytes))
            .map_err(|err| {
                Error::Config(format!(
                    "failed writing stripped header to {}: {err}",
                    tmp_path.display()
                ))
            })?;
        let mut scratch = vec![0_u8; STREAM_COPY_CHUNK_BYTES];
        for (orig_start, byte_len) in &copy_plan {
            let abs_pos = parsed.data_start.saturating_add(*orig_start);
            reader.seek(SeekFrom::Start(abs_pos)).map_err(|err| {
                Error::Config(format!(
                    "failed seeking to offset {abs_pos} in {}: {err}",
                    path.display()
                ))
            })?;
            copy_exact_bytes(&mut reader, &mut writer, *byte_len, &mut scratch)?;
        }
        writer.flush().map_err(|err| {
            Error::Config(format!(
                "failed flushing temp shard {}: {err}",
                tmp_path.display()
            ))
        })?;
        Ok(())
    })();

    drop(writer);
    drop(reader);
    if let Err(err) = write_res {
        if let Err(rm_err) = std::fs::remove_file(&tmp_path) {
            tracing::warn!(
                path = %tmp_path.display(),
                error = %rm_err,
                "failed cleaning up temporary stripped shard after error"
            );
        }
        return Err(err);
    }

    if !no_backup {
        let bak_path = path.with_extension(BACKUP_SUFFIX_SHARD);
        std::fs::copy(path, &bak_path).map_err(|err| {
            Error::Config(format!(
                "failed backing up shard {} -> {}: {err}",
                path.display(),
                bak_path.display()
            ))
        })?;
    }
    std::fs::rename(&tmp_path, path).map_err(|err| {
        Error::Config(format!(
            "failed replacing shard {} with {}: {err}",
            path.display(),
            tmp_path.display()
        ))
    })?;

    Ok(ShardStripOutcome {
        removed_count,
        remaining_count: copy_plan.len(),
        bytes_saved,
        remaining_bytes,
    })
}

fn sum_shard_tensor_bytes(path: &Path) -> Result<u64> {
    let parsed = read_shard_header(path)?;
    let mut total = 0_u64;
    for entry in parsed.tensors.values() {
        total = total.saturating_add(tensor_byte_len(entry)?);
    }
    Ok(total)
}

fn run_strip_vision_sharded(
    model_dir: &Path,
    index_path: &Path,
    no_backup: bool,
    dry_run: bool,
) -> Result<StripVisionReport> {
    let raw_index = std::fs::read_to_string(index_path)
        .map_err(|err| Error::Config(format!("failed reading {}: {err}", index_path.display())))?;
    let mut index: SafetensorsIndexFile = serde_json::from_str(&raw_index)
        .map_err(|err| Error::Config(format!("failed parsing {}: {err}", index_path.display())))?;

    let mut per_shard_drops: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut all_shards: BTreeSet<String> = BTreeSet::new();
    for (tensor_key, shard_name) in &index.weight_map {
        all_shards.insert(shard_name.clone());
        if is_vision_tensor_key(tensor_key) {
            per_shard_drops
                .entry(shard_name.clone())
                .or_default()
                .insert(tensor_key.clone());
        }
    }

    let mut shards_modified = 0usize;
    let mut tensors_removed = 0usize;
    let mut bytes_saved = 0_u64;
    let mut new_total_size_bytes = 0_u64;

    for shard_name in &all_shards {
        let shard_path = model_dir.join(shard_name);
        if let Some(drop_keys) = per_shard_drops.get(shard_name) {
            let outcome = strip_single_shard(&shard_path, drop_keys, no_backup, dry_run)?;
            if outcome.removed_count > 0 {
                shards_modified = shards_modified.saturating_add(1);
            }
            tensors_removed = tensors_removed.saturating_add(outcome.removed_count);
            bytes_saved = bytes_saved.saturating_add(outcome.bytes_saved);
            new_total_size_bytes = new_total_size_bytes.saturating_add(outcome.remaining_bytes);
        } else {
            let shard_bytes = sum_shard_tensor_bytes(&shard_path)?;
            new_total_size_bytes = new_total_size_bytes.saturating_add(shard_bytes);
        }
    }

    index.weight_map.retain(|k, _| !is_vision_tensor_key(k));
    index.metadata.total_size = Some(new_total_size_bytes);
    let tensors_remaining = index.weight_map.len();

    let index_updated = !dry_run && tensors_removed > 0;
    if index_updated {
        if !no_backup {
            let bak_idx = index_path.with_extension(BACKUP_SUFFIX_INDEX);
            std::fs::copy(index_path, &bak_idx).map_err(|err| {
                Error::Config(format!(
                    "failed backing up index {} -> {}: {err}",
                    index_path.display(),
                    bak_idx.display()
                ))
            })?;
        }
        let serialized = serde_json::to_string_pretty(&index).map_err(|err| {
            Error::Config(format!(
                "failed serializing updated {}: {err}",
                index_path.display()
            ))
        })?;
        let tmp_idx = index_path.with_extension(TEMP_INDEX_EXT);
        std::fs::write(&tmp_idx, format!("{serialized}\n")).map_err(|err| {
            Error::Config(format!(
                "failed writing temporary index {}: {err}",
                tmp_idx.display()
            ))
        })?;
        std::fs::rename(&tmp_idx, index_path).map_err(|err| {
            Error::Config(format!(
                "failed replacing index {}: {err}",
                index_path.display()
            ))
        })?;
    }

    Ok(StripVisionReport {
        model_dir: model_dir.display().to_string(),
        shards_modified,
        tensors_removed,
        tensors_remaining,
        bytes_saved,
        new_total_size_bytes,
        index_updated,
        dry_run,
    })
}

fn run_strip_vision_single(
    model_dir: &Path,
    shard_path: &Path,
    no_backup: bool,
    dry_run: bool,
) -> Result<StripVisionReport> {
    let parsed = read_shard_header(shard_path)?;
    let drop_keys: BTreeSet<String> = parsed
        .tensors
        .keys()
        .filter(|k| is_vision_tensor_key(k))
        .cloned()
        .collect();
    let outcome = strip_single_shard(shard_path, &drop_keys, no_backup, dry_run)?;
    Ok(StripVisionReport {
        model_dir: model_dir.display().to_string(),
        shards_modified: usize::from(outcome.removed_count > 0),
        tensors_removed: outcome.removed_count,
        tensors_remaining: outcome.remaining_count,
        bytes_saved: outcome.bytes_saved,
        new_total_size_bytes: outcome.remaining_bytes,
        index_updated: false,
        dry_run,
    })
}

fn bytes_to_mib_f64(bytes: u64) -> f64 {
    const TWO_POW_32_F64: f64 = 4_294_967_296.0;
    let [b0, b1, b2, b3, b4, b5, b6, b7] = bytes.to_le_bytes();
    let lo = f64::from(u32::from_le_bytes([b0, b1, b2, b3]));
    let hi = f64::from(u32::from_le_bytes([b4, b5, b6, b7]));
    (hi * TWO_POW_32_F64 + lo) / BYTES_PER_MIB_F64
}
/// Strip unused vision-tower weights from a `SafeTensors` checkpoint directory and update
/// `metadata.total_size` (`L188.F(4)`, PR `#117`).
///
/// # Errors
/// Returns an error if no `SafeTensors` files exist in `args.model_dir`, or if reading,
/// parsing, or rewriting shard/index files fails.
pub fn run_strip_vision(args: &StripVisionCliArgs, json: bool) -> Result<StripVisionReport> {
    let index_path = args.model_dir.join(SAFETENSORS_INDEX_FILENAME);
    let single_path = args.model_dir.join(SAFETENSORS_SINGLE_FILENAME);

    let report = if index_path.is_file() {
        run_strip_vision_sharded(&args.model_dir, &index_path, args.no_backup, args.dry_run)?
    } else if single_path.is_file() {
        run_strip_vision_single(&args.model_dir, &single_path, args.no_backup, args.dry_run)?
    } else {
        return Err(Error::Config(format!(
            "no {SAFETENSORS_INDEX_FILENAME} or {SAFETENSORS_SINGLE_FILENAME} found in {}",
            args.model_dir.display()
        )));
    };

    if json {
        crate::out_json!(&report);
    } else {
        let saved_mib = bytes_to_mib_f64(report.bytes_saved);
        let new_mib = bytes_to_mib_f64(report.new_total_size_bytes);
        let mode_label = if report.dry_run { " (dry-run)" } else { "" };
        crate::out_println!(
            "strip-vision{mode_label}: removed {} vision tensors ({saved_mib:.2} MiB) across {} shard(s); {} tensors remain (total_size={} bytes / {new_mib:.2} MiB)",
            report.tensors_removed,
            report.shards_modified,
            report.tensors_remaining,
            report.new_total_size_bytes,
        );
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_synthetic_shard(
        path: &Path,
        tensors: &[(&str, &str, &[usize], &[u8])],
        metadata: Option<BTreeMap<String, String>>,
    ) {
        let mut header: BTreeMap<String, SafetensorsHeaderEntry> = BTreeMap::new();
        let mut payload = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let start = payload.len() as u64;
            payload.extend_from_slice(bytes);
            let end = payload.len() as u64;
            header.insert(
                name.to_owned(),
                SafetensorsHeaderEntry::Tensor(SafetensorsTensorEntry {
                    dtype: dtype.to_owned(),
                    shape: shape.to_vec(),
                    data_offsets: [start, end],
                }),
            );
        }
        if let Some(meta) = metadata {
            header.insert(
                SAFETENSORS_METADATA_KEY.to_owned(),
                SafetensorsHeaderEntry::Metadata(meta),
            );
        }
        let mut hdr_bytes = serde_json::to_vec(&header).expect("serialize test header");
        let pad = (HEADER_ALIGNMENT_BYTES - (hdr_bytes.len() % HEADER_ALIGNMENT_BYTES))
            % HEADER_ALIGNMENT_BYTES;
        hdr_bytes.resize(hdr_bytes.len() + pad, b' ');
        let mut out = Vec::new();
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(&payload);
        std::fs::write(path, out).expect("write synthetic shard");
    }

    fn read_tensor_bytes(path: &Path, key: &str) -> Vec<u8> {
        let parsed = read_shard_header(path).expect("read shard header");
        let entry = parsed.tensors.get(key).expect("tensor exists");
        let [start, end] = entry.data_offsets;
        let len = usize::try_from(end - start).expect("tensor length fits usize");
        let mut f = File::open(path).expect("open shard");
        f.seek(SeekFrom::Start(parsed.data_start + start))
            .expect("seek tensor");
        let mut buf = vec![0_u8; len];
        f.read_exact(&mut buf).expect("read tensor bytes");
        buf
    }

    #[test]
    fn test_l188f_strip_vision_sharded_updates_metadata_total_size_and_preserves_text_weights() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let shard1_name = "model-00001-of-00002.safetensors";
        let shard2_name = "model-00002-of-00002.safetensors";

        let embed_bytes = vec![0x11_u8; 64];
        let vision_patch_bytes = vec![0xEE_u8; 512];
        let vision_proj_bytes = vec![0xDD_u8; 256];
        let lm_head_bytes = vec![0x22_u8; 128];

        let mut shard1_meta = BTreeMap::new();
        shard1_meta.insert("format".to_owned(), "pt".to_owned());
        shard1_meta.insert(
            METADATA_TOTAL_SIZE_KEY.to_owned(),
            (embed_bytes.len() + vision_patch_bytes.len() + vision_proj_bytes.len()).to_string(),
        );

        write_synthetic_shard(
            &tmp.path().join(shard1_name),
            &[
                ("model.embed_tokens.weight", "U8", &[64], &embed_bytes),
                (
                    "vision_tower.patch_embed.weight",
                    "U8",
                    &[512],
                    &vision_patch_bytes,
                ),
                (
                    "multi_modal_projector.linear.weight",
                    "U8",
                    &[256],
                    &vision_proj_bytes,
                ),
            ],
            Some(shard1_meta),
        );
        write_synthetic_shard(
            &tmp.path().join(shard2_name),
            &[("lm_head.weight", "U8", &[128], &lm_head_bytes)],
            None,
        );

        let mut weight_map = BTreeMap::new();
        weight_map.insert(
            "model.embed_tokens.weight".to_owned(),
            shard1_name.to_owned(),
        );
        weight_map.insert(
            "vision_tower.patch_embed.weight".to_owned(),
            shard1_name.to_owned(),
        );
        weight_map.insert(
            "multi_modal_projector.linear.weight".to_owned(),
            shard1_name.to_owned(),
        );
        weight_map.insert("lm_head.weight".to_owned(), shard2_name.to_owned());

        let index = SafetensorsIndexFile {
            metadata: IndexMetadata {
                total_size: Some(64 + 512 + 256 + 128),
                format: Some("pt".to_owned()),
            },
            weight_map,
        };
        std::fs::write(
            tmp.path().join(SAFETENSORS_INDEX_FILENAME),
            serde_json::to_string_pretty(&index).expect("serialize index"),
        )
        .expect("write index");

        let report = run_strip_vision(
            &StripVisionCliArgs {
                model_dir: tmp.path().to_path_buf(),
                no_backup: false,
                dry_run: false,
            },
            false,
        )
        .expect("strip-vision succeeds");

        assert_eq!(report.shards_modified, 1);
        assert_eq!(report.tensors_removed, 2);
        assert_eq!(report.tensors_remaining, 2);
        assert_eq!(report.bytes_saved, 512 + 256);
        assert_eq!(report.new_total_size_bytes, 64 + 128);
        assert!(report.index_updated);

        // Verify updated index JSON has exact recomputed metadata.total_size and dropped keys
        let updated_idx: SafetensorsIndexFile = serde_json::from_str(
            &std::fs::read_to_string(tmp.path().join(SAFETENSORS_INDEX_FILENAME))
                .expect("read updated index"),
        )
        .expect("parse updated index");
        assert_eq!(updated_idx.metadata.total_size, Some(64 + 128));
        assert_eq!(updated_idx.metadata.format.as_deref(), Some("pt"));
        assert_eq!(updated_idx.weight_map.len(), 2);
        assert!(
            updated_idx
                .weight_map
                .contains_key("model.embed_tokens.weight")
        );
        assert!(updated_idx.weight_map.contains_key("lm_head.weight"));

        // Verify shard 1 header + __metadata__.total_size + preserved tensor payload
        let shard1_path = tmp.path().join(shard1_name);
        let parsed1 = read_shard_header(&shard1_path).expect("parse stripped shard 1");
        assert_eq!(parsed1.tensors.len(), 1);
        assert_eq!(
            parsed1.tensors["model.embed_tokens.weight"].data_offsets,
            [0, 64]
        );
        assert_eq!(
            parsed1
                .metadata
                .as_ref()
                .and_then(|m| m.get(METADATA_TOTAL_SIZE_KEY))
                .map(String::as_str),
            Some("64")
        );
        assert_eq!(
            read_tensor_bytes(&shard1_path, "model.embed_tokens.weight"),
            embed_bytes
        );
        assert!(
            tmp.path()
                .join("model-00001-of-00002.safetensors.bak_vision")
                .is_file()
        );
        assert!(
            tmp.path()
                .join("model.safetensors.index.json.bak_vision")
                .is_file()
        );
    }

    #[test]
    fn test_l188f_strip_vision_single_shard_dry_run_and_apply() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let single_path = tmp.path().join(SAFETENSORS_SINGLE_FILENAME);
        let text_bytes = vec![0x33_u8; 96];
        let visual_bytes = vec![0xAA_u8; 400];

        let mut meta = BTreeMap::new();
        meta.insert(METADATA_TOTAL_SIZE_KEY.to_owned(), "496".to_owned());
        write_synthetic_shard(
            &single_path,
            &[
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    "U8",
                    &[96],
                    &text_bytes,
                ),
                (
                    "visual.blocks.0.attn.qkv.weight",
                    "U8",
                    &[400],
                    &visual_bytes,
                ),
            ],
            Some(meta),
        );

        let dry = run_strip_vision(
            &StripVisionCliArgs {
                model_dir: tmp.path().to_path_buf(),
                no_backup: true,
                dry_run: true,
            },
            false,
        )
        .expect("dry-run succeeds");
        assert_eq!(dry.tensors_removed, 1);
        assert_eq!(dry.bytes_saved, 400);
        assert_eq!(dry.new_total_size_bytes, 96);
        assert_eq!(
            read_shard_header(&single_path)
                .expect("still untouched")
                .tensors
                .len(),
            2
        );

        let applied = run_strip_vision(
            &StripVisionCliArgs {
                model_dir: tmp.path().to_path_buf(),
                no_backup: true,
                dry_run: false,
            },
            false,
        )
        .expect("apply succeeds");
        assert_eq!(applied.shards_modified, 1);
        assert_eq!(applied.tensors_removed, 1);
        assert_eq!(applied.tensors_remaining, 1);
        assert_eq!(applied.new_total_size_bytes, 96);
        assert_eq!(
            read_tensor_bytes(&single_path, "model.layers.0.self_attn.q_proj.weight"),
            text_bytes
        );
        let parsed = read_shard_header(&single_path).expect("parse rewritten single shard");
        assert_eq!(
            parsed
                .metadata
                .as_ref()
                .and_then(|m| m.get(METADATA_TOTAL_SIZE_KEY))
                .map(String::as_str),
            Some("96")
        );
    }
}
