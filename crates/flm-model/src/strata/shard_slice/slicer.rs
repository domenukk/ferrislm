//! Local-disk and remote `ByteSource` streaming `StrataPack` shard slicers.

use std::{
    fmt::Write as _,
    fs::{self, File},
    io::{BufWriter, Seek, SeekFrom, Write},
    ops::Range,
    path::Path,
};

use flm_common::{Error, Result};
use flm_quant::strata::{STRATA_TYPE_IQ4_NL, STRATA_TYPE_NVFP4, STRATA_TYPE_Q3_K};
use flm_safetensors::ByteSource;

use super::{
    DIR_MTP, DIR_SCALES, DIR_TOKENIZER, FILE_DU_Q4, FILE_DU_Q8, FILE_EXPERTS_BIN, FILE_LABELS_BIN,
    FILE_MODEL_JSON, FILE_MTP_DENSE_BIN, FILE_MTP_DENSE_TXT, FILE_MTP_DRAFT_VOCAB_BIN,
    FILE_MTP_EXPERTS_BIN, FILE_NATIVE_EXPERTS, FILE_PLE_GGUF, FILE_SKELETON_GGUF,
    FILE_STRATA_SHARD_MANIFEST, FILE_STRATA_SHARD_MANIFEST_TMP, FILE_TOKENIZER_JSON,
    SCALE_FILE_PREFIX, SCALE_FILE_SUFFIX, STRATA_SHARD_MANIFEST_VERSION, STREAM_COPY_BUF_BYTES,
    StrataRemoteSliceSources, StrataShardManifest, StrataShardSliceOptions,
    StrataShardSliceReceipt, copy_exact_stream, file_len_opt, slice_gguf_v3_from_byte_source,
    slice_gguf_v3_stream,
};
use crate::strata::{
    config::{
        StrataExpertFormat, StrataExpertsManifest, parse_expert_labels, parse_native_experts_txt,
        parse_skeleton_geometry,
    },
    gguf_header::{ByteSourceReader, parse_gguf_v3_header, parse_gguf_v3_header_from_byte_source},
    storage::LatentDenseSpec,
};

const BUF_WRITER_BYTES: usize = 64 * 1024;

fn format_sliced_native_experts_txt(
    src_text: &str,
    src_experts: &StrataExpertsManifest,
    layer_range: &Range<usize>,
) -> Result<(String, u64, u64)> {
    let mut out = String::new();
    for line in src_text.lines() {
        if line.trim_start().starts_with('#') {
            out.push_str(line);
            out.push('\n');
        }
    }
    if layer_range.is_empty() {
        return Ok((out, 0, 0));
    }
    let first = src_experts.layers.get(layer_range.start).ok_or_else(|| {
        Error::Config(format!(
            "native_experts.txt missing start layer {}",
            layer_range.start
        ))
    })?;
    let start_off = first.layer_offset;
    let mut total_slice_bytes = 0u64;
    for l in layer_range.clone() {
        let spec = src_experts
            .layers
            .get(l)
            .ok_or_else(|| Error::Config(format!("native_experts.txt missing layer {l}")))?;
        let (gu_type, d_type) = match spec.format {
            StrataExpertFormat::Q3kIq4Nl => (STRATA_TYPE_Q3_K, STRATA_TYPE_IQ4_NL),
            StrataExpertFormat::Nvfp4 => (STRATA_TYPE_NVFP4, STRATA_TYPE_NVFP4),
        };
        let rebased = spec.layer_offset.checked_sub(start_off).ok_or_else(|| {
            Error::Config(format!(
                "native_experts.txt layer {l} offset {} < start_off {start_off}",
                spec.layer_offset
            ))
        })?;
        let layer_bytes = (spec.blob_bytes as u64)
            .checked_mul(src_experts.n_expert as u64)
            .ok_or_else(|| Error::InvalidShape("sliced experts layer size overflow".to_owned()))?;
        total_slice_bytes = total_slice_bytes
            .checked_add(layer_bytes)
            .ok_or_else(|| Error::InvalidShape("sliced experts total size overflow".to_owned()))?;
        writeln!(out, "{l} {gu_type} {d_type} {rebased} {}", spec.blob_bytes)
            .map_err(|e| Error::Config(format!("failed formatting native_experts.txt row: {e}")))?;
    }
    Ok((out, start_off, total_slice_bytes))
}

fn validate_slice_options(opts: &StrataShardSliceOptions, n_layers: usize) -> Result<()> {
    if opts.layer_range.start > opts.layer_range.end || opts.layer_range.end > n_layers {
        return Err(Error::Config(format!(
            "invalid Strata shard slice layer_range {:?} for n_layers={n_layers}",
            opts.layer_range
        )));
    }
    if opts.layer_range.is_empty() && !opts.include_head_io {
        return Err(Error::Config(
            "cannot slice empty layer range 0..0 with include_head_io=false".to_owned(),
        ));
    }
    Ok(())
}

fn stream_copy_file_range(
    src_path: &Path,
    start_offset: u64,
    byte_len: u64,
    dst_path: &Path,
) -> Result<()> {
    let mut src = File::open(src_path)
        .map_err(|e| Error::Config(format!("cannot open {}: {e}", src_path.display())))?;
    let mut dst =
        BufWriter::with_capacity(BUF_WRITER_BYTES, File::create(dst_path).map_err(Error::Io)?);
    if byte_len > 0 {
        src.seek(SeekFrom::Start(start_offset)).map_err(Error::Io)?;
        let mut buf = vec![0u8; STREAM_COPY_BUF_BYTES];
        copy_exact_stream(
            &mut src,
            &mut dst,
            byte_len,
            &mut buf,
            &src_path.display().to_string(),
        )?;
    }
    dst.flush().map_err(Error::Io)?;
    Ok(())
}

fn stream_copy_byte_source_range(
    source: &dyn ByteSource,
    start_offset: u64,
    byte_len: u64,
    dst_path: &Path,
    ctx: &str,
) -> Result<()> {
    let mut dst =
        BufWriter::with_capacity(BUF_WRITER_BYTES, File::create(dst_path).map_err(Error::Io)?);
    if byte_len > 0 {
        let mut reader = ByteSourceReader::new(source);
        reader
            .seek(SeekFrom::Start(start_offset))
            .map_err(Error::Io)?;
        let mut buf = vec![0u8; STREAM_COPY_BUF_BYTES];
        copy_exact_stream(&mut reader, &mut dst, byte_len, &mut buf, ctx)?;
    }
    dst.flush().map_err(Error::Io)?;
    Ok(())
}

fn copy_small_local_metadata(src_dir: &Path, dst_dir: &Path) -> Result<u64> {
    let mut written = 0u64;
    let src_model_json = src_dir.join(FILE_MODEL_JSON);
    if src_model_json.is_file() {
        written = written.saturating_add(
            fs::copy(&src_model_json, dst_dir.join(FILE_MODEL_JSON)).map_err(Error::Io)?,
        );
    }
    written = written.saturating_add(
        fs::copy(src_dir.join(FILE_LABELS_BIN), dst_dir.join(FILE_LABELS_BIN))
            .map_err(Error::Io)?,
    );

    let src_scales = src_dir.join(DIR_SCALES);
    if src_scales.is_dir() {
        let mut scale_names = Vec::new();
        for entry_res in fs::read_dir(&src_scales).map_err(Error::Io)? {
            let entry = entry_res.map_err(Error::Io)?;
            let path = entry.path();
            if path.is_file()
                && let Some(name) = path.file_name().and_then(|n| n.to_str())
                && name.starts_with(SCALE_FILE_PREFIX)
                && name.ends_with(SCALE_FILE_SUFFIX)
            {
                scale_names.push(name.to_owned());
            }
        }
        scale_names.sort();
        if !scale_names.is_empty() {
            let dst_scales = dst_dir.join(DIR_SCALES);
            fs::create_dir_all(&dst_scales).map_err(Error::Io)?;
            for name in scale_names {
                written = written.saturating_add(
                    fs::copy(src_scales.join(&name), dst_scales.join(&name)).map_err(Error::Io)?,
                );
            }
        }
    }

    let src_tok_dir = src_dir.join(DIR_TOKENIZER);
    if src_tok_dir.is_dir() {
        let dst_tok_dir = dst_dir.join(DIR_TOKENIZER);
        fs::create_dir_all(&dst_tok_dir).map_err(Error::Io)?;
        let mut tok_names = Vec::new();
        for entry_res in fs::read_dir(&src_tok_dir).map_err(Error::Io)? {
            let entry = entry_res.map_err(Error::Io)?;
            let path = entry.path();
            if path.is_file()
                && let Some(name) = path.file_name().and_then(|n| n.to_str())
            {
                tok_names.push(name.to_owned());
            }
        }
        tok_names.sort();
        for name in tok_names {
            written = written.saturating_add(
                fs::copy(src_tok_dir.join(&name), dst_tok_dir.join(&name)).map_err(Error::Io)?,
            );
        }
    } else if src_dir.join(FILE_TOKENIZER_JSON).is_file() {
        written = written.saturating_add(
            fs::copy(
                src_dir.join(FILE_TOKENIZER_JSON),
                dst_dir.join(FILE_TOKENIZER_JSON),
            )
            .map_err(Error::Io)?,
        );
    }
    Ok(written)
}

fn copy_or_link_local_ple(
    src_dir: &Path,
    dst_dir: &Path,
    opts: &StrataShardSliceOptions,
    has_ple_layers: bool,
) -> Result<(bool, u64)> {
    let src_ple_path = src_dir.join(FILE_PLE_GGUF);
    let dst_ple_path = dst_dir.join(FILE_PLE_GGUF);
    if opts.include_ple && src_ple_path.is_file() {
        if dst_ple_path.exists() {
            fs::remove_file(&dst_ple_path).map_err(Error::Io)?;
        }
        let linked = if opts.hardlink_ple {
            match fs::hard_link(&src_ple_path, &dst_ple_path) {
                Ok(()) => true,
                Err(err) => {
                    tracing::info!(
                        src = %src_ple_path.display(),
                        dst = %dst_ple_path.display(),
                        error = %err,
                        "hard_link for ple-fp8.gguf unavailable; falling back to streaming copy"
                    );
                    false
                }
            }
        } else {
            false
        };
        if !linked {
            let ple_len = fs::metadata(&src_ple_path).map_err(Error::Io)?.len();
            stream_copy_file_range(&src_ple_path, 0, ple_len, &dst_ple_path)?;
        }
        let len = fs::metadata(&dst_ple_path).map_err(Error::Io)?.len();
        Ok((true, len))
    } else if opts.include_ple && has_ple_layers {
        Err(Error::Config(format!(
            "include_ple=true requested but source {} is missing",
            src_ple_path.display()
        )))
    } else {
        if dst_ple_path.is_file() {
            fs::remove_file(&dst_ple_path).map_err(Error::Io)?;
        }
        Ok((false, 0))
    }
}

fn copy_or_link_local_mtp(
    src_dir: &Path,
    dst_dir: &Path,
    opts: &StrataShardSliceOptions,
) -> Result<u64> {
    let src_mtp = src_dir.join(DIR_MTP);
    let dst_mtp = dst_dir.join(DIR_MTP);
    if !opts.include_head_io || !src_mtp.join(FILE_MTP_DENSE_TXT).is_file() {
        if dst_mtp.is_dir() {
            fs::remove_dir_all(&dst_mtp).map_err(Error::Io)?;
        }
        return Ok(0);
    }
    fs::create_dir_all(&dst_mtp).map_err(Error::Io)?;
    let mut written = 0u64;
    for name in [FILE_MTP_DENSE_TXT, FILE_MTP_DENSE_BIN] {
        let src_p = src_mtp.join(name);
        if !src_p.is_file() {
            return Err(Error::Config(format!(
                "source native MTP directory {} missing required file {name}",
                src_mtp.display()
            )));
        }
        let len = fs::metadata(&src_p).map_err(Error::Io)?.len();
        stream_copy_file_range(&src_p, 0, len, &dst_mtp.join(name))?;
        written = written.saturating_add(len);
    }
    let src_dv = src_mtp.join(FILE_MTP_DRAFT_VOCAB_BIN);
    if src_dv.is_file() {
        written = written.saturating_add(
            fs::copy(&src_dv, dst_mtp.join(FILE_MTP_DRAFT_VOCAB_BIN)).map_err(Error::Io)?,
        );
    }
    let src_exp = src_mtp.join(FILE_MTP_EXPERTS_BIN);
    if !src_exp.is_file() {
        return Err(Error::Config(format!(
            "source native MTP directory {} missing required file {FILE_MTP_EXPERTS_BIN}",
            src_mtp.display()
        )));
    }
    let dst_exp = dst_mtp.join(FILE_MTP_EXPERTS_BIN);
    if dst_exp.exists() {
        fs::remove_file(&dst_exp).map_err(Error::Io)?;
    }
    let linked = if opts.hardlink_ple {
        match fs::hard_link(&src_exp, &dst_exp) {
            Ok(()) => true,
            Err(err) => {
                tracing::info!(
                    src = %src_exp.display(),
                    dst = %dst_exp.display(),
                    error = %err,
                    "hard_link for mtp/experts.bin unavailable; falling back to streaming copy"
                );
                false
            }
        }
    } else {
        false
    };
    if !linked {
        let exp_len = fs::metadata(&src_exp).map_err(Error::Io)?.len();
        stream_copy_file_range(&src_exp, 0, exp_len, &dst_exp)?;
    }
    let final_exp_len = fs::metadata(&dst_exp).map_err(Error::Io)?.len();
    Ok(written.saturating_add(final_exp_len))
}

fn write_shard_manifest_atomic(dst_dir: &Path, manifest: &StrataShardManifest) -> Result<u64> {
    manifest.validate()?;
    let bytes = serde_json::to_vec_pretty(manifest).map_err(|e| {
        Error::Config(format!(
            "failed serializing {FILE_STRATA_SHARD_MANIFEST}: {e}"
        ))
    })?;
    let tmp_path = dst_dir.join(FILE_STRATA_SHARD_MANIFEST_TMP);
    let final_path = dst_dir.join(FILE_STRATA_SHARD_MANIFEST);
    fs::write(&tmp_path, &bytes).map_err(Error::Io)?;
    fs::rename(&tmp_path, &final_path).map_err(Error::Io)?;
    Ok(bytes.len() as u64)
}

fn validate_safe_rel_path(rel: &str) -> Result<&Path> {
    let path = Path::new(rel);
    if rel.is_empty() || rel.contains('\\') {
        return Err(Error::Config(format!(
            "invalid relative shard asset path '{rel}'"
        )));
    }
    for comp in path.components() {
        if matches!(
            comp,
            std::path::Component::ParentDir
                | std::path::Component::RootDir
                | std::path::Component::Prefix(_)
        ) {
            return Err(Error::Config(format!(
                "unsafe path traversal in shard asset '{rel}'"
            )));
        }
    }
    Ok(path)
}

fn write_remote_small_metadata(sources: &StrataRemoteSliceSources, dst_dir: &Path) -> Result<u64> {
    let mut written = 0u64;
    if let Some(ref mj) = sources.model_json {
        fs::write(dst_dir.join(FILE_MODEL_JSON), mj).map_err(Error::Io)?;
        written = written.saturating_add(mj.len() as u64);
    }
    fs::write(dst_dir.join(FILE_LABELS_BIN), &sources.labels_bin).map_err(Error::Io)?;
    written = written.saturating_add(sources.labels_bin.len() as u64);
    if !sources.scales_f32.is_empty() {
        let dst_scales = dst_dir.join(DIR_SCALES);
        fs::create_dir_all(&dst_scales).map_err(Error::Io)?;
        for (&layer, raw) in &sources.scales_f32 {
            let p = dst_scales.join(format!("{SCALE_FILE_PREFIX}{layer}{SCALE_FILE_SUFFIX}"));
            fs::write(&p, raw).map_err(Error::Io)?;
            written = written.saturating_add(raw.len() as u64);
        }
    }
    for (rel, raw) in &sources.tokenizer_files {
        let rel_path = validate_safe_rel_path(rel)?;
        let full = dst_dir.join(rel_path);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).map_err(Error::Io)?;
        }
        fs::write(&full, raw).map_err(Error::Io)?;
        written = written.saturating_add(raw.len() as u64);
    }
    Ok(written)
}

fn validate_local_source_dir(src_dir: &Path, dst_dir: &Path) -> Result<std::path::PathBuf> {
    if !src_dir.is_dir() {
        return Err(Error::Config(format!(
            "source StrataPack directory does not exist: {}",
            src_dir.display()
        )));
    }
    if StrataShardManifest::read_optional(src_dir)?.is_some() {
        return Err(Error::Config(format!(
            "source directory {} is already a sliced shard; slice from the full parent StrataPack",
            src_dir.display()
        )));
    }
    let canon_src = fs::canonicalize(src_dir).map_err(Error::Io)?;
    if dst_dir.exists() {
        let canon_dst = fs::canonicalize(dst_dir).map_err(Error::Io)?;
        if canon_src == canon_dst {
            return Err(Error::Config(format!(
                "refusing to slice StrataPack in place (src_dir == dst_dir: {})",
                canon_src.display()
            )));
        }
    }
    for name in [
        FILE_SKELETON_GGUF,
        FILE_NATIVE_EXPERTS,
        FILE_EXPERTS_BIN,
        FILE_LABELS_BIN,
    ] {
        let p = src_dir.join(name);
        if !p.is_file() {
            return Err(Error::Config(format!(
                "source StrataPack missing required file {}",
                p.display()
            )));
        }
    }
    Ok(canon_src)
}

/// Slice a complete local `StrataPack` directory into a self-contained layer-scoped shard at `dst_dir`.
///
/// Streams multi-GB `model-skeleton.gguf`, `experts.bin`, and `latent_dense_q{4,8}.bin` ranges
/// using a `4 MiB` buffer (zero full-file RAM materialization) and atomically writes
/// `strata_shard.json` on completion.
///
/// # Errors
/// Fails loudly on `src_dir == dst_dir`, missing/corrupt source pack files, invalid layer bounds,
/// or filesystem I/O failures.
pub fn slice_local_strata_pack(
    src_dir: &Path,
    dst_dir: &Path,
    opts: &StrataShardSliceOptions,
) -> Result<StrataShardSliceReceipt> {
    let canon_src = validate_local_source_dir(src_dir, dst_dir)?;
    let skel_src_path = src_dir.join(FILE_SKELETON_GGUF);
    let native_src_path = src_dir.join(FILE_NATIVE_EXPERTS);
    let experts_src_path = src_dir.join(FILE_EXPERTS_BIN);
    let labels_src_path = src_dir.join(FILE_LABELS_BIN);

    let mut skel_file = File::open(&skel_src_path).map_err(Error::Io)?;
    let skel_src_len = skel_file.metadata().map_err(Error::Io)?.len();
    let skel_hdr = parse_gguf_v3_header(
        &mut skel_file,
        skel_src_len,
        &skel_src_path.display().to_string(),
    )?;
    let geom = parse_skeleton_geometry(&skel_hdr)?;
    validate_slice_options(opts, geom.n_layers)?;

    let native_text = fs::read_to_string(&native_src_path).map_err(Error::Io)?;
    let src_experts = parse_native_experts_txt(&native_text, &geom)?;
    let actual_exp_len = fs::metadata(&experts_src_path).map_err(Error::Io)?.len();
    if actual_exp_len != src_experts.total_bytes {
        return Err(Error::Config(format!(
            "source {} size {actual_exp_len} B != native_experts.txt total {} B",
            experts_src_path.display(),
            src_experts.total_bytes
        )));
    }

    let q4_src = src_dir.join(FILE_DU_Q4);
    let q8_src = src_dir.join(FILE_DU_Q8);
    let q4_len = file_len_opt(&q4_src);
    let q8_len = file_len_opt(&q8_src);
    let (du_file_name, du_src_path, du_src_len, du_is_q4) = if opts.prefer_q4_du && q4_len > 0 {
        (FILE_DU_Q4, q4_src, q4_len, true)
    } else if q8_len > 0 {
        (FILE_DU_Q8, q8_src, q8_len, false)
    } else if q4_len > 0 {
        (FILE_DU_Q4, q4_src, q4_len, true)
    } else {
        return Err(Error::Config(format!(
            "source StrataPack {} contains neither {FILE_DU_Q4} nor {FILE_DU_Q8}",
            src_dir.display()
        )));
    };
    let du_spec = LatentDenseSpec::from_file_size(
        du_src_len,
        geom.n_layers,
        geom.n_embd,
        src_experts.latent_dim,
        du_is_q4,
        &du_src_path,
    )?;
    let labels_raw = fs::read(&labels_src_path).map_err(Error::Io)?;
    let _validated_labels = parse_expert_labels(
        &labels_raw,
        geom.n_layers,
        geom.n_expert,
        du_spec.num_groups,
    )?;

    fs::create_dir_all(dst_dir).map_err(Error::Io)?;
    if fs::canonicalize(dst_dir).map_err(Error::Io)? == canon_src {
        return Err(Error::Config(format!(
            "refusing to slice StrataPack in place (src_dir == dst_dir: {})",
            canon_src.display()
        )));
    }

    let mut small_bytes = copy_small_local_metadata(src_dir, dst_dir)?;
    let (sliced_native_txt, exp_start_off, sliced_exp_bytes) =
        format_sliced_native_experts_txt(&native_text, &src_experts, &opts.layer_range)?;
    fs::write(
        dst_dir.join(FILE_NATIVE_EXPERTS),
        sliced_native_txt.as_bytes(),
    )
    .map_err(Error::Io)?;
    small_bytes = small_bytes.saturating_add(sliced_native_txt.len() as u64);

    stream_copy_file_range(
        &experts_src_path,
        exp_start_off,
        sliced_exp_bytes,
        &dst_dir.join(FILE_EXPERTS_BIN),
    )?;

    let active_layers = opts.layer_range.end - opts.layer_range.start;
    let du_start_off = if active_layers > 0 {
        du_spec.layer_d_offset(opts.layer_range.start)
    } else {
        0
    };
    let sliced_du_bytes = (active_layers as u64).saturating_mul(du_spec.layer_stride_bytes());
    stream_copy_file_range(
        &du_src_path,
        du_start_off,
        sliced_du_bytes,
        &dst_dir.join(du_file_name),
    )?;

    let mut dst_skel = BufWriter::with_capacity(
        BUF_WRITER_BYTES,
        File::create(dst_dir.join(FILE_SKELETON_GGUF)).map_err(Error::Io)?,
    );
    let gguf_summary = slice_gguf_v3_stream(
        &mut skel_file,
        skel_src_len,
        &mut dst_skel,
        opts.layer_range.clone(),
        opts.include_head_io,
        &skel_src_path.display().to_string(),
    )?;

    let (ple_included, ple_bytes) =
        copy_or_link_local_ple(src_dir, dst_dir, opts, !geom.ple.layers.is_empty())?;
    let mtp_bytes = copy_or_link_local_mtp(src_dir, dst_dir, opts)?;
    small_bytes = small_bytes.saturating_add(mtp_bytes);
    let manifest = StrataShardManifest {
        format_version: STRATA_SHARD_MANIFEST_VERSION,
        total_layers: geom.n_layers,
        start_layer: opts.layer_range.start,
        end_layer: opts.layer_range.end,
        include_head_io: opts.include_head_io,
        include_ple: ple_included,
        du_file: du_file_name.to_owned(),
        du_num_groups: du_spec.num_groups,
        experts_bytes: sliced_exp_bytes,
        du_bytes: sliced_du_bytes,
    };
    let manifest_bytes = write_shard_manifest_atomic(dst_dir, &manifest)?;
    let total_bytes = gguf_summary
        .bytes_written
        .saturating_add(sliced_exp_bytes)
        .saturating_add(sliced_du_bytes)
        .saturating_add(ple_bytes)
        .saturating_add(small_bytes)
        .saturating_add(manifest_bytes);

    Ok(StrataShardSliceReceipt {
        output_dir: dst_dir.to_path_buf(),
        layer_range: opts.layer_range.clone(),
        include_head_io: opts.include_head_io,
        include_ple: ple_included,
        skeleton_bytes: gguf_summary.bytes_written,
        experts_bytes: sliced_exp_bytes,
        du_bytes: sliced_du_bytes,
        ple_bytes,
        total_bytes,
        kept_tensors: gguf_summary.kept_tensors,
    })
}

/// Slice a remote or in-memory `StrataPack` over [`ByteSource`] handles (e.g. HTTP `Range`) into
/// a self-contained local shard directory at `dst_dir` without downloading full weight files.
///
/// # Errors
/// Fails loudly on malformed remote headers/manifests, invalid layer bounds, missing required PLE
/// source when `opts.include_ple == true`, or I/O errors.
pub fn slice_remote_strata_pack_from_sources(
    sources: &StrataRemoteSliceSources,
    dst_dir: &Path,
    opts: &StrataShardSliceOptions,
) -> Result<StrataShardSliceReceipt> {
    let skel_hdr =
        parse_gguf_v3_header_from_byte_source(sources.skeleton_gguf.as_ref(), FILE_SKELETON_GGUF)?;
    let geom = parse_skeleton_geometry(&skel_hdr)?;
    validate_slice_options(opts, geom.n_layers)?;

    let native_text = std::str::from_utf8(&sources.native_experts_txt).map_err(|e| {
        Error::Config(format!(
            "invalid UTF-8 in remote {FILE_NATIVE_EXPERTS}: {e}"
        ))
    })?;
    let src_experts = parse_native_experts_txt(native_text, &geom)?;
    if sources.experts_bin.len_u64() != src_experts.total_bytes {
        return Err(Error::Config(format!(
            "remote {FILE_EXPERTS_BIN} size {} B != native_experts.txt total {} B",
            sources.experts_bin.len_u64(),
            src_experts.total_bytes
        )));
    }
    let du_file_name = if sources.latent_dense_is_q4 {
        FILE_DU_Q4
    } else {
        FILE_DU_Q8
    };
    let du_spec = LatentDenseSpec::from_byte_len(
        sources.latent_dense.len_u64(),
        geom.n_layers,
        geom.n_embd,
        src_experts.latent_dim,
        sources.latent_dense_is_q4,
        du_file_name,
    )?;
    let _validated_labels = parse_expert_labels(
        &sources.labels_bin,
        geom.n_layers,
        geom.n_expert,
        du_spec.num_groups,
    )?;

    fs::create_dir_all(dst_dir).map_err(Error::Io)?;
    let mut small_bytes = write_remote_small_metadata(sources, dst_dir)?;
    let (sliced_native_txt, exp_start_off, sliced_exp_bytes) =
        format_sliced_native_experts_txt(native_text, &src_experts, &opts.layer_range)?;
    fs::write(
        dst_dir.join(FILE_NATIVE_EXPERTS),
        sliced_native_txt.as_bytes(),
    )
    .map_err(Error::Io)?;
    small_bytes = small_bytes.saturating_add(sliced_native_txt.len() as u64);

    stream_copy_byte_source_range(
        sources.experts_bin.as_ref(),
        exp_start_off,
        sliced_exp_bytes,
        &dst_dir.join(FILE_EXPERTS_BIN),
        FILE_EXPERTS_BIN,
    )?;

    let active_layers = opts.layer_range.end - opts.layer_range.start;
    let du_start_off = if active_layers > 0 {
        du_spec.layer_d_offset(opts.layer_range.start)
    } else {
        0
    };
    let sliced_du_bytes = (active_layers as u64).saturating_mul(du_spec.layer_stride_bytes());
    stream_copy_byte_source_range(
        sources.latent_dense.as_ref(),
        du_start_off,
        sliced_du_bytes,
        &dst_dir.join(du_file_name),
        du_file_name,
    )?;

    let mut dst_skel = BufWriter::with_capacity(
        BUF_WRITER_BYTES,
        File::create(dst_dir.join(FILE_SKELETON_GGUF)).map_err(Error::Io)?,
    );
    let gguf_summary = slice_gguf_v3_from_byte_source(
        sources.skeleton_gguf.as_ref(),
        &mut dst_skel,
        opts.layer_range.clone(),
        opts.include_head_io,
        FILE_SKELETON_GGUF,
    )?;

    let dst_ple_path = dst_dir.join(FILE_PLE_GGUF);
    let (ple_included, ple_bytes) = if opts.include_ple {
        if let Some(ref ple_src) = sources.ple_gguf {
            let ple_len = ple_src.len_u64();
            stream_copy_byte_source_range(
                ple_src.as_ref(),
                0,
                ple_len,
                &dst_ple_path,
                FILE_PLE_GGUF,
            )?;
            (true, ple_len)
        } else if !geom.ple.layers.is_empty() {
            return Err(Error::Config(format!(
                "include_ple=true requested but remote {FILE_PLE_GGUF} source is absent"
            )));
        } else {
            (false, 0)
        }
    } else {
        if dst_ple_path.is_file() {
            fs::remove_file(&dst_ple_path).map_err(Error::Io)?;
        }
        (false, 0)
    };

    let manifest = StrataShardManifest {
        format_version: STRATA_SHARD_MANIFEST_VERSION,
        total_layers: geom.n_layers,
        start_layer: opts.layer_range.start,
        end_layer: opts.layer_range.end,
        include_head_io: opts.include_head_io,
        include_ple: ple_included,
        du_file: du_file_name.to_owned(),
        du_num_groups: du_spec.num_groups,
        experts_bytes: sliced_exp_bytes,
        du_bytes: sliced_du_bytes,
    };
    let manifest_bytes = write_shard_manifest_atomic(dst_dir, &manifest)?;
    let total_bytes = gguf_summary
        .bytes_written
        .saturating_add(sliced_exp_bytes)
        .saturating_add(sliced_du_bytes)
        .saturating_add(ple_bytes)
        .saturating_add(small_bytes)
        .saturating_add(manifest_bytes);

    Ok(StrataShardSliceReceipt {
        output_dir: dst_dir.to_path_buf(),
        layer_range: opts.layer_range.clone(),
        include_head_io: opts.include_head_io,
        include_ple: ple_included,
        skeleton_bytes: gguf_summary.bytes_written,
        experts_bytes: sliced_exp_bytes,
        du_bytes: sliced_du_bytes,
        ple_bytes,
        total_bytes,
        kept_tensors: gguf_summary.kept_tensors,
    })
}
