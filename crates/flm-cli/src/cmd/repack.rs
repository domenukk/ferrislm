//! Safetensors file repackaging and direct-I/O 4096-byte alignment utilities.

use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};

use clap::Args;
use serde_json::{Map, Value};

const REPACK_MODE_ALIGN_4096: &str = "align_4096";

#[derive(Debug, serde::Serialize)]
struct RepackAlignReportJson<'a> {
    dir: &'a Path,
    mode: &'static str,
    repacked_files: &'a [PathBuf],
    repacked_count: usize,
    tokenizer_flmtok: Option<&'a Path>,
}

/// Arguments for the repack command.
#[derive(Debug, Args)]
pub struct RepackArgs {
    /// Directory containing .safetensors files to repack.
    pub dir: PathBuf,
}

/// Run the repack command to pad safetensors files.
///
/// # Errors
/// Returns [`flm_common::Error`] if reading directory or repacking fails.
pub fn run_repack(args: &RepackArgs) -> flm_common::Result<()> {
    let entries = fs::read_dir(&args.dir).map_err(flm_common::Error::Io)?;

    crate::out_println!("Repacking .safetensors files in {:?}", args.dir);
    crate::out_println!(
        "NOTE: Skipping ContiguousBundle restacking (only applying 4096-byte alignment padding for O_DIRECT compliance)."
    );

    let mut repacked_files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(flm_common::Error::Io)?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            repack_file(&path)?;
            repacked_files.push(path);
        }
    }

    let tok_json = args.dir.join(flm_tokenizer::bpe::filenames::TOKENIZER_JSON);
    let tokenizer_flmtok = if tok_json.exists() {
        crate::out_println!("Compiling precompiled tokenizer.flmtok in {:?}", args.dir);
        let flmtok_path = flm_tokenizer::flmtok::compile_flmtok_in_dir(&args.dir)?;
        crate::out_println!("  -> Wrote {flmtok_path:?}");
        Some(flmtok_path)
    } else {
        None
    };

    if crate::output::is_json() {
        crate::out_json!(&RepackAlignReportJson {
            dir: &args.dir,
            mode: REPACK_MODE_ALIGN_4096,
            repacked_files: &repacked_files,
            repacked_count: repacked_files.len(),
            tokenizer_flmtok: tokenizer_flmtok.as_deref(),
        });
    }

    Ok(())
}

fn repack_file(path: &Path) -> flm_common::Result<()> {
    crate::out_println!("Processing {path:?}...");
    let data = fs::read(path).map_err(flm_common::Error::Io)?;
    if data.len() < 8 {
        return Err(flm_common::Error::Header(
            "File too small to contain safetensors header length".to_owned(),
        ));
    }

    let mut len_buf = [0u8; 8];
    if let Some(slice) = data.get(..8) {
        len_buf.copy_from_slice(slice);
    }
    let header_len_u64 = u64::from_le_bytes(len_buf);
    let header_len = usize::try_from(header_len_u64).map_err(|e| {
        flm_common::Error::Header(format!("Invalid header length {header_len_u64}: {e}"))
    })?;

    let header_end = 8usize.checked_add(header_len).ok_or_else(|| {
        flm_common::Error::Header(format!("Safetensors header length overflow: {header_len}"))
    })?;
    let Some(header_bytes) = data.get(8..header_end) else {
        return Err(flm_common::Error::Header(
            "Truncated safetensors file header".to_owned(),
        ));
    };
    let Some(buffer_data) = data.get(header_end..) else {
        return Err(flm_common::Error::Header(
            "Truncated safetensors file data".to_owned(),
        ));
    };

    // Parse json
    let mut json: Map<String, Value> = serde_json::from_slice(header_bytes)
        .map_err(|e| flm_common::Error::Header(format!("Invalid json: {e}")))?;

    // Always remove existing `pad` from __metadata__ if it exists to normalize
    if let Some(Value::Object(mut meta)) = json.get("__metadata__").cloned() {
        meta.remove("pad");
        json.insert("__metadata__".to_owned(), Value::Object(meta));
    }

    // Convert to unpadded string
    let unpadded = serde_json::to_string(&json)
        .map_err(|e| flm_common::Error::Header(format!("Serialization error: {e}")))?;

    // We want 8 (len) + N (json len) % 4096 == 0
    // => N % 4096 == 4088
    let current_len = unpadded.len();

    // If we just add spaces at the end of the JSON string:
    let needed = if current_len % 4096 == 4088 {
        0
    } else {
        (4088 - (current_len % 4096)).rem_euclid(4096)
    };

    let padded_str = format!("{unpadded}{}", " ".repeat(needed));
    let padded_len = padded_str.len();

    assert_eq!(padded_len % 4096, 4088);

    // Write back
    let new_path = path.with_extension("safetensors.tmp");
    let mut out = File::create(&new_path).map_err(flm_common::Error::Io)?;

    let padded_len_u64 = u64::try_from(padded_len)
        .map_err(|e| flm_common::Error::Header(format!("Invalid padded length: {e}")))?;
    out.write_all(&padded_len_u64.to_le_bytes())
        .map_err(flm_common::Error::Io)?;
    out.write_all(padded_str.as_bytes())
        .map_err(flm_common::Error::Io)?;
    out.write_all(buffer_data).map_err(flm_common::Error::Io)?;

    fs::rename(new_path, path).map_err(flm_common::Error::Io)?;
    crate::out_println!("  -> Aligned to 4096 boundary (header len: {padded_len})");

    Ok(())
}
