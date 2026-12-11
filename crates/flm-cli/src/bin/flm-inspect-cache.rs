//!
//! Another bin.
//! Inspect cache binary.
#![forbid(unsafe_code)]

use std::{env, fs::File, io::Read};

use xxhash_rust::xxh3::xxh3_64;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let is_help = match args.get(1) {
        Some(a) => a == "--help" || a == "-h",
        None => false,
    };
    if args.len() < 2 || is_help {
        std::io::Write::write_all(
            &mut std::io::stdout(),
            b"Usage: flm-inspect-cache <path.flmprefix>\n",
        )?;
        if args.len() < 2 {
            return Err("Missing argument".into());
        }
        return Ok(());
    }

    let path = args.get(1).ok_or("Missing path argument")?;
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();

    let mut len_bytes = [0u8; 8];
    file.read_exact(&mut len_bytes)?;
    let header_len = usize::try_from(u64::from_le_bytes(len_bytes))?;
    let data_offset = 8usize.checked_add(header_len).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Invalid .flmprefix header length overflow",
        )
    })?;
    if (data_offset as u64) > file_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!("Truncated .flmprefix file: length {file_len} < data_offset {data_offset}"),
        )
        .into());
    }

    let mut header_buf = vec![0u8; header_len];
    file.read_exact(&mut header_buf)?;

    let header_json: serde_json::Value = serde_json::from_slice(&header_buf)?;
    let metadata = header_json
        .get("__metadata__")
        .ok_or("Missing __metadata__")?;

    let compat_str = metadata
        .get("compatibility_key")
        .and_then(serde_json::Value::as_str)
        .ok_or("Missing compatibility_key")?;
    let key: flm_common::cache::PrefixCompatibilityKey = serde_json::from_str(compat_str)?;

    std::io::Write::write_all(
        &mut std::io::stdout(),
        format!("PrefixCompatibilityKey: {key:?}\n").as_bytes(),
    )?;

    std::io::Write::write_all(
        &mut std::io::stdout(),
        format!(
            "Header alignment check (data_offset % 16384 == 0): {}\n",
            data_offset.is_multiple_of(16_384)
        )
        .as_bytes(),
    )?;

    let file_len_usize = usize::try_from(file_len)?;
    let payload_len = file_len_usize.checked_sub(data_offset).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!("Truncated .flmprefix file: length {file_len} < data_offset {data_offset}"),
        )
    })?;

    let mut payload = vec![0u8; payload_len];
    file.read_exact(&mut payload)?;

    let hash = xxh3_64(&payload);
    std::io::Write::write_all(
        &mut std::io::stdout(),
        format!("Payload xxh3 hash: {hash:016x}\n").as_bytes(),
    )?;
    Ok(())
}
