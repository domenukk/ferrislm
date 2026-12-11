//! Buffered JSON file loading shared by the tokenizer constructors.
//!
//! `serde_json::from_reader` over an unbuffered [`std::fs::File`] pulls bytes one at a time
//! through the [`std::io::Read`] trait. On a 12 MB `tokenizer.json` that costs seconds of pure
//! syscall overhead, so every loader in this crate reads the file whole and parses the slice.

use std::path::Path;

use flm_common::{Error, Result};
use serde_json::Value;

/// Prefix of the error returned when a JSON file cannot be read.
const ERR_READ_PREFIX: &str = "Failed to read ";
/// Prefix of the error returned when a JSON file cannot be parsed.
const ERR_PARSE_PREFIX: &str = "Failed to parse ";

/// Read and parse a JSON file in a single buffered pass.
///
/// # Errors
/// Returns [`Error::Config`] if the file cannot be read or does not hold valid JSON.
pub(crate) fn read_json(path: &Path) -> Result<Value> {
    let bytes = std::fs::read(path)
        .map_err(|e| Error::Config(format!("{ERR_READ_PREFIX}{}: {e}", path.display())))?;
    serde_json::from_slice(&bytes)
        .map_err(|e| Error::Config(format!("{ERR_PARSE_PREFIX}{}: {e}", path.display())))
}

/// Read and parse an optional companion file such as `tokenizer_config.json`.
///
/// A missing companion is not an error — they are genuinely optional. A companion that exists but
/// cannot be read or parsed *is* an error: ignoring malformed configuration is how a tokenizer
/// ends up quietly mis-configured, which is far harder to diagnose than a failed load.
///
/// # Errors
/// Returns [`Error::Config`] if the file exists but cannot be read or parsed.
pub(crate) fn read_json_if_present(path: &Path) -> Result<Option<Value>> {
    if path.exists() {
        read_json(path).map(Some)
    } else {
        Ok(None)
    }
}
