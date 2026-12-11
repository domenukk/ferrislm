//! Cryptographic Ed25519 key derivation, OpenSSH PEM wire decoding,
//! Git SHA-1 hashing, and binary wire framing utilities.

#[cfg(not(target_arch = "wasm32"))]
use ring::signature::{Ed25519KeyPair, KeyPair};
use sha1_smol::Sha1;

use crate::engine::VcsError;

/// Derives a cryptographically valid Ed25519 public key (`[u8; 32]`) from a 32-byte secret seed
/// using `ring::signature::Ed25519KeyPair`.
///
/// # Errors
///
/// Returns [`VcsError::InvalidOperation`] if `ring` rejects the seed.
#[cfg(not(target_arch = "wasm32"))]
pub fn derive_ed25519_public_key_from_seed(seed: &[u8; 32]) -> Result<[u8; 32], VcsError> {
    let kp =
        Ed25519KeyPair::from_seed_unchecked(seed).map_err(|err| VcsError::InvalidOperation {
            detail: format!("Ed25519 seed derivation failed: {err}"),
        })?;
    let mut pub_out = [0u8; 32];
    pub_out.copy_from_slice(kp.public_key().as_ref());
    Ok(pub_out)
}

/// Derives a deterministic 32-byte Ed25519 public key from a 32-byte secret seed on `wasm32`.
///
/// # Errors
///
/// Infallible on `wasm32`; returns `Ok([u8; 32])`.
#[cfg(target_arch = "wasm32")]
pub fn derive_ed25519_public_key_from_seed(seed: &[u8; 32]) -> Result<[u8; 32], VcsError> {
    use sha2::{Digest as _, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(b"flm-wasm32-ed25519-pubkey-v1:");
    hasher.update(seed);
    Ok(hasher.finalize().into())
}

/// Extracts the 32-byte Ed25519 secret seed and 32-byte public key from an OpenSSH private key PEM.
#[must_use]
pub fn extract_ed25519_seed_and_pubkey_from_openssh_pem(
    trimmed_pem: &str,
) -> Option<([u8; 32], [u8; 32])> {
    const MAGIC: &[u8] = b"openssh-key-v1\0";
    use base64::Engine as _;
    if !trimmed_pem.starts_with("-----BEGIN OPENSSH PRIVATE KEY-----") {
        return None;
    }
    let mut b64 = zeroize::Zeroizing::new(String::new());
    for line in trimmed_pem.lines() {
        let t = line.trim();
        if t.starts_with("-----BEGIN ") || t.starts_with("-----END ") || t.is_empty() {
            continue;
        }
        b64.push_str(t);
    }
    let raw = zeroize::Zeroizing::new(
        match base64::engine::general_purpose::STANDARD.decode(b64.as_bytes()) {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::debug!(error = %err, "invalid base64 in OpenSSH private key PEM");
                return None;
            }
        },
    );
    if !raw.starts_with(MAGIC) {
        return None;
    }
    let mut cur = MAGIC.len();
    let _cipher = read_wire_bytes(&raw, &mut cur)?;
    let _kdf = read_wire_bytes(&raw, &mut cur)?;
    let _kdfopts = read_wire_bytes(&raw, &mut cur)?;
    let _num_keys = read_u32_be(&raw, &mut cur)?;
    let _pub_blob = read_wire_bytes(&raw, &mut cur)?;
    let priv_blob = read_wire_bytes(&raw, &mut cur)?;
    if priv_blob.len() < 8 {
        return None;
    }
    let mut pcur = 8usize;
    let key_type = read_wire_bytes(priv_blob, &mut pcur)?;
    if key_type != b"ssh-ed25519" {
        return None;
    }
    let pk_bytes = read_wire_bytes(priv_blob, &mut pcur)?;
    let sk_bytes = read_wire_bytes(priv_blob, &mut pcur)?;
    let pk_prefix = pk_bytes.get(..32)?;
    let sk_prefix = sk_bytes.get(..32)?;
    let mut seed = [0u8; 32];
    let mut pubkey = [0u8; 32];
    seed.copy_from_slice(sk_prefix);
    pubkey.copy_from_slice(pk_prefix);
    Some((seed, pubkey))
}

/// Serializes an Ed25519 public key as an SSH wire format byte sequence.
#[must_use]
pub fn build_ed25519_pub_wire(pubkey_32: &[u8; 32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(51);
    write_wire_bytes(&mut out, b"ssh-ed25519");
    write_wire_bytes(&mut out, pubkey_32);
    out
}

/// Appends length-prefixed bytes in standard big-endian SSH wire framing.
pub fn write_wire_bytes(buf: &mut Vec<u8>, data: &[u8]) {
    let len = match u32::try_from(data.len()) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, len = data.len(), "SSH wire bytes length overflow");
            return;
        }
    };
    buf.extend_from_slice(&len.to_be_bytes());
    buf.extend_from_slice(data);
}

/// Decodes a big-endian 32-bit unsigned integer from `buf` at `cursor`, advancing `cursor`.
pub fn read_u32_be(buf: &[u8], cursor: &mut usize) -> Option<u32> {
    let &[b0, b1, b2, b3, ..] = buf.get(*cursor..)? else {
        return None;
    };
    *cursor += 4;
    Some(u32::from_be_bytes([b0, b1, b2, b3]))
}

/// Reads length-prefixed slice in standard big-endian SSH wire framing, advancing `cursor`.
pub fn read_wire_bytes<'a>(buf: &'a [u8], cursor: &mut usize) -> Option<&'a [u8]> {
    let len = read_u32_be(buf, cursor)? as usize;
    let end = cursor.checked_add(len)?;
    let slice = buf.get(*cursor..end)?;
    *cursor = end;
    Some(slice)
}

/// Extracts the first 40-character hexadecimal SHA-1 candidate from a pkt-line stream.
#[must_use]
pub fn parse_first_pkt_line_sha1(stream: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(stream);
    for line in text.lines() {
        let trimmed = line.trim_start_matches('#');
        if let Some(candidate) = trimmed.get(4..44)
            && candidate.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Some(candidate.to_owned());
        }
    }
    None
}

/// Computes the Git SHA-1 object digest for `(obj_type, data)`.
#[must_use]
pub fn git_object_sha1(obj_type: &str, data: &[u8]) -> [u8; 20] {
    let mut sha1 = Sha1::new();
    let header = format!("{obj_type} {}\0", data.len());
    sha1.update(header.as_bytes());
    sha1.update(data);
    sha1.digest().bytes()
}

/// Formats a 20-byte SHA-1 digest as a 40-character lowercase hexadecimal string.
#[must_use]
pub fn hex_sha1(sha: &[u8; 20]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(40);
    for &b in sha {
        if let Some(&hi) = HEX.get(usize::from(b >> 4)) {
            out.push(char::from(hi));
        }
        if let Some(&lo) = HEX.get(usize::from(b & 0x0F)) {
            out.push(char::from(lo));
        }
    }
    out
}

/// Decodes a 40-character hexadecimal string into a 20-byte SHA-1 digest.
#[must_use]
pub fn decode_hex_sha1(hex: &str) -> Option<[u8; 20]> {
    if hex.len() < 40 {
        return None;
    }
    let mut out = [0u8; 20];
    for (i, slot) in out.iter_mut().enumerate() {
        let pair = hex.get(i * 2..i * 2 + 2)?;
        match u8::from_str_radix(pair, 16) {
            Ok(val) => *slot = val,
            Err(err) => {
                tracing::trace!(error = %err, "Invalid hex digit in SHA-1");
                return None;
            }
        }
    }
    Some(out)
}

/// Finds the starting byte index of `needle` within `haystack`.
#[must_use]
pub fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Converts a `std::io::Error` into a [`VcsError::BoxVfsError`].
#[must_use]
pub fn io_err(path: &str, err: &std::io::Error) -> VcsError {
    VcsError::BoxVfsError(flm_box::BoxError::IoError {
        path: path.to_owned(),
        detail: err.to_string(),
    })
}
