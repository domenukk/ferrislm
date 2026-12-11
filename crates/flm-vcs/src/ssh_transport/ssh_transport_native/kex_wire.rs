//! SSH transport key-exchange hash, `KEXINIT` wire framing, banner/unencrypted packet I/O, and `mpint` encoding.

use std::{
    io::{Read, Write},
    net::TcpStream,
};

use ring::rand::{SecureRandom, SystemRandom};
use sha2::{Digest, Sha256};

use super::{SSH_MSG_KEXINIT, write_wire_bytes};
use crate::VcsError;

pub(super) fn derive_ssh_key_bytes<const N: usize>(
    k_mpint: &[u8],
    h: &[u8; 32],
    letter: u8,
    session_id: &[u8; 32],
) -> [u8; N] {
    let mut hasher = Sha256::new();
    hasher.update(k_mpint);
    hasher.update(h);
    hasher.update([letter]);
    hasher.update(session_id);
    let digest = hasher.finalize();
    let mut out = [0u8; N];
    if let Some(src) = digest.get(..N) {
        out.copy_from_slice(src);
    }
    out
}

pub(crate) struct ExchangeHashInputs<'a> {
    pub(crate) v_c: &'a [u8],
    pub(crate) v_s: &'a [u8],
    pub(crate) i_c: &'a [u8],
    pub(crate) i_s: &'a [u8],
    pub(crate) k_s: &'a [u8],
    pub(crate) q_c: &'a [u8],
    pub(crate) q_s: &'a [u8],
    pub(crate) k_mpint: &'a [u8],
}

pub(crate) fn compute_exchange_hash(inputs: &ExchangeHashInputs<'_>) -> [u8; 32] {
    let mut hasher = Sha256::new();
    let mut buf = Vec::with_capacity(512);
    write_wire_bytes(&mut buf, inputs.v_c);
    write_wire_bytes(&mut buf, inputs.v_s);
    write_wire_bytes(&mut buf, inputs.i_c);
    write_wire_bytes(&mut buf, inputs.i_s);
    write_wire_bytes(&mut buf, inputs.k_s);
    write_wire_bytes(&mut buf, inputs.q_c);
    write_wire_bytes(&mut buf, inputs.q_s);
    buf.extend_from_slice(inputs.k_mpint);
    hasher.update(&buf);
    hasher.finalize().into()
}

pub(crate) fn build_kexinit_payload(rng: &SystemRandom) -> Result<Vec<u8>, VcsError> {
    let mut cookie = [0u8; 16];
    rng.fill(&mut cookie)
        .map_err(|err| VcsError::InvalidOperation {
            detail: format!("SystemRandom fill failed: {err}"),
        })?;
    let mut out = Vec::with_capacity(256);
    out.push(SSH_MSG_KEXINIT);
    out.extend_from_slice(&cookie);
    for list in [
        "curve25519-sha256,curve25519-sha256@libssh.org",
        "ssh-ed25519",
        "aes128-gcm@openssh.com",
        "aes128-gcm@openssh.com",
        "aes128-gcm@openssh.com",
        "aes128-gcm@openssh.com",
        "none",
        "none",
        "",
        "",
    ] {
        write_wire_bytes(&mut out, list.as_bytes());
    }
    out.push(0);
    out.extend_from_slice(&0u32.to_be_bytes());
    Ok(out)
}

pub(crate) fn read_ssh_banner_line(stream: &mut TcpStream) -> std::io::Result<String> {
    let mut line = Vec::with_capacity(64);
    let mut byte = [0u8; 1];
    while line.len() < 255 {
        stream.read_exact(&mut byte)?;
        let [b] = byte;
        if b == b'\n' {
            break;
        }
        if b != b'\r' {
            line.push(b);
        }
    }
    String::from_utf8(line)
        .map_err(|err| std::io::Error::other(format!("Invalid UTF-8 SSH banner: {err}")))
}

pub(crate) fn write_unencrypted_ssh_packet(
    stream: &mut TcpStream,
    payload: &[u8],
    _seq: u32,
) -> std::io::Result<()> {
    let block_size = 8usize;
    let unpadded = 5 + payload.len();
    let rem = unpadded % block_size;
    let mut pad_len = if rem == 0 { 0 } else { block_size - rem };
    if pad_len < 4 {
        pad_len += block_size;
    }
    let packet_len = u32::try_from(1 + payload.len() + pad_len)
        .map_err(|err| std::io::Error::other(format!("SSH packet length overflow: {err}")))?;
    let mut pkt = Vec::with_capacity(4 + packet_len as usize);
    pkt.extend_from_slice(&packet_len.to_be_bytes());
    pkt.push(u8::try_from(pad_len).unwrap_or(4));
    pkt.extend_from_slice(payload);
    pkt.resize(pkt.len() + pad_len, 0u8);
    stream.write_all(&pkt)?;
    stream.flush()
}

pub(crate) fn read_unencrypted_ssh_packet(stream: &mut TcpStream) -> std::io::Result<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf)?;
    let packet_len = u32::from_be_bytes(len_buf) as usize;
    if !(5..=262_144).contains(&packet_len) {
        return Err(std::io::Error::other(
            "Invalid unencrypted SSH packet length",
        ));
    }
    let mut body = vec![0u8; packet_len];
    stream.read_exact(&mut body)?;
    let pad_byte = body
        .first()
        .copied()
        .ok_or_else(|| std::io::Error::other("Empty unencrypted SSH packet"))?;
    let pad_len = usize::from(pad_byte);
    let end = body
        .len()
        .checked_sub(pad_len)
        .ok_or_else(|| std::io::Error::other("Invalid SSH packet padding"))?;
    let payload = body
        .get(1..end)
        .ok_or_else(|| std::io::Error::other("Invalid SSH packet padding"))?;
    Ok(payload.to_vec())
}

pub(crate) fn encode_ssh_mpint(raw: &[u8]) -> Vec<u8> {
    let first_nz = raw.iter().position(|&b| b != 0).unwrap_or(raw.len());
    let stripped = match raw.get(first_nz..) {
        Some(s) => s,
        None => &[],
    };
    let mut mp = Vec::with_capacity(4 + stripped.len() + 1);
    let Some(&first_byte) = stripped.first() else {
        mp.extend_from_slice(&0u32.to_be_bytes());
        return mp;
    };
    let needs_zero_pad = (first_byte & 0x80) != 0;
    let raw_len = stripped.len() + usize::from(needs_zero_pad);
    let len = match u32::try_from(raw_len) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, raw_len, "mpint length exceeded u32");
            return mp;
        }
    };
    mp.extend_from_slice(&len.to_be_bytes());
    if needs_zero_pad {
        mp.push(0);
    }
    mp.extend_from_slice(stripped);
    mp
}
