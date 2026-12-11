//! Extended agent CLI applets (`md5sum`, `sha1sum`, `bc`) for `flm-box`.

use md5::Md5;
use sha1_smol::Sha1;
use sha2::{Digest, Sha256};

use crate::vfs::{BoxEnv, BoxError, BoxVfs, CommandOutput};

const MD5_HEX_LEN: usize = 32;
const SHA1_HEX_LEN: usize = 40;

pub(super) fn applet_hash_compat(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    hex_len: usize,
) -> Result<CommandOutput, BoxError> {
    let files: Vec<String> = args
        .iter()
        .filter(|a| !a.starts_with('-'))
        .cloned()
        .collect();
    let mut out = String::new();
    let hash_bytes = |data: &[u8]| -> String {
        match hex_len {
            MD5_HEX_LEN => compute_rfc1321_md5_hex(data),
            SHA1_HEX_LEN => Sha1::from(data).digest().to_string(),
            _ => {
                let full = hex::encode(Sha256::digest(data));
                full.get(0..hex_len).unwrap_or(&full).to_owned()
            }
        }
    };
    if files.is_empty() {
        let h = hash_bytes(env.stdin.as_bytes());
        out.push_str(&h);
        out.push_str("  -\n");
    } else {
        for f in &files {
            let resolved = env.resolve_path(f)?;
            let bytes = vfs.read_file(&resolved)?;
            let h = hash_bytes(&bytes);
            out.push_str(&h);
            out.push_str("  ");
            out.push_str(f);
            out.push('\n');
        }
    }
    Ok(CommandOutput::success(out))
}

/// Computes the lowercase RFC 1321 MD5 hex digest of `data` via [`md5::Md5`].
#[must_use]
pub fn compute_rfc1321_md5_hex(data: &[u8]) -> String {
    hex::encode(Md5::digest(data))
}

/// Computes the lowercase FIPS 180-4 SHA-1 hex digest of `data` via [`sha1_smol::Sha1`].
#[must_use]
pub fn compute_sha1_hex(data: &[u8]) -> String {
    hex::encode(Sha1::from(data).digest().bytes())
}

pub(super) fn applet_bc(args: &[String], env: &BoxEnv) -> CommandOutput {
    let input = if env.stdin.trim().is_empty() {
        args.iter()
            .filter(|a| !a.starts_with('-'))
            .cloned()
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        env.stdin.clone()
    };
    let mut out = String::new();
    let mut scale = 2usize;
    for stmt in input.split(['\n', ';']) {
        let s = stmt.trim();
        if s.is_empty() {
            continue;
        }
        if let Some(rest) = s.strip_prefix("scale") {
            if let Some(eq_rhs) = rest.trim().strip_prefix('=')
                && let Ok(parsed) = eq_rhs.trim().parse::<usize>()
            {
                scale = parsed.min(12);
            }
            continue;
        }
        if let Some(val) = eval_simple_bc_expr(s) {
            if (val.fract()).abs() < 1e-12 && scale == 0 {
                let rounded = format!("{val:.0}");
                out.push_str(&rounded);
                out.push('\n');
            } else {
                let formatted = format!("{val:.scale$}");
                let trimmed = if formatted.contains('.') {
                    formatted.trim_end_matches('0').trim_end_matches('.')
                } else {
                    &formatted
                };
                out.push_str(trimmed);
                out.push('\n');
            }
        }
    }
    CommandOutput::success(out)
}

fn eval_simple_bc_expr(expr: &str) -> Option<f64> {
    let trimmed = expr.trim();
    match trimmed.parse::<f64>() {
        Ok(v) => return Some(v),
        Err(_not_literal) => {}
    }
    for op in ['+', '-', '*', '/'] {
        if let Some(idx) = trimmed.rfind(op)
            && idx > 0
        {
            let lhs = eval_simple_bc_expr(trimmed.get(..idx)?)?;
            let rhs = eval_simple_bc_expr(trimmed.get(idx + 1..)?)?;
            return match op {
                '+' => Some(lhs + rhs),
                '-' => Some(lhs - rhs),
                '*' => Some(lhs * rhs),
                '/' if rhs.abs() > 1e-15 => Some(lhs / rhs),
                _ => None,
            };
        }
    }
    None
}
