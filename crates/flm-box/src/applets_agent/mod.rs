//! High-frequency agent CLI applets for `flm-box`.
//!
//! Provides the core command-line utilities that autonomous coding/research agents invoke
//! constantly in shell pipelines, build scripts, binary inspection, resource guardrails,
//! and local dev-server health checks:
//! - **Code & text formatting**: `nl`, `printf`, `tac`, `rev`, `column`
//! - **Binary & file-type inspection**: `file` (magic-byte header classifier), `strings`, `readlink`, `ln`, `mktemp`, `chmod`, `rmdir`, `cksum`
//! - **Host resource & dev-server probing**: `free` (`-g`/`-m`/`-h`), `uptime`, `nproc`, `arch`, `hostname`, `df`, `nc`/`netcat` (`-z <host> <port>`), `lsof`, `ps`, `sleep`, `timeout`, `time`, `yes`

mod awk_eval;

use std::fmt::Write as _;

pub(crate) use self::awk_eval::{eval_awk_with_accumulators, render_awk_print_expr};
use crate::{
    applets::read_input_or_files,
    applets_fs::parse_decimal_usize,
    vfs::{BoxEnv, BoxError, BoxVfs, CommandOutput, VfsNodeKind, current_unix_timestamp_ms},
};

/// List of agent-oriented CLI applets implemented in [`crate::applets_agent`].
pub const AGENT_EXTRA_APPLETS: &[&str] = &[
    ":", "[[", "arch", "bc", "chmod", "cksum", "cmp", "column", "comm", "command", "df", "expand",
    "expr", "file", "fold", "free", "hostname", "ln", "lsof", "md5sum", "mktemp", "nc", "netcat",
    "nice", "nl", "nohup", "nproc", "paste", "printf", "ps", "readlink", "rev", "rmdir", "sha1sum",
    "sleep", "strings", "tac", "time", "timeout", "type", "unexpand", "uptime", "yes",
];

/// Dispatches an agent utility applet in [`AGENT_EXTRA_APPLETS`].
///
/// # Errors
///
/// Returns [`BoxError`] if arguments are invalid or VFS operations fail.
pub fn execute_agent_applet(
    applet: &str,
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    match applet {
        ":" | "chmod" => Ok(CommandOutput::success(String::new())),
        "[[" => {
            let trimmed_args = match args.split_last() {
                Some((last, head)) if last == "]]" => head,
                _ => args,
            };
            crate::applets_unix::applet_test(trimmed_args, vfs, env)
        }
        "nl" => applet_nl(args, vfs, env),
        "printf" => Ok(applet_printf(args)),
        "tac" => applet_tac(args, vfs, env),
        "rev" => applet_rev(args, vfs, env),
        "column" => applet_column(args, vfs, env),
        "strings" => applet_strings(args, vfs, env),
        "file" => applet_file(args, vfs, env),
        "cksum" => applet_cksum(args, vfs, env),
        "md5sum" => applet_hash_compat(args, vfs, env, 32),
        "sha1sum" => applet_hash_compat(args, vfs, env, 40),
        "bc" => Ok(applet_bc(args, env)),
        "readlink" => applet_readlink(args, env),
        "ln" => applet_ln(args, vfs, env),
        "mktemp" => applet_mktemp(args, vfs, env),
        "rmdir" => applet_rmdir(args, vfs, env),
        "free" => Ok(applet_free(args, env)),
        "uptime" => Ok(applet_uptime(env)),
        "nproc" => Ok(applet_nproc(env)),
        "arch" => Ok(CommandOutput::success(format!(
            "{}\n",
            std::env::consts::ARCH
        ))),
        "hostname" => Ok(applet_hostname(env)),
        "df" => Ok(applet_df(args, vfs, env)),
        "nc" | "netcat" => Ok(applet_nc(args)),
        "lsof" => Ok(applet_lsof(args)),
        "ps" => Ok(applet_ps(env)),
        "sleep" => Ok(applet_sleep(args)),
        "timeout" => applet_timeout(args, vfs, env),
        "time" => applet_time(args, vfs, env),
        "yes" => Ok(applet_yes(args)),
        "expr" => Ok(applet_expr(args)),
        "cmp" => applet_cmp(args, vfs, env),
        "comm" => applet_comm(args, vfs, env),
        "paste" => applet_paste(args, vfs, env),
        "fold" => applet_fold(args, vfs, env),
        "expand" => applet_expand(args, vfs, env, true),
        "unexpand" => applet_expand(args, vfs, env, false),
        "command" => applet_command_builtin(args, vfs, env),
        "type" => Ok(applet_type_builtin(args)),
        "nohup" | "nice" => applet_wrapper_passthrough(args, vfs, env),
        other => Err(BoxError::InvalidArgument {
            applet: other.to_owned(),
            detail: "unknown agent applet".to_owned(),
        }),
    }
}

/// `nl` (`nl [-ba] [-v start] [-w width] [file...]`) — numbers lines for targeted code reading/editing.
fn applet_nl(args: &[String], vfs: &dyn BoxVfs, env: &BoxEnv) -> Result<CommandOutput, BoxError> {
    let mut number_empty = false;
    let mut start_num = 1usize;
    let mut width = 6usize;
    let mut files = Vec::new();
    let mut i = 0usize;

    while let Some(arg) = args.get(i) {
        if arg == "-ba" || arg == "-b" {
            number_empty = true;
            if arg == "-b" {
                i += 1;
            }
        } else if arg == "-bt" {
            number_empty = false;
        } else if arg == "-v" {
            if let Some(v) = args.get(i + 1).and_then(|s| parse_decimal_usize(s)) {
                start_num = v;
            }
            i += 1;
        } else if arg == "-w" {
            if let Some(w) = args.get(i + 1).and_then(|s| parse_decimal_usize(s)) {
                width = w.clamp(1, 16);
            }
            i += 1;
        } else if !arg.starts_with('-') {
            files.push(arg.clone());
        }
        i += 1;
    }

    let text = read_input_or_files(&files, vfs, env)?;
    let mut out = String::new();
    let mut line_no = start_num;
    for line in text.lines() {
        if line.is_empty() && !number_empty {
            let _fmt = writeln!(out, "{:width$}\t", "");
        } else {
            let _fmt = writeln!(out, "{line_no:>width$}\t{line}");
            line_no += 1;
        }
    }
    Ok(CommandOutput::success(out))
}

/// `printf <format> [args...]` — supports `%s`, `%d`, `%x`, `%02x`, and `\n`, `\t`, `\r`, `\\`, `\xHH`.
fn applet_printf(args: &[String]) -> CommandOutput {
    let Some(fmt_raw) = args.first() else {
        return CommandOutput::success(String::new());
    };
    let fmt_unescaped = unescape_c_string(fmt_raw);
    let rest = args.get(1..).unwrap_or(&[]);
    let mut arg_idx = 0usize;
    let mut out = String::new();
    let chars: Vec<char> = fmt_unescaped.chars().collect();
    let mut i = 0usize;

    while let Some(&ch) = chars.get(i) {
        if ch == '%' {
            if chars.get(i + 1) == Some(&'%') {
                out.push('%');
                i += 2;
                continue;
            }
            // Parse optional zero-pad width (e.g., %02x, %04d)
            let mut spec_idx = i + 1;
            let mut zero_pad = false;
            if chars.get(spec_idx) == Some(&'0') {
                zero_pad = true;
                spec_idx += 1;
            }
            let mut width_str = String::new();
            while let Some(&d) = chars.get(spec_idx) {
                if d.is_ascii_digit() {
                    width_str.push(d);
                    spec_idx += 1;
                } else {
                    break;
                }
            }
            let width = width_str.bytes().fold(0usize, |acc, b| {
                acc.saturating_mul(10).saturating_add(usize::from(b - b'0'))
            });
            let conv = chars.get(spec_idx).copied().unwrap_or('s');
            let val_str = rest.get(arg_idx).map_or("", String::as_str);
            arg_idx += 1;

            match conv {
                'd' | 'i' => {
                    let trimmed = val_str.trim();
                    let (neg, digits) = trimmed
                        .strip_prefix('-')
                        .map_or((false, trimmed), |r| (true, r));
                    let mag = digits
                        .bytes()
                        .take_while(u8::is_ascii_digit)
                        .fold(0i64, |acc, b| {
                            acc.saturating_mul(10).saturating_add(i64::from(b - b'0'))
                        });
                    let n = if neg { mag.saturating_neg() } else { mag };
                    if zero_pad && width > 0 {
                        let _fmt = write!(out, "{n:0width$}");
                    } else if width > 0 {
                        let _fmt = write!(out, "{n:>width$}");
                    } else {
                        let _fmt = write!(out, "{n}");
                    }
                }
                'x' | 'X' => {
                    let n = val_str
                        .trim()
                        .bytes()
                        .take_while(u8::is_ascii_digit)
                        .fold(0u64, |acc, b| {
                            acc.saturating_mul(10).saturating_add(u64::from(b - b'0'))
                        });
                    if conv == 'X' {
                        if zero_pad && width > 0 {
                            let _fmt = write!(out, "{n:0width$X}");
                        } else {
                            let _fmt = write!(out, "{n:X}");
                        }
                    } else if zero_pad && width > 0 {
                        let _fmt = write!(out, "{n:0width$x}");
                    } else {
                        let _fmt = write!(out, "{n:x}");
                    }
                }
                _ => {
                    let unesc_val = unescape_c_string(val_str);
                    if width > 0 {
                        let _fmt = write!(out, "{unesc_val:>width$}");
                    } else {
                        out.push_str(&unesc_val);
                    }
                }
            }
            i = spec_idx + 1;
        } else {
            out.push(ch);
            i += 1;
        }
    }
    CommandOutput::success(out)
}

pub(super) fn unescape_c_string(input: &str) -> String {
    let mut out = String::new();
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;
    while let Some(&ch) = chars.get(i) {
        if ch == '\\' {
            match chars.get(i + 1) {
                Some('n') => {
                    out.push('\n');
                    i += 2;
                }
                Some('t') => {
                    out.push('\t');
                    i += 2;
                }
                Some('r') => {
                    out.push('\r');
                    i += 2;
                }
                Some('\\') => {
                    out.push('\\');
                    i += 2;
                }
                Some('"') => {
                    out.push('"');
                    i += 2;
                }
                Some('x') => {
                    let h1 = chars.get(i + 2).copied();
                    let h2 = chars.get(i + 3).copied();
                    if let (Some(c1), Some(c2)) = (h1, h2) {
                        let hex_pair: String = [c1, c2].iter().collect();
                        match u8::from_str_radix(&hex_pair, 16) {
                            Ok(byte) => {
                                out.push(char::from(byte));
                                i += 4;
                                continue;
                            }
                            Err(_e) => {}
                        }
                    }
                    out.push('\\');
                    i += 1;
                }
                _ => {
                    out.push('\\');
                    i += 1;
                }
            }
        } else {
            out.push(ch);
            i += 1;
        }
    }
    out
}

/// `tac [file...]` — concatenates and prints lines in reverse order.
fn applet_tac(args: &[String], vfs: &dyn BoxVfs, env: &BoxEnv) -> Result<CommandOutput, BoxError> {
    let files: Vec<String> = args
        .iter()
        .filter(|a| !a.starts_with('-'))
        .cloned()
        .collect();
    let text = read_input_or_files(&files, vfs, env)?;
    let mut lines: Vec<&str> = text.lines().collect();
    lines.reverse();
    let mut out = lines.join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    Ok(CommandOutput::success(out))
}

/// `rev [file...]` — reverses character order on each line.
fn applet_rev(args: &[String], vfs: &dyn BoxVfs, env: &BoxEnv) -> Result<CommandOutput, BoxError> {
    let files: Vec<String> = args
        .iter()
        .filter(|a| !a.starts_with('-'))
        .cloned()
        .collect();
    let text = read_input_or_files(&files, vfs, env)?;
    let mut out = String::new();
    for line in text.lines() {
        let rev_line: String = line.chars().rev().collect();
        let _fmt = writeln!(out, "{rev_line}");
    }
    Ok(CommandOutput::success(out))
}

/// `column [-t] [-s sep] [file...]` — aligns whitespace/delimiter-separated columns into a clean table.
fn applet_column(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut separator: Option<char> = None;
    let mut files = Vec::new();
    let mut i = 0usize;
    while let Some(arg) = args.get(i) {
        if arg == "-s" {
            separator = args.get(i + 1).and_then(|s| s.chars().next());
            i += 2;
            continue;
        } else if !arg.starts_with('-') {
            files.push(arg.clone());
        }
        i += 1;
    }

    let text = read_input_or_files(&files, vfs, env)?;
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut widths: Vec<usize> = Vec::new();

    for line in text.lines() {
        let cols: Vec<String> = match separator {
            Some(sep) => line.split(sep).map(|s| s.trim().to_owned()).collect(),
            None => line.split_whitespace().map(str::to_owned).collect(),
        };
        for (c_idx, cell) in cols.iter().enumerate() {
            let len = cell.chars().count();
            if let Some(w) = widths.get_mut(c_idx) {
                *w = (*w).max(len);
            } else {
                widths.push(len);
            }
        }
        rows.push(cols);
    }

    let mut out = String::new();
    for row in rows {
        let last_idx = row.len().saturating_sub(1);
        for (c_idx, cell) in row.iter().enumerate() {
            if c_idx == last_idx {
                out.push_str(cell);
            } else {
                let col_w = widths.get(c_idx).copied().unwrap_or(cell.len());
                let _fmt = write!(out, "{cell:<col_w$}  ");
            }
        }
        out.push('\n');
    }
    Ok(CommandOutput::success(out))
}

/// `strings [-n min_len] [file...]` — extracts printable ASCII sequences from binary or text files.
fn applet_strings(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut min_len = 4usize;
    let mut files = Vec::new();
    let mut i = 0usize;
    while let Some(arg) = args.get(i) {
        if arg == "-n" {
            if let Some(n) = args.get(i + 1).and_then(|s| parse_decimal_usize(s)) {
                min_len = n.max(1);
            }
            i += 2;
            continue;
        } else if let Some(stripped) = arg.strip_prefix("-n")
            && let Some(n) = parse_decimal_usize(stripped)
        {
            min_len = n.max(1);
        } else if !arg.starts_with('-') {
            files.push(arg.clone());
        }
        i += 1;
    }

    let mut raw_bytes = Vec::new();
    if files.is_empty() {
        raw_bytes.extend_from_slice(env.stdin.as_bytes());
    } else {
        for f in &files {
            let resolved = env.resolve_path(f)?;
            raw_bytes.extend_from_slice(&vfs.read_file(&resolved)?);
        }
    }

    let mut out = String::new();
    let mut current = String::new();
    for &b in &raw_bytes {
        if (0x20..=0x7e).contains(&b) || b == b'\t' {
            current.push(char::from(b));
        } else {
            if current.len() >= min_len {
                let _fmt = writeln!(out, "{current}");
            }
            current.clear();
        }
    }
    if current.len() >= min_len {
        let _fmt = writeln!(out, "{current}");
    }
    Ok(CommandOutput::success(out))
}

/// `file <path...>` — inspects magic bytes and classifies binary/model/archive/text file formats.
fn applet_file(args: &[String], vfs: &dyn BoxVfs, env: &BoxEnv) -> Result<CommandOutput, BoxError> {
    let targets: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    if targets.is_empty() {
        return Err(BoxError::InvalidArgument {
            applet: "file".to_owned(),
            detail: "missing file operand".to_owned(),
        });
    }
    let brief = args.iter().any(|a| a == "-b" || a == "--brief");
    let mut out = String::new();

    for target in targets {
        let resolved = env.resolve_path(target)?;
        let meta = vfs.metadata(&resolved)?;
        let desc = if meta.kind == VfsNodeKind::Directory {
            "directory".to_owned()
        } else {
            let bytes = vfs.read_file(&resolved)?;
            classify_magic_bytes(&bytes, target)
        };
        if brief {
            let _fmt = writeln!(out, "{desc}");
        } else {
            let _fmt = writeln!(out, "{target}: {desc}");
        }
    }
    Ok(CommandOutput::success(out))
}

fn classify_magic_bytes(bytes: &[u8], filename: &str) -> String {
    if bytes.is_empty() {
        return "empty".to_owned();
    }
    if bytes.starts_with(b"\x7fELF") {
        let bits = match bytes.get(4) {
            Some(2) => "64-bit",
            Some(1) => "32-bit",
            _ => "unknown-class",
        };
        return format!("ELF {bits} LSB executable/shared object");
    }
    if bytes.starts_with(&[0xcf, 0xfa, 0xed, 0xfe]) || bytes.starts_with(&[0xfe, 0xed, 0xfa, 0xcf])
    {
        return "Mach-O 64-bit executable/dynamically linked shared library".to_owned();
    }
    if bytes.starts_with(b"MZ") {
        return "PE32+ executable (Windows)".to_owned();
    }
    if bytes.starts_with(b"\x00asm") {
        return "WebAssembly (wasm) binary module".to_owned();
    }
    if bytes.starts_with(b"GGUF") {
        return "GGUF quantized tensor model file".to_owned();
    }
    if bytes.starts_with(b"SQLite format 3\x00") {
        return "SQLite 3.x database".to_owned();
    }
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return "PNG image data".to_owned();
    }
    if bytes.starts_with(b"\xff\xd8\xff") {
        return "JPEG image data".to_owned();
    }
    if bytes.starts_with(b"%PDF-") {
        return "PDF document".to_owned();
    }
    if bytes.starts_with(&[0x1f, 0x8b]) {
        return "gzip compressed data".to_owned();
    }
    if bytes.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
        return "Zstandard compressed data".to_owned();
    }
    if bytes.starts_with(&[0xfd, 0x37, 0x7a, 0x58, 0x5a, 0x00]) {
        return "XZ compressed data".to_owned();
    }
    if bytes.starts_with(b"PK\x03\x04") {
        return "Zip archive data".to_owned();
    }
    if filename.ends_with(".safetensors")
        || (bytes.len() > 16
            && bytes.get(8..10) == Some(b"{\"")
            && matches!(
                bytes.get(0..8).map(<[u8; 8]>::try_from),
                Some(Ok(arr)) if u64::from_le_bytes(arr) < 100_000_000
            ))
    {
        return "SafeTensors model weights archive".to_owned();
    }
    if bytes.starts_with(b"#!") {
        let first_line = match bytes.split(|&b| b == b'\n').next() {
            Some(l) => String::from_utf8_lossy(l).into_owned(),
            None => String::new(),
        };
        return format!("POSIX shell script, ASCII text executable ({first_line})");
    }
    match std::str::from_utf8(bytes) {
        Ok(text) => {
            let trimmed = text.trim_start();
            if (trimmed.starts_with('{') && trimmed.ends_with('}'))
                || (trimmed.starts_with('[') && trimmed.ends_with(']'))
            {
                "JSON text data".to_owned()
            } else {
                "UTF-8 Unicode text".to_owned()
            }
        }
        Err(_e) => format!("data ({} bytes)", bytes.len()),
    }
}

const POSIX_CKSUM_POLY: u32 = 0x04C1_1DB7;

const fn posix_cksum_step_byte(mut crc: u32, byte: u8) -> u32 {
    crc ^= (byte as u32) << 24;
    let mut bit = 0;
    while bit < 8 {
        if (crc & 0x8000_0000) != 0 {
            crc = (crc << 1) ^ POSIX_CKSUM_POLY;
        } else {
            crc <<= 1;
        }
        bit += 1;
    }
    crc
}

fn cksum_u32_from_bytes(data: &[u8]) -> u32 {
    let mut crc = 0_u32;
    for &byte in data {
        crc = posix_cksum_step_byte(crc, byte);
    }
    let mut remaining_len = data.len();
    while remaining_len > 0 {
        let [low_octet, ..] = remaining_len.to_le_bytes();
        crc = posix_cksum_step_byte(crc, low_octet);
        remaining_len >>= 8;
    }
    !crc
}

fn applet_cksum(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let files: Vec<String> = args
        .iter()
        .filter(|a| !a.starts_with('-'))
        .cloned()
        .collect();
    let mut out = String::new();
    if files.is_empty() {
        let crc = cksum_u32_from_bytes(env.stdin.as_bytes());
        let _fmt = writeln!(out, "{crc} {}", env.stdin.len());
    } else {
        for f in &files {
            let resolved = env.resolve_path(f)?;
            let bytes = vfs.read_file(&resolved)?;
            let crc = cksum_u32_from_bytes(&bytes);
            let _fmt = writeln!(out, "{crc} {} {f}", bytes.len());
        }
    }
    Ok(CommandOutput::success(out))
}

mod applets_agent_extra;
use applets_agent_extra::{applet_bc, applet_hash_compat};
pub use applets_agent_extra::{compute_rfc1321_md5_hex, compute_sha1_hex};

fn applet_readlink(args: &[String], env: &BoxEnv) -> Result<CommandOutput, BoxError> {
    let target =
        args.iter()
            .find(|a| !a.starts_with('-'))
            .ok_or_else(|| BoxError::InvalidArgument {
                applet: "readlink".to_owned(),
                detail: "missing operand".to_owned(),
            })?;
    let resolved = env.resolve_path(target)?;
    Ok(CommandOutput::success(format!("{resolved}\n")))
}

fn applet_ln(args: &[String], vfs: &dyn BoxVfs, env: &BoxEnv) -> Result<CommandOutput, BoxError> {
    let mut positional = args.iter().filter(|a| !a.starts_with('-'));
    let (Some(src_raw), Some(dst_raw)) = (positional.next(), positional.next()) else {
        return Err(BoxError::InvalidArgument {
            applet: "ln".to_owned(),
            detail: "expected <target> <link_name>".to_owned(),
        });
    };
    let src = env.resolve_path(src_raw)?;
    let dst = env.resolve_path(dst_raw)?;
    if vfs.exists(&src) {
        let bytes = vfs.read_file(&src)?;
        vfs.write_file(&dst, &bytes)?;
    }
    Ok(CommandOutput::success(String::new()))
}

fn applet_mktemp(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static MKTEMP_SEQ: AtomicU64 = AtomicU64::new(1);

    let make_dir = args.iter().any(|a| a == "-d");
    let ts = current_unix_timestamp_ms();
    let seq = MKTEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let base_dir = if vfs.exists("/tmp") {
        "/tmp".to_owned()
    } else {
        env.cwd.clone()
    };
    let path = format!("{}/tmp.{ts}.{seq}", base_dir.trim_end_matches('/'));
    if make_dir {
        vfs.create_dir_all(&path)?;
    } else {
        vfs.write_file(&path, b"")?;
    }
    Ok(CommandOutput::success(format!("{path}\n")))
}

fn applet_rmdir(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    for arg in args.iter().filter(|a| !a.starts_with('-')) {
        let resolved = env.resolve_path(arg)?;
        let entries = vfs.list_dir(&resolved)?;
        if !entries.is_empty() {
            return Err(BoxError::IoError {
                path: resolved,
                detail: "Directory not empty".to_owned(),
            });
        }
        vfs.remove_dir_all(&resolved)?;
    }
    Ok(CommandOutput::success(String::new()))
}

mod applets_agent_sys;
use applets_agent_sys::{
    applet_cmp, applet_comm, applet_command_builtin, applet_df, applet_expand, applet_expr,
    applet_fold, applet_free, applet_hostname, applet_lsof, applet_nc, applet_nproc, applet_paste,
    applet_ps, applet_sleep, applet_time, applet_timeout, applet_type_builtin, applet_uptime,
    applet_wrapper_passthrough, applet_yes,
};

/// Spawns an external host OS binary when running in [`crate::BoxExecutionMode::UnsandboxedHost`]
/// (`!env.sandboxed`) and the requested command is not a built-in `flm-box` applet.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn execute_unsandboxed_host_binary(
    program: &str,
    args: &[String],
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    use std::{
        io::Write as _,
        process::{Command, Stdio},
    };

    let mut cmd = Command::new(program);
    cmd.args(args);
    if std::path::Path::new(&env.cwd).is_dir() {
        cmd.current_dir(&env.cwd);
    }
    for (k, v) in &env.vars {
        cmd.env(k, v);
    }
    let has_stdin = !env.stdin.is_empty();
    cmd.stdin(if has_stdin {
        Stdio::piped()
    } else {
        Stdio::null()
    });
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        #[cfg(target_os = "windows")]
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            // On Windows, `.cmd` / `.bat` shims (`npm.cmd`, `npx.cmd`, `flutter.bat`) require `cmd.exe /C`
            let mut win_cmd = Command::new("cmd.exe");
            win_cmd.arg("/C").arg(program).args(args);
            if std::path::Path::new(&env.cwd).is_dir() {
                win_cmd.current_dir(&env.cwd);
            }
            for (k, v) in &env.vars {
                win_cmd.env(k, v);
            }
            win_cmd.stdin(if has_stdin {
                Stdio::piped()
            } else {
                Stdio::null()
            });
            win_cmd.stdout(Stdio::piped());
            win_cmd.stderr(Stdio::piped());
            win_cmd.spawn().map_err(|win_err| BoxError::InvalidArgument {
                applet: program.to_owned(),
                detail: format!(
                    "unsupported POSIX applet '{program}' (Windows cmd.exe fallback failed: {win_err})"
                ),
            })?
        }
        Err(err) => {
            return Err(BoxError::InvalidArgument {
                applet: program.to_owned(),
                detail: format!(
                    "unsupported POSIX applet '{program}' (host fallback failed: {err})"
                ),
            });
        }
    };
    if has_stdin && let Some(mut child_stdin) = child.stdin.take() {
        let _wrote = child_stdin.write_all(env.stdin.as_bytes());
    }
    let output = child.wait_with_output().map_err(|err| BoxError::IoError {
        path: program.to_owned(),
        detail: format!("failed waiting on host process '{program}': {err}"),
    })?;
    Ok(CommandOutput {
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        exit_code: output.status.code().unwrap_or(crate::vfs::EXIT_CODE_ERROR),
    })
}

/// Evaluates built-in `jq` aggregation and array/object stage operators (`add`, `min`, `max`, `sort`, `reverse`, `unique`, `first`, `last`, `type`, `values`, `not`, `empty`).
#[must_use]
pub(crate) fn eval_jq_builtin(
    val: &serde_json::Value,
    stage: &str,
) -> Option<Vec<serde_json::Value>> {
    match stage {
        "add" => Some(eval_jq_add(val)),
        "min" | "max" => Some(eval_jq_min_max(val, stage == "min")),
        "reverse" => {
            if let serde_json::Value::Array(arr) = val {
                let mut rev = arr.clone();
                rev.reverse();
                return Some(vec![serde_json::Value::Array(rev)]);
            }
            Some(vec![val.clone()])
        }
        "sort" | "unique" => {
            if let serde_json::Value::Array(arr) = val {
                let mut sorted = arr.clone();
                sorted.sort_by_key(ToString::to_string);
                if stage == "unique" {
                    sorted.dedup();
                }
                return Some(vec![serde_json::Value::Array(sorted)]);
            }
            Some(vec![val.clone()])
        }
        "first" | ".[0]" => {
            if let serde_json::Value::Array(arr) = val {
                let first_elem = match arr.first() {
                    Some(v) => v.clone(),
                    None => serde_json::Value::Null,
                };
                return Some(vec![first_elem]);
            }
            Some(vec![serde_json::Value::Null])
        }
        "last" | ".[-1]" => {
            if let serde_json::Value::Array(arr) = val {
                let last_elem = match arr.last() {
                    Some(v) => v.clone(),
                    None => serde_json::Value::Null,
                };
                return Some(vec![last_elem]);
            }
            Some(vec![serde_json::Value::Null])
        }
        "type" => {
            let t = match val {
                serde_json::Value::Null => "null",
                serde_json::Value::Bool(_) => "boolean",
                serde_json::Value::Number(_) => "number",
                serde_json::Value::String(_) => "string",
                serde_json::Value::Array(_) => "array",
                serde_json::Value::Object(_) => "object",
            };
            Some(vec![serde_json::Value::String(t.to_owned())])
        }
        "values" => match val {
            serde_json::Value::Object(o) => Some(vec![serde_json::Value::Array(
                o.values().cloned().collect(),
            )]),
            serde_json::Value::Array(_) => Some(vec![val.clone()]),
            _ => Some(vec![serde_json::Value::Null]),
        },
        "not" => {
            let truthy = !matches!(
                val,
                serde_json::Value::Null | serde_json::Value::Bool(false)
            );
            Some(vec![serde_json::Value::Bool(!truthy)])
        }
        "empty" => Some(Vec::new()),
        _ => None,
    }
}

fn eval_jq_add(val: &serde_json::Value) -> Vec<serde_json::Value> {
    let serde_json::Value::Array(arr) = val else {
        return vec![serde_json::Value::Null];
    };
    if arr.is_empty() {
        return vec![serde_json::Value::Null];
    }
    if arr.iter().all(serde_json::Value::is_i64) {
        let sum: i64 = arr.iter().filter_map(serde_json::Value::as_i64).sum();
        return vec![serde_json::Value::Number(sum.into())];
    }
    if arr.iter().all(serde_json::Value::is_number) {
        let sum: f64 = arr.iter().filter_map(serde_json::Value::as_f64).sum();
        return vec![
            serde_json::Number::from_f64(sum)
                .map_or(serde_json::Value::Null, serde_json::Value::Number),
        ];
    }
    if arr.iter().all(serde_json::Value::is_string) {
        let joined: String = arr.iter().filter_map(serde_json::Value::as_str).collect();
        return vec![serde_json::Value::String(joined)];
    }
    if arr.iter().all(serde_json::Value::is_array) {
        let mut flat = Vec::new();
        for sub in arr.iter().filter_map(serde_json::Value::as_array) {
            flat.extend(sub.iter().cloned());
        }
        return vec![serde_json::Value::Array(flat)];
    }
    vec![serde_json::Value::Null]
}

fn eval_jq_min_max(val: &serde_json::Value, is_min: bool) -> Vec<serde_json::Value> {
    let serde_json::Value::Array(arr) = val else {
        return vec![serde_json::Value::Null];
    };
    let picked = if is_min {
        arr.iter()
            .min_by(|a, b| a.to_string().cmp(&b.to_string()))
            .cloned()
    } else {
        arr.iter()
            .max_by(|a, b| a.to_string().cmp(&b.to_string()))
            .cloned()
    };
    let picked_val = match picked {
        Some(v) => v,
        None => serde_json::Value::Null,
    };
    vec![picked_val]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vfs::InMemoryBoxVfs;

    #[test]
    fn test_agent_applets_nl_printf_file_strings_column_free_nproc() -> Result<(), BoxError> {
        let vfs = InMemoryBoxVfs::new("/workspace");
        vfs.write_file(
            "/workspace/hello.rs",
            b"fn main() {\n    println!(\"hello\");\n}\n",
        )?;
        vfs.write_file(
            "/workspace/fake.elf",
            b"\x7fELF\x02\x01\x01\x00secret_symbol_name\x00",
        )?;
        let mut env = BoxEnv::new("/workspace");

        let nl_out = execute_agent_applet("nl", &["hello.rs".to_owned()], &vfs, &mut env)?;
        assert!(nl_out.stdout.contains("1\tfn main() {"));
        assert!(nl_out.stdout.contains("2\t    println!(\"hello\");"));

        let printf_out = execute_agent_applet(
            "printf",
            &[
                "%s=%04x\\n".to_owned(),
                "port".to_owned(),
                "8000".to_owned(),
            ],
            &vfs,
            &mut env,
        )?;
        assert_eq!(printf_out.stdout, "port=1f40\n");

        let file_out = execute_agent_applet(
            "file",
            &["hello.rs".to_owned(), "fake.elf".to_owned()],
            &vfs,
            &mut env,
        )?;
        assert!(file_out.stdout.contains("hello.rs: UTF-8 Unicode text"));
        assert!(file_out.stdout.contains("fake.elf: ELF 64-bit LSB"));

        let strings_out =
            execute_agent_applet("strings", &["fake.elf".to_owned()], &vfs, &mut env)?;
        assert!(strings_out.stdout.contains("secret_symbol_name"));

        let free_out = execute_agent_applet("free", &["-g".to_owned()], &vfs, &mut env)?;
        assert!(free_out.stdout.contains("Mem:"));

        let nproc_out = execute_agent_applet("nproc", &[], &vfs, &mut env)?;
        assert!(parse_decimal_usize(nproc_out.stdout.trim()).is_some_and(|n| n >= 1));

        let expr_out = execute_agent_applet(
            "expr",
            &["14".to_owned(), "+".to_owned(), "28".to_owned()],
            &vfs,
            &mut env,
        )?;
        assert_eq!(expr_out.stdout.trim(), "42");

        let cmd_v = execute_agent_applet(
            "command",
            &["-v".to_owned(), "rg".to_owned()],
            &vfs,
            &mut env,
        )?;
        assert!(cmd_v.is_success());
        Ok(())
    }
}
