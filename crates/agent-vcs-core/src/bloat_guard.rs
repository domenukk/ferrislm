//! Binary magic detection, file size capping, `.gitbloatallow` glob exemptions,
//! dense directory exclude compaction, and `(size, mtime)` stat caching (`BloatGuard`).

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt,
};

use serde::{Deserialize, Serialize};

/// Default maximum file size (10 MiB) permitted in workspace VCS snapshots.
pub const DEFAULT_MAX_COMMITTED_FILE_SIZE_BYTES: u64 = 10 * 1024 * 1024;

/// Default filename for glob exemptions allowing specific large or binary files in VCS.
pub const BLOAT_ALLOWLIST_FILENAME: &str = ".gitbloatallow";

/// Default number of excluded files in a subdirectory before compacting to `/<dir>/`.
pub const DENSE_EXCLUDE_DIR_THRESHOLD: usize = 16;

/// Default number of leading bytes inspected by [`detect_binary_magic`].
pub const MAGIC_PROBE_LEN: usize = 512;

const ELF_MAGIC: &[u8] = b"\x7fELF";
const GZIP_MAGIC: &[u8] = &[0x1f, 0x8b, 0x08];
const XZ_MAGIC: &[u8] = &[0xfd, b'7', b'z', b'X', b'Z', 0x00];
const ZSTD_MAGIC: &[u8] = &[0x28, 0xb5, 0x2f, 0xfd];
const BZIP2_PREFIX: &[u8] = b"BZh";
const BZIP2_LEVEL_BYTE_INDEX: usize = 3;
const BZIP2_MIN_LEVEL: u8 = b'1';
const BZIP2_MAX_LEVEL: u8 = b'9';
const QCOW_MAGIC: &[u8] = &[b'Q', b'F', b'I', 0xfb];
const CPIO_ASCII_NEWC: &[u8] = b"070701";
const CPIO_ASCII_CRC: &[u8] = b"070702";
const CPIO_ASCII_ODC: &[u8] = b"070707";
const CPIO_BIN_LE: &[u8] = &[0xc7, 0x71];
const CPIO_BIN_BE: &[u8] = &[0x71, 0xc7];
const TAR_USTAR_OFFSET: usize = 257;
const TAR_USTAR_LEN: usize = 6;
const TAR_USTAR_POSIX: &[u8] = b"ustar\x00";
const TAR_USTAR_GNU: &[u8] = b"ustar ";
const MACHO_32_BE: &[u8] = &[0xfe, 0xed, 0xfa, 0xce];
const MACHO_64_BE: &[u8] = &[0xfe, 0xed, 0xfa, 0xcf];
const MACHO_32_LE: &[u8] = &[0xce, 0xfa, 0xed, 0xfe];
const MACHO_64_LE: &[u8] = &[0xcf, 0xfa, 0xed, 0xfe];
const WASM_MAGIC: &[u8] = b"\x00asm\x01\x00\x00\x00";
const SQLITE3_MAGIC: &[u8] = b"SQLite format 3\x00";
const ZIP_LOCAL_MAGIC: &[u8] = b"PK\x03\x04";
const GGUF_MAGIC: &[u8] = b"GGUF";
const PE_MZ_MAGIC: &[u8] = b"MZ";
const PE_LFANEW_OFFSET: usize = 0x3c;
const PE_OFFSET_WIDTH: usize = 4;
const PE_SIGNATURE: &[u8] = b"PE\x00\x00";

/// Strongly-typed binary or archive container format detected from a file header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinaryMagicKind {
    /// Linux/SVR4 Executable and Linkable Format (`\x7fELF`).
    Elf,
    /// RFC 1952 Gzip stream (`\x1f\x8b\x08`).
    Gzip,
    /// XZ compressed stream (`\xfd7zXZ\x00`).
    Xz,
    /// Zstandard compressed frame (`\x28\xb5\x2f\xfd`).
    Zstd,
    /// Bzip2 compressed stream (`BZh1`..`BZh9`).
    Bzip2,
    /// QEMU Copy-On-Write disk image (`QFI\xfb`).
    Qcow,
    /// CPIO archive (`070701`, `070702`, `070707`, or binary `070707`).
    Cpio,
    /// POSIX / GNU `ustar` tape archive (`ustar` at byte offset 257).
    TarUstar,
    /// Apple Mach-O 32/64-bit binary (`\xfe\xed\xfa\xce` / `\xcf\xfa\xed\xfe`).
    MachO,
    /// Windows Portable Executable (`MZ` + `PE\0\0`).
    Pe,
    /// WebAssembly binary module (`\0asm\x01\0\0\0`).
    Wasm,
    /// `SQLite` 3 database file (`SQLite format 3\0`).
    Sqlite3,
    /// ZIP / JAR / APK archive (`PK\x03\x04`).
    Zip,
    /// GGUF quantized tensor model file (`GGUF`).
    Gguf,
}

impl BinaryMagicKind {
    /// Returns the canonical wire label for this binary magic format.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Elf => "elf",
            Self::Gzip => "gzip",
            Self::Xz => "xz",
            Self::Zstd => "zstd",
            Self::Bzip2 => "bzip2",
            Self::Qcow => "qcow",
            Self::Cpio => "cpio",
            Self::TarUstar => "tar",
            Self::MachO => "macho",
            Self::Pe => "pe",
            Self::Wasm => "wasm",
            Self::Sqlite3 => "sqlite3",
            Self::Zip => "zip",
            Self::Gguf => "gguf",
        }
    }
}

impl fmt::Display for BinaryMagicKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Reason why a workspace file was excluded by [`BloatGuard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum BloatReason {
    /// File byte size exceeds [`BloatGuard::max_file_size_bytes`].
    ExceedsSizeCap {
        /// Observed file size in bytes.
        size_bytes: u64,
        /// Configured maximum size in bytes.
        max_bytes: u64,
    },
    /// File header matched a binary executable, archive, or model magic signature.
    BinaryMagic {
        /// Detected binary format kind.
        kind: BinaryMagicKind,
        /// Observed file size in bytes.
        size_bytes: u64,
    },
}

/// Configurable policy guarding workspace VCS snapshots against oversized or binary build/archive bloat.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BloatGuard {
    /// Maximum allowed file size in bytes (defaults to [`DEFAULT_MAX_COMMITTED_FILE_SIZE_BYTES`]).
    pub max_file_size_bytes: u64,
    /// Whether to inspect the leading `magic_probe_len` bytes for binary magic signatures.
    pub detect_binary_magic: bool,
    /// Number of leading bytes to inspect when `detect_binary_magic` is enabled.
    pub magic_probe_len: usize,
    /// Subdirectory file threshold for collapsing excluded paths into `/<dir>/`.
    pub dense_exclude_dir_threshold: usize,
    /// Workspace-relative filename used for glob exemptions (defaults to [`BLOAT_ALLOWLIST_FILENAME`]).
    pub allowlist_filename: String,
    /// Parsed glob patterns exempting matching relative paths.
    pub allowlist_patterns: Vec<String>,
}

impl Default for BloatGuard {
    fn default() -> Self {
        Self {
            max_file_size_bytes: DEFAULT_MAX_COMMITTED_FILE_SIZE_BYTES,
            detect_binary_magic: true,
            magic_probe_len: MAGIC_PROBE_LEN,
            dense_exclude_dir_threshold: DENSE_EXCLUDE_DIR_THRESHOLD,
            allowlist_filename: BLOAT_ALLOWLIST_FILENAME.to_owned(),
            allowlist_patterns: Vec::new(),
        }
    }
}

impl BloatGuard {
    /// Creates a [`BloatGuard`] with `max_file_size_bytes` and binary magic probing enabled.
    #[must_use]
    pub fn new(max_file_size_bytes: u64, detect_binary_magic: bool) -> Self {
        Self {
            max_file_size_bytes,
            detect_binary_magic,
            ..Self::default()
        }
    }

    /// Overrides the allowlist filename (defaults to `.gitbloatallow`).
    #[must_use]
    pub fn with_allowlist_filename(mut self, filename: impl Into<String>) -> Self {
        self.allowlist_filename = filename.into();
        self
    }

    /// Overrides the dense directory compaction threshold.
    #[must_use]
    pub const fn with_dense_dir_threshold(mut self, threshold: usize) -> Self {
        self.dense_exclude_dir_threshold = threshold;
        self
    }

    /// Appends exemption globs parsed from allowlist content.
    #[must_use]
    pub fn with_allowlist_content(mut self, content: &str) -> Self {
        self.allowlist_patterns = parse_bloat_allowlist(content);
        self
    }

    /// Returns `true` if `rel_path` matches any configured allowlist exemption pattern.
    #[must_use]
    pub fn is_path_allowed(&self, rel_path: &str) -> bool {
        let clean = rel_path.trim_start_matches('/');
        is_bloat_allowed(clean, &self.allowlist_patterns)
    }

    /// Classifies a file given its relative path, total byte length, and header bytes.
    #[must_use]
    pub fn classify_file(
        &self,
        rel_path: &str,
        size_bytes: u64,
        header_bytes: &[u8],
    ) -> Option<BloatReason> {
        if self.is_path_allowed(rel_path) {
            return None;
        }
        if size_bytes > self.max_file_size_bytes {
            return Some(BloatReason::ExceedsSizeCap {
                size_bytes,
                max_bytes: self.max_file_size_bytes,
            });
        }
        if self.detect_binary_magic {
            let probe_end = header_bytes.len().min(self.magic_probe_len);
            let probe = header_bytes.get(..probe_end).unwrap_or(header_bytes);
            if let Some(kind) = detect_binary_magic(probe) {
                return Some(BloatReason::BinaryMagic { kind, size_bytes });
            }
        }
        None
    }

    /// Classifies an in-memory file slice against size and binary magic rules.
    #[must_use]
    pub fn classify_bytes(&self, rel_path: &str, bytes: &[u8]) -> Option<BloatReason> {
        let size_bytes = match u64::try_from(bytes.len()) {
            Ok(len) => len,
            Err(err) => {
                tracing::debug!(error = %err, "byte slice length overflowed u64");
                u64::MAX
            }
        };
        self.classify_file(rel_path, size_bytes, bytes)
    }
}

/// Probes the leading bytes of a file for binary/archive magic numbers.
#[must_use]
pub fn detect_binary_magic(header: &[u8]) -> Option<BinaryMagicKind> {
    if let Some(kind) = detect_compression_or_archive_magic(header) {
        return Some(kind);
    }
    detect_executable_or_container_magic(header)
}

fn detect_compression_or_archive_magic(header: &[u8]) -> Option<BinaryMagicKind> {
    if header.starts_with(GZIP_MAGIC) {
        return Some(BinaryMagicKind::Gzip);
    }
    if header.starts_with(XZ_MAGIC) {
        return Some(BinaryMagicKind::Xz);
    }
    if header.starts_with(ZSTD_MAGIC) {
        return Some(BinaryMagicKind::Zstd);
    }
    if header.starts_with(BZIP2_PREFIX)
        && header
            .get(BZIP2_LEVEL_BYTE_INDEX)
            .is_some_and(|b| (BZIP2_MIN_LEVEL..=BZIP2_MAX_LEVEL).contains(b))
    {
        return Some(BinaryMagicKind::Bzip2);
    }
    if header.starts_with(CPIO_ASCII_NEWC)
        || header.starts_with(CPIO_ASCII_CRC)
        || header.starts_with(CPIO_ASCII_ODC)
        || header.starts_with(CPIO_BIN_LE)
        || header.starts_with(CPIO_BIN_BE)
    {
        return Some(BinaryMagicKind::Cpio);
    }
    if let Some(ustar_slice) = header.get(TAR_USTAR_OFFSET..TAR_USTAR_OFFSET + TAR_USTAR_LEN)
        && (ustar_slice == TAR_USTAR_POSIX || ustar_slice == TAR_USTAR_GNU)
    {
        return Some(BinaryMagicKind::TarUstar);
    }
    if header.starts_with(ZIP_LOCAL_MAGIC) {
        return Some(BinaryMagicKind::Zip);
    }
    None
}

fn detect_executable_or_container_magic(header: &[u8]) -> Option<BinaryMagicKind> {
    if header.starts_with(ELF_MAGIC) {
        return Some(BinaryMagicKind::Elf);
    }
    if header.starts_with(MACHO_32_BE)
        || header.starts_with(MACHO_64_BE)
        || header.starts_with(MACHO_32_LE)
        || header.starts_with(MACHO_64_LE)
    {
        return Some(BinaryMagicKind::MachO);
    }
    if is_pe_executable_header(header) {
        return Some(BinaryMagicKind::Pe);
    }
    if header.starts_with(WASM_MAGIC) {
        return Some(BinaryMagicKind::Wasm);
    }
    if header.starts_with(QCOW_MAGIC) {
        return Some(BinaryMagicKind::Qcow);
    }
    if header.starts_with(SQLITE3_MAGIC) {
        return Some(BinaryMagicKind::Sqlite3);
    }
    if header.starts_with(GGUF_MAGIC) {
        return Some(BinaryMagicKind::Gguf);
    }
    None
}

fn is_pe_executable_header(header: &[u8]) -> bool {
    if !header.starts_with(PE_MZ_MAGIC) {
        return false;
    }
    let Some(&[b0, b1, b2, b3]) = header.get(PE_LFANEW_OFFSET..PE_LFANEW_OFFSET + PE_OFFSET_WIDTH)
    else {
        return false;
    };
    let pe_offset = u32::from_le_bytes([b0, b1, b2, b3]) as usize;
    header
        .get(pe_offset..pe_offset.saturating_add(PE_OFFSET_WIDTH))
        .is_some_and(|sig| sig == PE_SIGNATURE)
}

/// Parses `.gitbloatallow` lines, ignoring blank lines and `#` comments.
#[must_use]
pub fn parse_bloat_allowlist(content: &str) -> Vec<String> {
    content
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| line.trim_start_matches('/').to_owned())
        .collect()
}

/// Returns `true` if `rel_path` matches any allowlist glob pattern.
#[must_use]
pub fn is_bloat_allowed(rel_path: &str, patterns: &[String]) -> bool {
    let clean = rel_path.trim_start_matches('/');
    let basename = clean.rsplit_once('/').map_or(clean, |(_, base)| base);
    patterns.iter().any(|pat| {
        if pat.contains('/') {
            glob_match(pat, clean)
        } else {
            glob_match(pat, basename) || glob_match(pat, clean)
        }
    })
}

/// Matches a glob pattern (`*`, `**`, `?`) against `text` in $O(P \times T)$ time.
#[must_use]
pub fn glob_match(pattern: &str, text: &str) -> bool {
    glob_match_bytes(pattern.as_bytes(), text.as_bytes())
}

fn glob_match_bytes(pat: &[u8], txt: &[u8]) -> bool {
    let (mut p_idx, mut t_idx) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None::<usize>, 0usize);
    let (mut dstar_p, mut dstar_t, mut dstar_slash) = (None::<usize>, 0usize, false);

    while let Some(&t_cur) = txt.get(t_idx) {
        let p_cur = pat.get(p_idx).copied();
        if p_cur == Some(b'*') {
            if pat.get(p_idx + 1) == Some(&b'*') {
                while pat.get(p_idx) == Some(&b'*') {
                    p_idx += 1;
                }
                dstar_slash = pat.get(p_idx) == Some(&b'/');
                if dstar_slash {
                    p_idx += 1;
                }
                dstar_p = Some(p_idx);
                dstar_t = t_idx;
                star_p = None;
            } else {
                p_idx += 1;
                star_p = Some(p_idx);
                star_t = t_idx;
            }
        } else if p_cur == Some(t_cur) || (p_cur == Some(b'?') && t_cur != b'/') {
            p_idx += 1;
            t_idx += 1;
        } else if let Some(sp) = star_p
            && txt.get(star_t) != Some(&b'/')
        {
            star_t += 1;
            t_idx = star_t;
            p_idx = sp;
        } else if let Some(dsp) = dstar_p {
            star_p = None;
            if dstar_slash {
                while txt.get(dstar_t).is_some_and(|&c| c != b'/') {
                    dstar_t += 1;
                }
                if txt.get(dstar_t) == Some(&b'/') {
                    dstar_t += 1;
                } else {
                    return false;
                }
            } else {
                dstar_t += 1;
            }
            t_idx = dstar_t;
            p_idx = dsp;
        } else {
            return false;
        }
    }
    while pat.get(p_idx) == Some(&b'*') {
        p_idx += 1;
    }
    p_idx == pat.len()
}

/// Compacts excluded file paths by collapsing any subdirectory with at least `dense_dir_threshold`
/// excluded entries into a single `/<dir>/` directory rule.
#[must_use]
pub fn compact_exclude_entries(
    existing: &[String],
    newly_excluded: &[String],
    dense_dir_threshold: usize,
) -> Vec<String> {
    let threshold = dense_dir_threshold.max(1);
    let mut all_entries = BTreeSet::new();
    for entry in existing.iter().chain(newly_excluded.iter()) {
        let trimmed = entry.trim();
        if !trimmed.is_empty() {
            all_entries.insert(trimmed.to_owned());
        }
    }

    let mut dir_counts: BTreeMap<String, usize> = BTreeMap::new();
    for entry in &all_entries {
        let rel = entry.trim_start_matches('/');
        if !rel.ends_with('/')
            && let Some((parent, _)) = rel.rsplit_once('/')
            && !parent.is_empty()
        {
            *dir_counts.entry(parent.to_owned()).or_insert(0) += 1;
        }
    }

    let dense_dirs: BTreeSet<String> = dir_counts
        .into_iter()
        .filter_map(|(dir, count)| (count >= threshold).then_some(dir))
        .collect();

    let mut compacted = BTreeSet::new();
    for dir in &dense_dirs {
        compacted.insert(format!("/{dir}/"));
    }
    for entry in all_entries {
        let rel = entry.trim_start_matches('/');
        let covered = dense_dirs.iter().any(|d| rel.starts_with(&format!("{d}/")));
        if !covered {
            let formatted = if entry.starts_with('/') || entry.starts_with('#') {
                entry
            } else {
                format!("/{rel}")
            };
            compacted.insert(formatted);
        }
    }
    compacted.into_iter().collect()
}

/// Stat key `(size_bytes, mtime_nanos)` used to skip redundant magic probes on unchanged files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FileStatKey {
    /// File length in bytes.
    pub size_bytes: u64,
    /// Last modification timestamp in nanoseconds since UNIX epoch.
    pub mtime_nanos: i128,
}

/// Per-workspace `(path -> (FileStatKey, Option<BloatReason>))` cache avoiding repeated magic header reads.
#[derive(Debug, Clone, Default)]
pub struct StatBloatCache {
    entries: HashMap<String, (FileStatKey, Option<BloatReason>)>,
}

impl StatBloatCache {
    /// Creates an empty [`StatBloatCache`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns cached bloat classification if `(size_bytes, mtime_nanos)` is unchanged,
    /// or invokes `read_header_fn` to probe at most `guard.magic_probe_len` bytes and caches the result.
    pub fn classify_cached<F>(
        &mut self,
        guard: &BloatGuard,
        rel_path: &str,
        stat: FileStatKey,
        read_header_fn: F,
    ) -> Option<BloatReason>
    where
        F: FnOnce() -> Vec<u8>,
    {
        if guard.is_path_allowed(rel_path) {
            return None;
        }
        if stat.size_bytes > guard.max_file_size_bytes {
            return Some(BloatReason::ExceedsSizeCap {
                size_bytes: stat.size_bytes,
                max_bytes: guard.max_file_size_bytes,
            });
        }
        if let Some((cached_stat, cached_reason)) = self.entries.get(rel_path)
            && *cached_stat == stat
        {
            return *cached_reason;
        }
        let header = if guard.detect_binary_magic {
            read_header_fn()
        } else {
            Vec::new()
        };
        let reason = guard.classify_file(rel_path, stat.size_bytes, &header);
        self.entries.insert(rel_path.to_owned(), (stat, reason));
        reason
    }
}
