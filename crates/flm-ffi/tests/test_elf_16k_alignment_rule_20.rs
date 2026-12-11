// verification-level: V5
#![forbid(unsafe_code)]
//! Integration and verification test suite for `L40.5`:
//! Rule 20: 16 KiB ELF `PT_LOAD` segment alignment (`p_align >= 0x4000`, `(p_vaddr - p_offset) % 0x4000 == 0`).
//! 4 KiB-aligned (`0x1000`) ELF binaries are caught and rejected by both the Rust ELF inspector
//! and `scripts/validate_android_harness.py --elf`.
#![cfg(test)]

use std::{
    error::Error,
    path::{Path, PathBuf},
    process::Command,
};

const ALIGN_16K: u64 = 0x4000;
const ALIGN_16K_MASK: u64 = 0x3FFF;
const ALIGN_4K: u64 = 0x1000;
const ELF_PT_LOAD: u32 = 1;

/// Alignment report for a single ELF `PT_LOAD` program header segment.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ElfSegmentInfo {
    /// Segment file offset (`p_offset`).
    offset: u64,
    /// Segment virtual address (`p_vaddr`).
    vaddr: u64,
    /// Segment alignment (`p_align`).
    align: u64,
    /// Whether `p_align >= 0x4000` and `(p_vaddr - p_offset) % 0x4000 == 0`.
    aligned_16k: bool,
}

/// Complete 16 KiB ELF alignment inspection report.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ElfAlignmentReport {
    /// Inspected binary path.
    path: String,
    /// Inspected `PT_LOAD` segments.
    segments: Vec<ElfSegmentInfo>,
    /// True if non-empty and all `PT_LOAD` segments conform to 16 KiB page alignment.
    all_aligned_16k: bool,
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, String> {
    let slice = bytes
        .get(offset..offset.saturating_add(2))
        .ok_or_else(|| format!("EOF reading u16 at offset {offset}"))?;
    let arr: [u8; 2] = slice
        .try_into()
        .map_err(|_e| "slice to [u8; 2] failed".to_owned())?;
    Ok(u16::from_le_bytes(arr))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let slice = bytes
        .get(offset..offset.saturating_add(4))
        .ok_or_else(|| format!("EOF reading u32 at offset {offset}"))?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_e| "slice to [u8; 4] failed".to_owned())?;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Result<u64, String> {
    let slice = bytes
        .get(offset..offset.saturating_add(8))
        .ok_or_else(|| format!("EOF reading u64 at offset {offset}"))?;
    let arr: [u8; 8] = slice
        .try_into()
        .map_err(|_e| "slice to [u8; 8] failed".to_owned())?;
    Ok(u64::from_le_bytes(arr))
}

/// Inspects a 64-bit ELF binary and verifies 16 KiB (`0x4000`) alignment on all `PT_LOAD` segments.
///
/// # Errors
/// Returns an error string if the file cannot be read or is not a valid 64-bit little-endian ELF.
fn inspect_elf_16k_alignment(path: &Path) -> Result<ElfAlignmentReport, String> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if bytes.get(0..4) != Some(b"\x7fELF") {
        return Err(format!("not a valid ELF binary: {}", path.display()));
    }
    if bytes.get(4).copied() != Some(2) {
        return Err(format!("not a 64-bit ELF binary: {}", path.display()));
    }

    let e_phoff =
        usize::try_from(read_u64_le(&bytes, 32)?).map_err(|_e| "e_phoff overflow".to_owned())?;
    let e_phentsize = usize::from(read_u16_le(&bytes, 54)?);
    let e_phnum = usize::from(read_u16_le(&bytes, 56)?);

    let mut segments = Vec::new();
    let mut all_aligned = true;

    for idx in 0..e_phnum {
        let entry_offset = e_phoff.saturating_add(idx.saturating_mul(e_phentsize));
        let p_type = read_u32_le(&bytes, entry_offset)?;
        if p_type == ELF_PT_LOAD {
            let p_offset = read_u64_le(&bytes, entry_offset.saturating_add(8))?;
            let p_vaddr = read_u64_le(&bytes, entry_offset.saturating_add(16))?;
            let p_align = read_u64_le(&bytes, entry_offset.saturating_add(48))?;
            let congruent = (p_vaddr.wrapping_sub(p_offset) & ALIGN_16K_MASK) == 0;
            let aligned_16k = (p_align >= ALIGN_16K) && congruent;
            if !aligned_16k {
                all_aligned = false;
            }
            segments.push(ElfSegmentInfo {
                offset: p_offset,
                vaddr: p_vaddr,
                align: p_align,
                aligned_16k,
            });
        }
    }

    if segments.is_empty() {
        return Err(format!("no PT_LOAD segments found in {}", path.display()));
    }

    Ok(ElfAlignmentReport {
        path: path.display().to_string(),
        segments,
        all_aligned_16k: all_aligned,
    })
}

fn create_4k_unaligned_elf_copy(src_elf: &Path, dst_elf: &Path) -> Result<(), String> {
    let mut bytes =
        std::fs::read(src_elf).map_err(|e| format!("read {} failed: {e}", src_elf.display()))?;
    let e_phoff =
        usize::try_from(read_u64_le(&bytes, 32)?).map_err(|_e| "e_phoff overflow".to_owned())?;
    let e_phentsize = usize::from(read_u16_le(&bytes, 54)?);
    let e_phnum = usize::from(read_u16_le(&bytes, 56)?);

    let mut modified = false;
    for idx in 0..e_phnum {
        let entry_offset = e_phoff.saturating_add(idx.saturating_mul(e_phentsize));
        let p_type = read_u32_le(&bytes, entry_offset)?;
        if p_type == ELF_PT_LOAD {
            let align_offset = entry_offset.saturating_add(48);
            let align_bytes = ALIGN_4K.to_le_bytes();
            let target_slice = bytes
                .get_mut(align_offset..align_offset.saturating_add(8))
                .ok_or_else(|| "EOF writing p_align".to_owned())?;
            target_slice.copy_from_slice(&align_bytes);
            modified = true;
            break;
        }
    }

    if !modified {
        return Err("no PT_LOAD segment found to patch".to_owned());
    }

    std::fs::write(dst_elf, &bytes)
        .map_err(|e| format!("write {} failed: {e}", dst_elf.display()))?;
    Ok(())
}

fn create_portable_temp_dir(prefix: &str) -> Result<tempfile::TempDir, Box<dyn Error>> {
    let android_tmp = Path::new("/data/local/tmp");
    if android_tmp.is_dir() && !Path::new("/tmp").is_dir() {
        Ok(tempfile::Builder::new()
            .prefix(prefix)
            .tempdir_in(android_tmp)?)
    } else {
        Ok(tempfile::Builder::new().prefix(prefix).tempdir()?)
    }
}

fn write_synthetic_16k_elf64(dst: &Path) -> Result<(), Box<dyn Error>> {
    let mut buf = vec![0u8; 120];
    if let Some(s) = buf.get_mut(0..4) {
        s.copy_from_slice(b"\x7fELF");
    }
    if let Some(b) = buf.get_mut(4) {
        *b = 2; // ELFCLASS64
    }
    if let Some(b) = buf.get_mut(5) {
        *b = 1; // ELFDATA2LSB
    }
    if let Some(s) = buf.get_mut(32..40) {
        s.copy_from_slice(&64u64.to_le_bytes()); // e_phoff = 64
    }
    if let Some(s) = buf.get_mut(54..56) {
        s.copy_from_slice(&56u16.to_le_bytes()); // e_phentsize = 56
    }
    if let Some(s) = buf.get_mut(56..58) {
        s.copy_from_slice(&1u16.to_le_bytes()); // e_phnum = 1
    }
    if let Some(s) = buf.get_mut(64..68) {
        s.copy_from_slice(&1u32.to_le_bytes()); // p_type = PT_LOAD
    }
    if let Some(s) = buf.get_mut(72..80) {
        s.copy_from_slice(&0u64.to_le_bytes()); // p_offset = 0
    }
    if let Some(s) = buf.get_mut(80..88) {
        s.copy_from_slice(&0u64.to_le_bytes()); // p_vaddr = 0
    }
    if let Some(s) = buf.get_mut(112..120) {
        s.copy_from_slice(&0x4000u64.to_le_bytes()); // p_align = 16 KiB
    }
    std::fs::write(dst, &buf)?;
    Ok(())
}

fn find_repo_root() -> PathBuf {
    match std::env::var("CARGO_MANIFEST_DIR") {
        Ok(manifest_dir) => {
            let path = PathBuf::from(manifest_dir);
            if let Some(root) = path.parent().and_then(Path::parent) {
                return root.to_path_buf();
            }
            PathBuf::from(".")
        }
        Err(err) => {
            tracing::debug!("CARGO_MANIFEST_DIR not set: {err}");
            PathBuf::from(".")
        }
    }
}

fn find_python_bin() -> Option<&'static str> {
    ["python3", "python"].into_iter().find(|candidate| {
        Command::new(candidate)
            .arg("--version")
            .output()
            .is_ok_and(|out| out.status.success())
    })
}

/// Enforces Rule 20: verifies that 16 KiB-aligned ELF binaries pass inspection while 4 KiB-aligned
/// ELF binaries are caught and rejected by both Rust and `validate_android_harness.py --elf`.
#[test]
fn test_elf_16k_alignment_rule_20_positive_and_negative() -> Result<(), Box<dyn Error>> {
    if std::env::var("FLM_RUN_FFI_WORKER").is_ok() {
        return Ok(());
    }

    let temp_dir = create_portable_temp_dir("flm_elf_rule20_")?;

    // 1. Inspect built Android / musl 16 KiB-aligned libflm_ffi.so if present, plus synthetic 16 KiB ELF
    let repo_root = find_repo_root();
    let target_root = std::env::var_os("CARGO_TARGET_DIR")
        .map_or_else(|| repo_root.join("target"), PathBuf::from);
    let lib_candidates = [
        target_root.join("aarch64-linux-android/debug/libflm_ffi.so"),
        target_root.join("aarch64-linux-android/release/libflm_ffi.so"),
        target_root.join("x86_64-linux-android/debug/libflm_ffi.so"),
        target_root.join("x86_64-linux-android/release/libflm_ffi.so"),
        target_root.join("x86_64-unknown-linux-musl/debug/libflm_ffi.so"),
        target_root.join("x86_64-unknown-linux-musl/release/libflm_ffi.so"),
        repo_root.join("target/aarch64-linux-android/debug/libflm_ffi.so"),
        repo_root.join("target/aarch64-linux-android/release/libflm_ffi.so"),
        repo_root.join("target/x86_64-linux-android/debug/libflm_ffi.so"),
        repo_root.join("target/x86_64-linux-android/release/libflm_ffi.so"),
    ];

    let existing_lib = lib_candidates.iter().find(|p| p.is_file()).cloned();
    let target_elf = if let Some(lib_path) = existing_lib {
        lib_path
    } else {
        let exe = std::env::current_exe()?;
        let exe_bytes = std::fs::read(&exe)?;
        if exe_bytes.get(0..4) == Some(b"\x7fELF") {
            let host_report = inspect_elf_16k_alignment(&exe)?;
            assert!(
                !host_report.segments.is_empty(),
                "expected PT_LOAD segments in {}",
                exe.display()
            );
            if exe.to_string_lossy().contains("x86_64-unknown-linux-musl") {
                assert!(
                    host_report.all_aligned_16k,
                    "Expected 16 KiB alignment on {}, got report: {host_report:?}",
                    exe.display()
                );
            }
        }
        let synth = temp_dir.path().join("synthetic_16k_libflm_ffi.so");
        write_synthetic_16k_elf64(&synth)?;
        synth
    };

    let report = inspect_elf_16k_alignment(&target_elf)?;
    assert!(
        !report.segments.is_empty(),
        "expected PT_LOAD segments in {}",
        target_elf.display()
    );
    assert!(
        report.all_aligned_16k,
        "Expected 16 KiB alignment on {}, got report: {report:?}",
        target_elf.display()
    );

    // 2. Negative control (Rule 20): patch a copy to 4 KiB (0x1000) alignment and verify rejection
    let unaligned_elf = temp_dir.path().join("unaligned_4k.so");
    create_4k_unaligned_elf_copy(&target_elf, &unaligned_elf)?;

    let bad_report = inspect_elf_16k_alignment(&unaligned_elf)?;
    assert!(
        !bad_report.all_aligned_16k,
        "Rule 20 violation: 4 KiB-aligned ELF binary was not rejected by inspect_elf_16k_alignment!"
    );

    // If python3/python and validate_android_harness.py exist on host, verify --elf rejects the 4 KiB binary
    let harness_script = repo_root.join("scripts/validate_android_harness.py");
    if harness_script.is_file()
        && let Some(py_bin) = find_python_bin()
    {
        let neg_out = Command::new(py_bin)
            .arg(&harness_script)
            .arg("--elf")
            .arg(&unaligned_elf)
            .output()?;
        let neg_stdout = String::from_utf8_lossy(&neg_out.stdout);
        assert!(
            !neg_out.status.success(),
            "Rule 20 violation: validate_android_harness.py --elf must exit non-zero on 4 KiB ELF!\nOutput:\n{neg_stdout}"
        );
        assert!(
            neg_stdout.contains("[FAIL]"),
            "expected [FAIL] in validate_android_harness.py output:\n{neg_stdout}"
        );
    }

    Ok(())
}
