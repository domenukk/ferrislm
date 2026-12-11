// verification-level: V5
//! Integration test for `L153.H.1`: Host-pointer weight import on unified memory
//! (`VK_EXT_external_memory_host`) with explicit logged fallback to the host-copy path.
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use gpu_compute::{
    UploadStrategy,
    vulkan::{
        Context, FALLBACK_REASON_ALIGNMENT_MISMATCH,
        FALLBACK_REASON_ANDROID_VM_PIN_BUDGET_EXCEEDED, FALLBACK_REASON_EXTENSION_UNAVAILABLE,
        FALLBACK_REASON_NOT_UNIFIED_MEMORY, HostImportExtensionPolicy, HostImportPolicy,
        HostPointerFallbackDiagnostic, HostPointerFallbackReason, HostPointerWeightImportOutcome,
        clear_host_pointer_fallback_log, host_pointer_fallback_log_count,
        import_or_copy_weight_pages_with_diagnostic, last_host_pointer_fallback_log,
        min_host_pointer_alignment,
    },
};

const PAGE_BYTES: usize = 4096;
const UNALIGNED_SLICE_BYTES: usize = 512;
const SMALL_VM_PIN_CAP_BYTES: u64 = 1024;
const SAMPLE_WORD_0: u32 = 0x0302_0100;
const SAMPLE_WORD_1: u32 = 0x0706_0504;
const PAGE_ALIGN_WORDS: usize = PAGE_BYTES >> 2;

#[repr(C, align(4096))]
struct PageAlignedBlock {
    bytes: [u8; PAGE_BYTES],
}

#[test]
fn test_l153_external_host_weight_import_logged_fallbacks() -> Result<(), Box<dyn std::error::Error>>
{
    let ctx = Context::new()?;
    assert!(min_host_pointer_alignment(&ctx) >= PAGE_BYTES as u64);

    let mut aligned_block = Box::new(PageAlignedBlock {
        bytes: [0u8; PAGE_BYTES],
    });
    for (idx, byte) in aligned_block.bytes.iter_mut().enumerate() {
        *byte = u8::try_from(idx & 0xFF)?;
    }
    let raw_pages = &aligned_block.bytes[..];

    // 1. Missing extension fallback: must copy weight bytes and emit structured fallback log.
    clear_host_pointer_fallback_log();
    let (buf_ext, outcome_ext) = import_or_copy_weight_pages_with_diagnostic(
        &ctx,
        HostImportPolicy::DesktopUnbounded,
        raw_pages,
        HostImportExtensionPolicy::SimulateExtensionUnavailable,
    )?;
    assert!(!buf_ext.is_zero_copy());
    assert!(buf_ext.copied_buffer().is_some());
    assert!(buf_ext.imported_buffer().is_none());
    assert_eq!(buf_ext.size_bytes(), PAGE_BYTES as u64);
    assert_eq!(
        outcome_ext,
        HostPointerWeightImportOutcome::FallbackToHostCopy {
            copied_bytes: PAGE_BYTES as u64,
            reason: HostPointerFallbackReason::ExtensionUnavailable,
        }
    );
    assert_eq!(
        last_host_pointer_fallback_log(),
        Some(HostPointerFallbackDiagnostic {
            reason_kind: HostPointerFallbackReason::ExtensionUnavailable,
            reason: FALLBACK_REASON_EXTENSION_UNAVAILABLE.to_owned(),
            size_bytes: PAGE_BYTES as u64,
        }),
        "Fallback to copy path must emit a structured diagnostic log (never degrade silently)"
    );
    assert_eq!(host_pointer_fallback_log_count(), 1);
    let readback_words = buf_ext.read()?;
    assert_eq!(readback_words.len(), PAGE_ALIGN_WORDS);
    assert_eq!(readback_words.first().copied(), Some(SAMPLE_WORD_0));
    assert_eq!(readback_words.get(1).copied(), Some(SAMPLE_WORD_1));

    let has_ext = ctx.supports_external_memory_host();
    let is_unified = ctx.device_info().caps.upload_strategy == UploadStrategy::DirectUnified;

    // 2. Unaligned slice fallback: on UMA/Lavapipe (`UploadStrategy::DirectUnified`) with
    //    `VK_EXT_external_memory_host`, checks reach alignment validation and log
    //    `alignment_mismatch`. On discrete staged GPUs (`UploadStrategy::StagingBufferCopy`,
    //    e.g. AMD Radeon PRO W6400), the memory-model gate fires first with `not_unified_memory`.
    clear_host_pointer_fallback_log();
    let unaligned_slice = &raw_pages[..UNALIGNED_SLICE_BYTES];
    let (buf_align, outcome_align) = ctx.import_or_copy_weight_pages_with_diagnostic(
        HostImportPolicy::DesktopUnbounded,
        unaligned_slice,
        HostImportExtensionPolicy::UseDeviceCapabilities,
    )?;
    assert!(!buf_align.is_zero_copy());
    assert!(buf_align.copied_buffer().is_some());
    let (expected_align_kind, expected_align_code) = if !has_ext {
        (
            HostPointerFallbackReason::ExtensionUnavailable,
            FALLBACK_REASON_EXTENSION_UNAVAILABLE,
        )
    } else if !is_unified {
        (
            HostPointerFallbackReason::NotUnifiedMemory,
            FALLBACK_REASON_NOT_UNIFIED_MEMORY,
        )
    } else {
        (
            HostPointerFallbackReason::AlignmentMismatch,
            FALLBACK_REASON_ALIGNMENT_MISMATCH,
        )
    };
    assert_eq!(
        outcome_align,
        HostPointerWeightImportOutcome::FallbackToHostCopy {
            copied_bytes: UNALIGNED_SLICE_BYTES as u64,
            reason: expected_align_kind,
        }
    );
    assert_eq!(
        last_host_pointer_fallback_log(),
        Some(HostPointerFallbackDiagnostic {
            reason_kind: expected_align_kind,
            reason: expected_align_code.to_owned(),
            size_bytes: UNALIGNED_SLICE_BYTES as u64,
        })
    );
    assert_eq!(host_pointer_fallback_log_count(), 1);
    let align_words = buf_align.read()?;
    assert_eq!(align_words.first().copied(), Some(SAMPLE_WORD_0));

    // 3. Android VmPin cap exceeded fallback: on unified memory with the extension this logs
    //    `android_vm_pin_budget_exceeded`; on discrete staged GPUs the earlier
    //    `not_unified_memory` check triggers first.
    clear_host_pointer_fallback_log();
    let bounded_policy = HostImportPolicy::AndroidBounded {
        max_vm_pin_bytes: SMALL_VM_PIN_CAP_BYTES,
    };
    let (buf_pin, outcome_pin) = ctx.import_or_copy_weight_pages_with_diagnostic(
        bounded_policy,
        raw_pages,
        HostImportExtensionPolicy::UseDeviceCapabilities,
    )?;
    assert!(!buf_pin.is_zero_copy());
    assert!(buf_pin.copied_buffer().is_some());
    let (expected_pin_kind, expected_pin_code) = if !has_ext {
        (
            HostPointerFallbackReason::ExtensionUnavailable,
            FALLBACK_REASON_EXTENSION_UNAVAILABLE,
        )
    } else if !is_unified {
        (
            HostPointerFallbackReason::NotUnifiedMemory,
            FALLBACK_REASON_NOT_UNIFIED_MEMORY,
        )
    } else {
        (
            HostPointerFallbackReason::AndroidVmPinBudgetExceeded,
            FALLBACK_REASON_ANDROID_VM_PIN_BUDGET_EXCEEDED,
        )
    };
    assert_eq!(
        outcome_pin,
        HostPointerWeightImportOutcome::FallbackToHostCopy {
            copied_bytes: PAGE_BYTES as u64,
            reason: expected_pin_kind,
        }
    );
    assert_eq!(
        last_host_pointer_fallback_log(),
        Some(HostPointerFallbackDiagnostic {
            reason_kind: expected_pin_kind,
            reason: expected_pin_code.to_owned(),
            size_bytes: PAGE_BYTES as u64,
        })
    );
    assert_eq!(host_pointer_fallback_log_count(), 1);
    let pin_words = buf_pin.read()?;
    assert_eq!(pin_words.first().copied(), Some(SAMPLE_WORD_0));

    // 4. Page-aligned import with device capabilities:
    //    - On unified memory, `ImportedZeroCopy` retains the imported mapping without allocating a
    //      second `Buffer<u32>` (or falls back with `extension_unavailable` if not enabled).
    //    - On discrete staged GPUs with the extension, falls back cleanly with `not_unified_memory`.
    clear_host_pointer_fallback_log();
    let (buf_zc, outcome_zc) = ctx.import_or_copy_weight_pages_with_diagnostic(
        HostImportPolicy::DesktopUnbounded,
        raw_pages,
        HostImportExtensionPolicy::UseDeviceCapabilities,
    )?;
    match outcome_zc {
        HostPointerWeightImportOutcome::ImportedZeroCopy { imported_bytes } => {
            assert!(is_unified && has_ext);
            assert_eq!(imported_bytes, PAGE_BYTES as u64);
            assert!(buf_zc.is_zero_copy());
            assert!(buf_zc.imported_buffer().is_some());
            assert!(buf_zc.copied_buffer().is_none());
            assert_eq!(host_pointer_fallback_log_count(), 0);
        }
        HostPointerWeightImportOutcome::FallbackToHostCopy {
            copied_bytes,
            reason,
        } => {
            assert_eq!(copied_bytes, PAGE_BYTES as u64);
            if has_ext && !is_unified {
                assert_eq!(reason, HostPointerFallbackReason::NotUnifiedMemory);
            }
            assert!(!buf_zc.is_zero_copy());
            assert!(buf_zc.copied_buffer().is_some());
            assert_eq!(host_pointer_fallback_log_count(), 1);
        }
    }
    let zc_words = buf_zc.read()?;
    assert_eq!(zc_words.first().copied(), Some(SAMPLE_WORD_0));
    assert_eq!(zc_words.get(1).copied(), Some(SAMPLE_WORD_1));

    Ok(())
}
