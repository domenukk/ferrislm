// GENERATED CODE - DO NOT MODIFY BY HAND.
// Browser model verdict derived from browser API support and the worker's typed capability probe.
// Source of truth: crates/flm-web/src/protocol.rs
// Regenerate with: python3 scripts/gen_worker_protocol.py
// Checked in CI by: python3 scripts/check_generated.py
import 'package:flutter/foundation.dart';
import 'payloads.dart';

/// Pre-download browser capability verdict status (`L67.6.5`).
///
/// Only facts the client can observe are encoded: browser API support, adapter
/// presence and the typed `WebGpuCapabilityStatus` reported by the worker. Per-model
/// byte requirements are not part of the worker protocol, so they are never guessed here.
enum BrowserModelVerdictStatus {
  runnable(
    wireName: 'runnable',
    displayTitle: 'Runnable on WebGPU Adapter',
    blocksDownload: false,
  ),
  probePending(
    wireName: 'probe_pending',
    displayTitle: 'Capability Probe Pending',
    blocksDownload: false,
  ),
  needsMoreStorage(
    wireName: 'needs_more_storage',
    displayTitle: 'Insufficient Browser OPFS Storage Quota',
    blocksDownload: true,
  ),
  insufficientAdapterLimits(
    wireName: 'insufficient_adapter_limits',
    displayTitle: 'WebGPU Adapter Limits Insufficient',
    blocksDownload: true,
  ),
  persistenceRefused(
    wireName: 'persistence_refused',
    displayTitle: 'Persistent Storage Refused',
    blocksDownload: true,
  ),
  noWebGpuAdapter(
    wireName: 'no_webgpu_adapter',
    displayTitle: 'No WebGPU Adapter Available',
    blocksDownload: true,
  ),
  unsupportedBrowser(
    wireName: 'unsupported_browser',
    displayTitle: 'Unsupported Browser Environment',
    blocksDownload: true,
  ),
  workerUnavailable(
    wireName: 'worker_unavailable',
    displayTitle: 'WebGPU Worker Unavailable',
    blocksDownload: true,
  );

  const BrowserModelVerdictStatus({
    required this.wireName,
    required this.displayTitle,
    required this.blocksDownload,
  });
  final String wireName;
  final String displayTitle;

  /// Whether the client refuses to start a download in this status.
  final bool blocksDownload;
}

/// Evaluated browser model verdict combining browser API support and the worker probe (`L67.6.5`).
@immutable
class BrowserModelVerdict {
  /// Reason shown while the worker has not yet answered a capability probe.
  static const String probePendingReason =
      'The WebGPU worker has not reported a capability probe yet; storage and adapter limits are enforced by the worker during download.';
  final BrowserModelVerdictStatus status;
  final String reason;
  final int? requiredBytes;
  final int? availableBytes;
  const BrowserModelVerdict({
    required this.status,
    required this.reason,
    this.requiredBytes,
    this.availableBytes,
  });
  const BrowserModelVerdict.runnable({
    this.reason =
        'WebGPU adapter and OPFS storage preconditions reported as satisfied.',
  })  : status = BrowserModelVerdictStatus.runnable,
        requiredBytes = null,
        availableBytes = null;
  const BrowserModelVerdict.probePending()
      : status = BrowserModelVerdictStatus.probePending,
        reason = probePendingReason,
        requiredBytes = null,
        availableBytes = null;
  factory BrowserModelVerdict.needsMoreStorage({
    required int requiredBytes,
    required int availableBytes,
  }) =>
      BrowserModelVerdict(
        status: BrowserModelVerdictStatus.needsMoreStorage,
        requiredBytes: requiredBytes,
        availableBytes: availableBytes,
        reason:
            'Worker reports the model requires $requiredBytes bytes of OPFS storage, but only $availableBytes bytes are available.',
      );
  const BrowserModelVerdict.insufficientAdapterLimits({required this.reason})
      : status = BrowserModelVerdictStatus.insufficientAdapterLimits,
        requiredBytes = null,
        availableBytes = null;
  const BrowserModelVerdict.persistenceRefused({
    this.reason =
        'The browser or user refused persistent storage; cached model weights could be evicted.',
  })  : status = BrowserModelVerdictStatus.persistenceRefused,
        requiredBytes = null,
        availableBytes = null;
  const BrowserModelVerdict.noWebGpuAdapter({
    this.reason =
        'No WebGPU adapter (navigator.gpu) was detected in this browser.',
  })  : status = BrowserModelVerdictStatus.noWebGpuAdapter,
        requiredBytes = null,
        availableBytes = null;
  const BrowserModelVerdict.unsupportedBrowser({
    this.reason =
        'Browser lacks OPFS FileSystemSyncAccessHandle or Dedicated Web Worker support.',
  })  : status = BrowserModelVerdictStatus.unsupportedBrowser,
        requiredBytes = null,
        availableBytes = null;

  /// Verdict for a Dedicated Worker that failed to spawn or crashed; [reason] is the transport error.
  const BrowserModelVerdict.workerUnavailable({required this.reason})
      : status = BrowserModelVerdictStatus.workerUnavailable,
        requiredBytes = null,
        availableBytes = null;

  /// True when the client-side gate lets a download start.
  bool get isRunnable => !status.blocksDownload;

  /// True when the UI should surface [status] and [reason] to the user.
  bool get showsDiagnostic => status != BrowserModelVerdictStatus.runnable;

  /// Maps browser support flags, an observed worker transport failure and the worker probe onto a typed verdict.
  factory BrowserModelVerdict.evaluate({
    required bool supportsBrowserApis,
    required bool hasWebGpuAdapter,
    required WorkerCapabilityProbeStatus? probeStatus,
    String? workerFailure,
  }) {
    if (workerFailure != null) {
      return BrowserModelVerdict.workerUnavailable(reason: workerFailure);
    }
    if (!supportsBrowserApis) {
      return const BrowserModelVerdict.unsupportedBrowser();
    }
    if (!hasWebGpuAdapter) {
      return const BrowserModelVerdict.noWebGpuAdapter();
    }
    return switch (probeStatus) {
      null => const BrowserModelVerdict.probePending(),
      WorkerCapabilitySupported() => const BrowserModelVerdict.runnable(),
      WorkerCapabilityModelMissing(:final String modelName) =>
        BrowserModelVerdict.runnable(
          reason:
              'Model "$modelName" is not cached in OPFS yet; adapter and storage preconditions are satisfied.',
        ),
      WorkerCapabilityMissingWebGpu() =>
        const BrowserModelVerdict.noWebGpuAdapter(),
      WorkerCapabilityQuotaRefused(
        :final int requiredBytes,
        :final int availableBytes
      ) =>
        BrowserModelVerdict.needsMoreStorage(
          requiredBytes: requiredBytes,
          availableBytes: availableBytes,
        ),
      WorkerCapabilityInsufficientLimits(:final String reason) =>
        BrowserModelVerdict.insufficientAdapterLimits(reason: reason),
      WorkerCapabilityPersistenceRefused() =>
        const BrowserModelVerdict.persistenceRefused(),
    };
  }
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is BrowserModelVerdict &&
          other.status == status &&
          other.reason == reason &&
          other.requiredBytes == requiredBytes &&
          other.availableBytes == availableBytes);
  @override
  int get hashCode =>
      Object.hash(status, reason, requiredBytes, availableBytes);
}
