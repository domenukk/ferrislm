import 'dart:async';

import 'package:flutter/foundation.dart';

import '../../../core/constants/string_constants.dart';
import '../../../core/services/web_worker_transport.dart';
import '../../../core/services/webgpu_worker_providers.dart';
import '../../../rust/api/dto.dart';

/// Severity of an execution banner notice.
enum ExecutionBannerSeverity { warning, error }

/// Notice model displayed by the execution-path and capability banner.
@immutable
sealed class ExecutionBannerNotice {
  const ExecutionBannerNotice();

  ExecutionBannerSeverity get severity;
  String get headline;
  String get summary;
  String? get details;
  bool get isRetryable;

  /// Returns a notice if [path] is degraded (CPU, mock), or null if healthy.
  static ExecutionBannerNotice? forExecutionPath(ExecutionPath path) {
    switch (path) {
      case ExecutionPath.gpuVulkan:
      case ExecutionPath.webGpu:
      case ExecutionPath.remote:
        return null;
      case ExecutionPath.cpuReference:
      case ExecutionPath.mock:
        return DegradedPathNotice(path);
    }
  }
}

/// Notice when running on a degraded or fallback execution path.
@immutable
class DegradedPathNotice extends ExecutionBannerNotice {
  final ExecutionPath executionPath;

  const DegradedPathNotice(this.executionPath);

  @override
  ExecutionBannerSeverity get severity => ExecutionBannerSeverity.warning;

  @override
  String get headline => switch (executionPath) {
        ExecutionPath.cpuReference => StringConstants.bannerCpuReferenceTitle,
        ExecutionPath.mock => StringConstants.bannerMockTitle,
        _ => StringConstants.bannerCpuReferenceTitle,
      };

  @override
  String get summary => switch (executionPath) {
        ExecutionPath.cpuReference => StringConstants.bannerCpuReference,
        ExecutionPath.mock => StringConstants.bannerMock,
        _ => StringConstants.bannerCpuReference,
      };

  @override
  String? get details => null;

  @override
  bool get isRetryable => false;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is DegradedPathNotice &&
          runtimeType == other.runtimeType &&
          executionPath == other.executionPath;

  @override
  int get hashCode => executionPath.hashCode;
}

/// Notice when a backend probe fails.
@immutable
class ProbeFailureNotice extends ExecutionBannerNotice {
  final Object error;

  const ProbeFailureNotice(this.error);

  @override
  ExecutionBannerSeverity get severity => ExecutionBannerSeverity.error;

  @override
  String get headline {
    final Object err = error;
    if (err is WebWorkerTransportException) {
      return StringConstants.probeFailedTransportTitle;
    }
    if (err is TimeoutException) {
      return StringConstants.probeFailedTimeoutTitle;
    }
    if (err is WebGpuWorkerException) {
      return StringConstants.probeFailedWorkerTitle;
    }
    return StringConstants.probeFailedGenericTitle;
  }

  @override
  String get summary {
    final Object err = error;
    if (err is WebWorkerTransportException) {
      return '${err.stage.label} ${StringConstants.probeFailedTransportSummarySuffix}';
    }
    if (err is TimeoutException) {
      return StringConstants.probeFailedTimeoutSummary;
    }
    if (err is WebGpuWorkerException) {
      return StringConstants.probeFailedWorkerSummary;
    }
    return StringConstants.probeFailedGenericSummary;
  }

  @override
  String? get details => error.toString();

  @override
  bool get isRetryable {
    final Object err = error;
    if (err is TimeoutException || err is StateError) {
      return true;
    }
    if (err is WebGpuWorkerException || err is WebWorkerTransportException) {
      return false;
    }
    return false;
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ProbeFailureNotice &&
          runtimeType == other.runtimeType &&
          details == other.details;

  @override
  int get hashCode => details.hashCode;
}
