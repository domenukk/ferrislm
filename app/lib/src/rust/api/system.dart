import 'dart:async' show unawaited;
import 'dart:convert';

import 'package:flutter/foundation.dart';

import '../../core/platform/platform_detector.dart';
import '../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../core/services/frb_chat_event_ffi_io.dart';
import '../frb_generated.dart';

/// Default host CPU model string when telemetry supplies a fallback label (`L150.E.2`).
const String kDefaultHostCpuModel = 'Host CPU';

/// Default logical CPU core count when telemetry supplies a fallback count (`L150.E.2`).
const int kDefaultHostCpuCores = 4;

/// Unmeasured physical memory sentinel (`0` bytes) when hardware telemetry is absent (`D-06`).
const int kDefaultFallbackTotalMemoryBytes = 0;

const String _kEmptyString = '';

/// Strongly-typed snapshot of host device memory and Vulkan / GPU capabilities (`L139.A.5`, `L150.E.2`, `D-06`).
class DeviceTelemetrySnapshot {
  /// Total physical system RAM in bytes (`0` when unmeasured).
  final int totalMemoryBytes;

  /// Available physical system RAM in bytes (`0` when unmeasured).
  final int availableMemoryBytes;

  /// Available VRAM budget in MiB (`0` when unmeasured or CPU-only).
  final int availableVramMib;

  /// Detected GPU or NPU accelerator name (empty when unmeasured).
  final String gpuOrNpuName;

  /// Whether Vulkan 1.2+ compute is available on this host.
  final bool vulkanAvailable;

  /// Resolved [VulkanSupportStatus] for this host.
  final VulkanSupportStatus vulkanSupportStatus;

  /// Detected host CPU model string (`L150.E.2`).
  final String cpuModel;

  /// Logical CPU core count (`L150.E.2`).
  final int cpuCores;

  /// Recommended model preset identifier.
  final String recommendedModelPreset;

  /// Hardware residency tier (`class_r_resident` or `class_s_streaming`).
  final String hardwareTier;

  const DeviceTelemetrySnapshot({
    required this.totalMemoryBytes,
    required this.availableMemoryBytes,
    required this.availableVramMib,
    required this.gpuOrNpuName,
    required this.vulkanAvailable,
    required this.vulkanSupportStatus,
    this.cpuModel = kDefaultHostCpuModel,
    this.cpuCores = kDefaultHostCpuCores,
    this.recommendedModelPreset = _kEmptyString,
    this.hardwareTier = _kEmptyString,
  });

  /// Genuine unavailable hardware telemetry state when native symbols are unbound (`D-06`).
  static const DeviceTelemetrySnapshot unavailable = DeviceTelemetrySnapshot(
    totalMemoryBytes: 0,
    availableMemoryBytes: 0,
    availableVramMib: 0,
    gpuOrNpuName: _kEmptyString,
    vulkanAvailable: false,
    vulkanSupportStatus: VulkanSupportStatus.missing,
    cpuModel: _kEmptyString,
    cpuCores: 0,
    recommendedModelPreset: _kEmptyString,
    hardwareTier: _kEmptyString,
  );

  /// Whether measured hardware telemetry was reported by the host runtime (`D-06`).
  bool get isTelemetryAvailable => totalMemoryBytes > 0 || vulkanAvailable;

  factory DeviceTelemetrySnapshot.fromJson(Map<String, dynamic> json) {
    final int availRamMib = (json['available_ram_mib'] as num?)?.toInt() ?? 0;
    final int totalBytes = (json['total_memory_bytes'] as num?)?.toInt() ??
        (availRamMib * _kBytesPerMib);
    final int availBytes =
        (json['available_memory_bytes'] as num?)?.toInt() ?? totalBytes;
    final int vramMib = (json['available_vram_mib'] as num?)?.toInt() ?? 0;
    final bool vkAvailable = json['vulkan_available'] as bool? ?? (vramMib > 0);
    final String rawCpuModel =
        (json['cpu_model'] as String?)?.trim() ?? _kEmptyString;
    final int rawCpuCores = (json['cpu_cores'] as num?)?.toInt() ?? 0;
    return DeviceTelemetrySnapshot(
      totalMemoryBytes: totalBytes,
      availableMemoryBytes: availBytes,
      availableVramMib: vramMib,
      gpuOrNpuName:
          (json['gpu_or_npu_name'] as String?)?.trim() ?? _kEmptyString,
      vulkanAvailable: vkAvailable,
      vulkanSupportStatus: vkAvailable
          ? VulkanSupportStatus.supported
          : VulkanSupportStatus.missing,
      cpuModel: rawCpuModel,
      cpuCores: rawCpuCores > 0 ? rawCpuCores : 0,
      recommendedModelPreset:
          json['recommended_model_preset'] as String? ?? _kEmptyString,
      hardwareTier: json['hardware_tier'] as String? ?? _kEmptyString,
    );
  }
}

/// Strongly-typed DTO mirroring Rust `HostHardwareInfoDto` (`L150.E.2`).
class HostHardwareInfoDto {
  /// Total physical system RAM in bytes.
  final int totalRamBytes;

  /// Available physical system RAM in bytes.
  final int availableRamBytes;

  /// Detected host CPU model string.
  final String cpuModel;

  /// Logical CPU core count.
  final int cpuCores;

  /// Detected GPU or NPU accelerator name.
  final String gpuName;

  /// Whether Vulkan 1.2+ compute acceleration is available on this host.
  final bool hasVulkan;

  const HostHardwareInfoDto({
    required this.totalRamBytes,
    required this.availableRamBytes,
    required this.cpuModel,
    required this.cpuCores,
    required this.gpuName,
    required this.hasVulkan,
  });

  factory HostHardwareInfoDto.fromTelemetry(
    DeviceTelemetrySnapshot snapshot,
  ) {
    return HostHardwareInfoDto(
      totalRamBytes: snapshot.totalMemoryBytes,
      availableRamBytes: snapshot.availableMemoryBytes,
      cpuModel: snapshot.cpuModel,
      cpuCores: snapshot.cpuCores,
      gpuName: snapshot.gpuOrNpuName,
      hasVulkan: snapshot.vulkanAvailable,
    );
  }
}

/// Actionable remediation hint returned when no Vulkan 1.2+ compute ICD is detected (`L150.D.3`).
const String kMissingVulkanRemediationHint =
    'No Vulkan 1.2+ compute ICD detected. Install Mesa RADV/ANV, NVIDIA Vulkan driver, or MoltenVK to enable GPU acceleration.';

/// Canonical Class R resident hardware tier identifier (`L150.D.3`).
const String kHardwareTierResident = 'class_r_resident';

/// Canonical Class S streaming hardware tier identifier (`L150.D.3`).
const String kHardwareTierStreaming = 'class_s_streaming';

/// Canonical resident model preset (`L150.D.3`).
const String kPresetEdge08bQ4 = 'edge0-8b-q4';

/// Canonical streaming model preset (`L150.D.3`).
const String kPresetEdge08bStreaming = 'edge0-8b-streaming';

/// Default accelerator label when telemetry does not supply one (`L150.D.3`).
const String kDefaultAcceleratorName = 'Integrated Vulkan / CPU SIMD';

const int _kBytesPerMib = 1024 * 1024;
const int _kResidentVramThresholdMib = 8192;
const int _kResidentRamThresholdMib = 12288;
const String _kUnavailableAcceleratorLabel = 'Unavailable';
const String _kDiagnosticsOpSystemTelemetry = '{"op":"system_telemetry"}';
const String _kDiagnosticsOpRunSystemDiagnostics =
    '{"op":"run_system_diagnostics"}';

/// Strongly-typed environment and Vulkan accelerator diagnostic report (`flm doctor`, `L150.D.3`).
class SystemDiagnosticsDto {
  /// Whether Vulkan 1.2+ compute acceleration is ready on this host.
  final bool vulkanReady;

  /// Detected GPU or NPU accelerator name.
  final String gpuName;

  /// Available VRAM budget in MiB.
  final int vramMib;

  /// Total physical system RAM in MiB.
  final int totalRamMib;

  /// Available physical system RAM in MiB.
  final int availableRamMib;

  /// Detected host CPU model string.
  final String cpuModel;

  /// Logical CPU core count.
  final int cpuCores;

  /// Hardware residency tier (`class_r_resident` or `class_s_streaming`).
  final String hardwareTier;

  /// Recommended model preset (`edge0-8b-q4` or `edge0-8b-streaming`).
  final String recommendedModelPreset;

  /// Whether the host temporary/model storage directory is writable.
  final bool storageWritable;

  /// Actionable driver guidance when `!vulkanReady`, or `null` when Vulkan is ready.
  final String? remediationHint;

  const SystemDiagnosticsDto({
    required this.vulkanReady,
    required this.gpuName,
    required this.vramMib,
    required this.totalRamMib,
    required this.availableRamMib,
    required this.cpuModel,
    required this.cpuCores,
    required this.hardwareTier,
    required this.recommendedModelPreset,
    required this.storageWritable,
    this.remediationHint,
  });

  factory SystemDiagnosticsDto.fromTelemetry(
    DeviceTelemetrySnapshot telemetry, {
    bool storageWritable = true,
  }) {
    final bool isVulkanReady = telemetry.vulkanAvailable &&
        telemetry.vulkanSupportStatus == VulkanSupportStatus.supported;
    final int totalRamMib = telemetry.totalMemoryBytes ~/ _kBytesPerMib;
    final int availableRamMib = telemetry.availableMemoryBytes ~/ _kBytesPerMib;
    final bool hasMeasuredMemory =
        totalRamMib > 0 || telemetry.availableVramMib > 0;
    final bool isResident =
        telemetry.availableVramMib >= _kResidentVramThresholdMib ||
            availableRamMib >= _kResidentRamThresholdMib;
    final String resolvedTier = telemetry.hardwareTier.trim().isNotEmpty
        ? telemetry.hardwareTier.trim()
        : (hasMeasuredMemory
            ? (isResident ? kHardwareTierResident : kHardwareTierStreaming)
            : _kEmptyString);
    final String resolvedPreset =
        telemetry.recommendedModelPreset.trim().isNotEmpty
            ? telemetry.recommendedModelPreset.trim()
            : (hasMeasuredMemory
                ? (isResident ? kPresetEdge08bQ4 : kPresetEdge08bStreaming)
                : _kEmptyString);
    final String resolvedGpu = telemetry.gpuOrNpuName.trim().isNotEmpty
        ? telemetry.gpuOrNpuName.trim()
        : (isVulkanReady
            ? kDefaultAcceleratorName
            : _kUnavailableAcceleratorLabel);
    final String resolvedCpu = telemetry.cpuModel.trim().isNotEmpty
        ? telemetry.cpuModel.trim()
        : _kUnavailableAcceleratorLabel;
    final int resolvedCores = telemetry.cpuCores > 0 ? telemetry.cpuCores : 0;
    return SystemDiagnosticsDto(
      vulkanReady: isVulkanReady,
      gpuName: resolvedGpu,
      vramMib: telemetry.availableVramMib,
      totalRamMib: totalRamMib,
      availableRamMib: availableRamMib,
      cpuModel: resolvedCpu,
      cpuCores: resolvedCores,
      hardwareTier: resolvedTier,
      recommendedModelPreset: resolvedPreset,
      storageWritable: storageWritable,
      remediationHint: isVulkanReady ? null : kMissingVulkanRemediationHint,
    );
  }

  factory SystemDiagnosticsDto.fromJson(Map<String, dynamic> json) {
    final int vramMib = (json['vram_mib'] as num?)?.toInt() ?? 0;
    final bool vkReady = json['vulkan_ready'] as bool? ?? (vramMib > 0);
    final int totalRamMib = (json['total_ram_mib'] as num?)?.toInt() ?? 0;
    final int availableRamMib =
        (json['available_ram_mib'] as num?)?.toInt() ?? totalRamMib;
    final bool hasMeasuredMemory = totalRamMib > 0 || vramMib > 0;
    final bool isResident = vramMib >= _kResidentVramThresholdMib ||
        availableRamMib >= _kResidentRamThresholdMib;
    final String rawGpu =
        (json['gpu_name'] as String?)?.trim() ?? _kEmptyString;
    final String rawCpu =
        (json['cpu_model'] as String?)?.trim() ?? _kEmptyString;
    final int rawCores = (json['cpu_cores'] as num?)?.toInt() ?? 0;
    final String rawTier =
        (json['hardware_tier'] as String?)?.trim() ?? _kEmptyString;
    final String rawPreset =
        (json['recommended_model_preset'] as String?)?.trim() ?? _kEmptyString;
    final bool storageWritable = json['storage_writable'] as bool? ?? true;
    final String? rawHint = (json['remediation_hint'] as String?)?.trim();
    final String? resolvedHint = vkReady
        ? null
        : ((rawHint != null && rawHint.isNotEmpty)
            ? rawHint
            : kMissingVulkanRemediationHint);
    return SystemDiagnosticsDto(
      vulkanReady: vkReady,
      gpuName: rawGpu.isEmpty
          ? (vkReady ? kDefaultAcceleratorName : _kUnavailableAcceleratorLabel)
          : rawGpu,
      vramMib: vramMib,
      totalRamMib: totalRamMib,
      availableRamMib: availableRamMib,
      cpuModel: rawCpu.isEmpty ? _kUnavailableAcceleratorLabel : rawCpu,
      cpuCores: rawCores > 0 ? rawCores : 0,
      hardwareTier: rawTier.isEmpty
          ? (hasMeasuredMemory
              ? (isResident ? kHardwareTierResident : kHardwareTierStreaming)
              : _kEmptyString)
          : rawTier,
      recommendedModelPreset: rawPreset.isEmpty
          ? (hasMeasuredMemory
              ? (isResident ? kPresetEdge08bQ4 : kPresetEdge08bStreaming)
              : _kEmptyString)
          : rawPreset,
      storageWritable: storageWritable,
      remediationHint: resolvedHint,
    );
  }
}

DeviceTelemetrySnapshot? _cachedTelemetrySnapshot;
SystemDiagnosticsDto? _cachedSystemDiagnostics;
DeviceTelemetrySnapshot Function()? _globalTelemetryOverride;

/// Sets or clears a test override for [getDeviceTelemetry] and [runSystemDiagnostics].
@visibleForTesting
void setDeviceTelemetryOverrideForTesting(
  DeviceTelemetrySnapshot Function()? override,
) {
  _globalTelemetryOverride = override;
  _cachedTelemetrySnapshot = null;
  _cachedSystemDiagnostics = null;
}

/// Queries measured host device telemetry, returning `null` when native hardware telemetry is absent (`D-06`).
DeviceTelemetrySnapshot? tryGetDeviceTelemetry({
  DeviceTelemetrySnapshot Function()? providerOverride,
}) {
  if (providerOverride != null) {
    return providerOverride();
  }
  if (_globalTelemetryOverride != null) {
    return _globalTelemetryOverride!();
  }
  final DeviceTelemetrySnapshot? cached = _cachedTelemetrySnapshot;
  if (cached != null && cached.isTelemetryAvailable) {
    return cached;
  }
  if (!DynamicLibraryChatRuntimeService.instance.hasBoundHardwareSymbols) {
    return null;
  }
  final HardwareProbeResult? probe =
      DynamicLibraryChatRuntimeService.instance.tryProbeHardwareNativeOnly();
  if (probe == null) {
    return null;
  }
  final int totalBytes = probe.totalRamMib * _kBytesPerMib;
  final int availBytes = probe.availableRamMib * _kBytesPerMib;
  final bool vkAvailable = probe.availableVramMib > 0;
  final DeviceTelemetrySnapshot snap = DeviceTelemetrySnapshot(
    totalMemoryBytes: totalBytes,
    availableMemoryBytes: availBytes,
    availableVramMib: probe.availableVramMib,
    gpuOrNpuName: probe.gpuOrNpuName,
    vulkanAvailable: vkAvailable,
    vulkanSupportStatus: vkAvailable
        ? VulkanSupportStatus.supported
        : VulkanSupportStatus.missing,
    cpuModel: _kEmptyString,
    cpuCores: 0,
    recommendedModelPreset: probe.recommendedModelPreset,
    hardwareTier: probe.hardwareTier,
  );
  _cachedTelemetrySnapshot = snap;
  return snap;
}

DeviceTelemetrySnapshot _computeUnprobedDeviceTelemetry({
  int? probedMemoryBytesFallback,
}) {
  final int resolvedTotalBytes =
      (probedMemoryBytesFallback != null && probedMemoryBytesFallback > 0)
          ? probedMemoryBytesFallback
          : 0;
  return DeviceTelemetrySnapshot(
    totalMemoryBytes: resolvedTotalBytes,
    availableMemoryBytes: 0,
    availableVramMib: 0,
    gpuOrNpuName: _kEmptyString,
    vulkanAvailable: false,
    vulkanSupportStatus: kIsWeb
        ? VulkanSupportStatus.unsupportedOnPlatform
        : VulkanSupportStatus.missing,
    cpuModel: _kEmptyString,
    cpuCores: 0,
    recommendedModelPreset: _kEmptyString,
    hardwareTier: _kEmptyString,
  );
}

const Duration _kTelemetryCacheRefreshTtl = Duration(seconds: 30);
final Stopwatch _telemetryRefreshClock = Stopwatch();

/// Refreshes the cached [DeviceTelemetrySnapshot] from the Rust FFI diagnostics endpoint (`L168.A.2`, `D-06`).
Future<DeviceTelemetrySnapshot> refreshDeviceTelemetry() async {
  if (_globalTelemetryOverride != null) {
    final DeviceTelemetrySnapshot snap = _globalTelemetryOverride!();
    _cachedTelemetrySnapshot = snap;
    _telemetryRefreshClock
      ..reset()
      ..start();
    return snap;
  }
  if (RustLib.instance.initialized) {
    try {
      final String rawJson = DynamicLibraryChatRuntimeService.instance
          .dispatchDiagnosticsRpc(_kDiagnosticsOpSystemTelemetry);
      final Map<String, dynamic> decoded =
          jsonDecode(rawJson) as Map<String, dynamic>;
      final DeviceTelemetrySnapshot snap =
          DeviceTelemetrySnapshot.fromJson(decoded);
      _cachedTelemetrySnapshot = snap;
      _telemetryRefreshClock
        ..reset()
        ..start();
      return snap;
    } catch (err, stackTrace) {
      debugPrint(
        '[system.dart] refreshDeviceTelemetry FFI call failed: $err\n$stackTrace',
      );
    }
  }
  return tryGetDeviceTelemetry() ?? _computeUnprobedDeviceTelemetry();
}

/// Queries host device memory and Vulkan capability telemetry from the Rust FFI hardware probe (`L139.A.5`, `L150.E.2`, `D-06`).
DeviceTelemetrySnapshot getDeviceTelemetry({
  DeviceTelemetrySnapshot Function()? providerOverride,
  int? probedMemoryBytesFallback,
}) {
  final DeviceTelemetrySnapshot? measured = tryGetDeviceTelemetry(
    providerOverride: providerOverride,
  );
  if (measured != null) {
    final bool cacheStale = !_telemetryRefreshClock.isRunning ||
        _telemetryRefreshClock.elapsed >= _kTelemetryCacheRefreshTtl;
    if (cacheStale &&
        RustLib.instance.initialized &&
        providerOverride == null &&
        _globalTelemetryOverride == null) {
      unawaited(refreshDeviceTelemetry());
    }
    return measured;
  }
  final DeviceTelemetrySnapshot unprobed = _computeUnprobedDeviceTelemetry(
    probedMemoryBytesFallback: probedMemoryBytesFallback,
  );
  if (RustLib.instance.initialized) {
    unawaited(refreshDeviceTelemetry());
  }
  return unprobed;
}

/// Queries the unified Rust FFI host hardware info snapshot (`L150.E.2`).
HostHardwareInfoDto getHostHardwareInfo({
  DeviceTelemetrySnapshot Function()? providerOverride,
  int? probedMemoryBytesFallback,
}) {
  final DeviceTelemetrySnapshot snapshot = getDeviceTelemetry(
    providerOverride: providerOverride,
    probedMemoryBytesFallback: probedMemoryBytesFallback,
  );
  return HostHardwareInfoDto.fromTelemetry(snapshot);
}

/// Synchronously resolves the host environment and Vulkan accelerator diagnostics (`flm doctor`, `L150.D.3`).
SystemDiagnosticsDto runSystemDiagnostics({
  DeviceTelemetrySnapshot Function()? providerOverride,
}) {
  if (providerOverride != null || _globalTelemetryOverride != null) {
    final DeviceTelemetrySnapshot telemetry = getDeviceTelemetry(
      providerOverride: providerOverride,
    );
    final SystemDiagnosticsDto dto =
        SystemDiagnosticsDto.fromTelemetry(telemetry);
    _cachedSystemDiagnostics = dto;
    return dto;
  }
  final SystemDiagnosticsDto? cached = _cachedSystemDiagnostics;
  if (cached != null) {
    return cached;
  }
  final DeviceTelemetrySnapshot telemetry = getDeviceTelemetry();
  final SystemDiagnosticsDto dto =
      SystemDiagnosticsDto.fromTelemetry(telemetry);
  if (telemetry.isTelemetryAvailable) {
    _cachedSystemDiagnostics = dto;
  }
  if (RustLib.instance.initialized) {
    unawaited(refreshSystemDiagnostics());
  }
  return dto;
}

/// Refreshes the cached [SystemDiagnosticsDto] from the Rust FFI diagnostics endpoint (`L150.D.3`, `L168.A.2`).
Future<SystemDiagnosticsDto> refreshSystemDiagnostics({
  DeviceTelemetrySnapshot Function()? providerOverride,
}) async {
  if (providerOverride != null || _globalTelemetryOverride != null) {
    final DeviceTelemetrySnapshot telemetry = getDeviceTelemetry(
      providerOverride: providerOverride,
    );
    final SystemDiagnosticsDto dto =
        SystemDiagnosticsDto.fromTelemetry(telemetry);
    _cachedSystemDiagnostics = dto;
    return dto;
  }
  if (RustLib.instance.initialized) {
    try {
      final String rawJson = DynamicLibraryChatRuntimeService.instance
          .dispatchDiagnosticsRpc(_kDiagnosticsOpRunSystemDiagnostics);
      final Map<String, dynamic> decoded =
          jsonDecode(rawJson) as Map<String, dynamic>;
      final SystemDiagnosticsDto dto = SystemDiagnosticsDto.fromJson(decoded);
      _cachedSystemDiagnostics = dto;
      return dto;
    } catch (err, stackTrace) {
      debugPrint(
        '[system.dart] refreshSystemDiagnostics FFI call failed: $err\n$stackTrace',
      );
    }
  }
  final DeviceTelemetrySnapshot telemetry = await refreshDeviceTelemetry();
  final SystemDiagnosticsDto dto =
      SystemDiagnosticsDto.fromTelemetry(telemetry);
  if (telemetry.isTelemetryAvailable) {
    _cachedSystemDiagnostics = dto;
  }
  return dto;
}
