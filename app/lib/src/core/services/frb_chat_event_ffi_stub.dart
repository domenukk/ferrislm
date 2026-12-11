import 'package:flutter/foundation.dart' show kIsWeb, visibleForTesting;
import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart';

import '../platform/platform_detector.dart';
import 'browser_device_memory_stub.dart'
    if (dart.library.js_interop) 'browser_device_memory_web.dart';

const int _kZeroMib = 0;
const int _kDefaultWebBrowserRamMib = 8192;
const int _kMaxWebBrowserRamMib = 8192;
const int _kResidentVramThresholdMib = 8192;
const int _kResidentRamThresholdMib = 12288;
const int _kWebResidentVramThresholdMib = 6144;
const int _kMinProbedVramClampMib = 1024;
const int _kMaxProbedVramClampMib = 65536;
const String _kPresetResident = 'edge0-8b-q4';
const String _kPresetStreaming = 'edge0-8b-streaming';
const String _kTierResident = 'class_r_resident';
const String _kTierStreaming = 'class_s_streaming';
const String _kDefaultVulkanAcceleratorLabel = 'GPU / CPU';
const String _kCpuNoVulkanAcceleratorLabel = 'CPU (No Vulkan driver)';
const String _kWebGpuAcceleratorLabel = 'WebGPU / Browser Compute';

/// Hardware probe result representing host GPU/NPU memory and tier classification.
class HardwareProbeResult {
  final String gpuOrNpuName;
  final int availableVramMib;
  final int availableRamMib;
  final int? _totalRamMib;
  final String recommendedModelPreset;
  final String hardwareTier;
  final bool isIosRam6GbCeiling;

  const HardwareProbeResult({
    required this.gpuOrNpuName,
    required this.availableVramMib,
    required this.availableRamMib,
    required this.recommendedModelPreset,
    required this.hardwareTier,
    int? totalRamMib,
    this.isIosRam6GbCeiling = false,
  }) : _totalRamMib = totalRamMib;

  /// Total physical RAM in MiB (`totalRamMb`).
  int get totalRamMib => _totalRamMib ?? availableRamMib;

  /// Total physical RAM in MiB (`totalRamMb`).
  int get totalRamMb => totalRamMib;

  /// Available physical RAM in MiB (`availableRamMb`).
  int get availableRamMb => availableRamMib;

  bool get isResident =>
      hardwareTier == _kTierResident ||
      recommendedModelPreset == _kPresetResident;

  factory HardwareProbeResult.fromJson(Map<String, dynamic> json) {
    final int availVram =
        (json['available_vram_mib'] as num?)?.toInt() ?? _kZeroMib;
    final int availRam =
        (json['available_ram_mib'] as num?)?.toInt() ?? _kZeroMib;
    final int totalRam = (json['total_ram_mib'] as num?)?.toInt() ?? availRam;
    final bool isResident = availVram >= _kResidentVramThresholdMib ||
        availRam >= _kResidentRamThresholdMib;
    final String rawGpuName =
        (json['gpu_or_npu_name'] as String?)?.trim() ?? '';
    final String rawPreset =
        (json['recommended_model_preset'] as String?)?.trim() ?? '';
    final String rawTier = (json['hardware_tier'] as String?)?.trim() ?? '';
    return HardwareProbeResult(
      gpuOrNpuName: rawGpuName.isNotEmpty
          ? rawGpuName
          : (availVram > _kZeroMib
              ? _kDefaultVulkanAcceleratorLabel
              : _kCpuNoVulkanAcceleratorLabel),
      availableVramMib: availVram,
      availableRamMib: availRam,
      totalRamMib: totalRam,
      recommendedModelPreset: rawPreset.isNotEmpty
          ? rawPreset
          : (isResident ? _kPresetResident : _kPresetStreaming),
      hardwareTier: rawTier.isNotEmpty
          ? rawTier
          : (isResident ? _kTierResident : _kTierStreaming),
      isIosRam6GbCeiling: json['is_ios_ram_6gb_ceiling'] as bool? ?? false,
    );
  }
}

/// Web/non-IO stub for [DynamicLibraryChatRuntimeService].
class DynamicLibraryChatRuntimeService {
  DynamicLibraryChatRuntimeService._();

  static final DynamicLibraryChatRuntimeService instance =
      DynamicLibraryChatRuntimeService._();

  List<String> buildCandidatePaths(
    String fileName, {
    String? cargoTargetDir,
    String? explicitLibraryPath,
  }) =>
      const <String>[];

  ExternalLibrary? resolveExternalLibrary() => null;

  bool get hasBoundSymbols => false;

  bool get hasBoundHardwareSymbols => false;

  bool get hasBoundKeyActionSymbols => false;

  bool get hasBoundDomainRpcSymbols => false;

  String dispatchKeyAction(String actionId) {
    throw UnsupportedError(
      'Native keybinding FFI is unavailable on Web ($actionId).',
    );
  }

  String dispatchSlashRpc(String payload) =>
      throw UnsupportedError('Native slash FFI is unavailable on Web.');

  String dispatchBenchmarkRpc(String payload) =>
      throw UnsupportedError('Native benchmark FFI is unavailable on Web.');

  String dispatchCatalogueRpc(String payload) =>
      throw UnsupportedError('Native catalogue FFI is unavailable on Web.');

  String dispatchConversationRpc(String payload) =>
      throw UnsupportedError('Native conversation FFI is unavailable on Web.');

  String dispatchTurnControlRpc(String payload) =>
      throw UnsupportedError('Native turn_control FFI is unavailable on Web.');

  String dispatchDiagnosticsRpc(String payload) =>
      throw UnsupportedError('Native diagnostics FFI is unavailable on Web.');

  String dispatchDeviceBridgeRpc(String payload) =>
      throw UnsupportedError('Native device_bridge FFI is unavailable on Web.');

  String dispatchPersonalAssistantRpc(String payload) => throw UnsupportedError(
        'Native personal_assistant FFI is unavailable on Web.',
      );

  String dispatchWorkspaceInspectRpc(String payload) => throw UnsupportedError(
        'Native workspace_inspect FFI is unavailable on Web.',
      );

  String dispatchStateBundleRpc(String payload) =>
      throw UnsupportedError('Native state_bundle FFI is unavailable on Web.');

  String dispatchStorageRpc(String payload) =>
      throw UnsupportedError('Native storage FFI is unavailable on Web.');

  String dispatchTrainingRpc(String payload) =>
      throw UnsupportedError('Native training FFI is unavailable on Web.');

  String dispatchEmbeddedServerRpc(String payload) => throw UnsupportedError(
        'Native embedded_server FFI is unavailable on Web.',
      );

  Uint8List exportStateBundleBytes({
    int? trajectoryDays,
    required bool includeAttachments,
    required bool includeBoxVfsWorkspace,
    required bool includeSecrets,
  }) =>
      throw UnsupportedError(
        'Native exportStateBundleBytes FFI is unavailable on Web.',
      );

  String importStateBundleBytes({
    required List<int> bytes,
    required bool replaceAll,
  }) =>
      throw UnsupportedError(
        'Native importStateBundleBytes FFI is unavailable on Web.',
      );

  @visibleForTesting
  void debugSimulateNoNativeLibraryForTesting() {}

  @visibleForTesting
  void debugSimulateZeroRamNativeHardwareProbeForTesting() {}

  @visibleForTesting
  void resetForTesting() {}

  HardwareProbeResult? tryProbeHardwareNativeOnly() => null;

  HardwareProbeResult probeHardware({PlatformDetector? detector}) {
    final DefaultPlatformDetector hostDetector =
        detector is DefaultPlatformDetector
            ? detector
            : const DefaultPlatformDetector();
    final int rawBrowserRamMib = probeBrowserDeviceMemoryMib();
    // Browser tabs run inside WASM32 + WebGPU allocation limits even when a desktop
    // workstation reports 32+ GiB via `navigator.deviceMemory`.
    final int browserRamMib = rawBrowserRamMib > _kMaxWebBrowserRamMib
        ? _kMaxWebBrowserRamMib
        : rawBrowserRamMib;
    final bool hasCustomDetector = detector != null;
    final int totalRamMib = browserRamMib > 0 && !hasCustomDetector
        ? browserRamMib
        : (kIsWeb && !hasCustomDetector
            ? _kDefaultWebBrowserRamMib
            : (hostDetector.totalRamMb > 0
                ? hostDetector.totalRamMb
                : browserRamMib));
    final int availableRamMib = browserRamMib > 0 && !hasCustomDetector
        ? browserRamMib
        : (kIsWeb && !hasCustomDetector
            ? _kDefaultWebBrowserRamMib
            : (hostDetector.availableRamMb > 0
                ? hostDetector.availableRamMb
                : browserRamMib));
    final int availableVramMib = availableRamMib > 0
        ? (availableRamMib ~/ 2).clamp(
            _kMinProbedVramClampMib,
            _kMaxProbedVramClampMib,
          )
        : _kZeroMib;
    final bool isResidentTier =
        availableVramMib >= _kWebResidentVramThresholdMib ||
            availableRamMib >= _kResidentRamThresholdMib;
    return HardwareProbeResult(
      gpuOrNpuName: _kWebGpuAcceleratorLabel,
      availableVramMib: availableVramMib,
      availableRamMib: availableRamMib,
      totalRamMib: totalRamMib,
      recommendedModelPreset:
          isResidentTier ? _kPresetResident : _kPresetStreaming,
      hardwareTier: isResidentTier ? _kTierResident : _kTierStreaming,
      isIosRam6GbCeiling: hostDetector.isIosRam6GbCeiling,
    );
  }
}

/// Unified FFI facade for hardware telemetry.
class FrbChatEventFfi {
  const FrbChatEventFfi._();

  /// Probes host hardware capabilities via FFI or OS telemetry.
  static HardwareProbeResult probeHardware({PlatformDetector? detector}) =>
      DynamicLibraryChatRuntimeService.instance.probeHardware(
        detector: detector,
      );
}

DynamicLibraryChatRuntimeService createDefaultChatRuntimeService() =>
    DynamicLibraryChatRuntimeService.instance;

/// Web/non-IO stub for native FFI ExternalLibrary resolution.
ExternalLibrary? resolveNativeFlmFfiExternalLibrary({
  bool isReleaseMode = false,
}) =>
    DynamicLibraryChatRuntimeService.instance.resolveExternalLibrary();

/// Web/non-IO stub for native FFI hardware probe.
HardwareProbeResult flmFfiProbeHardware() =>
    DynamicLibraryChatRuntimeService.instance.probeHardware();
