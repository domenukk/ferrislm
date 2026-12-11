import 'dart:io' show Platform;

import 'package:flutter/foundation.dart' show kIsWeb;

import '../../rust/api/system.dart';
import '../constants/platform_constants.dart';

const int _kBytesPerMebibyte = 1024 * 1024;
const int _kIosRamCeilingMib = 6144;
const int _kDefaultSubgroupSize = 32;
const int _kDefaultMaxStorageBufferRange = 4294967295;
const String _kAppleMoltenVkGpuName = 'Apple GPU (MoltenVK)';
const String _kVulkanCompatibleGpuName = 'Vulkan 1.2 Compatible Device';
const String _kCpuNoVulkanGpuName = 'CPU (No Vulkan ICD)';
const String _kSupportedVulkanApiVersion = '1.2.0';
const String _kOutdatedVulkanApiVersion = '1.1.0';
const String _kNoVulkanApiVersion = '0.0.0';
const String _kVulkanComputeDriver = 'flm-vk-compute';
const String _kCpuSimdDriver = 'cpu-simd';
const String _kBrowserDeviceLabel = 'browser';
const List<String> _kVulkanGrantedFeatures = <String>[
  'subgroup_basic',
  'shader_int8',
  'timestamp_query',
];

/// Supported target platform classification.
enum TargetPlatformType {
  /// Apple macOS on desktop.
  macos(kPlatformMacos),

  /// Linux desktop.
  linux(kPlatformLinux),

  /// Microsoft Windows desktop.
  windows(kPlatformWindows),

  /// Android mobile/tablet.
  android(kPlatformAndroid),

  /// Apple iOS / iPadOS.
  ios(kPlatformIos),

  /// Web browser client.
  web(kPlatformWeb),

  /// Unrecognized target.
  unknown(kPlatformUnknown);

  const TargetPlatformType(this.name);

  /// Standardized name matching trace schema.
  final String name;
}

/// Vulkan runtime capability status.
enum VulkanSupportStatus {
  /// Vulkan 1.2+ is fully supported and available.
  supported,

  /// Device only supports Vulkan 1.1 or older.
  outdated,

  /// No Vulkan ICD or driver detected.
  missing,

  /// Vulkan is not available on this platform (e.g. Web).
  unsupportedOnPlatform,
}

/// Interface for querying platform environment and hardware capabilities.
abstract class PlatformDetector {
  /// Returns the current active target platform type.
  TargetPlatformType get currentPlatform;

  /// Whether current platform is a desktop OS (macOS, Linux, Windows).
  bool get isDesktop;

  /// Whether current platform is a mobile OS (Android, iOS).
  bool get isMobile;

  /// Whether current runtime is web browser.
  bool get isWeb;

  /// Checks device Vulkan API version support against requirement (1.2+).
  VulkanSupportStatus checkVulkanSupport({
    int major = kRequiredVulkanVersionMajor,
    int minor = kRequiredVulkanVersionMinor,
  });

  /// Total system physical RAM in bytes.
  int getDeviceMemoryBytes();

  /// Total system physical RAM in bytes (`L150.E.2` alias for [getDeviceMemoryBytes]).
  int getDeviceRamBytes() => getDeviceMemoryBytes();

  /// Whether device has constrained memory (<= 6 GB).
  bool isMemoryConstrained();

  /// Device hardware descriptor dictionary for trace export.
  Map<String, dynamic> getDeviceInfo();
}

/// Default production implementation querying environment and Rust FFI hardware telemetry (`L139.A.5`, `L150.E.2`).
class DefaultPlatformDetector implements PlatformDetector {
  /// Creates a platform detector with optional test overrides.
  const DefaultPlatformDetector({
    TargetPlatformType? platformOverride,
    int? memoryOverrideBytes,
    VulkanSupportStatus? vulkanStatusOverride,
    DeviceTelemetrySnapshot Function()? telemetryProvider,
  })  : _platformOverride = platformOverride,
        _memoryOverrideBytes = memoryOverrideBytes,
        _vulkanStatusOverride = vulkanStatusOverride,
        _telemetryProvider = telemetryProvider;

  final TargetPlatformType? _platformOverride;
  final int? _memoryOverrideBytes;
  final VulkanSupportStatus? _vulkanStatusOverride;
  final DeviceTelemetrySnapshot Function()? _telemetryProvider;

  @override
  TargetPlatformType get currentPlatform {
    if (_platformOverride != null) {
      return _platformOverride;
    }
    if (kIsWeb) {
      return TargetPlatformType.web;
    }
    if (Platform.isMacOS) {
      return TargetPlatformType.macos;
    }
    if (Platform.isLinux) {
      return TargetPlatformType.linux;
    }
    if (Platform.isWindows) {
      return TargetPlatformType.windows;
    }
    if (Platform.isAndroid) {
      return TargetPlatformType.android;
    }
    if (Platform.isIOS) {
      return TargetPlatformType.ios;
    }
    return TargetPlatformType.unknown;
  }

  @override
  bool get isDesktop =>
      currentPlatform == TargetPlatformType.macos ||
      currentPlatform == TargetPlatformType.linux ||
      currentPlatform == TargetPlatformType.windows;

  @override
  bool get isMobile =>
      currentPlatform == TargetPlatformType.android ||
      currentPlatform == TargetPlatformType.ios;

  @override
  bool get isWeb => currentPlatform == TargetPlatformType.web;

  @override
  VulkanSupportStatus checkVulkanSupport({
    int major = kRequiredVulkanVersionMajor,
    int minor = kRequiredVulkanVersionMinor,
  }) {
    if (_vulkanStatusOverride != null) {
      return _vulkanStatusOverride;
    }
    if (isWeb) {
      return VulkanSupportStatus.unsupportedOnPlatform;
    }
    final DeviceTelemetrySnapshot telemetry = getDeviceTelemetry(
      providerOverride: _telemetryProvider,
      probedMemoryBytesFallback: kDefaultFallbackTotalMemoryBytes,
    );
    return telemetry.vulkanSupportStatus;
  }

  @override
  int getDeviceMemoryBytes() {
    if (_memoryOverrideBytes != null) {
      return _memoryOverrideBytes;
    }
    final HostHardwareInfoDto hw = getHostHardwareInfo(
      providerOverride: _telemetryProvider,
      probedMemoryBytesFallback: kDefaultFallbackTotalMemoryBytes,
    );
    return hw.totalRamBytes > 0
        ? hw.totalRamBytes
        : kDefaultFallbackTotalMemoryBytes;
  }

  @override
  int getDeviceRamBytes() => getDeviceMemoryBytes();

  /// Total physical RAM in MiB (`totalRamMb`).
  int get totalRamMb => getDeviceMemoryBytes() ~/ _kBytesPerMebibyte;

  /// Available physical RAM in MiB (`availableRamMb`).
  int get availableRamMb {
    if (_memoryOverrideBytes != null) {
      return _memoryOverrideBytes ~/ _kBytesPerMebibyte;
    }
    final HostHardwareInfoDto hw = getHostHardwareInfo(
      providerOverride: _telemetryProvider,
      probedMemoryBytesFallback: kDefaultFallbackTotalMemoryBytes,
    );
    if (hw.availableRamBytes > 0) {
      return hw.availableRamBytes ~/ _kBytesPerMebibyte;
    }
    return (totalRamMb * 3) ~/ 4;
  }

  /// Whether this device is an iOS target at or below the 6 GB RAM ceiling.
  bool get isIosRam6GbCeiling =>
      currentPlatform == TargetPlatformType.ios &&
      totalRamMb <= _kIosRamCeilingMib;

  @override
  bool isMemoryConstrained() =>
      getDeviceMemoryBytes() <= kIosMemoryBudgetCeilingBytes;

  @override
  Map<String, dynamic> getDeviceInfo() {
    final HostHardwareInfoDto hw = getHostHardwareInfo(
      providerOverride: _telemetryProvider,
      probedMemoryBytesFallback: kDefaultFallbackTotalMemoryBytes,
    );
    final VulkanSupportStatus? statusOverride = _vulkanStatusOverride;
    final bool hasVulkan = statusOverride != null
        ? statusOverride == VulkanSupportStatus.supported
        : (!isWeb && hw.hasVulkan);
    final String rawGpuName = hw.gpuName.trim();
    final bool isDefaultVulkanPlaceholder = rawGpuName.isEmpty ||
        (!hasVulkan && rawGpuName == kDefaultAcceleratorName);
    final String resolvedGpuName = !isDefaultVulkanPlaceholder
        ? rawGpuName
        : (hasVulkan
            ? (currentPlatform == TargetPlatformType.macos
                ? _kAppleMoltenVkGpuName
                : _kVulkanCompatibleGpuName)
            : _kCpuNoVulkanGpuName);
    final String vulkanApiVersion = switch (statusOverride) {
      VulkanSupportStatus.supported => _kSupportedVulkanApiVersion,
      VulkanSupportStatus.outdated => _kOutdatedVulkanApiVersion,
      VulkanSupportStatus.missing ||
      VulkanSupportStatus.unsupportedOnPlatform =>
        _kNoVulkanApiVersion,
      null => hasVulkan ? _kSupportedVulkanApiVersion : _kNoVulkanApiVersion,
    };
    final Map<String, dynamic> gpuInfo = <String, dynamic>{
      'name': resolvedGpuName,
      'vulkan_api_version': vulkanApiVersion,
      'driver': hasVulkan ? _kVulkanComputeDriver : _kCpuSimdDriver,
      'has_vulkan': hasVulkan,
    };

    return <String, dynamic>{
      'platform': currentPlatform.name,
      'device_name': kIsWeb ? _kBrowserDeviceLabel : Platform.localHostname,
      'os_version':
          kIsWeb ? _kBrowserDeviceLabel : Platform.operatingSystemVersion,
      'cpu': hw.cpuModel,
      'cpu_cores': hw.cpuCores,
      'total_ram_bytes': getDeviceMemoryBytes(),
      'total_ram_mb': totalRamMb,
      'available_ram_mb': availableRamMb,
      'is_ios_ram_6gb_ceiling': isIosRam6GbCeiling,
      'gpu': gpuInfo,
      'granted_features':
          hasVulkan ? _kVulkanGrantedFeatures : const <String>[],
      'subgroup_size': _kDefaultSubgroupSize,
      'max_storage_buffer_range': _kDefaultMaxStorageBufferRange,
    };
  }
}
