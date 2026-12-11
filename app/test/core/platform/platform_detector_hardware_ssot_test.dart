import 'dart:io';

import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart'
    as ffi_io;
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    as ffi_stub;
import 'package:ferrislm_app/src/rust/api/system.dart';
import 'package:flutter_test/flutter_test.dart';

const int _kBytesPerGiB = 1024 * 1024 * 1024;
const int _kMibPerGiB = 1024;

void main() {
  tearDown(() {
    setDeviceTelemetryOverrideForTesting(null);
    ffi_io.DynamicLibraryChatRuntimeService.instance.resetForTesting();
  });

  group('L150.E.2: PlatformDetector Hardware Detection SSOT on Rust FFI', () {
    test(
      'DefaultPlatformDetector delegates RAM, CPU, GPU, and Vulkan telemetry to Rust FFI DeviceTelemetrySnapshot / HostHardwareInfoDto',
      () {
        const DeviceTelemetrySnapshot rustSnapshot = DeviceTelemetrySnapshot(
          totalMemoryBytes: 32 * _kBytesPerGiB,
          availableMemoryBytes: 24 * _kBytesPerGiB,
          availableVramMib: 16 * _kMibPerGiB,
          gpuOrNpuName: 'AMD Radeon RX 7900 XTX (RADV)',
          vulkanAvailable: true,
          vulkanSupportStatus: VulkanSupportStatus.supported,
          cpuModel: 'AMD Ryzen 9 7950X 16-Core Processor',
          cpuCores: 32,
          recommendedModelPreset: 'edge0-8b-q4',
          hardwareTier: 'class_r_resident',
        );

        final DefaultPlatformDetector detector = DefaultPlatformDetector(
          platformOverride: TargetPlatformType.linux,
          telemetryProvider: () => rustSnapshot,
        );

        final HostHardwareInfoDto dto = getHostHardwareInfo(
          providerOverride: () => rustSnapshot,
        );
        expect(dto.totalRamBytes, equals(32 * _kBytesPerGiB));
        expect(dto.availableRamBytes, equals(24 * _kBytesPerGiB));
        expect(dto.cpuModel, equals('AMD Ryzen 9 7950X 16-Core Processor'));
        expect(dto.cpuCores, equals(32));
        expect(dto.gpuName, equals('AMD Radeon RX 7900 XTX (RADV)'));
        expect(dto.hasVulkan, isTrue);

        expect(detector.getDeviceMemoryBytes(), equals(32 * _kBytesPerGiB));
        expect(detector.getDeviceRamBytes(), equals(32 * _kBytesPerGiB));
        expect(detector.totalRamMb, equals(32 * _kMibPerGiB));
        expect(detector.availableRamMb, equals(24 * _kMibPerGiB));
        expect(detector.isMemoryConstrained(), isFalse);
        expect(
          detector.checkVulkanSupport(),
          equals(VulkanSupportStatus.supported),
        );

        final Map<String, dynamic> info = detector.getDeviceInfo();
        expect(info['cpu'], equals('AMD Ryzen 9 7950X 16-Core Processor'));
        expect(info['cpu_cores'], equals(32));
        expect(info['total_ram_bytes'], equals(32 * _kBytesPerGiB));
        expect(info['total_ram_mb'], equals(32 * _kMibPerGiB));
        expect(info['available_ram_mb'], equals(24 * _kMibPerGiB));
        final Map<String, dynamic> gpu = info['gpu'] as Map<String, dynamic>;
        expect(gpu['name'], equals('AMD Radeon RX 7900 XTX (RADV)'));
        expect(gpu['has_vulkan'], isTrue);
      },
    );

    test(
      'Mocking 4 GiB RAM in Rust FFI telemetry immediately propagates to getDeviceRamBytes() and isMemoryConstrained()',
      () {
        setDeviceTelemetryOverrideForTesting(
          () => const DeviceTelemetrySnapshot(
            totalMemoryBytes: 4 * _kBytesPerGiB,
            availableMemoryBytes: 3 * _kBytesPerGiB,
            availableVramMib: 0,
            gpuOrNpuName: 'Adreno 610 Integrated',
            vulkanAvailable: false,
            vulkanSupportStatus: VulkanSupportStatus.missing,
            cpuModel: 'Qualcomm Snapdragon 665',
            cpuCores: 8,
            recommendedModelPreset: 'edge0-8b-streaming',
            hardwareTier: 'class_s_streaming',
          ),
        );

        const DefaultPlatformDetector detector = DefaultPlatformDetector(
          platformOverride: TargetPlatformType.android,
        );

        expect(detector.getDeviceRamBytes(), equals(4 * _kBytesPerGiB));
        expect(detector.getDeviceMemoryBytes(), equals(4 * _kBytesPerGiB));
        expect(detector.totalRamMb, equals(4 * _kMibPerGiB));
        expect(detector.availableRamMb, equals(3 * _kMibPerGiB));
        expect(detector.isMemoryConstrained(), isTrue);
        expect(
          detector.checkVulkanSupport(),
          equals(VulkanSupportStatus.missing),
        );
        final Map<String, dynamic> info = detector.getDeviceInfo();
        expect(info['cpu'], equals('Qualcomm Snapdragon 665'));
        expect(info['cpu_cores'], equals(8));
        final Map<String, dynamic> gpu = info['gpu'] as Map<String, dynamic>;
        expect(gpu['name'], equals('Adreno 610 Integrated'));
      },
    );

    test(
      'DeviceTelemetrySnapshot.fromJson parses cpu_model and cpu_cores from __system_telemetry__ JSON',
      () {
        final DeviceTelemetrySnapshot parsed = DeviceTelemetrySnapshot.fromJson(
          <String, dynamic>{
            'total_memory_bytes': 16 * _kBytesPerGiB,
            'available_memory_bytes': 12 * _kBytesPerGiB,
            'available_ram_mib': 12 * _kMibPerGiB,
            'available_vram_mib': 8 * _kMibPerGiB,
            'cpu_model': 'Apple M3 Pro',
            'cpu_cores': 12,
            'gpu_or_npu_name': 'Apple M3 Pro GPU',
            'vulkan_available': true,
            'recommended_model_preset': 'edge0-8b-q4',
            'hardware_tier': 'class_r_resident',
          },
        );

        expect(parsed.totalMemoryBytes, equals(16 * _kBytesPerGiB));
        expect(parsed.availableMemoryBytes, equals(12 * _kBytesPerGiB));
        expect(parsed.cpuModel, equals('Apple M3 Pro'));
        expect(parsed.cpuCores, equals(12));
        expect(parsed.gpuOrNpuName, equals('Apple M3 Pro GPU'));
        expect(parsed.vulkanAvailable, isTrue);
      },
    );

    test(
      'platform_detector.dart contains zero /proc/meminfo, /proc/cpuinfo, sysctl, or wmic host scraping strings',
      () {
        final File detectorFile = File(
          'lib/src/core/platform/platform_detector.dart',
        );
        expect(detectorFile.existsSync(), isTrue);
        final String source = detectorFile.readAsStringSync();
        expect(source, isNot(contains('/proc/meminfo')));
        expect(source, isNot(contains('/proc/cpuinfo')));
        expect(source, isNot(contains('wmic')));
        expect(source, isNot(contains('sysctl')));
        expect(source, isNot(contains('Process.runSync')));
      },
    );

    test(
      'D-06: system.dart reports genuine 0-byte / missing Vulkan state instead of synthetic 16 GiB lie when unprobed',
      () {
        expect(kDefaultFallbackTotalMemoryBytes, equals(0));
        expect(DeviceTelemetrySnapshot.unavailable.totalMemoryBytes, equals(0));
        expect(DeviceTelemetrySnapshot.unavailable.availableVramMib, equals(0));
        expect(DeviceTelemetrySnapshot.unavailable.vulkanAvailable, isFalse);
        expect(
          DeviceTelemetrySnapshot.unavailable.vulkanSupportStatus,
          equals(VulkanSupportStatus.missing),
        );
        expect(
          DeviceTelemetrySnapshot.unavailable.isTelemetryAvailable,
          isFalse,
        );

        final SystemDiagnosticsDto unprobedDiag =
            SystemDiagnosticsDto.fromTelemetry(
          DeviceTelemetrySnapshot.unavailable,
        );
        expect(unprobedDiag.vulkanReady, isFalse);
        expect(unprobedDiag.totalRamMib, equals(0));
        expect(unprobedDiag.vramMib, equals(0));
        expect(unprobedDiag.hardwareTier, isEmpty);
        expect(unprobedDiag.recommendedModelPreset, isEmpty);

        final DeviceTelemetrySnapshot? nativeProbe = tryGetDeviceTelemetry();
        if (nativeProbe != null) {
          expect(nativeProbe.cpuModel, isEmpty);
          expect(nativeProbe.cpuCores, equals(0));
        }
      },
    );

    test(
      'Gate R (Round-2 Area 5): frb_chat_event_ffi_stub.dart uses 0 instead of 16384/8192 fallbacks and tryGetDeviceTelemetry never recurses into DefaultPlatformDetector when native probe returns 0',
      () {
        final ffi_stub.HardwareProbeResult emptyStub =
            ffi_stub.HardwareProbeResult.fromJson(const <String, dynamic>{});
        expect(emptyStub.availableRamMib, equals(0));
        expect(emptyStub.totalRamMib, equals(0));
        expect(emptyStub.availableVramMib, equals(0));

        setDeviceTelemetryOverrideForTesting(null);
        ffi_io.DynamicLibraryChatRuntimeService.instance
            .debugSimulateZeroRamNativeHardwareProbeForTesting();
        expect(tryGetDeviceTelemetry(), isNull);
        const DefaultPlatformDetector detector = DefaultPlatformDetector();
        expect(detector.getDeviceMemoryBytes(), equals(0));
      },
    );
  });
}
