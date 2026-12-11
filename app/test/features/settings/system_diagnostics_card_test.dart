import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/developer_settings_page.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/system_diagnostics_card.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/system.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'recording_config_gateway.dart';

void main() {
  const int mibBytes = 1024 * 1024;

  tearDown(() {
    setDeviceTelemetryOverrideForTesting(null);
  });

  group('L150.D.3 SystemDiagnosticsCard (`flm doctor`)', () {
    testWidgets(
      'DeveloperSettingsPage and SystemDiagnosticsCard render GPU name, VRAM, RAM, CPU cores, and Vulkan GPU: Ready status',
      (WidgetTester tester) async {
        setDeviceTelemetryOverrideForTesting(
          () => const DeviceTelemetrySnapshot(
            totalMemoryBytes: 32768 * mibBytes,
            availableMemoryBytes: 24576 * mibBytes,
            availableVramMib: 16384,
            gpuOrNpuName: 'AMD Radeon RX 7900 XTX (RADV)',
            vulkanAvailable: true,
            vulkanSupportStatus: VulkanSupportStatus.supported,
            cpuModel: 'AMD Ryzen 9 7950X',
            cpuCores: 16,
            recommendedModelPreset: 'edge0-8b-q4',
            hardwareTier: 'class_r_resident',
          ),
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            settingsProvider.overrideWith(
              (Ref ref) => ConfigProjectionNotifier(
                gateway: RecordingConfigGateway(current: baseConfigDto),
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: DeveloperSettingsPage()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(SystemDiagnosticsCard.cardKey), findsOneWidget);
        expect(find.text(SystemDiagnosticsCard.headerTitle), findsOneWidget);
        expect(
          find.text(SystemDiagnosticsCard.vulkanReadyLabel),
          findsOneWidget,
        );
        expect(
          find.text(SystemDiagnosticsCard.storageWritableLabel),
          findsOneWidget,
        );
        expect(
          find.byKey(SystemDiagnosticsCard.vulkanWarningBannerKey),
          findsNothing,
        );
        expect(
          find.textContaining('AMD Radeon RX 7900 XTX (RADV)'),
          findsOneWidget,
        );
        expect(find.textContaining('VRAM: 16.0 GB'), findsOneWidget);
        expect(
          find.textContaining('AMD Ryzen 9 7950X (16 cores)'),
          findsOneWidget,
        );
        expect(
          find.textContaining('24.0 GB available'),
          findsOneWidget,
        );
        expect(
          find.textContaining('32.0 GB total'),
          findsOneWidget,
        );
        expect(
          find.textContaining('Resident GPU · Preset: edge0-8b'),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'tapping Run System Check refreshes SystemDiagnosticsDto from updated telemetry',
      (WidgetTester tester) async {
        DeviceTelemetrySnapshot activeTelemetry = const DeviceTelemetrySnapshot(
          totalMemoryBytes: 16384 * mibBytes,
          availableMemoryBytes: 12288 * mibBytes,
          availableVramMib: 8192,
          gpuOrNpuName: 'NVIDIA GeForce RTX 4070',
          vulkanAvailable: true,
          vulkanSupportStatus: VulkanSupportStatus.supported,
          cpuModel: 'Intel Core i7-13700K',
          cpuCores: 12,
          recommendedModelPreset: 'edge0-8b-q4',
          hardwareTier: 'class_r_resident',
        );
        setDeviceTelemetryOverrideForTesting(() => activeTelemetry);

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: SystemDiagnosticsCard(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.textContaining('NVIDIA GeForce RTX 4070'),
          findsOneWidget,
        );
        expect(find.textContaining('VRAM: 8.0 GB'), findsOneWidget);

        activeTelemetry = const DeviceTelemetrySnapshot(
          totalMemoryBytes: 65536 * mibBytes,
          availableMemoryBytes: 49152 * mibBytes,
          availableVramMib: 24576,
          gpuOrNpuName: 'NVIDIA GeForce RTX 4090',
          vulkanAvailable: true,
          vulkanSupportStatus: VulkanSupportStatus.supported,
          cpuModel: 'AMD Threadripper PRO',
          cpuCores: 32,
          recommendedModelPreset: 'edge0-8b-q4',
          hardwareTier: 'class_r_resident',
        );

        await tester.tap(find.byKey(SystemDiagnosticsCard.runCheckButtonKey));
        await tester.pumpAndSettle();

        expect(
          find.textContaining('NVIDIA GeForce RTX 4090'),
          findsOneWidget,
        );
        expect(find.textContaining('VRAM: 24.0 GB'), findsOneWidget);
        expect(
          find.textContaining('AMD Threadripper PRO (32 cores)'),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'missing Vulkan ICD renders warning badge and remediation banner with driver installation guidance',
      (WidgetTester tester) async {
        setDeviceTelemetryOverrideForTesting(
          () => const DeviceTelemetrySnapshot(
            totalMemoryBytes: 8192 * mibBytes,
            availableMemoryBytes: 6144 * mibBytes,
            availableVramMib: 0,
            gpuOrNpuName: 'Software Rasterizer / CPU SIMD',
            vulkanAvailable: false,
            vulkanSupportStatus: VulkanSupportStatus.missing,
            cpuModel: 'Generic ARM64 CPU',
            cpuCores: 4,
            recommendedModelPreset: 'edge0-8b-streaming',
            hardwareTier: 'class_s_streaming',
          ),
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: SystemDiagnosticsCard(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.text(SystemDiagnosticsCard.vulkanMissingLabel),
          findsOneWidget,
        );
        expect(
          find.byKey(SystemDiagnosticsCard.vulkanWarningBannerKey),
          findsOneWidget,
        );
        expect(find.text(kMissingVulkanRemediationHint), findsOneWidget);
        expect(
          find.textContaining('Streamed MoE · Preset: edge0-8b'),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'displays honest unmeasured state before async Rust telemetry arrives and never fabricates hardware specs',
      (WidgetTester tester) async {
        setDeviceTelemetryOverrideForTesting(
          () => const DeviceTelemetrySnapshot(
            totalMemoryBytes: 32768 * mibBytes,
            availableMemoryBytes: 24576 * mibBytes,
            availableVramMib: 12288,
            gpuOrNpuName: 'Measured Accelerator',
            vulkanAvailable: true,
            vulkanSupportStatus: VulkanSupportStatus.supported,
            cpuModel: 'Measured Host CPU',
            cpuCores: 8,
            recommendedModelPreset: 'measured-preset',
            hardwareTier: 'class_r_resident',
          ),
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: SystemDiagnosticsCard(),
              ),
            ),
          ),
        );

        // First frame (before async hydration settles) must show honest checking/unmeasured placeholders.
        expect(
          find.text(SystemDiagnosticsCard.vulkanCheckingLabel),
          findsOneWidget,
        );
        expect(
          find.text(SystemDiagnosticsCard.storageCheckingLabel),
          findsOneWidget,
        );
        expect(
          find.text(SystemDiagnosticsCard.unmeasuredAcceleratorValue),
          findsOneWidget,
        );
        expect(
          find.text(SystemDiagnosticsCard.unmeasuredCpuRamValue),
          findsOneWidget,
        );
        expect(
          find.text(SystemDiagnosticsCard.unmeasuredTierPresetValue),
          findsOneWidget,
        );
        expect(find.text(SystemDiagnosticsCard.vulkanReadyLabel), findsNothing);
        expect(find.textContaining('8.0 GB'), findsNothing);
        expect(find.textContaining('16.0 GB'), findsNothing);
        expect(find.textContaining('edge0-8b'), findsNothing);
        expect(
          find.byKey(SystemDiagnosticsCard.vulkanWarningBannerKey),
          findsNothing,
        );

        expect(
          SystemDiagnosticsCard.formatModelPreset(''),
          SystemDiagnosticsCard.unmeasuredLabel,
        );
        expect(
          SystemDiagnosticsCard.formatHardwareTier(''),
          SystemDiagnosticsCard.unmeasuredLabel,
        );

        // After async telemetry completes, the real measured values appear.
        await tester.pumpAndSettle();
        expect(
          find.text(SystemDiagnosticsCard.vulkanReadyLabel),
          findsOneWidget,
        );
        expect(find.textContaining('Measured Accelerator'), findsOneWidget);
        expect(find.textContaining('VRAM: 12.0 GB'), findsOneWidget);
      },
    );
  });
}
