import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart'
    as ffi_bridge;
import 'helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_view.dart';
import 'package:ferrislm_app/src/features/model/presentation/onboarding_wizard_modal.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

List<ModelCatalogueEntry> _uninstalledCatalogue() => <ModelCatalogueEntry>[
      ModelCatalogueEntry(
        id: 'edge0-35b',
        hubRepo: 'Edge0/Edge0-35B-A3B-preview',
        installState: ModelInstallState.notInstalled,
        statusMessage: null,
        localPath: null,
        diskUsageBytes: BigInt.from(19250000000),
        appRamOverheadBytes: BigInt.zero,
        architecture: 'edge0_moe',
        numHiddenLayers: BigInt.from(40),
        quantization: null,
        supportsVision: true,
        supportsAudio: true,
        supportsThinking: true,
        supportsTools: true,
      ),
      ModelCatalogueEntry(
        id: 'edge0-8b',
        hubRepo: 'Edge0/Edge0-8B-A1B-preview',
        installState: ModelInstallState.notInstalled,
        statusMessage: null,
        localPath: null,
        diskUsageBytes: BigInt.from(4500000000),
        appRamOverheadBytes: BigInt.zero,
        architecture: 'edge0_moe',
        numHiddenLayers: BigInt.from(32),
        quantization: null,
        supportsVision: true,
        supportsAudio: true,
        supportsThinking: true,
        supportsTools: true,
      ),
      ModelCatalogueEntry(
        id: 'qwen3.5-0.8b',
        hubRepo: 'mlx-community/Qwen3.5-0.8B-MLX-4bit',
        installState: ModelInstallState.notInstalled,
        statusMessage: null,
        localPath: null,
        diskUsageBytes: BigInt.from(550000000),
        appRamOverheadBytes: BigInt.zero,
        architecture: 'qwen3',
        numHiddenLayers: BigInt.from(28),
        quantization: null,
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsTools: true,
      ),
      ModelCatalogueEntry(
        id: 'qwen3.5-4b',
        hubRepo: 'mlx-community/Qwen3.5-4B-MLX-4bit',
        installState: ModelInstallState.notInstalled,
        statusMessage: null,
        localPath: null,
        diskUsageBytes: BigInt.from(2650000000),
        appRamOverheadBytes: BigInt.zero,
        architecture: 'qwen3',
        numHiddenLayers: BigInt.from(36),
        quantization: null,
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsTools: true,
      ),
    ];

void main() {
  group('First-Run Onboarding Flow & Hardware Tier Auto-Probe (L84.I.2)', () {
    testWidgets(
      'EmptyChatView recommends edge0-8b on Class R Resident high-RAM workstation and qwen3.5-0.8b on low-RAM device',
      (WidgetTester tester) async {
        const residentProbe = ffi_bridge.HardwareProbeResult(
          gpuOrNpuName: 'NVIDIA RTX 4090 GPU',
          availableVramMib: 24576,
          availableRamMib: 65536,
          recommendedModelPreset: 'edge0-8b-q4',
          hardwareTier: 'class_r_resident',
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              hardwareProbeProvider.overrideWithValue(residentProbe),
              backendServiceProvider.overrideWithValue(
                MockBackendService(catalogue: _uninstalledCatalogue()),
              ),
            ],
            child: const MaterialApp(
              home: Scaffold(body: EmptyChatView()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('empty_chat_download_model_edge0-8b')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('empty_chat_download_model_edge0-35b')),
          findsNothing,
        );

        const lowRamProbe = ffi_bridge.HardwareProbeResult(
          gpuOrNpuName: 'Adreno 730 Mobile GPU',
          availableVramMib: 2048,
          availableRamMib: 4096,
          recommendedModelPreset: 'edge0-8b-streaming',
          hardwareTier: 'class_s_streaming',
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              hardwareProbeProvider.overrideWithValue(lowRamProbe),
              backendServiceProvider.overrideWithValue(
                MockBackendService(catalogue: _uninstalledCatalogue()),
              ),
            ],
            child: const MaterialApp(
              home: Scaffold(body: EmptyChatView()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('empty_chat_download_model_qwen3.5-0.8b')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'OnboardingWizardModal displays auto-probed hardware tier and recommended preset badge',
      (WidgetTester tester) async {
        OnboardingPathway? completedPathway;
        String? completedValue;

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: OnboardingWizardModal(
                  onComplete: (pathway, value) {
                    completedPathway = pathway;
                    completedValue = value;
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('onboarding_modal_hardware_banner')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('onboarding_modal_hardware_tier_badge')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('onboarding_modal_recommended_preset_badge')),
          findsOneWidget,
        );

        // The official catalogue is first-party only (`KNOWN_HUB_ALIASES`), so
        // the wizard offers the first-party flagship rather than third-party models.
        final downloadBtn = find.byKey(
          const Key('onboarding_download_edge0_8b'),
        );
        await tester.ensureVisible(downloadBtn);
        await tester.tap(downloadBtn);
        await tester.pumpAndSettle();

        await tester.tap(find.text('Start Chatting'));
        await tester.pumpAndSettle();

        expect(completedPathway, equals(OnboardingPathway.officialModels));
        expect(completedValue, equals('edge0-8b'));
      },
    );
  });
}
