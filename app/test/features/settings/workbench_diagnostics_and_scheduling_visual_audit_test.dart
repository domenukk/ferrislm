import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/code_intelligence_settings_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/keybindings_settings_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/scheduling_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/system_diagnostics_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/workspace_instructions_and_hooks_card.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:ferrislm_app/src/rust/api/system.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kAuditDir = '/tmp/ferrislm_visual_audit';

Future<void> _loadRealFonts() async {
  TestWidgetsFlutterBinding.ensureInitialized();
  final File regularFile = File(
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
  );
  final File boldFile = File(
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
  );
  final File monoFile = File(
    '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
  );
  if (!regularFile.existsSync()) {
    return;
  }
  final ByteData regularBytes = ByteData.sublistView(
    await regularFile.readAsBytes(),
  );
  final ByteData boldBytes = boldFile.existsSync()
      ? ByteData.sublistView(await boldFile.readAsBytes())
      : regularBytes;
  final ByteData monoBytes = monoFile.existsSync()
      ? ByteData.sublistView(await monoFile.readAsBytes())
      : regularBytes;

  for (final String family in <String>[
    'Roboto',
    'Inter',
    '.SF Pro Text',
    '.SF Pro Display',
    'sans-serif',
  ]) {
    final FontLoader loader = FontLoader(family)
      ..addFont(Future<ByteData>.value(regularBytes))
      ..addFont(Future<ByteData>.value(boldBytes));
    await loader.load();
  }
  for (final String monoFamily in <String>[
    'JetBrains Mono',
    'monospace',
    'Courier',
  ]) {
    final FontLoader monoLoader = FontLoader(monoFamily)
      ..addFont(Future<ByteData>.value(monoBytes));
    await monoLoader.load();
  }
}

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filename,
) async {
  await tester.pump(const Duration(milliseconds: 100));
  final RenderRepaintBoundary boundary =
      boundaryKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  late ui.Image image;
  late ByteData? byteData;
  await tester.runAsync(() async {
    image = await boundary.toImage(pixelRatio: 2.0);
    byteData = await image.toByteData(format: ui.ImageByteFormat.png);
    final Directory dir = Directory(_kAuditDir);
    if (!dir.existsSync()) {
      await dir.create(recursive: true);
    }
    final File outFile = File('${dir.path}/$filename');
    await outFile.writeAsBytes(byteData!.buffer.asUint8List(), flush: true);
    image.dispose();
  });
}

void main() {
  setUpAll(() async {
    await _loadRealFonts();
  });

  const Map<String, Size> viewports = <String, Size>{
    'desktop': Size(1280, 1450),
    'tablet': Size(768, 1550),
    'phone': Size(390, 2100),
    'ultra_narrow': Size(320, 2350),
  };

  for (final MapEntry<String, Size> entry in viewports.entries) {
    final String vpName = entry.key;
    final Size vpSize = entry.value;

    testWidgets(
      'CodeIntelligenceSettingsCard & WorkspaceInstructionsAndHooksCard visual audit ($vpName)',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(vpSize);
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final GlobalKey boundaryKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: boundaryKey,
                child: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(16),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: <Widget>[
                        const CodeIntelligenceSettingsCard(
                          initialConfig: ConfigCodeIntelligenceDto(
                            lspEnabled: true,
                            formattersEnabled: true,
                            formatOnEdit: true,
                            lspServers: <ConfigLspServerDto>[
                              ConfigLspServerDto(
                                id: 'rust-analyzer',
                                command: 'rust-analyzer',
                                args: <String>[],
                                extensions: <String>['rs'],
                                enabled: true,
                              ),
                              ConfigLspServerDto(
                                id: 'pyright',
                                command: 'pyright-langserver',
                                args: <String>['--stdio'],
                                extensions: <String>['py', 'pyi'],
                                enabled: true,
                              ),
                              ConfigLspServerDto(
                                id: 'typescript',
                                command: 'typescript-language-server',
                                args: <String>['--stdio'],
                                extensions: <String>['ts', 'tsx', 'js', 'jsx'],
                                enabled: false,
                              ),
                            ],
                            formatters: <ConfigFormatterDto>[
                              ConfigFormatterDto(
                                id: 'rustfmt',
                                command: 'rustfmt',
                                args: <String>['--edition', '2024'],
                                extensions: <String>['rs'],
                                enabled: true,
                              ),
                              ConfigFormatterDto(
                                id: 'ruff',
                                command: 'ruff',
                                args: <String>['format'],
                                extensions: <String>['py', 'pyi'],
                                enabled: true,
                              ),
                              ConfigFormatterDto(
                                id: 'dart',
                                command: 'dart',
                                args: <String>['format'],
                                extensions: <String>['dart'],
                                enabled: false,
                              ),
                            ],
                          ),
                          initialProvenance: <frb_config
                              .ConfigProvenanceItemDto>[
                            frb_config.ConfigProvenanceItemDto(
                              key: 'lsp.enabled',
                              layer: 'Workspace',
                              sourceDetail: '.flm/agent.toml',
                            ),
                            frb_config.ConfigProvenanceItemDto(
                              key: 'formatters.format_on_edit',
                              layer: 'User',
                              sourceDetail: '~/.config/flm/agent.toml',
                            ),
                          ],
                        ),
                        const SizedBox(height: 16),
                        WorkspaceInstructionsAndHooksCard(
                          initialConfig: const ConfigInstructionsAndHooksDto(
                            instructions: <InstructionDocumentDto>[
                              InstructionDocumentDto(
                                path: 'AGENTS.md',
                                scope: 'Agent System Instructions',
                              ),
                              InstructionDocumentDto(
                                path: 'CLAUDE.md',
                                scope: 'Claude Project Instructions',
                              ),
                              InstructionDocumentDto(
                                path:
                                    '.cursor/rules/rust-safety-invariants.mdc',
                                scope: 'Cursor Rules',
                              ),
                            ],
                            hooks: <HookConfigDto>[
                              HookConfigDto(
                                event: HookEventNameUi.preToolUse,
                                command:
                                    'python3 scripts/check_no_allows.py --strict',
                                onError: HookErrorPolicyUi.failTurn,
                              ),
                              HookConfigDto(
                                event: HookEventNameUi.turnEnd,
                                command:
                                    'python3 scripts/check_file_lengths.py',
                                onError: HookErrorPolicyUi.ask,
                              ),
                            ],
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await _capturePng(
          tester,
          boundaryKey,
          'workbench_code_intel_and_hooks_$vpName.png',
        );

        expect(tester.takeException(), isNull);
        expect(
            find.byKey(CodeIntelligenceSettingsCard.cardKey), findsOneWidget);
        expect(
          find.byKey(WorkspaceInstructionsAndHooksCard.cardKey),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'SystemDiagnosticsCard, SchedulingConfigCard & KeybindingsSettingsCard visual audit ($vpName)',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(vpSize);
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final GlobalKey boundaryKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: boundaryKey,
                child: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(16),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: <Widget>[
                        SystemDiagnosticsCard(
                          telemetryOverride: () =>
                              const DeviceTelemetrySnapshot(
                            totalMemoryBytes: 64 * 1024 * 1024 * 1024,
                            availableMemoryBytes: 48 * 1024 * 1024 * 1024,
                            availableVramMib: 0,
                            gpuOrNpuName: 'llvmpipe (LLVM 19.1.7, 256 bits)',
                            vulkanAvailable: false,
                            vulkanSupportStatus: VulkanSupportStatus.missing,
                            cpuModel: 'AMD EPYC 7B13 64-Core Processor',
                            cpuCores: 64,
                            hardwareTier: 'class_s_streaming',
                            recommendedModelPreset: 'edge0-8b-streaming',
                          ),
                        ),
                        const SizedBox(height: 16),
                        const SchedulingConfigCard(
                          initialConfig: ConfigSchedulingSectionDto(
                            quantumTokens: 64,
                            interactiveWeight: 4,
                            backgroundWeight: 2,
                            bulkWeight: 1,
                            maxConcurrentRuns: 4,
                          ),
                        ),
                        const SizedBox(height: 16),
                        const KeybindingsSettingsCard(
                          initialConfig: ConfigKeybindingsDto(
                            vimMode: true,
                            leaderKey: '<Space>',
                          ),
                          initialProvenance: <frb_config
                              .ConfigProvenanceItemDto>[
                            frb_config.ConfigProvenanceItemDto(
                              key: 'keybindings.vim_mode',
                              layer: 'User',
                              sourceDetail: '~/.config/flm/agent.toml',
                            ),
                            frb_config.ConfigProvenanceItemDto(
                              key: 'keybindings.leader_key',
                              layer: 'Workspace',
                              sourceDetail: '.flm/agent.toml',
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await _capturePng(
          tester,
          boundaryKey,
          'diagnostics_scheduling_and_keybindings_$vpName.png',
        );

        expect(tester.takeException(), isNull);
        expect(find.byKey(SystemDiagnosticsCard.cardKey), findsOneWidget);
        expect(find.byKey(SchedulingConfigCard.cardKey), findsOneWidget);
        expect(find.byKey(KeybindingsSettingsCard.cardKey), findsOneWidget);
      },
    );
  }

  testWidgets(
    'SchedulingConfigCard renders errorBannerKey on gateway failure and SystemDiagnosticsCard updates on telemetryOverride change',
    (WidgetTester tester) async {
      await tester.binding.setSurfaceSize(const Size(600, 1200));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(
              const _FailingConfigGateway(),
            ),
          ],
          child: MaterialApp(
            theme: AppTheme.dark(),
            home: Scaffold(
              body: SingleChildScrollView(
                child: Column(
                  children: <Widget>[
                    SystemDiagnosticsCard(
                      telemetryOverride: () => const DeviceTelemetrySnapshot(
                        totalMemoryBytes: 16 * 1024 * 1024 * 1024,
                        availableMemoryBytes: 12 * 1024 * 1024 * 1024,
                        availableVramMib: 0,
                        gpuOrNpuName: 'Initial GPU',
                        vulkanAvailable: false,
                        vulkanSupportStatus: VulkanSupportStatus.missing,
                        cpuModel: 'Initial CPU',
                        cpuCores: 8,
                        hardwareTier: 'class_a_phone',
                        recommendedModelPreset: 'ferrislm-2b',
                      ),
                    ),
                    const SchedulingConfigCard(
                      initialConfig: ConfigSchedulingSectionDto(
                        quantumTokens: 64,
                        interactiveWeight: 4,
                        backgroundWeight: 2,
                        bulkWeight: 1,
                        maxConcurrentRuns: 4,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.textContaining('Initial CPU (8 cores)'), findsOneWidget);
      expect(find.byKey(SchedulingConfigCard.errorBannerKey), findsNothing);

      // Tap concurrency segment '1' to trigger gateway.apply failure
      await tester.tap(
        find.byKey(const Key('scheduling_concurrency_segment_1')),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(SchedulingConfigCard.errorBannerKey), findsOneWidget);
      expect(
        find.textContaining('Snapshot unavailable'),
        findsOneWidget,
      );

      // Update SystemDiagnosticsCard telemetryOverride and verify didUpdateWidget re-fetches
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(
              const _FailingConfigGateway(),
            ),
          ],
          child: MaterialApp(
            theme: AppTheme.dark(),
            home: Scaffold(
              body: SingleChildScrollView(
                child: Column(
                  children: <Widget>[
                    SystemDiagnosticsCard(
                      telemetryOverride: () => const DeviceTelemetrySnapshot(
                        totalMemoryBytes: 32 * 1024 * 1024 * 1024,
                        availableMemoryBytes: 24 * 1024 * 1024 * 1024,
                        availableVramMib: 8192,
                        gpuOrNpuName: 'Updated GPU',
                        vulkanAvailable: true,
                        vulkanSupportStatus: VulkanSupportStatus.supported,
                        cpuModel: 'Updated CPU',
                        cpuCores: 16,
                        hardwareTier: 'class_c_desktop',
                        recommendedModelPreset: 'edge0-8b',
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.textContaining('Updated CPU (16 cores)'), findsOneWidget);
    },
  );
}

class _FailingConfigGateway implements SettingsConfigGateway {
  const _FailingConfigGateway();

  @override
  Future<frb_config.ConfigOverviewDto> snapshot() async {
    throw StateError('Snapshot unavailable');
  }

  @override
  Future<frb_config.ConfigOverviewDto> apply(SettingsPatch patch) async {
    throw StateError('Failed to persist scheduling patch');
  }

  @override
  Stream<frb_config.ConfigOverviewDto> updates() =>
      const Stream<frb_config.ConfigOverviewDto>.empty();
}
