import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart'
    as ffi_bridge;
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import '../../../integration_test/checks/visual_defect_checker.dart';
import '../../../integration_test/runner/screenshot_capture.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_view.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/trajectory_quote_link.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/model/presentation/onboarding_wizard_modal.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';

List<ModelCatalogueEntry> _buildScreenshotModelCatalogue() =>
    <ModelCatalogueEntry>[
      MockBackendFixtures.installedEntry(
        id: KnownHubAliases.all.first.alias,
        supportsVision: true,
        supportsAudio: false,
      ),
      for (final KnownHubAlias alias in KnownHubAliases.all.skip(1))
        ModelCatalogueEntry(
          id: alias.alias,
          hubRepo: alias.repo,
          installState: ModelInstallState.notInstalled,
          statusMessage: null,
          localPath: null,
          diskUsageBytes: BigInt.from(alias.weightBytes),
          appRamOverheadBytes: BigInt.zero,
          architecture: null,
          numHiddenLayers: null,
          quantization: null,
          supportsVision: true,
          supportsAudio: false,
          supportsThinking: true,
          supportsTools: true,
        ),
    ];

const ffi_bridge.HardwareProbeResult _deterministicHardwareProbe =
    ffi_bridge.HardwareProbeResult(
  gpuOrNpuName: 'Vulkan GPU',
  availableVramMib: 24576,
  availableRamMib: 65536,
  totalRamMib: 65536,
  recommendedModelPreset: 'edge0-8b-q4',
  hardwareTier: 'vulkan_gpu',
);

/// Optional directory for exporting curated PNG screenshots (never under `app/test/`).
const String _exportScreenshotsDirEnv = 'FLM_EXPORT_SCREENSHOTS_DIR';

/// Environment variable the `flutter` tool exports with the SDK root.
const String _flutterRootEnv = 'FLUTTER_ROOT';

/// SDK-relative location of the Material fonts cache.
const String _materialFontsRelativeDir = 'bin/cache/artifacts/material_fonts';

/// Path segments identifying the SDK cache inside the test runner's executable path.
const List<String> _sdkCacheSegments = <String>['bin', 'cache'];

const List<String> _robotoFiles = <String>[
  'Roboto-Regular.ttf',
  'Roboto-Medium.ttf',
  'Roboto-Bold.ttf',
  'Roboto-Italic.ttf',
];
const String _materialIconsFile = 'MaterialIcons-Regular.otf';
const List<String> _robotoAliases = <String>[
  'Roboto',
  'monospace',
  'RobotoMono',
  'JetBrains Mono',
  'Courier',
];

/// Locates the Material fonts cache of the Flutter SDK running this test.
///
/// Prefers `FLUTTER_ROOT`; otherwise derives the SDK root from the
/// `bin/cache` segment of [Platform.resolvedExecutable] (the `flutter_tester`
/// engine binary lives under `bin/cache/artifacts/engine/...`). Throws a
/// [StateError] naming every location that was tried when none resolves.
Directory _resolveMaterialFontsDir() {
  final List<String> tried = <String>[];
  final String? flutterRoot = Platform.environment[_flutterRootEnv];
  if (flutterRoot != null && flutterRoot.isNotEmpty) {
    final Directory fromEnv = Directory(
      '$flutterRoot/$_materialFontsRelativeDir',
    );
    if (fromEnv.existsSync()) {
      return fromEnv;
    }
    tried.add('$_flutterRootEnv=${fromEnv.path}');
  }
  final List<String> segments = Directory(Platform.resolvedExecutable)
      .uri
      .pathSegments
      .where((String segment) => segment.isNotEmpty)
      .toList();
  for (int index = 0;
      index + _sdkCacheSegments.length <= segments.length;
      index++) {
    final bool matches =
        segments.sublist(index, index + _sdkCacheSegments.length).join('/') ==
            _sdkCacheSegments.join('/');
    if (!matches) {
      continue;
    }
    final String sdkRoot = '/${segments.sublist(0, index).join('/')}';
    final Directory fromExecutable = Directory(
      '$sdkRoot/$_materialFontsRelativeDir',
    );
    if (fromExecutable.existsSync()) {
      return fromExecutable;
    }
    tried.add('resolvedExecutable=${fromExecutable.path}');
  }
  throw StateError(
    'Material fonts cache not found for the running Flutter SDK '
    '(executable ${Platform.resolvedExecutable}); tried: '
    '${tried.isEmpty ? 'nothing resolvable' : tried.join(', ')}',
  );
}

/// Reads a font file from [fontsDir]; a missing file is a [StateError].
Future<ByteData> _requireFontBytes(Directory fontsDir, String fileName) {
  final File file = File('${fontsDir.path}/$fileName');
  if (!file.existsSync()) {
    throw StateError('Required font file missing: ${file.path}');
  }
  final Uint8List bytes = file.readAsBytesSync();
  return Future<ByteData>.value(ByteData.sublistView(bytes));
}

Future<void> _loadRealFonts() async {
  final Directory fontsDir = _resolveMaterialFontsDir();
  for (final String family in _robotoAliases) {
    final FontLoader loader = FontLoader(family);
    for (final String file in _robotoFiles) {
      loader.addFont(_requireFontBytes(fontsDir, file));
    }
    await loader.load();
  }

  final FontLoader iconLoader = FontLoader('MaterialIcons');
  iconLoader.addFont(_requireFontBytes(fontsDir, _materialIconsFile));
  await iconLoader.load();
}

ThemeData _buildFerrisDarkTheme() {
  return AppTheme.dark();
}

Future<void> _writePngExport(
  WidgetTester tester,
  Finder boundaryFinder,
  String outputPath,
) async {
  final Uint8List? pngBytes = await tester.runAsync<Uint8List?>(() async {
    final RenderObject? renderObject =
        boundaryFinder.evaluate().firstOrNull?.renderObject;
    if (renderObject is! RenderRepaintBoundary) {
      return null;
    }
    final ui.Image image = await renderObject.toImage(pixelRatio: 1.0);
    final ByteData? data = await image.toByteData(
      format: ui.ImageByteFormat.png,
    );
    return data?.buffer.asUint8List();
  });
  if (pngBytes == null) {
    throw StateError('Failed to encode PNG screenshot for $outputPath');
  }
  final File outFile = File(outputPath);
  outFile.parent.createSync(recursive: true);
  outFile.writeAsBytesSync(pngBytes);
}

Future<void> _auditFrameAndMaybeExport(
  WidgetTester tester, {
  required GlobalKey captureKey,
  required Size viewportSize,
  required ThemeData theme,
  String? exportFileName,
}) async {
  final Finder boundaryFinder = find.byKey(captureKey);
  final Uint8List? pixels = await ScreenshotCapture.captureRawRgba(
    tester,
    finder: boundaryFinder,
  );
  expect(pixels, isNotNull);
  final int expectedByteLength =
      viewportSize.width.toInt() * viewportSize.height.toInt() * 4;
  expect(pixels!.length, equals(expectedByteLength));
  final List<String> defects = <String>[
    ...VisualDefectChecker.checkLayoutOverflow(tester),
    ...VisualDefectChecker.checkOutOfBoundsWidgets(tester, viewportSize),
    ...VisualDefectChecker.checkThemeContrast(theme),
    ...VisualDefectChecker.checkNonUniformFrame(pixels),
  ];
  expect(defects, isEmpty);
  final String? exportDir = Platform.environment[_exportScreenshotsDirEnv];
  if (exportFileName == null || exportDir == null || exportDir.isEmpty) {
    return;
  }
  await _writePngExport(tester, boundaryFinder, '$exportDir/$exportFileName');
}

void main() {
  setUpAll(() async {
    await _loadRealFonts();
  });

  testWidgets('EmptyChatView and OnboardingWizardModal render cleanly', (
    tester,
  ) async {
    const Size viewportSize = Size(1280, 860);
    tester.view.physicalSize = viewportSize;
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    final BrowserSettingsConfigGateway gateway = BrowserSettingsConfigGateway();
    addTearDown(gateway.dispose);
    final GlobalKey captureKey = GlobalKey();
    final ThemeData theme = _buildFerrisDarkTheme();

    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          settingsConfigGatewayProvider.overrideWithValue(gateway),
          hardwareProbeProvider.overrideWithValue(_deterministicHardwareProbe),
          backendServiceProvider.overrideWithValue(
            MockBackendService(catalogue: _buildScreenshotModelCatalogue()),
          ),
          backendCapsProvider.overrideWith(
            (ref) => Future<BackendCaps>.value(
              const BackendCaps(
                supportsReasoning: true,
                supportsTools: true,
                maxContextLength: 4096,
                executionPath: ExecutionPath.gpuVulkan,
              ),
            ),
          ),
        ],
        child: RepaintBoundary(
          key: captureKey,
          child: MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: theme,
            home: Scaffold(
              body: Column(
                children: <Widget>[
                  const Expanded(flex: 3, child: EmptyChatView()),
                  Expanded(
                    flex: 8,
                    child: OnboardingWizardModal(
                      hardwareProbe: _deterministicHardwareProbe,
                      onComplete: (_, __) {},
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

    expect(find.byType(EmptyChatView), findsOneWidget);
    expect(find.byType(OnboardingWizardModal), findsOneWidget);

    await _auditFrameAndMaybeExport(
      tester,
      captureKey: captureKey,
      viewportSize: viewportSize,
      theme: theme,
    );

    await tester.tap(find.text('Hugging Face'));
    await tester.pumpAndSettle();
    await _auditFrameAndMaybeExport(
      tester,
      captureKey: captureKey,
      viewportSize: viewportSize,
      theme: theme,
      exportFileName: 'model_setup.png',
    );

    await tester.tap(find.text('Local Disk'));
    await tester.pumpAndSettle();
    await _auditFrameAndMaybeExport(
      tester,
      captureKey: captureKey,
      viewportSize: viewportSize,
      theme: theme,
    );

    await tester.tap(
      find.descendant(
        of: find.byType(OnboardingWizardModal),
        matching: find.widgetWithText(ChoiceChip, 'Server'),
      ),
      warnIfMissed: false,
    );
    await tester.pumpAndSettle();
    await _auditFrameAndMaybeExport(
      tester,
      captureKey: captureKey,
      viewportSize: viewportSize,
      theme: theme,
    );

    await tester.tap(
      find.byKey(const Key('onboarding_modal_configure_permissions_button')),
    );
    await tester.pumpAndSettle();
    await _auditFrameAndMaybeExport(
      tester,
      captureKey: captureKey,
      viewportSize: viewportSize,
      theme: theme,
      exportFileName: 'permissions.png',
    );
  });

  testWidgets(
    'Capture screenshots of Trajectory Selection Quote & Compact 2-Column Layouts',
    (tester) async {
      const Size viewportSize = Size(1280, 800);
      tester.view.physicalSize = viewportSize;
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      final BrowserSettingsConfigGateway gateway =
          BrowserSettingsConfigGateway();
      addTearDown(gateway.dispose);
      final GlobalKey captureKey = GlobalKey();
      final ThemeData theme = _buildFerrisDarkTheme();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            hardwareProbeProvider.overrideWithValue(
              _deterministicHardwareProbe,
            ),
            backendServiceProvider.overrideWithValue(
              MockBackendService(
                activeExecutionPath: ExecutionPath.gpuVulkan,
                seedConversations: true,
                catalogue: _buildScreenshotModelCatalogue(),
              ),
            ),
            backendCapsProvider.overrideWith(
              (ref) => Future<BackendCaps>.value(
                const BackendCaps(
                  supportsReasoning: true,
                  supportsTools: true,
                  maxContextLength: 4096,
                  executionPath: ExecutionPath.gpuVulkan,
                ),
              ),
            ),
          ],
          child: RepaintBoundary(
            key: captureKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: theme,
              home: Stack(
                children: <Widget>[
                  const AdaptiveScaffold(),
                  // Visual selection highlight on the selected text span in Turn #2
                  Positioned(
                    left: 352.0,
                    top: 294.0,
                    child: Material(
                      elevation: 8.0,
                      borderRadius: BorderRadius.circular(24.0),
                      color: const Color(0xFF2B2220),
                      child: Container(
                        decoration: BoxDecoration(
                          borderRadius: BorderRadius.circular(24.0),
                          border: Border.all(
                            color:
                                const Color(0xFFFF6E40).withValues(alpha: 0.45),
                          ),
                        ),
                        padding: const EdgeInsets.symmetric(
                          horizontal: 10.0,
                          vertical: 6.0,
                        ),
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: <Widget>[
                            Container(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 10.0,
                                vertical: 4.0,
                              ),
                              decoration: BoxDecoration(
                                color: const Color(0xFFFF6E40),
                                borderRadius: BorderRadius.circular(16.0),
                              ),
                              child: const Row(
                                mainAxisSize: MainAxisSize.min,
                                children: <Widget>[
                                  Icon(
                                    Icons.format_quote_rounded,
                                    size: 14.0,
                                    color: Colors.white,
                                  ),
                                  SizedBox(width: 4.0),
                                  Text(
                                    'Quote to Prompt',
                                    style: TextStyle(
                                      fontSize: 12.0,
                                      fontWeight: FontWeight.w600,
                                      color: Colors.white,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                            const SizedBox(width: 10.0),
                            const Icon(Icons.copy_rounded, size: 14.0),
                            const SizedBox(width: 4.0),
                            const Text('Copy',
                                style: TextStyle(fontSize: 12.0)),
                            const SizedBox(width: 10.0),
                            const Icon(Icons.select_all_rounded, size: 14.0),
                            const SizedBox(width: 4.0),
                            const Text(
                              'Select All',
                              style: TextStyle(fontSize: 12.0),
                            ),
                            const SizedBox(width: 10.0),
                            const Icon(Icons.travel_explore_rounded,
                                size: 14.0),
                            const SizedBox(width: 4.0),
                            const Text(
                              'Web Search',
                              style: TextStyle(fontSize: 12.0),
                            ),
                            const SizedBox(width: 10.0),
                            Text(
                              '10 words · 42 chars',
                              style: TextStyle(
                                fontSize: 11.0,
                                color: Colors.white.withValues(alpha: 0.65),
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                  Positioned(
                    left: 352.0,
                    top: 236.0,
                    child: IgnorePointer(
                      child: Container(
                        width: 282.0,
                        height: 20.0,
                        decoration: BoxDecoration(
                          color:
                              const Color(0xFFFF6E40).withValues(alpha: 0.28),
                          borderRadius: BorderRadius.circular(4.0),
                          border: Border.all(
                            color:
                                const Color(0xFFFF6E40).withValues(alpha: 0.65),
                          ),
                        ),
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final element = tester.element(find.byType(AdaptiveScaffold));
      final container = ProviderScope.containerOf(element);

      final quote = TrajectoryQuoteLink.fromSelection(
        messageId: 'msg-assistant-1',
        turnNumber: 2,
        roleName: 'Assistant',
        selectedText:
            'local Mixture-of-Experts streaming keeps active memory under 4 GB',
      );

      // Seed rich conversation messages with embedded trajectory:// quote link and composer quote chip
      container.read(chatProvider.notifier).state =
          container.read(chatProvider).copyWith(
        messages: <ChatMessage>[
          ChatMessage(
            id: 'msg-user-1',
            role: MessageRole.user,
            content:
                'Following up on ${quote.rawMarkdown}\nHow should I tune local memory limits and context budgets on my laptop?',
            createdAt: DateTime(2026, 9, 19, 11, 40),
          ),
          ChatMessage(
            id: 'msg-assistant-1',
            role: MessageRole.assistant,
            content: '### Local Memory & Context Tuning\n\n'
                'Keeping `Balanced` coexistence active reserves headroom for your browser and editor while streaming cold expert weights on demand.\n\n'
                'Select any span of text in a reply to open `Quote to Prompt`, `Copy`, `Select All`, or `Web Search`.',
            createdAt: DateTime(2026, 9, 19, 11, 41),
          ),
        ],
      );
      container.read(composerProvider.notifier).updateText(
            'Summarize ${quote.rawMarkdown} into a quick setup checklist.',
          );
      await tester.pumpAndSettle();

      await _auditFrameAndMaybeExport(
        tester,
        captureKey: captureKey,
        viewportSize: viewportSize,
        theme: theme,
        exportFileName: 'chat_workbench.png',
      );
    },
  );

  testWidgets(
    'Capture screenshot of Compact Two-Column Settings Layout (200dp left panel)',
    (tester) async {
      const Size viewportSize = Size(860, 800);
      tester.view.physicalSize = viewportSize;
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      final BrowserSettingsConfigGateway gateway =
          BrowserSettingsConfigGateway();
      addTearDown(gateway.dispose);
      final GlobalKey captureKey = GlobalKey();
      final ThemeData theme = _buildFerrisDarkTheme();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            backendServiceProvider.overrideWithValue(
              MockBackendService(catalogue: _buildScreenshotModelCatalogue()),
            ),
            backendCapsProvider.overrideWith(
              (ref) => Future<BackendCaps>.value(
                const BackendCaps(
                  supportsReasoning: true,
                  supportsTools: true,
                  maxContextLength: 4096,
                  executionPath: ExecutionPath.gpuVulkan,
                ),
              ),
            ),
          ],
          child: RepaintBoundary(
            key: captureKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: theme,
              home: const SettingsScreen(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await _auditFrameAndMaybeExport(
        tester,
        captureKey: captureKey,
        viewportSize: viewportSize,
        theme: theme,
        exportFileName: 'settings.png',
      );
    },
  );
}
