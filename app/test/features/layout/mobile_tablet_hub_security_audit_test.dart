import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/constants/agent_settings_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/download_progress_card.dart';
import 'package:ferrislm_app/src/features/model/presentation/hub_explorer_panel.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/models/agent_config.dart';
import 'package:ferrislm_app/src/features/settings/presentation/security_permissions_screen.dart';
import 'package:ferrislm_app/src/features/settings/presentation/tune_assistant_sheet.dart';
import 'package:ferrislm_app/src/features/settings/providers/agent_config_provider.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart' show ModelStatus;
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

String get _artifactDir =>
    Platform.environment['FLM_SCREENSHOT_DIR'] ?? Directory.systemTemp.path;
String get _materialFontsDir => (Directory(
            "${File(Platform.resolvedExecutable).parent.parent.parent.path}/material_fonts")
        .existsSync()
    ? "${File(Platform.resolvedExecutable).parent.parent.parent.path}/material_fonts"
    : "${File(Platform.resolvedExecutable).parent.parent.parent.path}/artifacts/material_fonts");
const String _materialIconsFile = 'MaterialIcons-Regular.otf';

const List<String> _robotoFiles = <String>[
  'Roboto-Regular.ttf',
  'Roboto-Medium.ttf',
  'Roboto-Bold.ttf',
  'Roboto-Italic.ttf',
];

const List<String> _robotoAliases = <String>[
  'Roboto',
  'monospace',
  'RobotoMono',
  'JetBrains Mono',
  'Courier',
  'sans-serif',
  'FlutterTest',
];

Future<ByteData> _requireFontBytes(String fileName) async {
  final file = File('$_materialFontsDir/$fileName');
  if (!file.existsSync()) {
    throw StateError('Required font file missing: ${file.path}');
  }
  final bytes = await file.readAsBytes();
  return ByteData.sublistView(bytes);
}

Future<void> _loadRealFonts() async {
  final fontsDir = Directory(_materialFontsDir);
  if (!fontsDir.existsSync()) return;

  for (final family in _robotoAliases) {
    final loader = FontLoader(family);
    for (final file in _robotoFiles) {
      loader.addFont(_requireFontBytes(file));
    }
    await loader.load();
  }

  final iconLoader = FontLoader('MaterialIcons');
  iconLoader.addFont(_requireFontBytes(_materialIconsFile));
  await iconLoader.load();
}

Future<void> _captureArtifactPng(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String fileName,
) async {
  await tester.runAsync(() async {
    final RenderRepaintBoundary? boundary = boundaryKey.currentContext
        ?.findRenderObject() as RenderRepaintBoundary?;
    if (boundary == null) {
      throw StateError('RepaintBoundary not found for key: $boundaryKey');
    }
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData == null) {
      throw StateError('Failed to convert image to PNG byte data');
    }
    final pngBytes = byteData.buffer.asUint8List();
    final outPath = '$_artifactDir/$fileName';
    final outFile = File(outPath);
    await outFile.parent.create(recursive: true);
    await outFile.writeAsBytes(pngBytes, flush: true);
  });
}

class FakeHubSearchBackendService extends MockBackendService {
  final List<HubModelSummaryDto> hubModels;

  FakeHubSearchBackendService({required this.hubModels});

  @override
  Future<List<ModelSizeBucketDescriptorDto>> listModelSizeBuckets() async {
    return ModelSizeBucketDescriptorDto.canonicalList;
  }

  @override
  Future<List<HubModelSummaryDto>> searchHubModels(
    HubSearchRequestDto request,
  ) async {
    if (request.query != null && request.query!.isNotEmpty) {
      final q = request.query!.toLowerCase();
      return hubModels
          .where((m) =>
              m.repoId.toLowerCase().contains(q) ||
              m.modelName.toLowerCase().contains(q))
          .toList();
    }
    return hubModels;
  }
}

class _TestAgentConfigNotifier extends AgentConfigNotifier {
  _TestAgentConfigNotifier(AgentConfig initial)
      : super(
          initialDefaultMode: initial.defaultMode,
          onPersistDefaultMode: (mode) async => null,
        ) {
    state = AgentConfigState(
      config: initial,
      activeExecutionMode: initial.defaultMode,
      isSaved: true,
    );
  }
}

class _TestModelManagerNotifier extends ModelManagerNotifier {
  _TestModelManagerNotifier(super.backend, List<ModelItem> initialModels) {
    state = state.copyWith(
      models: initialModels,
      catalogueState: ModelCatalogueLoadState.loaded,
    );
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUpAll(() async {
    await _loadRealFonts();
  });

  group('Mobile, Tablet & Desktop Hub & Security UX Audit (Loop Cycle 4)', () {
    testWidgets(
      'Mobile Phone Portrait: Security Permissions, Sandbox Allowlist & Tool Governance Screen',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final boundaryKey = GlobalKey();

        const initialConfig = AgentConfig(
          schemaVersion: 1,
          defaultMode: SessionExecutionMode.standard,
          confirmYoloActivation: true,
          appLocalRoot: '~/.local/share/ferrislm',
          allowAppLocalWritesInStandard: true,
          strictRamOnlyInAnonymous: true,
          allowlistFiles: <String>[
            '/tmp/datasets/synthetic_eval.jsonl',
            '/var/models/qwen2.5-coder.safetensors',
          ],
          allowlistDirectories: <String>[
            '/usr/local/share/ferrislm',
            '/tmp/ferrislm/scratch',
          ],
          denylistPaths: <String>[
            '/etc/shadow',
            '/root/.ssh/*',
            '~/.config/credentials',
          ],
          shellEnabledOnDesktop: true,
          shellCommandPatterns: <String>[
            'cargo test --release',
            'python3 -m pytest',
            'git status --short',
          ],
          shellDenyPatterns: <String>[
            'rm -rf /',
            ':(){ :|:& };:',
          ],
          shellExactCommands: <String>[
            'id',
            'uname -a',
          ],
          allowLanAccess: false,
        );

        final testNotifier = _TestAgentConfigNotifier(initialConfig);

        final container = ProviderContainer(
          overrides: <Override>[
            agentConfigProvider.overrideWith((ref) => testNotifier),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              theme: AppTheme.dark(),
              builder: (context, child) => RepaintBoundary(
                key: boundaryKey,
                child: child!,
              ),
              home: const SecurityPermissionsScreen(),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        // Verify key sections are present (compact mobile title on 390px width).
        expect(
          find.text(AgentSettingsConstants.securityScreenCompactTitle),
          findsOneWidget,
        );
        expect(find.text('Filesystem Path Allowlists'), findsOneWidget);
        expect(find.text('/tmp/datasets/synthetic_eval.jsonl'), findsOneWidget);
        expect(find.text('/usr/local/share/ferrislm/*'), findsOneWidget);
        expect(find.text('Desktop Shell Command Allowlists'), findsOneWidget);
        expect(
          find.text(
            AgentSettingsConstants.networkSecurityTitle,
            skipOffstage: false,
          ),
          findsOneWidget,
        );

        // Open Add Path Allowlist dialog.
        final addPathButton = find.byTooltip(StringConstants.addPathAllowlist);
        expect(addPathButton, findsOneWidget);
        await tester.tap(addPathButton);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 200));

        expect(find.text('Add File to Allowlist'), findsOneWidget);
        final inputField = find.byType(TextField);
        expect(inputField, findsOneWidget);
        await tester.enterText(inputField, '/home/user/custom_eval.jsonl');
        await tester.pump();
        FocusManager.instance.primaryFocus?.unfocus();
        await tester.pump();

        // Submit the dialog.
        await tester.tap(find.text(StringConstants.add));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 200));

        // Verify the new path appears on the screen.
        expect(find.text('/home/user/custom_eval.jsonl'), findsOneWidget);

        // Capture screenshot of mobile security permissions screen.
        await _captureArtifactPng(
          tester,
          boundaryKey,
          'mobile_06_security_permissions_and_allowlists.png',
        );

        // Tap Save to ensure notification snackbar triggers properly.
        final saveButton = find.text(StringConstants.save);
        expect(saveButton, findsOneWidget);
        await tester.tap(saveButton);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        expect(find.text(StringConstants.savedAgentToml), findsOneWidget);
        await tester.pump(const Duration(seconds: 3));
      },
    );

    testWidgets(
      'Tablet Portrait: Assistant Tuning & Preset Persona Sampling Sheet',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(768, 1024);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final boundaryKey = GlobalKey();

        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              theme: AppTheme.dark(),
              builder: (context, child) => RepaintBoundary(
                key: boundaryKey,
                child: child!,
              ),
              home: Builder(
                builder: (context) => Scaffold(
                  appBar: AppBar(title: const Text('Assistant Playground')),
                  body: Center(
                    child: ElevatedButton(
                      key: const Key('open_tune_assistant_button'),
                      onPressed: () => TuneAssistantSheet.show(context),
                      child: const Text('Tune Assistant'),
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 200));

        // Open TuneAssistantSheet modal bottom sheet.
        await tester.tap(find.byKey(const Key('open_tune_assistant_button')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));

        // Verify sheet content.
        expect(find.byType(TuneAssistantSheet), findsOneWidget);
        expect(
          find.descendant(
            of: find.byType(TuneAssistantSheet),
            matching: find.text(StringConstants.tuneAssistantTitle),
          ),
          findsOneWidget,
        );
        expect(find.text(StringConstants.personaSectionTitle), findsOneWidget);
        expect(find.text('Helpful Assistant'), findsOneWidget);
        expect(find.text('Rust Ace'), findsNothing);
        expect(find.text('Code Architect'), findsNothing);
        expect(find.text('Concise Explainer'), findsNothing);

        // Add a custom [agents.security_reviewer] profile and switch to it.
        const String customSlug = 'security_reviewer';
        const String customName = 'Security Reviewer';
        final String customToml = TuneAssistantTomlCodec.upsertCustomPersona(
          container.read(settingsProvider).rustConfigToml,
          const CustomPersonaProfile(
            slug: customSlug,
            name: customName,
            description: 'Audits diffs for safety and correctness',
            systemPrompt: 'Focus on memory safety and invariant checks.',
            temperature: 0.2,
            topP: 0.85,
          ),
        );
        await container
            .read(settingsProvider.notifier)
            .applyRawToml(customToml);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 200));

        expect(find.text(customName), findsOneWidget);
        await tester.tap(find.text(customName));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 200));
        expect(
          container.read(settingsProvider).activePreset,
          equals(customSlug),
        );

        // Verify sampling sliders.
        expect(find.text(StringConstants.samplingSectionTitle), findsOneWidget);
        expect(find.text(StringConstants.temperatureLabel), findsOneWidget);
        expect(find.text(StringConstants.topPLabel), findsOneWidget);
        expect(find.text(StringConstants.maxTokensLabel), findsOneWidget);

        // Tap the randomize seed dice button.
        final diceButton = find.byTooltip(StringConstants.randomizeSeedTooltip);
        expect(diceButton, findsOneWidget);
        await tester.tap(diceButton);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 200));

        // Capture screenshot of tablet tune assistant sheet.
        await _captureArtifactPng(
          tester,
          boundaryKey,
          'tablet_06_tune_assistant_and_sampling_sheet.png',
        );

        // Dismiss sheet cleanly.
        await tester.tap(find.byTooltip(StringConstants.cancel));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));
      },
    );

    testWidgets(
      'Desktop Ultra-Wide: Hugging Face Hub Model Discovery & Download Progress Queue',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1920, 1080);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final boundaryKey = GlobalKey();

        final mockHubModels = <HubModelSummaryDto>[
          HubModelSummaryDto(
            repoId: 'Qwen/Qwen2.5-Coder-7B-Instruct',
            author: 'Qwen',
            modelName: 'Qwen2.5-Coder-7B-Instruct',
            downloads: 1240000,
            likes: 15400,
            trendingScore: 88.5,
            parameterCount: 7615000000,
            formattedParams: '7.6B',
            estimatedDiskBytes: 4617089792,
            quantizationHint: '4-bit SafeTensors',
            pipelineTag: 'text-generation',
            tags: <String>['code', 'qwen', 'safetensors', 'chat'],
            lastModified: '2026-09-20T12:00:00Z',
            isPinnedOfficial: true,
            compatibilityKind: FlmCompatibilityKindDto.supportedQuantized,
            compatibilityDetail: 'Native SafeTensors (GPU Accelerated)',
          ),
          HubModelSummaryDto(
            repoId: 'deepseek-ai/DeepSeek-R1-Distill-Qwen-8B',
            author: 'deepseek-ai',
            modelName: 'DeepSeek-R1-Distill-Qwen-8B',
            downloads: 2150000,
            likes: 28900,
            trendingScore: 96.0,
            parameterCount: 8200000000,
            formattedParams: '8.2B',
            estimatedDiskBytes: 5200000000,
            quantizationHint: '4-bit SafeTensors',
            pipelineTag: 'text-generation',
            tags: <String>['reasoning', 'deepseek', 'distill', 'r1'],
            lastModified: '2026-09-22T08:30:00Z',
            isPinnedOfficial: true,
            compatibilityKind: FlmCompatibilityKindDto.supportedQuantized,
            compatibilityDetail: 'Verified Thinking Reasoning Model',
          ),
          HubModelSummaryDto(
            repoId: 'google/gemma-2-9b-it',
            author: 'google',
            modelName: 'gemma-2-9b-it',
            downloads: 850000,
            likes: 9200,
            trendingScore: 74.2,
            parameterCount: 9240000000,
            formattedParams: '9.2B',
            estimatedDiskBytes: 19327352832,
            quantizationHint: 'BF16',
            pipelineTag: 'text-generation',
            tags: <String>['gemma', 'google', 'conversational'],
            lastModified: '2026-09-15T10:00:00Z',
            isPinnedOfficial: false,
            compatibilityKind: FlmCompatibilityKindDto.supported,
            compatibilityDetail: 'Full Precision SafeTensors',
          ),
        ];

        final fakeBackend =
            FakeHubSearchBackendService(hubModels: mockHubModels);

        final activeDownloadProgress = DownloadProgress.downloading(
          doneBytes: BigInt.from(1420000000),
          totalBytes: BigInt.from(4617089792),
          bytesPerS: 48500000.0,
          etaSecs: BigInt.from(66),
        ) as DownloadProgress_Downloading;

        // Pre-fill model manager with a model being downloaded.
        const localDownloadingModel = ModelItem(
          id: 'Qwen/Qwen2.5-Coder-7B-Instruct',
          name: 'Qwen2.5-Coder-7B-Instruct',
          description: 'Local download in progress',
          sizeBytes: 4617089792,
          status: ModelStatus.downloading,
          installState: ModelInstallState.downloading,
          capabilities: ModelModalityCapabilities(
            supportsVision: false,
            supportsAudio: false,
            supportsThinking: true,
            supportsTools: true,
          ),
          hubRepo: 'Qwen/Qwen2.5-Coder-7B-Instruct',
        );

        final testModelManagerNotifier = _TestModelManagerNotifier(
          fakeBackend,
          <ModelItem>[localDownloadingModel],
        );

        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(fakeBackend),
            modelManagerProvider
                .overrideWith((ref) => testModelManagerNotifier),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              theme: AppTheme.dark(),
              builder: (context, child) => RepaintBoundary(
                key: boundaryKey,
                child: child!,
              ),
              home: Scaffold(
                appBar: AppBar(
                  title:
                      const Text('Hugging Face Hub Explorer & Model Catalogue'),
                  actions: <Widget>[
                    IconButton(
                      icon: const Icon(Icons.refresh_rounded),
                      onPressed: () {},
                    ),
                  ],
                ),
                body: ListView(
                  padding: const EdgeInsets.all(24.0),
                  children: <Widget>[
                    Card(
                      child: Padding(
                        padding: const EdgeInsets.all(16.0),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: <Widget>[
                            Builder(
                              builder: (context) => Text(
                                'Active Weight Ingestion Stream',
                                style: Theme.of(context)
                                    .textTheme
                                    .titleMedium
                                    ?.copyWith(fontWeight: FontWeight.bold),
                              ),
                            ),
                            const SizedBox(height: 12.0),
                            DownloadProgressCard(
                              progress: activeDownloadProgress,
                            ),
                          ],
                        ),
                      ),
                    ),
                    const SizedBox(height: 24.0),
                    const HubExplorerPanel(
                      initialBucket: ModelSizeBucketDto.b7To10,
                      initialSort: HubSortOrderDto.trending,
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));

        // Verify Hub Explorer UI elements.
        expect(
            find.byKey(const Key('hub_explorer_search_field')), findsOneWidget);
        expect(find.byKey(const Key('hub_filter_compatible_only')),
            findsOneWidget);
        expect(find.text('Qwen2.5-Coder-7B-Instruct'), findsWidgets);
        expect(find.text('DeepSeek-R1-Distill-Qwen-8B'), findsOneWidget);
        expect(find.text('gemma-2-9b-it'), findsOneWidget);

        // Verify active download card.
        expect(find.byType(DownloadProgressCard), findsOneWidget);
        expect(find.textContaining('1m 6s'), findsOneWidget);

        // Capture screenshot of desktop Hub Explorer & Download progress.
        await _captureArtifactPng(
          tester,
          boundaryKey,
          'desktop_10_hub_explorer_and_download_queue.png',
        );
      },
    );
  });
}
