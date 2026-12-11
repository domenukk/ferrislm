import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/markdown_renderer.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/trajectory_ref.dart';
import 'package:ferrislm_app/src/features/composer/presentation/trajectory_ref_chip.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/conversation/models/conversation_item.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_provider.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/onboarding_svg_icons.dart';
import 'package:ferrislm_app/src/features/project/domain/attach_file_to_chat.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/workspace_browser.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';

import '../tasks/fake_script_runner_service.dart';
import 'in_memory_workspace_service.dart';

String get _artifactDir =>
    Platform.environment['FLM_SCREENSHOT_DIR'] ?? Directory.systemTemp.path;
String get _fontRoot {
  final Directory cacheDir =
      File(Platform.resolvedExecutable).parent.parent.parent;
  return (Directory("${cacheDir.path}/material_fonts").existsSync()
      ? "${cacheDir.path}/material_fonts"
      : "${cacheDir.path}/artifacts/material_fonts");
}

const String _rootId = 'sandbox';
const String _pyScriptName = 'eval_pipeline.py';
const String _pyScriptSource = '''#!/usr/bin/env python3
"""FerrisLM Evaluation Pipeline."""

def run_benchmark() -> None:
    print("[eval_pipeline] Starting MMLU-Pro + HumanEval pass@1 suite...")
    print("[eval_pipeline] Pass rate: 94.2% (155/164 tasks)")

if __name__ == "__main__":
    run_benchmark()
''';
const String _rustSource = 'pub fn dispatch_kernel(tokens: usize) {}\n';
const String _mdSource = '# Release Checklist\n- [x] Verify orange bubble\n';
const String _csvSource = 'benchmark,score\nMMLU-Pro,82.4\n';

Future<void> _loadRealTestFonts() async {
  Future<ByteData?> readBytes(String path) async {
    final file = File(path);
    if (!file.existsSync()) {
      return null;
    }
    final Uint8List bytes = await file.readAsBytes();
    return ByteData.view(bytes.buffer);
  }

  final ByteData? regular = await readBytes('$_fontRoot/Roboto-Regular.ttf');
  final ByteData? medium = await readBytes('$_fontRoot/Roboto-Medium.ttf');
  final ByteData? bold = await readBytes('$_fontRoot/Roboto-Bold.ttf');
  final ByteData? italic = await readBytes('$_fontRoot/Roboto-Italic.ttf');
  final ByteData? icons =
      await readBytes('$_fontRoot/MaterialIcons-Regular.otf');
  final ByteData? mono = regular;

  for (final String family in <String>[
    'FlutterTest',
    'Roboto',
    'sans-serif',
    '.SF UI Text',
    '.SF Pro Text',
  ]) {
    if (regular != null) {
      final loader = FontLoader(family)
        ..addFont(Future<ByteData>.value(regular));
      if (medium != null) loader.addFont(Future<ByteData>.value(medium));
      if (bold != null) loader.addFont(Future<ByteData>.value(bold));
      if (italic != null) loader.addFont(Future<ByteData>.value(italic));
      await loader.load();
    }
  }
  if (mono != null) {
    final monoLoader = FontLoader('monospace')
      ..addFont(Future<ByteData>.value(mono));
    await monoLoader.load();
  }
  if (icons != null) {
    final iconLoader = FontLoader('MaterialIcons')
      ..addFont(Future<ByteData>.value(icons));
    await iconLoader.load();
  }
}

Future<Uint8List?> _captureScreenshot(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filePath,
) async {
  Uint8List? pngBytes;
  await tester.runAsync(() async {
    final RenderRepaintBoundary boundary = boundaryKey.currentContext!
        .findRenderObject()! as RenderRepaintBoundary;
    final ui.Image image = await boundary.toImage(pixelRatio: 2.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData != null) {
      pngBytes = byteData.buffer.asUint8List();
      final File outFile = File(filePath);
      if (outFile.parent.existsSync()) {
        await outFile.writeAsBytes(pngBytes!);
      }
    }
    image.dispose();
  });
  return pngBytes;
}

WorkspaceRoot _sandboxRoot() => const WorkspaceRoot(
      id: _rootId,
      kind: WorkspaceRootKind.sandboxWorkspace,
      access: WorkspaceRootAccess.nativeFs,
      displayName: 'Sandbox Workspace',
      pathOrUri: '/tmp/test-store/flm_workspace',
      writable: true,
    );

void main() {
  setUpAll(() async {
    await _loadRealTestFonts();
  });

  group(
      '1. In-Chat Inline Code Pill Contrast (User Orange vs Assistant Bubble)',
      () {
    testWidgets(
      'FlmMarkdownDocumentView and StreamingMarkdownRenderer style inline code distinctly for isOnPrimaryBubble: true vs false',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: const Scaffold(
              body: Column(
                children: <Widget>[
                  KeyedSubtree(
                    key: ValueKey<String>('primary_bubble_md'),
                    child: StreamingMarkdownRenderer(
                      content: 'Run `eval_pipeline.py` with `--threads=2` now',
                      isOnPrimaryBubble: true,
                    ),
                  ),
                  KeyedSubtree(
                    key: ValueKey<String>('assistant_bubble_md'),
                    child: StreamingMarkdownRenderer(
                      content: 'Executed `eval_pipeline.py` cleanly',
                      isOnPrimaryBubble: false,
                    ),
                  ),
                ],
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder primaryInlineText = find.descendant(
          of: find.byKey(const ValueKey<String>('primary_bubble_md')),
          matching: find.text('eval_pipeline.py'),
        );
        expect(primaryInlineText, findsOneWidget);

        final Text primaryTextWidget = tester.widget<Text>(primaryInlineText);
        expect(
          primaryTextWidget.style?.color,
          equals(ThemeConstants.darkOnPrimaryBubble),
        );
        expect(primaryTextWidget.style?.fontFamily, equals('monospace'));

        final Color expectedPrimaryBg = Colors.black.withValues(
          alpha: FlmInlineCodeSpanChip.primaryBubbleDarkBgAlpha,
        );
        final Finder primaryContainerFinder = find.ancestor(
          of: primaryInlineText,
          matching: find.byWidgetPredicate(
            (Widget w) =>
                w is Container &&
                w.decoration is BoxDecoration &&
                (w.decoration! as BoxDecoration).color == expectedPrimaryBg,
          ),
        );
        expect(primaryContainerFinder, findsOneWidget);
        final BoxDecoration primaryDeco = tester
            .widget<Container>(primaryContainerFinder)
            .decoration! as BoxDecoration;
        expect(primaryDeco.border, isNull);

        final Finder primaryNonFileText = find.descendant(
          of: find.byKey(const ValueKey<String>('primary_bubble_md')),
          matching: find.text('--threads=2'),
        );
        expect(primaryNonFileText, findsOneWidget);
        final Finder primaryNonFileContainer = find.ancestor(
          of: primaryNonFileText,
          matching: find.byWidgetPredicate(
            (Widget w) =>
                w is Container &&
                w.decoration is BoxDecoration &&
                (w.decoration! as BoxDecoration).color == expectedPrimaryBg,
          ),
        );
        expect(primaryNonFileContainer, findsOneWidget);
        final BoxDecoration primaryNonFileDeco = tester
            .widget<Container>(primaryNonFileContainer)
            .decoration! as BoxDecoration;
        expect(primaryNonFileDeco.border, isNull);

        final Finder assistantInlineText = find.descendant(
          of: find.byKey(const ValueKey<String>('assistant_bubble_md')),
          matching: find.text('eval_pipeline.py'),
        );
        expect(assistantInlineText, findsOneWidget);

        final Text assistantTextWidget =
            tester.widget<Text>(assistantInlineText);
        expect(
          assistantTextWidget.style?.color,
          equals(ThemeConstants.darkInlineCodeFg),
        );

        final Finder assistantContainerFinder = find.ancestor(
          of: assistantInlineText,
          matching: find.byWidgetPredicate(
            (Widget w) =>
                w is Container &&
                w.decoration is BoxDecoration &&
                (w.decoration! as BoxDecoration).color ==
                    ThemeConstants.darkInlineCodeBg,
          ),
        );
        expect(assistantContainerFinder, findsOneWidget);
        final BoxDecoration assistantDeco = tester
            .widget<Container>(assistantContainerFinder)
            .decoration! as BoxDecoration;
        expect(assistantDeco.border, isNull);
      },
    );

    testWidgets(
      'MessageBubble automatically wires isOnPrimaryBubble: true for user messages and false for assistant messages',
      (WidgetTester tester) async {
        final GlobalKey repaintKey = GlobalKey();
        final ChatMessage userMsg = ChatMessage(
          id: 'u1',
          role: MessageRole.user,
          content:
              'Please execute `eval_pipeline.py` and attach `@artifact:file_eval_pipeline.py`.',
          createdAt: DateTime.utc(2026, 9, 22, 12),
        );
        final ChatMessage assistantMsg = ChatMessage(
          id: 'a1',
          role: MessageRole.assistant,
          content: 'Completed `eval_pipeline.py` with **94.2%** accuracy.',
          createdAt: DateTime.utc(2026, 9, 22, 12, 1),
        );

        await tester.pumpWidget(
          ProviderScope(
            child: RepaintBoundary(
              key: repaintKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: Scaffold(
                  body: ListView(
                    padding: const EdgeInsets.all(16),
                    children: <Widget>[
                      MessageBubble(message: userMsg, promptNumber: 1),
                      const SizedBox(height: 12),
                      MessageBubble(
                        message: assistantMsg,
                        turnNumber: 1,
                        isLatestAssistant: true,
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final List<FlmMarkdownDocumentView> views = tester
            .widgetList<FlmMarkdownDocumentView>(
              find.byType(FlmMarkdownDocumentView),
            )
            .toList();
        expect(views.length, equals(2));
        expect(views[0].isOnPrimaryBubble, isTrue);
        expect(views[1].isOnPrimaryBubble, isFalse);

        final Uint8List? png = await _captureScreenshot(
          tester,
          repaintKey,
          '$_artifactDir/test_verify_01_chat_inline_code_contrast.png',
        );
        expect(png, isNotNull);
        expect(png!.length, greaterThan(5000));
      },
    );
  });

  group('2. Dark Theme Surface Hierarchy & Dark Floating SnackBar Toast', () {
    test(
      'ThemeConstants and AppTheme.dark() configure dark surface hierarchy and dark floating SnackBar',
      () {
        final ThemeData dark = AppTheme.dark();
        expect(
          dark.scaffoldBackgroundColor,
          equals(ThemeConstants.darkSurfaceColor),
        );
        expect(
          dark.colorScheme.surface,
          equals(ThemeConstants.darkSurfaceColor),
        );
        expect(
          dark.colorScheme.surfaceContainerLow,
          equals(ThemeConstants.darkCardColor),
        );
        expect(
          dark.colorScheme.surfaceContainer,
          equals(ThemeConstants.darkContainerColor),
        );
        expect(
          dark.colorScheme.surfaceContainerHigh,
          equals(ThemeConstants.darkContainerHigh),
        );
        expect(
          dark.colorScheme.surfaceContainerHighest,
          equals(ThemeConstants.darkContainerHighest),
        );
        expect(
          dark.snackBarTheme.behavior,
          equals(SnackBarBehavior.floating),
        );
        expect(
          dark.snackBarTheme.actionTextColor,
          equals(ThemeConstants.rustAccentGlow),
        );
      },
    );

    testWidgets(
      'attachWorkspaceFileToChat attaches file + runOutput TrajectoryRefs, pins doc, renders dark toast, and navigates on Go to Chat',
      (WidgetTester tester) async {
        final GlobalKey repaintKey = GlobalKey();
        final InMemoryWorkspaceService workspace = InMemoryWorkspaceService(
          roots: <WorkspaceRoot>[_sandboxRoot()],
          files: <String, Map<String, String>>{
            _rootId: <String, String>{_pyScriptName: _pyScriptSource},
          },
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            workspaceServiceProvider.overrideWithValue(workspace),
          ],
        );
        addTearDown(container.dispose);

        container.read(routerProvider.notifier).navigateTo(AppRoute.files);

        const ProjectFileItem item = ProjectFileItem(
          name: _pyScriptName,
          path: '/$_pyScriptName',
          isDirectory: false,
          mimeType: 'text/x-python',
          sizeBytes: _pyScriptSource.length,
          modifiedAtMs: 1700000000000,
          content: _pyScriptSource,
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: RepaintBoundary(
              key: repaintKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: Scaffold(
                  body: Consumer(
                    builder: (BuildContext context, WidgetRef ref, _) {
                      return Center(
                        child: FilledButton(
                          key: const ValueKey<String>('trigger_attach_btn'),
                          onPressed: () {
                            attachWorkspaceFileToChat(
                              context: context,
                              ref: ref,
                              item: item,
                              runOutput: '[exit 0] Pass rate: 94.2%',
                            );
                          },
                          child: const Text('Add to Chat'),
                        ),
                      );
                    },
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(
          find.byKey(const ValueKey<String>('trigger_attach_btn')),
        );
        await tester.pumpAndSettle();

        // Verify ComposerState attachments and TrajectoryRefs
        final ComposerState composerState = container.read(composerProvider);
        expect(composerState.attachments.length, equals(1));
        expect(composerState.attachments.first.name, equals(_pyScriptName));
        expect(composerState.references.length, equals(2));
        expect(
          composerState.references.map((TrajectoryRef r) => r.handle),
          containsAll(<String>[
            '@artifact:file_eval_pipeline.py@v1',
            '@artifact:run_output_eval_pipeline.py@v1',
          ]),
        );

        // Verify dark floating SnackBar toast is visible with explicit Roboto #F1F3F7 text
        final Finder toastTextFinder = find.text(
          'Added "eval_pipeline.py" to Chat context',
        );
        expect(toastTextFinder, findsOneWidget);
        final Text toastText = tester.widget<Text>(toastTextFinder);
        expect(toastText.style?.color, equals(const Color(0xFFF1F3F7)));
        expect(toastText.style?.fontFamily, equals('Roboto'));

        final Uint8List? png = await _captureScreenshot(
          tester,
          repaintKey,
          '$_artifactDir/test_verify_02_dark_snackbar_toast.png',
        );
        expect(png, isNotNull);

        // Tap "Go to Chat" on SnackBar and verify navigation to AppRoute.chat
        await tester.tap(find.text('Go to Chat'));
        await tester.pumpAndSettle();
        expect(
          container.read(routerProvider).currentRoute,
          equals(AppRoute.chat),
        );
      },
    );
  });

  group(
      '3. File Browser Semantic Palette, Console & Mobile Overflow Protection',
      () {
    testWidgets(
      'WorkspaceBrowser renders semantic file icons, 340px desktop sidebar, emerald Run Script button, and Console output',
      (WidgetTester tester) async {
        final GlobalKey repaintKey = GlobalKey();
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final InMemoryWorkspaceService workspace = InMemoryWorkspaceService(
          roots: <WorkspaceRoot>[_sandboxRoot()],
          files: <String, Map<String, String>>{
            _rootId: <String, String>{
              _pyScriptName: _pyScriptSource,
              'kernel_dispatch.rs': _rustSource,
              'release_notes.md': _mdSource,
              'benchmarks.csv': _csvSource,
            },
          },
        );
        final FakeScriptRunnerService runner = FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (request) => successfulRunEvents(
            request,
            stdoutLine: '[eval_pipeline] Pass rate: 94.2% (155/164 tasks)',
            durationMs: 38,
          ),
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            workspaceServiceProvider.overrideWithValue(workspace),
            scriptRunnerServiceProvider.overrideWithValue(runner),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: RepaintBoundary(
              key: repaintKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const Scaffold(body: WorkspaceBrowser()),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Select eval_pipeline.py
        await tester.tap(find.text(_pyScriptName).first);
        await tester.pumpAndSettle();

        // Verify semantic file icons and cohesive vector playTriangle Run action.
        final Iterable<Icon> icons = tester.widgetList<Icon>(find.byType(Icon));
        final Iterable<OnboardingSvgIcon> svgIcons = tester
            .widgetList<OnboardingSvgIcon>(find.byType(OnboardingSvgIcon));
        expect(
          icons.any((Icon i) => i.color == const Color(0xFF38BDF8)) ||
              svgIcons.any(
                (OnboardingSvgIcon i) => i.glyph == OnboardingSvgGlyph.terminal,
              ),
          isTrue,
          reason: 'Expected code/script icon for .py/.rs files',
        );
        expect(
          svgIcons.any(
            (OnboardingSvgIcon i) =>
                i.glyph == OnboardingSvgGlyph.playTriangle &&
                i.fallbackIcon == Icons.play_arrow_rounded,
          ),
          isTrue,
          reason: 'Expected cohesive vector playTriangle glyph on Run button',
        );

        // Execute script and verify Console mode output
        await tester.tap(find.byKey(const Key('file_run_script_button')));
        await tester.pumpAndSettle();
        expect(
          find.textContaining('Pass rate: 94.2% (155/164 tasks)'),
          findsOneWidget,
        );

        final Uint8List? png = await _captureScreenshot(
          tester,
          repaintKey,
          '$_artifactDir/test_verify_03_workspace_workbench_console.png',
        );
        expect(png, isNotNull);
      },
    );

    testWidgets(
      'TrajectoryRefChip constrains long artifact handles on ultra-narrow 360px mobile screens with zero RenderFlex overflow',
      (WidgetTester tester) async {
        final GlobalKey repaintKey = GlobalKey();
        tester.view.physicalSize = const Size(360, 780);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final TrajectoryRef longRef = TrajectoryRef.artifact(
          artifactId: 'file_eval_pipeline_very_long_benchmark_script_name.py',
          title: 'eval_pipeline_very_long_benchmark_script_name.py (4.2 KB)',
          kindLabel: 'Workspace Script',
          snippet: _pyScriptSource,
        );

        await tester.pumpWidget(
          RepaintBoundary(
            key: repaintKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: Scaffold(
                body: Padding(
                  padding: const EdgeInsets.all(12),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      TrajectoryRefChip(reference: longRef, onRemove: () {}),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        final Size chipSize = tester.getSize(find.byType(TrajectoryRefChip));
        expect(chipSize.width, lessThanOrEqualTo(336.0));

        final Uint8List? png = await _captureScreenshot(
          tester,
          repaintKey,
          '$_artifactDir/test_verify_04_mobile_360px_chip_and_layout.png',
        );
        expect(png, isNotNull);
      },
    );
  });

  group(
      '4. Full-App Desktop & Mobile Screenshot Verification (desktop_01..05, mobile_01..04)',
      () {
    List<ScheduledScriptTask> buildInitialScheduledTasks() {
      final BigInt nextFireMs = BigInt.from(
        DateTime.utc(2026, 9, 22, 18, 0).millisecondsSinceEpoch,
      );
      return <ScheduledScriptTask>[
        ScheduledScriptTask(
          taskId: 'sst_hourly_eval_01',
          label: 'Hourly Accuracy Benchmark (MMLU-Pro + HumanEval)',
          script: const RunScriptRequest(
            rootId: _rootId,
            relPath: _pyScriptName,
            runner: ScriptRunner.embeddedPython,
            args: <String>['--suite=mmlu_pro'],
          ),
          spec: const ScheduleSpec.cron(expr: '0 * * * *'),
          fireAtUnixMs: nextFireMs,
          state: const ScheduledTaskState.armed(),
          createdAtMs: nextFireMs,
          firedCount: 14,
          lastRun: ScriptRunSummary(
            startedAtMs: nextFireMs,
            durationMs: BigInt.from(38),
            outcome: const ScriptRunOutcome.exited(code: 0),
            stdoutTail: '[eval_pipeline] Pass rate: 94.2% (155/164 tasks)',
            stderrTail: '',
          ),
        ),
        ScheduledScriptTask(
          taskId: 'sst_nightly_metrics_02',
          label: 'Nightly Telemetry & Latency Rollup',
          script: const RunScriptRequest(
            rootId: _rootId,
            relPath: 'benchmarks.csv',
            runner: ScriptRunner.embeddedPython,
            args: <String>['--export-json'],
          ),
          spec: const ScheduleSpec.cron(expr: '0 2 * * *'),
          fireAtUnixMs: nextFireMs,
          state: const ScheduledTaskState.armed(),
          createdAtMs: nextFireMs,
          firedCount: 5,
          lastRun: ScriptRunSummary(
            startedAtMs: nextFireMs,
            durationMs: BigInt.from(24),
            outcome: const ScriptRunOutcome.exited(code: 0),
            stdoutTail:
                '[rollup] Exported 42 benchmark rows to telemetry ledger',
            stderrTail: '',
          ),
        ),
      ];
    }

    ProviderContainer buildFullAppContainer() {
      final InMemoryWorkspaceService workspace = InMemoryWorkspaceService(
        roots: <WorkspaceRoot>[
          const WorkspaceRoot(
            id: _rootId,
            kind: WorkspaceRootKind.sandboxWorkspace,
            access: WorkspaceRootAccess.nativeFs,
            displayName: 'Sandbox Workspace',
            pathOrUri: '/workspace/ferrislm_sandbox',
            writable: true,
          ),
        ],
        files: <String, Map<String, String>>{
          _rootId: <String, String>{
            _pyScriptName: _pyScriptSource,
            'kernel_dispatch.rs': _rustSource,
            'release_notes.md': _mdSource,
            'benchmarks.csv': _csvSource,
          },
        },
      );
      final FakeScriptRunnerService runner = FakeScriptRunnerService(
        caps: embeddedOnlyCaps,
        initialTasks: buildInitialScheduledTasks(),
        eventsFor: (request) => successfulRunEvents(
          request,
          stdoutLine: '[eval_pipeline] Pass rate: 94.2% (155/164 tasks)',
          durationMs: 38,
        ),
      );
      final userMsg = ChatMessage(
        id: 'u1',
        role: MessageRole.user,
        content:
            'Please run `eval_pipeline.py` in the workspace sandbox and summarize the pass rate.',
        createdAt: DateTime.utc(2026, 9, 22, 12, 0),
      );
      final assistantMsg = ChatMessage(
        id: 'a1',
        role: MessageRole.assistant,
        content:
            '''I executed `eval_pipeline.py` in the embedded Python sandbox.

### Evaluation Summary
- **Benchmark Suite**: `MMLU-Pro + HumanEval`
- **Pass Rate**: **94.2%** (`155 / 164` tasks passed)
- **Execution Time**: `38 ms` (exit code `0`)''',
        createdAt: DateTime.utc(2026, 9, 22, 12, 1),
      );

      final mockBackend = MockBackendService();
      final container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(mockBackend),
          backendCapsProvider.overrideWith(
            (ref) => Future<BackendCaps>.value(
              const BackendCaps(
                supportsReasoning: true,
                supportsTools: true,
                maxContextLength: 131072,
                executionPath: ExecutionPath.gpuVulkan,
              ),
            ),
          ),
          workspaceServiceProvider.overrideWithValue(workspace),
          scriptRunnerServiceProvider.overrideWithValue(runner),
          chatProvider.overrideWith(
            (ref) => ChatNotifier(mockBackend)
              ..state = ChatState(
                conversationId: 'conv_eval_01',
                messages: <ChatMessage>[userMsg, assistantMsg],
              ),
          ),
          conversationListProvider.overrideWith(
            (ref) => ConversationListNotifier(mockBackend)
              ..state = ConversationListState(
                conversations: <ConversationItem>[
                  ConversationItem(
                    id: 'conv_eval_01',
                    title: 'eval_pipeline.py Benchmark Analysis',
                    createdAt: DateTime.utc(2026, 9, 22, 12, 0),
                    updatedAt: DateTime.utc(2026, 9, 22, 12, 1),
                    messageCount: 2,
                    activeBranch: 'main',
                    preset: 'default',
                    lastMessagePreview:
                        'Pass Rate: 94.2% (155 / 164 tasks passed)',
                  ),
                ],
              ),
          ),
        ],
      );
      return container;
    }

    testWidgets(
      'captures Desktop (1440x900) and Mobile (390x844) full-app screenshots with all visual and OS improvements',
      (WidgetTester tester) async {
        final GlobalKey repaintKey = GlobalKey();
        final ProviderContainer container = buildFullAppContainer();
        addTearDown(container.dispose);

        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: RepaintBoundary(
              key: repaintKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const AdaptiveScaffold(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. desktop_01_chat_and_workbench.png (Chat + Right Files Workbench by default, zero Studio filler, zero red banner)
        await _captureScreenshot(
          tester,
          repaintKey,
          '$_artifactDir/desktop_01_chat_and_workbench.png',
        );

        // 2. Navigate to Files route and select eval_pipeline.py -> desktop_02_file_browser_preview.png
        container.read(routerProvider.notifier).navigateTo(AppRoute.files);
        await tester.pumpAndSettle();
        await tester.tap(find.text(_pyScriptName).first);
        await tester.pumpAndSettle();
        await _captureScreenshot(
          tester,
          repaintKey,
          '$_artifactDir/desktop_02_file_browser_preview.png',
        );

        // 3. Click Run Script -> Console + Click + Chat -> desktop_03_script_console_and_attach.png
        await tester.tap(find.byKey(const Key('file_run_script_button')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('file_add_to_chat_button')));
        await tester.pumpAndSettle();
        await _captureScreenshot(
          tester,
          repaintKey,
          '$_artifactDir/desktop_03_script_console_and_attach.png',
        );

        // Dismiss snackbar before next capture
        ScaffoldMessenger.of(
          tester.element(find.byType(AdaptiveScaffold)),
        ).clearSnackBars();
        await tester.pumpAndSettle();

        // 4. ⋯ → Open with… -> desktop_04_forward_to_editor.png (shows materialized /tmp/ferrislm_workspace/eval_pipeline.py + System Share Sheet)
        await tester.tap(find.byKey(const Key('file_more_actions_button')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('file_forward_editor_button')));
        await tester.pumpAndSettle();
        await _captureScreenshot(
          tester,
          repaintKey,
          '$_artifactDir/desktop_04_forward_to_editor.png',
        );

        // 5. Navigate to Scheduled Tasks -> desktop_05_scheduled_tasks.png (shows armed cron tasks + Roboto AppBar title)
        container.read(routerProvider.notifier).navigateTo(AppRoute.tasks);
        await tester.pumpAndSettle();
        await _captureScreenshot(
          tester,
          repaintKey,
          '$_artifactDir/desktop_05_scheduled_tasks.png',
        );

        // =====================================================================
        // Mobile Viewport (390x844)
        // =====================================================================
        tester.view.physicalSize = const Size(390, 844);
        container.read(routerProvider.notifier).navigateTo(AppRoute.chat);
        await tester.pumpAndSettle();

        // 6. mobile_01_chat_screen.png (Clickable inline code pill on orange bubble + trajectory ref chips)
        await _captureScreenshot(
          tester,
          repaintKey,
          '$_artifactDir/mobile_01_chat_screen.png',
        );

        // 7. Navigate to Files on Mobile -> mobile_02_file_browser_list.png
        // First back out of selected file so we see the full mobile file list
        container.read(routerProvider.notifier).navigateTo(AppRoute.files);
        await tester.pumpAndSettle();
        final backBtn =
            find.byKey(const Key('mobile_file_preview_back_button'));
        if (backBtn.evaluate().isNotEmpty) {
          await tester.tap(backBtn);
          await tester.pumpAndSettle();
        }
        await _captureScreenshot(
          tester,
          repaintKey,
          '$_artifactDir/mobile_02_file_browser_list.png',
        );

        // 8. Tap eval_pipeline.py on Mobile -> mobile_03_file_preview_workbench.png (Wrap: ON with visual wrap continuation markers & hanging indent)
        await tester.tap(find.text(_pyScriptName).first);
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('file_add_to_chat_button')));
        await tester.pumpAndSettle();
        await _captureScreenshot(
          tester,
          repaintKey,
          '$_artifactDir/mobile_03_file_preview_workbench.png',
        );

        ScaffoldMessenger.of(
          tester.element(find.byType(AdaptiveScaffold)),
        ).clearSnackBars();
        await tester.pumpAndSettle();

        // 8b. Toggle Word Wrap OFF -> mobile_03b_file_preview_nowrap_scroll.png (Unwrapped 1-line-per-row with pinned gutter & horizontal+vertical scroll)
        await tester.tap(find.byKey(const Key('code_word_wrap_toggle')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('code_unwrapped_body')), findsOneWidget);
        expect(
          find.byKey(const Key('code_horizontal_scroll_view')),
          findsOneWidget,
        );
        await _captureScreenshot(
          tester,
          repaintKey,
          '$_artifactDir/mobile_03b_file_preview_nowrap_scroll.png',
        );

        // 9. Navigate to Scheduled Tasks on Mobile -> mobile_04_scheduled_tasks.png
        container.read(routerProvider.notifier).navigateTo(AppRoute.tasks);
        await tester.pumpAndSettle();
        await _captureScreenshot(
          tester,
          repaintKey,
          '$_artifactDir/mobile_04_scheduled_tasks.png',
        );
      },
    );
  });
}
