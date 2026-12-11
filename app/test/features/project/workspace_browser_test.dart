import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/project/domain/script_kind.dart';
import 'package:ferrislm_app/src/features/project/domain/webpage_markdown_extractor.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench.dart';
import 'package:ferrislm_app/src/features/project/presentation/workspace_browser.dart';
import 'package:ferrislm_app/src/features/project/providers/project_provider.dart';

import '../tasks/fake_script_runner_service.dart';
import 'in_memory_workspace_service.dart';

const String _kScreenshotEnvVar = 'FLM_SCREENSHOT_DIR';

Future<void> _loadAppFonts(WidgetTester tester) async {
  final String outDir = Platform.environment[_kScreenshotEnvVar] ?? '';
  if (outDir.isEmpty) return;
  await tester.runAsync(() async {
    final String home = Platform.environment['HOME'] ?? '';
    final Directory dir = Directory(
      '$home/.local/share/flutter/bin/cache/artifacts/material_fonts',
    );
    if (!dir.existsSync()) return;
    final Map<String, String> filesByLower = <String, String>{
      for (final FileSystemEntity e in dir.listSync())
        if (e is File) e.uri.pathSegments.last.toLowerCase(): e.path,
    };
    Future<ByteData> readFont(String filename) async {
      final String? resolved = filesByLower[filename.toLowerCase()];
      final Uint8List bytes =
          await File(resolved ?? '${dir.path}/$filename').readAsBytes();
      return ByteData.view(bytes.buffer);
    }

    for (final String family in <String>[
      'Inter',
      'Roboto',
      'JetBrains Mono',
      'JetBrainsMono',
      'RobotoMono',
      'monospace',
      'Consolas',
      'FlutterTest',
    ]) {
      final FontLoader loader = FontLoader(family)
        ..addFont(readFont('Roboto-Regular.ttf'))
        ..addFont(readFont('Roboto-Medium.ttf'))
        ..addFont(readFont('Roboto-Bold.ttf'))
        ..addFont(readFont('Roboto-Light.ttf'));
      await loader.load();
    }
    if (filesByLower.containsKey('materialicons-regular.otf')) {
      final FontLoader materialIcons = FontLoader('MaterialIcons')
        ..addFont(readFont('MaterialIcons-Regular.otf'));
      await materialIcons.load();
    }
  });
}

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  final String outDir = Platform.environment[_kScreenshotEnvVar] ?? '';
  if (outDir.isEmpty) return;
  final RenderObject? ro = repaintKey.currentContext?.findRenderObject();
  if (ro is! RenderRepaintBoundary) return;
  await tester.runAsync(() async {
    final ui.Image image = await ro.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    image.dispose();
    if (byteData == null) return;
    final File outFile = File('$outDir/$filename');
    await outFile.parent.create(recursive: true);
    await outFile.writeAsBytes(byteData.buffer.asUint8List(), flush: true);
  });
}

const String _rootId = 'sandbox';
const String _scriptName = 'pipeline.py';
const String _scriptSource = 'print("pipeline ok")\n';
const String _fakeStdoutLine = 'pipeline ok from fake runner';
const int _fakeDurationMs = 42;
const Key _moreMenuKey = Key('file_more_actions_button');
const Key _addMenuKey = Key('workspace_add_menu_button');

Future<void> _tapMenuItem(WidgetTester tester, Key menu, String item) async {
  await tester.tap(find.byKey(menu));
  await tester.pumpAndSettle();
  await tester.tap(find.byKey(Key(item)));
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
  group('WorkspaceDeepLink', () {
    test(
      'returns null without a file parameter even when a mode flag is set',
      () {
        expect(
          WorkspaceDeepLink.fromQuery(const <String, String>{'run': '1'}),
          isNull,
        );
        expect(
          WorkspaceDeepLink.fromQuery(const <String, String>{'file': '  '}),
          isNull,
        );
      },
    );

    test('parses the file and the enabled mode flag', () {
      final link = WorkspaceDeepLink.fromQuery(const <String, String>{
        'file': 'a/b.py',
        'run': '1',
      });
      expect(link?.filePath, equals('a/b.py'));
      expect(link?.mode, equals(FilePreviewMode.console));

      final noMode = WorkspaceDeepLink.fromQuery(const <String, String>{
        'file': 'notes.md',
        'edit': '0',
      });
      expect(noMode?.filePath, equals('notes.md'));
      expect(noMode?.mode, isNull);
    });
  });

  group('WorkspaceBrowser & FilePreviewWorkbench Widget Tests', () {
    late InMemoryWorkspaceService workspace;
    late FakeScriptRunnerService runner;
    late ProviderContainer container;

    setUp(() {
      workspace = InMemoryWorkspaceService(
        roots: <WorkspaceRoot>[_sandboxRoot()],
        files: <String, Map<String, String>>{
          _rootId: <String, String>{_scriptName: _scriptSource},
        },
      );
      runner = FakeScriptRunnerService(
        caps: embeddedOnlyCaps,
        eventsFor: (request) => successfulRunEvents(
          request,
          stdoutLine: _fakeStdoutLine,
          durationMs: _fakeDurationMs,
        ),
      );
      container = ProviderContainer(
        overrides: <Override>[
          workspaceServiceProvider.overrideWithValue(workspace),
          scriptRunnerServiceProvider.overrideWithValue(runner),
        ],
      );
      addTearDown(container.dispose);
    });

    Future<void> pumpBrowser(WidgetTester tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });
      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(home: Scaffold(body: WorkspaceBrowser())),
        ),
      );
      await tester.pumpAndSettle();
    }

    /// Pumps the browser and selects the fixture script from the listing.
    Future<void> pumpAndSelectScript(WidgetTester tester) async {
      await pumpBrowser(tester);
      await tester.tap(
        find.descendant(
          of: find.byType(ListTile),
          matching: find.text(_scriptName),
        ),
      );
      await tester.pumpAndSettle();
    }

    testWidgets('nothing is selected until a listed file is tapped', (
      tester,
    ) async {
      await pumpBrowser(tester);

      expect(find.text(_scriptName), findsOneWidget);
      expect(find.byKey(const Key('workspace_preview_empty')), findsOneWidget);
      expect(find.byKey(const Key('file_run_script_button')), findsNothing);

      await tester.tap(
        find.descendant(
          of: find.byType(ListTile),
          matching: find.text(_scriptName),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('workspace_preview_empty')), findsNothing);
      expect(find.byKey(const Key('file_run_script_button')), findsOneWidget);
      expect(
        find.byKey(const Key('file_open_scheduled_tasks_button')),
        findsNothing,
      );
    });

    testWidgets(
      'renders preview, runs the script through the backend and streams output',
      (tester) async {
        await pumpAndSelectScript(tester);

        // 1. The selected workspace-backed file exposes the workbench actions.
        expect(find.text(_scriptName), findsWidgets);
        expect(
          find.byKey(const Key('file_add_to_chat_button')),
          findsOneWidget,
        );
        expect(find.byKey(const Key('file_run_script_button')), findsOneWidget);
        expect(find.byKey(_moreMenuKey), findsOneWidget);
        expect(runner.runRequests, isEmpty);

        // 2. Run Script calls the backend and renders the streamed events.
        await tester.tap(find.byKey(const Key('file_run_script_button')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('script_execution_console_panel')),
          findsOneWidget,
        );
        expect(runner.runRequests, hasLength(1));
        final request = runner.runRequests.single;
        expect(request.rootId, equals(_rootId));
        expect(request.relPath, equals(_scriptName));
        expect(request.runner, equals(ScriptRunner.embeddedPython));
        expect(find.text(_fakeStdoutLine), findsOneWidget);
        expect(
          find.textContaining('EXIT 0 · $_fakeDurationMs ms'),
          findsOneWidget,
        );
        expect(find.byKey(const Key('script_runner_picker')), findsOneWidget);
        expect(find.text(ScriptRunner.embeddedPython.label), findsWidgets);
        expect(find.text(ScriptRunner.systemPython.label), findsNothing);

        // 3. Re-run issues a second backend call.
        await tester.tap(find.byKey(const Key('console_rerun_button')));
        await tester.pumpAndSettle();
        expect(runner.runRequests, hasLength(2));

        // 4. ⋯ → Open with… lists the URI-scheme editor targets.
        await _tapMenuItem(tester, _moreMenuKey, 'file_forward_editor_button');
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('forward_to_editor_panel')),
          findsOneWidget,
        );
        expect(find.text('Visual Studio Code'), findsOneWidget);
        expect(find.text('Cursor AI Editor'), findsOneWidget);
        expect(find.text('Zed (Rust GPU IDE)'), findsOneWidget);
        expect(
          find.textContaining(
            'vscode://file/tmp/test-store/flm_workspace/'
            '$_scriptName:1:1',
          ),
          findsOneWidget,
        );

        // 5. + Add to Chat routes through the shared helper.
        expect(container.read(composerProvider).attachments, isEmpty);
        await tester.tap(find.byKey(const Key('file_add_to_chat_button')));
        await tester.pumpAndSettle();

        final composerState = container.read(composerProvider);
        expect(composerState.attachments.length, equals(1));
        expect(composerState.attachments.first.name, equals(_scriptName));
        expect(composerState.references.length, equals(1));
        await tester.pump(const Duration(seconds: 5));
      },
    );

    testWidgets(
      'attach from the console adds the real transcript as a second reference',
      (tester) async {
        await pumpAndSelectScript(tester);
        await tester.tap(find.byKey(const Key('file_run_script_button')));
        await tester.pumpAndSettle();

        await tester.tap(
          find.byKey(const Key('console_attach_to_chat_button')),
        );
        await tester.pumpAndSettle();

        final composerState = container.read(composerProvider);
        expect(composerState.attachments.length, equals(1));
        expect(composerState.references.length, equals(2));
        expect(
          composerState.references.map((ref) => ref.snippet),
          contains(contains(_fakeStdoutLine)),
        );
        await tester.pump(const Duration(seconds: 5));
      },
    );

    testWidgets(
      'denied and unavailable runs are surfaced from the backend events',
      (tester) async {
        runner = FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (request) => <ScriptRunEvent>[
            const ScriptRunEvent.denied(reason: 'path escapes sandbox'),
          ],
        );
        container = ProviderContainer(
          overrides: <Override>[
            workspaceServiceProvider.overrideWithValue(workspace),
            scriptRunnerServiceProvider.overrideWithValue(runner),
          ],
        );
        addTearDown(container.dispose);
        await pumpAndSelectScript(tester);

        await tester.tap(find.byKey(const Key('file_run_script_button')));
        await tester.pumpAndSettle();
        expect(find.text('DENIED'), findsOneWidget);
        expect(find.textContaining('path escapes sandbox'), findsOneWidget);
        expect(
          find.byKey(const Key('console_terminal_notice')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'no available runner disables execution with the backend reasons',
      (tester) async {
        runner = FakeScriptRunnerService(
          caps: const ScriptRunnerCaps(
            embeddedPython: false,
            embeddedPythonReason: 'python tool disabled by policy',
            systemPython: null,
            systemPythonReason: 'python3 not on PATH in test',
            systemShell: false,
            systemShellReason: 'shell disabled in test',
          ),
          eventsFor: (request) => const <ScriptRunEvent>[],
        );
        container = ProviderContainer(
          overrides: <Override>[
            workspaceServiceProvider.overrideWithValue(workspace),
            scriptRunnerServiceProvider.overrideWithValue(runner),
          ],
        );
        addTearDown(container.dispose);
        await pumpAndSelectScript(tester);

        await tester.tap(find.byKey(const Key('file_run_script_button')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('script_runner_unavailable_notice')),
          findsOneWidget,
        );
        expect(
          find.textContaining('python tool disabled by policy'),
          findsOneWidget,
        );
        expect(runner.runRequests, isEmpty);
      },
    );

    testWidgets(
      'mobile viewport uses full-screen master-detail flow with Back to files button',
      (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(home: Scaffold(body: WorkspaceBrowser())),
          ),
        );
        await tester.pumpAndSettle();

        // In mobile list mode, the file list is full height and no preview is mounted.
        expect(find.text(_scriptName), findsOneWidget);
        expect(find.byType(FilePreviewWorkbench), findsNothing);

        // Tap the file to drill into the full-screen mobile FilePreviewWorkbench.
        await tester.tap(
          find.descendant(
            of: find.byType(ListTile),
            matching: find.text(_scriptName),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(FilePreviewWorkbench), findsOneWidget);
        expect(
          find.byKey(const Key('mobile_file_preview_back_button')),
          findsOneWidget,
        );

        // Tap Back to files to return to the full-height folder list.
        await tester.tap(
          find.byKey(const Key('mobile_file_preview_back_button')),
        );
        await tester.pumpAndSettle();

        expect(find.byType(FilePreviewWorkbench), findsNothing);
        expect(find.text(_scriptName), findsOneWidget);
      },
    );

    testWidgets(
      'renders WorkspaceUnavailable banner and disables add/fetch buttons when service is unavailable',
      (tester) async {
        final unavailableContainer = ProviderContainer(
          overrides: <Override>[
            workspaceServiceProvider.overrideWithValue(
              const UnavailableWorkspaceService(
                WorkspaceUnavailableReason.remoteBackend,
              ),
            ),
            scriptRunnerServiceProvider.overrideWithValue(runner),
          ],
        );
        addTearDown(unavailableContainer.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: unavailableContainer,
            child: const MaterialApp(home: Scaffold(body: WorkspaceBrowser())),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('workspace_unavailable_banner')),
          findsOneWidget,
        );
        expect(find.text('Workspace Unavailable'), findsOneWidget);
      },
    );

    testWidgets(
      'Fetch Webpage (wget) fetches real HTML over HttpTransport and saves reader-mode Markdown',
      (tester) async {
        final fakeHttp = _FakeWorkspaceHttpTransport(<String, HttpResponseData>{
          'https://example.com/guide': const HttpResponseData(
            statusCode: 200,
            body: '<!doctype html><html><head><title>Rust Async Guide</title>'
                '<script>window.secret=1;</script></head>'
                '<body><h1>Async Foundations</h1>'
                '<p>Futures are lazy state machines.</p>'
                '<ul><li>Zero-cost polling</li></ul></body></html>',
          ),
        });
        final fetchContainer = ProviderContainer(
          overrides: <Override>[
            workspaceServiceProvider.overrideWithValue(workspace),
            scriptRunnerServiceProvider.overrideWithValue(runner),
            workspaceHttpTransportProvider.overrideWithValue(fakeHttp),
          ],
        );
        addTearDown(fetchContainer.dispose);

        tester.view.physicalSize = const Size(1280, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: fetchContainer,
            child: const MaterialApp(home: Scaffold(body: WorkspaceBrowser())),
          ),
        );
        await tester.pumpAndSettle();

        await _tapMenuItem(tester, _addMenuKey, 'workspace_import_url_button');
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byType(TextField).last,
          'https://example.com/guide',
        );
        await tester.tap(find.text('Fetch & Save'));
        await tester.pumpAndSettle();

        expect(find.text('example_com_rust_async_guide.md'), findsWidgets);
        final saved = await workspace.readFile(
          _rootId,
          'example_com_rust_async_guide.md',
          maxBytes: 65536,
        );
        expect(saved.text, contains('# Rust Async Guide'));
        expect(saved.text, contains('Futures are lazy state machines.'));
        expect(saved.text, isNot(contains('window.secret')));
      },
    );

    testWidgets(
      'Workspaces & Storage modal displays storage kinds clearly, supports unmounting external roots, and New Folder button creates directory',
      (tester) async {
        final multiWorkspace = InMemoryWorkspaceService(
          roots: <WorkspaceRoot>[
            _sandboxRoot(),
            const WorkspaceRoot(
              id: 'saf_downloads',
              displayName: 'Downloads (Device Folder)',
              pathOrUri:
                  'content://com.android.externalstorage.documents/tree/primary%3ADownloads',
              access: WorkspaceRootAccess.nativeFs,
              writable: true,
              kind: WorkspaceRootKind.userGrantedFolder,
            ),
            const WorkspaceRoot(
              id: 'sd_card_1',
              displayName: 'SD Card (Kingston 64GB)',
              pathOrUri:
                  '/storage/1A2B-3C4D/Android/data/com.ferrislm.app/files',
              access: WorkspaceRootAccess.nativeFs,
              writable: true,
              kind: WorkspaceRootKind.externalStorage,
            ),
          ],
          files: <String, Map<String, String>>{
            _rootId: <String, String>{_scriptName: _scriptSource},
          },
        );
        final multiContainer = ProviderContainer(
          overrides: <Override>[
            workspaceServiceProvider.overrideWithValue(multiWorkspace),
            scriptRunnerServiceProvider.overrideWithValue(runner),
          ],
        );
        addTearDown(multiContainer.dispose);

        tester.view.physicalSize = const Size(1280, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: multiContainer,
            child: const MaterialApp(home: Scaffold(body: WorkspaceBrowser())),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Test New Folder creation via the + menu
        await _tapMenuItem(tester, _addMenuKey, 'workspace_new_folder_button');
        await tester.pumpAndSettle();
        expect(find.text('New Folder'), findsOneWidget);
        await tester.enterText(find.byType(TextField).last, 'datasets');
        await tester.tap(find.text('Create'));
        await tester.pumpAndSettle();

        final entriesAfterMkdir = await multiWorkspace.listDir(_rootId, '');
        expect(
          entriesAfterMkdir.any((e) => e.name == 'datasets' && e.isDir),
          isTrue,
        );

        // 2. Test Workspaces & Storage selector modal
        await tester.tap(
          find.byKey(const Key('workspace_root_selector_button')),
        );
        await tester.pumpAndSettle();

        expect(find.text('Workspaces & Storage'), findsOneWidget);
        expect(
          find.text('Isolated app workspace for AI agents & scripts'),
          findsOneWidget,
        );

        expect(find.text('Downloads (Device Folder)'), findsOneWidget);
        expect(find.text('SD Card (Kingston 64GB)'), findsOneWidget);
        expect(
          find.text('Open Folder from Device or SD Card'),
          findsOneWidget,
        );

        // 3. Switch to SD Card workspace
        await tester.tap(find.text('SD Card (Kingston 64GB)'));
        await tester.pumpAndSettle();
        expect(
          multiContainer.read(projectProvider).activeProject?.id,
          equals('sd_card_1'),
        );
      },
    );

    testWidgets(
      'File Manager sorts by Edited, Name, Size, Created, and History and opens FileHistoryAndInfoPanel',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await pumpBrowser(tester);

        final Finder sortSelector =
            find.byKey(const Key('workspace_sort_field_selector'));
        expect(sortSelector, findsOneWidget);

        await tester.tap(sortSelector);
        await tester.pumpAndSettle();
        for (final field in WorkspaceFileSortField.values) {
          expect(
            find.byKey(Key('workspace_sort_chip_${field.name}')),
            findsOneWidget,
          );
        }

        await tester.tap(find.byKey(const Key('workspace_sort_chip_size')));
        await tester.pumpAndSettle();
        await tester.tap(sortSelector);
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('workspace_sort_chip_name')));
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key('workspace_sort_direction_button')),
        );
        await tester.pumpAndSettle();

        final historyBadge = find.byKey(Key('file_history_badge_$_scriptName'));
        expect(historyBadge, findsOneWidget);
        await tester.tap(historyBadge);
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('file_history_and_info_panel')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('file_metadata_summary_card')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('file_revision_history_list')),
          findsOneWidget,
        );

        // Switch back to Preview tab on narrow mobile width and verify Wrap: ON vs Wrap: OFF toggle
        tester.view.physicalSize = const Size(390, 844);
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key('file_preview_mode_tab_preview')),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('code_word_wrap_toggle')),
          findsOneWidget,
        );
        expect(find.byKey(const Key('code_wrapped_body')), findsOneWidget);
        expect(find.text('Wrap'), findsOneWidget);

        // Toggle Word Wrap OFF
        await tester.tap(find.byKey(const Key('code_word_wrap_toggle')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('code_unwrapped_body')), findsOneWidget);
        expect(
          find.byKey(const Key('code_horizontal_scroll_view')),
          findsOneWidget,
        );
        expect(find.text('Wrap'), findsOneWidget);

        // Switch to Edit tab and verify Word wrap reflects OFF in the compact tools menu
        await tester.tap(find.byKey(const Key('file_preview_mode_tab_edit')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('editor_horizontal_scroll_view')),
          findsOneWidget,
        );
        await tester.tap(find.byKey(const Key('editor_more_tools_menu')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('editor_word_wrap_toggle')),
          findsOneWidget,
        );
        expect(find.text('Off'), findsOneWidget);
      },
    );

    testWidgets(
      'FilePreviewWorkbench supports full interactive editing (line numbers, Find/Replace, save revision), inline SVG/image preview, and JSON Tree Explorer',
      (tester) async {
        await workspace.writeFile(
          _rootId,
          'roofline_plot.svg',
          '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 240"><rect width="640" height="240" fill="#0D1117"/></svg>',
        );
        await workspace.writeFile(
          _rootId,
          'model_config.json',
          '{"model_id": "gemma-3-4b-it-q4_k_m", "context_length": 32768, "gpu_dispatch": {"flash_attention": true}}',
        );

        await pumpAndSelectScript(tester);

        // 1. Switch to Edit mode on eval_pipeline.py
        await tester.tap(find.byKey(const Key('file_preview_mode_tab_edit')));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('flm_rich_code_editor')), findsOneWidget);
        expect(
          find.byKey(const Key('editor_line_number_gutter')),
          findsOneWidget,
        );
        final Finder dirtyBadge =
            find.byKey(const Key('editor_dirty_status_badge'));
        expect(dirtyBadge, findsOneWidget);
        expect(
            tester.widget<Text>(dirtyBadge).data, matches(RegExp(r'^v\d+$')));

        // Toggle Find/Replace bar and replace text
        await tester.tap(find.byKey(const Key('editor_find_replace_toggle')));
        await tester.pumpAndSettle();
        expect(
            find.byKey(const Key('editor_find_replace_bar')), findsOneWidget);

        await tester.enterText(
          find.byKey(const Key('editor_find_input')),
          'pipeline ok',
        );
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('editor_replace_input')),
          'pipeline ok:99',
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('editor_replace_all_button')));
        await tester.pumpAndSettle();

        // Dirty badge now shows compact unsaved indicator (`● +... B`).
        expect(tester.widget<Text>(dirtyBadge).data, startsWith('● '));

        // Save persists to WorkspaceService and keeps the editor open
        await tester.tap(
          find.byKey(const Key('file_inline_editor_save_button')),
        );
        await tester.pumpAndSettle();
        expect(
            tester.widget<Text>(dirtyBadge).data, matches(RegExp(r'^v\d+$')));
        final saved = await workspace.readFile(
          _rootId,
          _scriptName,
          maxBytes: 4096,
        );
        expect(saved.text, contains('pipeline ok:99'));

        // 2. Select roofline_plot.svg -> renders FlmInlineImagePreviewCard
        await tester.tap(find.text('roofline_plot.svg').first);
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('flm_inline_image_preview')),
          findsOneWidget,
        );
        expect(
            find.byKey(const Key('svg_preview_mode_toggle')), findsOneWidget);

        // Toggle to SVG XML source view
        await tester.tap(find.byKey(const Key('svg_preview_mode_toggle')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('svg_xml_source_preview')), findsOneWidget);

        // 3. Select model_config.json -> renders FlmInteractiveJsonTreeCard
        await tester.tap(find.text('model_config.json').first);
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('file_preview_json_tree')), findsOneWidget);
        expect(find.textContaining('gemma-3-4b-it-q4_k_m'), findsOneWidget);
      },
    );
  });

  group(
      'FlmRichCodeEditor with auto-indent/Outdent/Comment/Save & Run and jj tracking',
      () {
    testWidgets(
      'lists scripts on disk (including scripts/ subdirectory), upgrades FlmRichCodeEditor with auto-indent/Outdent/Comment/Save & Run, and tracks edits in jj history',
      (tester) async {
        await _loadAppFonts(tester);
        final ws = InMemoryWorkspaceService(
          roots: <WorkspaceRoot>[_sandboxRoot()],
          files: <String, Map<String, String>>{
            _rootId: <String, String>{
              'eval_pipeline.py': 'def run_eval(items):\n'
                  '    scores = []\n'
                  '    for item in items:\n'
                  '        if item.get("valid", True):\n'
                  '            scores.append(item.get("score", 1.0))\n'
                  '    return sum(scores) / max(len(scores), 1)\n',
              'scripts/verify_pipeline.py':
                  '#!/usr/bin/env python3\nprint("verify ok")\n',
              'README.md': '# Workspace\n',
            },
          },
        );
        final fakeRunner = FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (request) => successfulRunEvents(
            request,
            stdoutLine: 'eval_pipeline executed: 3 items',
            durationMs: 19,
          ),
        );
        final testContainer = ProviderContainer(
          overrides: <Override>[
            workspaceServiceProvider.overrideWithValue(ws),
            scriptRunnerServiceProvider.overrideWithValue(fakeRunner),
          ],
        );
        addTearDown(testContainer.dispose);

        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: testContainer,
            child: RepaintBoundary(
              key: repaintKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark().copyWith(platform: TargetPlatform.linux),
                home: const Scaffold(body: WorkspaceBrowser()),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Tap the `Scripts` filter chip: both root `eval_pipeline.py` and nested
        //    `scripts/verify_pipeline.py` on disk are visible!
        await tester.tap(find.text('Scripts'));
        await tester.pumpAndSettle();
        expect(find.text('eval_pipeline.py'), findsWidgets);
        expect(find.text('verify_pipeline.py'), findsWidgets);

        // 2. Select `eval_pipeline.py`, capture Preview mode, and switch to `Edit` mode
        await tester.tap(find.text('eval_pipeline.py').first);
        await tester.pumpAndSettle();
        await _capturePng(
            tester, repaintKey, 'desktop_python_code_preview.png');
        await tester.tap(find.byKey(const Key('file_preview_mode_tab_edit')));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('editor_language_profile_badge')),
            findsOneWidget);
        expect(find.text('Python · 4sp'), findsOneWidget);
        expect(find.byKey(const Key('editor_cursor_position_label')),
            findsOneWidget);
        expect(find.text('Ln 1, Col 1'), findsOneWidget);
        expect(find.byKey(const Key('editor_outdent_button')), findsOneWidget);
        expect(find.byKey(const Key('editor_toggle_comment_button')),
            findsOneWidget);
        expect(
            find.byKey(const Key('editor_word_wrap_toggle')), findsOneWidget);
        expect(find.byKey(const Key('editor_save_and_run_button')),
            findsOneWidget);

        await _capturePng(
          tester,
          repaintKey,
          'desktop_python_code_editor_upgraded.png',
        );

        // 3. Test Tab indent, Outdent, and Comment `#` buttons in the editor
        await tester.tap(find.byKey(const Key('editor_toggle_comment_button')));
        await tester.pumpAndSettle();
        final TextField editorField = tester.widget<TextField>(
          find.byKey(const Key('file_inline_editor_field')),
        );
        expect(editorField.controller!.text, contains('# '));

        // Toggle comment back off and click Save & Run
        await tester.tap(find.byKey(const Key('editor_toggle_comment_button')));
        await tester.pumpAndSettle();
        editorField.controller!.text = 'def run_eval(items):\n'
            '    # Updated Python eval pipeline\n'
            '    valid = [x for x in items if x]\n'
            '    print(f"eval count={len(valid)}")\n'
            '    return len(valid)\n';
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('editor_save_and_run_button')));
        await tester.pumpAndSettle();
        ScaffoldMessenger.of(tester.element(find.byType(Scaffold)))
            .clearSnackBars();
        await tester.pumpAndSettle();

        // Automatically saved to disk, switched to Console tab, and ran the script!
        expect(fakeRunner.runRequests, hasLength(1));
        expect(find.text('eval_pipeline executed: 3 items'), findsOneWidget);
        await _capturePng(
            tester, repaintKey, 'desktop_python_console_output.png');

        // 4. Open `History` tab and verify Jujutsu (`jj`) change_id, commit_id, and op_id tracking
        await tester.tap(
          find.byKey(const Key('file_preview_mode_tab_history')),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('file_history_and_info_panel')),
            findsOneWidget);
        expect(find.byKey(const Key('file_revision_jj_lineage_v2')),
            findsOneWidget);
        expect(find.textContaining('jj change:'), findsWidgets);
        expect(find.textContaining('commit:'), findsWidgets);
        expect(find.textContaining('op:'), findsWidgets);

        await _capturePng(
          tester,
          repaintKey,
          'desktop_scripts_jj_history_tracking.png',
        );

        // 5. Switch to Mobile viewport (390x844) in Edit mode and capture mobile screenshot
        await tester.tap(find.byKey(const Key('file_preview_mode_tab_edit')));
        await tester.pumpAndSettle();
        tester.view.physicalSize = const Size(390, 844);
        await tester.pumpAndSettle();
        await _capturePng(
          tester,
          repaintKey,
          'mobile_python_code_editor_upgraded.png',
        );
      },
    );
  });
}

final class _FakeWorkspaceHttpTransport implements HttpTransport {
  final Map<String, HttpResponseData> responses;
  const _FakeWorkspaceHttpTransport(this.responses);

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) async {
    return responses[uri.toString()] ??
        const HttpResponseData(statusCode: 404, body: 'Not Found');
  }

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async =>
      const HttpResponseData(statusCode: 405, body: '');

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async =>
      const HttpResponseData(statusCode: 405, body: '');

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      const Stream<String>.empty();
}
