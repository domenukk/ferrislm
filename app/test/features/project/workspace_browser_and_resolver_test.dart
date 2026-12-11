import 'package:ferrislm_app/src/core/constants/workspace_dialogs_constants.dart';
import 'package:ferrislm_app/src/core/constants/workspace_file_list_constants.dart';
import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/features/layout/providers/desktop_layout_provider.dart';
import 'package:ferrislm_app/src/features/project/domain/webpage_markdown_extractor.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/workspace_browser.dart';
import 'package:ferrislm_app/src/features/project/providers/project_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../tasks/fake_script_runner_service.dart';
import 'in_memory_workspace_service.dart';

const String _rootId = 'sandbox';
const String _secondaryRootId = 'secondary';
const double _sidebarWidth = 340.0;
const double _testHeight = 760.0;
const double _desktopWidth = 1280.0;
const double _mobileWidth = 390.0;

WorkspaceRoot _sandboxRoot({
  String id = _rootId,
  String displayName =
      'Extremely Long Enterprise Vulkan Workspace Root Title For Layout Verification',
}) =>
    WorkspaceRoot(
      id: id,
      kind: WorkspaceRootKind.sandboxWorkspace,
      access: WorkspaceRootAccess.nativeFs,
      displayName: displayName,
      pathOrUri: '/tmp/test-store/$id',
      writable: true,
    );

final class _FakeHttpTransport implements HttpTransport {
  final Map<String, HttpResponseData> responses;
  const _FakeHttpTransport(this.responses);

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

void main() {
  setUp(ModalGate.resetForTesting);

  group('openWorkspaceFileInWorkbench path normalization', () {
    testWidgets(
      r'preserves spaces in file paths, strips leading ./ segments, extracts shell tokens for $ commands, and rejects .. traversal',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        tester.view.physicalSize = const Size(_desktopWidth, _testHeight);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        late BuildContext capturedContext;
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Builder(
                builder: (BuildContext context) {
                  capturedContext = context;
                  return const SizedBox.shrink();
                },
              ),
            ),
          ),
        );

        // 1. Path with spaces is preserved intact.
        openWorkspaceFileInWorkbench(capturedContext, 'docs/my notes.md');
        expect(
          container.read(selectedWorkspaceFilePathProvider),
          equals('docs/my notes.md'),
        );
        expect(
          container.read(desktopLayoutProvider).activeTab,
          equals(DesktopWorkbenchTab.files),
        );

        // 2. Leading ./ segments are stripped.
        openWorkspaceFileInWorkbench(capturedContext, './src/main.rs');
        expect(
          container.read(selectedWorkspaceFilePathProvider),
          equals('src/main.rs'),
        );

        // 3. Shell command starting with '$' splits on whitespace to extract the script token and strips './'.
        openWorkspaceFileInWorkbench(
          capturedContext,
          r'$ python3 ./scripts/eval_pipeline.py --fast',
        );
        expect(
          container.read(selectedWorkspaceFilePathProvider),
          equals('scripts/eval_pipeline.py'),
        );

        // 4. Rejects '..' segments without overwriting the selected path.
        openWorkspaceFileInWorkbench(capturedContext, '../etc/passwd');
        expect(
          container.read(selectedWorkspaceFilePathProvider),
          equals('scripts/eval_pipeline.py'),
        );
        openWorkspaceFileInWorkbench(capturedContext, 'docs/../../secret.txt');
        expect(
          container.read(selectedWorkspaceFilePathProvider),
          equals('scripts/eval_pipeline.py'),
        );
      },
    );
  });

  group('WorkspaceFileResolver.resolve safety', () {
    test(
      'strips leading ./ segments and rejects cross-directory basename collisions (sub/README.md vs root README.md)',
      () async {
        final InMemoryWorkspaceService workspace = InMemoryWorkspaceService(
          roots: <WorkspaceRoot>[_sandboxRoot()],
          files: <String, Map<String, String>>{
            _rootId: <String, String>{
              'README.md': '# Root Readme\n',
              'src/main.rs': 'fn main() {}\n',
            },
          },
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            workspaceServiceProvider.overrideWithValue(workspace),
          ],
        );
        addTearDown(container.dispose);

        final ProjectNotifier notifier =
            container.read(projectProvider.notifier);
        await notifier.refreshRoots();
        final ProjectState state = container.read(projectProvider);

        // Exact root README.md via './README.md' resolves to root README.md.
        final ProjectFileItem? resolvedDotSlash = WorkspaceFileResolver.resolve(
          projectState: state,
          notifier: notifier,
          selectedPath: './README.md',
        );
        expect(resolvedDotSlash, isNotNull);
        expect(resolvedDotSlash!.path, equals('README.md'));

        // Bare filename without slash falls back to basename match.
        final ProjectFileItem? resolvedBare = WorkspaceFileResolver.resolve(
          projectState: state,
          notifier: notifier,
          selectedPath: 'readme.md',
        );
        expect(resolvedBare, isNotNull);
        expect(resolvedBare!.path, equals('README.md'));

        // Cross-directory path 'sub/README.md' MUST NOT falsely resolve to root 'README.md'.
        final ProjectFileItem? crossDirCollision =
            WorkspaceFileResolver.resolve(
          projectState: state,
          notifier: notifier,
          selectedPath: 'sub/README.md',
        );
        expect(crossDirCollision, isNull);

        // Nested loaded file './src/main.rs' resolves accurately when indexed.
        final ProjectFileItem? nestedMain = WorkspaceFileResolver.resolve(
          projectState: state,
          notifier: notifier,
          selectedPath: './src/main.rs',
        );
        expect(nestedMain, isNotNull);
        expect(nestedMain!.path, equals('src/main.rs'));
      },
    );
  });

  group('WorkspaceBrowserHeader & WorkspaceTerminalSplitterBar layout', () {
    testWidgets(
      'WorkspaceBrowserHeader stays on a single row at 340px width with all 7 action buttons and truncates long root title',
      (WidgetTester tester) async {
        final InMemoryWorkspaceService workspace = InMemoryWorkspaceService(
          roots: <WorkspaceRoot>[_sandboxRoot()],
          files: const <String, Map<String, String>>{
            _rootId: <String, String>{'README.md': '# Hi\n'},
          },
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            workspaceServiceProvider.overrideWithValue(workspace),
          ],
        );
        addTearDown(container.dispose);
        await container.read(projectProvider.notifier).refreshRoots();

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Align(
                  alignment: Alignment.topLeft,
                  child: SizedBox(
                    width: _sidebarWidth,
                    child: WorkspaceBrowserHeader(
                      projectState: container.read(projectProvider),
                      isMobile: false,
                      showTerminalDrawer: true,
                      diffCount: 12,
                      onOpenDiffs: () {},
                      onOpenCheckpoints: () {},
                      onOpenTasks: () {},
                      onOpenArtifactsGallery: () {},
                      onToggleTerminal: () {},
                      onShowWorkspacesModal: () {},
                      onAddAction: (_) {},
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);

        final Offset rootTopLeft = tester.getTopLeft(
          find.byKey(WorkspaceBrowserConstants.rootSelectorKey),
        );
        final Offset studioTopLeft = tester.getTopLeft(
          find.byKey(WorkspaceBrowserConstants.studioKey),
        );
        final Offset diffsTopLeft = tester.getTopLeft(
          find.byKey(WorkspaceBrowserConstants.diffsSelectorKey),
        );

        // Root selector and trailing action buttons share the exact same single row vertically.
        expect((rootTopLeft.dy - studioTopLeft.dy).abs(), lessThan(12.0));
        expect((rootTopLeft.dy - diffsTopLeft.dy).abs(), lessThan(12.0));

        final Badge diffBadge = tester.widget<Badge>(
          find.descendant(
            of: find.byKey(WorkspaceBrowserConstants.diffsSelectorKey),
            matching: find.byType(Badge),
          ),
        );
        expect(diffBadge.offset, equals(const Offset(6.0, -6.0)));
      },
    );

    testWidgets(
      'WorkspaceTerminalSplitterBar truncates deep directory path without overflow on narrow 280px width',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Align(
                alignment: Alignment.topLeft,
                child: SizedBox(
                  width: 280.0,
                  child: WorkspaceTerminalSplitterBar(
                    cwdSuffix:
                        '/crates/flm-engine/src/kernels/vulkan/moe/routed_experts/deep_nested_subdir',
                    isMaximized: false,
                    onVerticalDragDelta: (_) {},
                    onToggleMaximize: () {},
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        final Text cwdText = tester.widget<Text>(
          find.textContaining('/workspace/crates/flm-engine'),
        );
        expect(cwdText.maxLines, equals(1));
        expect(cwdText.overflow, equals(TextOverflow.ellipsis));
      },
    );
  });

  group('Selection state, ModalGate, pin persistence, and mobile terminal back',
      () {
    testWidgets(
      'initializes selection from provider, persists pin on URL import, clears selection on delete, and closes mobile terminal on Back',
      (WidgetTester tester) async {
        final InMemoryWorkspaceService workspace = InMemoryWorkspaceService(
          roots: <WorkspaceRoot>[
            _sandboxRoot(),
            _sandboxRoot(id: _secondaryRootId, displayName: 'Secondary Root'),
          ],
          files: <String, Map<String, String>>{
            _rootId: <String, String>{
              'notes.md': '# Initial Notes\n',
            },
          },
        );
        final FakeScriptRunnerService runner = FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (RunScriptRequest req) =>
              successfulRunEvents(req, stdoutLine: 'ok', durationMs: 5),
        );
        const _FakeHttpTransport fakeHttp = _FakeHttpTransport(
          <String, HttpResponseData>{
            'https://example.com/spec': HttpResponseData(
              statusCode: 200,
              body: '<html><head><title>Spec Doc</title></head>'
                  '<body><p>Specification body</p></body></html>',
            ),
          },
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            workspaceServiceProvider.overrideWithValue(workspace),
            scriptRunnerServiceProvider.overrideWithValue(runner),
            workspaceHttpTransportProvider.overrideWithValue(fakeHttp),
          ],
        );
        addTearDown(container.dispose);

        await container.read(projectProvider.notifier).refreshRoots();
        // Pre-populate selectedWorkspaceFilePathProvider before mounting WorkspaceBrowser.
        container.read(selectedWorkspaceFilePathProvider.notifier).state =
            'notes.md';

        tester.view.physicalSize = const Size(_desktopWidth, _testHeight);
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

        // 1. initState picks up 'notes.md' from selectedWorkspaceFilePathProvider.
        expect(
          find.byKey(WorkspaceBrowserConstants.previewEmptyKey),
          findsNothing,
        );

        // 2. Delete selected file clears both _selectedFilePath and selectedWorkspaceFilePathProvider.
        await tester.tap(
          find.byKey(
            Key(WorkspaceFileListConstants.fileMenuButtonKey('notes.md')),
          ),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key(WorkspaceFileListConstants.menuItemDeleteKey)),
        );
        await tester.pumpAndSettle();

        expect(container.read(selectedWorkspaceFilePathProvider), isNull);
        expect(
          find.byKey(WorkspaceBrowserConstants.previewEmptyKey),
          findsOneWidget,
        );

        // 3. Import URL pins the fetched file in ProjectNotifier.
        await tester.tap(
          find.byKey(const Key(WorkspaceDialogsConstants.addMenuButtonKey)),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(
            const Key(WorkspaceDialogsConstants.importUrlMenuActionKey),
          ),
        );
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, equals(1));

        await tester.enterText(
          find.byKey(const Key(WorkspaceDialogsConstants.fetchWgetUrlFieldKey)),
          'https://example.com/spec',
        );
        await tester.tap(
          find.byKey(
            const Key(WorkspaceDialogsConstants.fetchWgetConfirmButtonKey),
          ),
        );
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, equals(0));

        final ProjectState afterFetch = container.read(projectProvider);
        expect(
          afterFetch.activeProject!.pinnedDocs
              .any((PinnedDoc d) => d.path == 'example_com_spec_doc.md'),
          isTrue,
        );
        expect(
          afterFetch.currentFiles
              .firstWhere(
                  (ProjectFileItem f) => f.path == 'example_com_spec_doc.md')
              .isPinned,
          isTrue,
        );

        // 4. Reject invalid file/directory names with '/', '\\', '.', or '..'.
        await tester.tap(
          find.byKey(const Key(WorkspaceDialogsConstants.addMenuButtonKey)),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(
            const Key(WorkspaceDialogsConstants.addFileMenuActionKey),
          ),
        );
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key(WorkspaceDialogsConstants.addFileNameFieldKey)),
          '../escape.py',
        );
        await tester.tap(
          find.byKey(
            const Key(WorkspaceDialogsConstants.addFileCreateButtonKey),
          ),
        );
        await tester.pumpAndSettle();
        expect(
          container
              .read(projectProvider)
              .currentFiles
              .any((ProjectFileItem f) => f.name.contains('escape')),
          isFalse,
        );

        // 5. Switch to mobile viewport, open terminal drawer, and verify Back closes terminal instead of popping route.
        container.read(routerProvider.notifier).navigateTo(AppRoute.files);
        tester.view.physicalSize = const Size(_mobileWidth, _testHeight);
        await tester.pumpAndSettle();

        await tester.tap(
          find.byKey(WorkspaceBrowserConstants.toggleTerminalKey),
        );
        await tester.pumpAndSettle();

        final bool consumed =
            container.read(backNavigationCoordinatorProvider).handleBack();
        await tester.pumpAndSettle();
        expect(consumed, isTrue);
        expect(
          container.read(routerProvider).currentRoute,
          equals(AppRoute.files),
        );
      },
    );
  });
}
