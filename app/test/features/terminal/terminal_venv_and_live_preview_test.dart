import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/file_preview_workbench_constants.dart';
import 'package:ferrislm_app/src/core/constants/terminal_constants.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/onboarding_svg_icons.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench.dart';
import 'package:ferrislm_app/src/features/project/providers/project_provider.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact_kind.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';

class _StaticProjectNotifier extends ProjectNotifier {
  _StaticProjectNotifier(ProjectState seeded)
      : super(SandboxMemoryWorkspaceService()) {
    state = seeded;
  }

  @override
  Future<void> refreshRoots() async {}

  @override
  Future<void> reloadDirectory() async {}
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('Terminal .venv quick action & loopback Preview :PORT chips', () {
    test('extracts deduplicated loopback dev-server URLs including ANSI output',
        () {
      const String stdout = '\x1B[32m  ➜  Local:\x1B[0m   '
          'http://localhost:5173/app?dev=1\n'
          'INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)\n'
          'Duplicate log: http://127.0.0.1:8000/health.\n'
          'External URL ignored: http://example.com:8080/test\n';

      final List<TerminalLoopbackEndpoint> endpoints =
          TerminalVenvAndPreviewHelper.extractLoopbackEndpoints(stdout);
      expect(endpoints, hasLength(2));
      expect(endpoints[0].port, equals(5173));
      expect(endpoints[0].chipLabel, equals('Preview :5173'));
      expect(endpoints[0].url, equals('http://localhost:5173/app?dev=1'));
      expect(endpoints[1].port, equals(8000));
      expect(endpoints[1].chipLabel, equals('Preview :8000'));
      expect(endpoints[1].url, equals('http://127.0.0.1:8000'));
    });

    test('hides .venv on Web, restricted iOS, flmBox, and montyRepl', () {
      expect(
        TerminalVenvAndPreviewHelper.resolveVenvState(
          engine: TerminalEngineKind.sandboxedShell,
          isRestrictedIos: false,
          cwd: '/workspace',
          isWebOverride: true,
        ),
        TerminalPythonVenvState.hidden,
      );
      expect(
        TerminalVenvAndPreviewHelper.resolveVenvState(
          engine: TerminalEngineKind.ptyHost,
          isRestrictedIos: true,
          cwd: '/workspace',
          isWebOverride: false,
        ),
        TerminalPythonVenvState.hidden,
      );
      expect(
        TerminalVenvAndPreviewHelper.resolveVenvState(
          engine: TerminalEngineKind.flmBox,
          isRestrictedIos: false,
          cwd: '/workspace',
          isWebOverride: false,
        ),
        TerminalPythonVenvState.hidden,
      );
      expect(
        TerminalVenvAndPreviewHelper.resolveVenvState(
          engine: TerminalEngineKind.montyRepl,
          isRestrictedIos: false,
          cwd: '/workspace',
          isWebOverride: false,
        ),
        TerminalPythonVenvState.hidden,
      );
    });

    testWidgets(
      'dispatches 1-click .venv setup, shows active badge when present, and opens Preview :PORT in Studio at 360 dp with zero overflow',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(360, 780);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final List<String> submitted = <String>[];
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            projectProvider.overrideWith(
              (Ref ref) => _StaticProjectNotifier(
                const ProjectState(
                  currentFiles: <ProjectFileItem>[
                    ProjectFileItem(
                      name: 'server.py',
                      path: 'server.py',
                      isDirectory: false,
                      sizeBytes: 120,
                      modifiedAtMs: 1,
                    ),
                  ],
                  phase: WorkspaceReady(),
                ),
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              theme: AppTheme.dark(),
              home: Scaffold(
                body: UserTerminalPane(
                  sessionId: 'venv_s1',
                  cwd: '/workspace/demo-app',
                  initialEngine: TerminalEngineKind.sandboxedShell,
                  iosAppStoreRestricted: false,
                  onSubmitCommand: submitted.add,
                  blocks: const <TerminalCommandBlock>[
                    TerminalCommandBlock(
                      id: 7,
                      command: 'python3 -m http.server 8080 --bind 127.0.0.1',
                      cwd: '/workspace/demo-app',
                      stdout:
                          'Serving HTTP on 127.0.0.1 port 8080 (http://127.0.0.1:8080/) ...',
                      status: TerminalBlockStatus.succeeded,
                      exitCode: 0,
                      engine: TerminalEngineKind.sandboxedShell,
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        // 1. Verify .venv quick action is present with 'Create Python .venv' tooltip and dispatches one-liner.
        final Finder venvChip = find.byKey(
          TerminalConstants.venvActionKey('venv_s1'),
        );
        expect(venvChip, findsOneWidget);
        expect(
          find.byTooltip(TerminalConstants.createPythonVenvTooltip),
          findsOneWidget,
        );
        await tester.tap(venvChip);
        await tester.pump();
        expect(
          submitted,
          contains(TerminalConstants.createPythonVenvCommand),
        );
        expect(tester.takeException(), isNull);

        // 2. Verify Preview :8080 chip renders and opens live loopback URL in Studio Web Sandbox.
        final Finder previewChip = find.byKey(
          TerminalConstants.previewPortKey(7, 8080),
        );
        expect(previewChip, findsOneWidget);
        expect(find.text('Preview :8080'), findsOneWidget);

        await tester.tap(previewChip);
        await tester.pumpAndSettle();

        final StudioState studio = container.read(studioProvider);
        expect(studio.isOpen, isTrue);
        expect(studio.activeTab, equals(StudioTab.preview));
        expect(studio.activeArtifact, isNotNull);
        expect(
          studio.activeArtifact!.kind,
          equals(ArtifactKind.interactiveWebApp),
        );
        expect(
          StudioNotifier.extractLiveLoopbackUri(
            studio.activeArtifact!.currentContent,
          )?.toString(),
          equals('http://127.0.0.1:8080/'),
        );

        // 3. Verify active .venv badge tooltip when workspace has `.venv`.
        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: const Scaffold(
              body: TerminalHeaderBar(
                sessionId: 'venv_active',
                cwd: '/workspace/demo-app',
                activeEngine: TerminalEngineKind.ptyHost,
                sharedWithAgent: true,
                pythonVenvState: TerminalPythonVenvState.active,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(
          find.byTooltip(TerminalConstants.activePythonVenvTooltip),
          findsOneWidget,
        );
        expect(find.text(TerminalConstants.venvBadgeLabel), findsOneWidget);
      },
    );
  });

  group('FilePreviewWorkbench 1-click HTML Live Preview in Studio', () {
    testWidgets(
      'loads .html file directly into Studio interactive Web Sandbox and hides button on non-HTML files',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(360, 780);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        const ProjectFileItem htmlFile = ProjectFileItem(
          name: 'index.html',
          path: 'web/index.html',
          isDirectory: false,
          sizeBytes: 128,
          modifiedAtMs: 10,
          mimeType: 'text/html',
          content: '<!DOCTYPE html><html><body><h1>Hello ferrisLM</h1>'
              '<button id="go">Launch</button></body></html>',
        );
        const ProjectFileItem pythonFile = ProjectFileItem(
          name: 'main.py',
          path: 'main.py',
          isDirectory: false,
          sizeBytes: 32,
          modifiedAtMs: 11,
          content: 'print("ok")\n',
        );

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              theme: AppTheme.dark(),
              home: const Scaffold(body: FilePreviewWorkbench(item: htmlFile)),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        final Finder livePreviewBtn = find.byKey(
          FilePreviewWorkbenchConstants.livePreviewButtonKey,
        );
        expect(livePreviewBtn, findsOneWidget);
        expect(
          find.descendant(
            of: livePreviewBtn,
            matching: find.byWidgetPredicate(
              (Widget w) =>
                  w is OnboardingSvgIcon && w.glyph == OnboardingSvgGlyph.globe,
            ),
          ),
          findsOneWidget,
        );

        await tester.tap(livePreviewBtn);
        await tester.pumpAndSettle();

        final StudioState studio = container.read(studioProvider);
        expect(studio.isOpen, isTrue);
        expect(studio.activeTab, equals(StudioTab.preview));
        expect(studio.activeArtifact, isNotNull);
        expect(studio.activeArtifact!.title, equals('index.html'));
        expect(
          studio.activeArtifact!.kind,
          equals(ArtifactKind.interactiveWebApp),
        );
        expect(
          studio.activeArtifact!.currentContent,
          contains('Hello ferrisLM'),
        );

        // Non-HTML file does not show the HTML Live Preview icon action.
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              theme: AppTheme.dark(),
              home:
                  const Scaffold(body: FilePreviewWorkbench(item: pythonFile)),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(
          find.byKey(FilePreviewWorkbenchConstants.livePreviewButtonKey),
          findsNothing,
        );
      },
    );
  });
}
