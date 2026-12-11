import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/workspace_dialogs_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/features/composer/models/composer_drop_payload.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/external_composer_drop_zone.dart';
import 'package:ferrislm_app/src/features/project/presentation/workspace_browser.dart';
import 'package:ferrislm_app/src/features/project/providers/project_provider.dart';
import 'package:ferrislm_app/src/features/settings/ssh_keys_settings_sheet.dart';

import '../tasks/fake_script_runner_service.dart';
import 'in_memory_workspace_service.dart';

final class _FakeSystemFilePicker implements WorkspaceSystemFilePicker {
  final List<PickedWorkspaceFile> filesToReturn;

  const _FakeSystemFilePicker(this.filesToReturn);

  @override
  Future<List<PickedWorkspaceFile>> pickFiles() async => filesToReturn;
}

const String _rootId = 'sandbox';

WorkspaceRoot _sandboxRoot() => const WorkspaceRoot(
      id: _rootId,
      kind: WorkspaceRootKind.sandboxWorkspace,
      access: WorkspaceRootAccess.nativeFs,
      displayName: 'Sandbox Workspace',
      pathOrUri: '/tmp/test-store/flm_workspace',
      writable: true,
    );

void main() {
  setUp(ModalGate.resetForTesting);

  group('Workspace switcher, system file import, and drag-and-drop', () {
    testWidgets(
      'switcher supports New Workspace subfolder creation and Clone Repo modal',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final InMemoryWorkspaceService workspace = InMemoryWorkspaceService(
          roots: <WorkspaceRoot>[_sandboxRoot()],
          files: const <String, Map<String, String>>{
            _rootId: <String, String>{'notes.md': '# Notes\n'},
          },
        );
        final FakeScriptRunnerService runner = FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (RunScriptRequest req) =>
              successfulRunEvents(req, stdoutLine: 'ok', durationMs: 1),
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
            child: const MaterialApp(home: Scaffold(body: WorkspaceBrowser())),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Open switcher -> verify Open Folder, New Workspace, Clone Repo.
        await tester.tap(find.byKey(WorkspaceBrowserConstants.rootSelectorKey));
        await tester.pumpAndSettle();

        expect(
          find.byKey(
            const Key(
              WorkspaceDialogsConstants.workspacesSelectorOpenFolderButtonKey,
            ),
          ),
          findsOneWidget,
        );
        final Finder newWorkspaceBtn = find.byKey(
          const Key(
            WorkspaceDialogsConstants.workspacesSelectorNewWorkspaceButtonKey,
          ),
        );
        final Finder cloneRepoBtn = find.byKey(
          const Key(
            WorkspaceDialogsConstants.workspacesSelectorCloneRepoButtonKey,
          ),
        );
        expect(newWorkspaceBtn, findsOneWidget);
        expect(cloneRepoBtn, findsOneWidget);

        // 2. Create a new named workspace subfolder and switch into it.
        await tester.tap(newWorkspaceBtn);
        await tester.pumpAndSettle();
        expect(
          find.byKey(
            const Key(WorkspaceDialogsConstants.createWorkspaceDialogKey),
          ),
          findsOneWidget,
        );
        await tester.enterText(
          find.byKey(
            const Key(WorkspaceDialogsConstants.createWorkspaceNameFieldKey),
          ),
          'experiment_alpha',
        );
        await tester.tap(
          find.byKey(
            const Key(
              WorkspaceDialogsConstants.createWorkspaceConfirmButtonKey,
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          container.read(projectProvider).currentDirectoryPath,
          equals('/experiment_alpha'),
        );

        // 3. Re-open switcher and tap Clone Repo -> opens SshKeysSettingsSheet.
        await tester.tap(find.byKey(WorkspaceBrowserConstants.rootSelectorKey));
        await tester.pumpAndSettle();
        await tester.tap(cloneRepoBtn);
        await tester.pumpAndSettle();

        expect(find.byType(SshKeysSettingsSheet), findsOneWidget);
      },
    );

    testWidgets(
      'imports system files via empty workbench CTA, empty folder CTA, and + menu',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final InMemoryWorkspaceService workspace = InMemoryWorkspaceService(
          roots: <WorkspaceRoot>[_sandboxRoot()],
          files: const <String, Map<String, String>>{
            _rootId: <String, String>{},
          },
        );
        final FakeScriptRunnerService runner = FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (RunScriptRequest req) =>
              successfulRunEvents(req, stdoutLine: 'ok', durationMs: 1),
        );
        final _FakeSystemFilePicker fakePicker = _FakeSystemFilePicker(
          <PickedWorkspaceFile>[
            PickedWorkspaceFile(
              name: 'metrics.csv',
              bytes: Uint8List.fromList(utf8.encode('col_a,col_b\n1,2\n')),
            ),
          ],
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            workspaceServiceProvider.overrideWithValue(workspace),
            scriptRunnerServiceProvider.overrideWithValue(runner),
            workspaceSystemFilePickerProvider.overrideWithValue(fakePicker),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(home: Scaffold(body: WorkspaceBrowser())),
          ),
        );
        await tester.pumpAndSettle();

        // Both empty folder sidebar view and empty preview workbench expose Import file + drop hint.
        expect(
          find.byKey(WorkspaceBrowserConstants.emptyFolderImportButtonKey),
          findsOneWidget,
        );
        expect(
          find.byKey(WorkspaceBrowserConstants.emptyImportFileButtonKey),
          findsOneWidget,
        );
        expect(
          find.text(WorkspaceBrowserConstants.dropFilesHint),
          findsNWidgets(2),
        );

        // Tap Import file in the empty workbench pane.
        await tester.tap(
          find.byKey(WorkspaceBrowserConstants.emptyImportFileButtonKey),
        );
        await tester.pumpAndSettle();

        expect(
          container.read(selectedWorkspaceFilePathProvider),
          equals('metrics.csv'),
        );
        final WorkspaceFileContent? written = await tester.runAsync(
          () => workspace.readFile(_rootId, 'metrics.csv', maxBytes: 4096),
        );
        expect(written?.text, equals('col_a,col_b\n1,2\n'));

        // Also test + -> Import files… menu action.
        await tester.tap(
          find.byKey(const Key(WorkspaceDialogsConstants.addMenuButtonKey)),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(
            const Key(WorkspaceDialogsConstants.importFilesMenuActionKey),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.text('metrics.csv'), findsWidgets);
      },
    );

    testWidgets(
      'shows calm hover overlay and imports dropped files into active workspace via ExternalComposerDropChannel',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final InMemoryWorkspaceService workspace = InMemoryWorkspaceService(
          roots: <WorkspaceRoot>[_sandboxRoot()],
          files: const <String, Map<String, String>>{
            _rootId: <String, String>{},
          },
        );
        final FakeScriptRunnerService runner = FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (RunScriptRequest req) =>
              successfulRunEvents(req, stdoutLine: 'ok', durationMs: 1),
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
            child: const MaterialApp(home: Scaffold(body: WorkspaceBrowser())),
          ),
        );
        await tester.pumpAndSettle();

        // Hover triggers borderless drop overlay.
        ExternalComposerDropChannel.simulateExternalHoverForTest(true);
        await tester.pump();
        expect(
          find.byKey(WorkspaceBrowserConstants.dropOverlayKey),
          findsOneWidget,
        );
        expect(
          find.text(WorkspaceBrowserConstants.dropOverlayMessage),
          findsOneWidget,
        );

        // Drop a UTF-8 file -> overlay clears, file is persisted and opened.
        ExternalComposerDropChannel.simulateExternalDropForTest(
          ExternalMediaOrFileDropPayload(
            filename: 'dropped_notes.md',
            bytes: Uint8List.fromList(utf8.encode('# Dropped Note\n')),
            mimeType: 'text/markdown',
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(WorkspaceBrowserConstants.dropOverlayKey),
          findsNothing,
        );
        expect(
          container.read(selectedWorkspaceFilePathProvider),
          equals('dropped_notes.md'),
        );
        final WorkspaceFileContent? written = await tester.runAsync(
          () => workspace.readFile(_rootId, 'dropped_notes.md', maxBytes: 4096),
        );
        expect(written?.text, equals('# Dropped Note\n'));
      },
    );
  });
}
