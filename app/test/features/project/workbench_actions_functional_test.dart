import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/layout/providers/desktop_layout_provider.dart';
import 'package:ferrislm_app/src/features/project/presentation/workspace_browser.dart';
import 'package:ferrislm_app/src/features/settings/ssh_keys_settings_sheet.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';

import '../../support/test_fonts.dart';
import '../tasks/fake_script_runner_service.dart';
import 'in_memory_workspace_service.dart';

/// Functional coverage for every control in the file workbench toolbar, its
/// `⋯` menu, the inline editor, and the sidebar `+` menu: each test drives the
/// real widget and asserts the side effect (service call, route, state), not
/// just that a button exists.

const String _rootId = 'sandbox';
const String _script = 'pipeline.py';
const String _doc = 'notes.md';
const String _scriptV1 = 'print("v1")\n';
const String _scriptV2Suffix = '# v2\n';
const String _docText = '# Notes\n';
const String _newFileName = 'fresh.py';

const Size _desktop = Size(1280, 900);
const Size _phone = Size(390, 844);

const Key _moreMenu = Key('file_more_actions_button');
const Key _addMenu = Key('workspace_add_menu_button');
const Key _editorField = Key('file_inline_editor_field');
const Key _saveButton = Key('file_inline_editor_save_button');
const Key _runButton = Key('file_run_script_button');
const Key _editTab = Key('file_preview_mode_tab_edit');
const Key _previewTab = Key('file_preview_mode_tab_preview');

/// Ordered `⋯` items for a runnable script with a Studio handler.
const List<String> _scriptMoreItems = <String>[
  'file_preview_add_line_comment_button',
  'file_schedule_script_button',
  'file_open_studio_button',
  'file_forward_editor_button',
];

/// Ordered `+` items.
const List<String> _addItems = <String>[
  'workspace_add_file_button',
  'workspace_new_folder_button',
  'workspace_import_files_button',
  'workspace_import_url_button',
  'workspace_mount_folder_button',
  'workspace_ssh_clone_button',
];

/// Items that need a writable root.
const Set<String> _writeOnlyAddItems = <String>{
  'workspace_add_file_button',
  'workspace_new_folder_button',
  'workspace_import_files_button',
  'workspace_import_url_button',
};

WorkspaceRoot _root({required bool writable, String id = _rootId}) =>
    WorkspaceRoot(
      id: id,
      kind: WorkspaceRootKind.sandboxWorkspace,
      access: WorkspaceRootAccess.nativeFs,
      displayName: 'Sandbox $id',
      pathOrUri: '/tmp/test-store/$id',
      writable: writable,
    );

final class _Harness {
  static const int _maxReadBytes = 65536;

  final InMemoryWorkspaceService workspace;
  final FakeScriptRunnerService runner;
  final ProviderContainer container;

  const _Harness(this.workspace, this.runner, this.container);

  /// Reads [relPath] through the service; throws if it does not exist.
  Future<String?> fileText(WidgetTester tester, String relPath) async {
    final WorkspaceFileContent? content = await tester.runAsync(
      () => workspace.readFile(_rootId, relPath, maxBytes: _maxReadBytes),
    );
    return content?.text;
  }
}

Future<_Harness> _pump(
  WidgetTester tester, {
  bool writable = true,
  WorkspaceRoot? folderToPick,
  Size size = _desktop,
}) async {
  await tester.runAsync(loadRealTestFonts);
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.reset);
  final workspace = InMemoryWorkspaceService(
    roots: <WorkspaceRoot>[_root(writable: writable)],
    files: const <String, Map<String, String>>{
      _rootId: <String, String>{_script: _scriptV1, _doc: _docText},
    },
    folderToPick: folderToPick,
  );
  final runner = FakeScriptRunnerService(
    caps: embeddedOnlyCaps,
    eventsFor: (RunScriptRequest request) =>
        successfulRunEvents(request, stdoutLine: 'ok', durationMs: 1),
  );
  final container = ProviderContainer(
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
  return _Harness(workspace, runner, container);
}

Future<void> _select(WidgetTester tester, String name) async {
  await tester.tap(
    find.descendant(of: find.byType(ListTile), matching: find.text(name)),
  );
  await tester.pumpAndSettle();
}

Future<void> _openMenu(WidgetTester tester, Key menu) async {
  await tester.tap(find.byKey(menu));
  await tester.pumpAndSettle();
}

Future<void> _chooseFromMenu(WidgetTester tester, Key menu, String item) async {
  await _openMenu(tester, menu);
  await tester.tap(find.byKey(Key(item)));
  await tester.pumpAndSettle();
}

Future<void> _appendToEditor(WidgetTester tester, String suffix) async {
  final TextField field = tester.widget<TextField>(find.byKey(_editorField));
  final TextEditingController controller = field.controller!;
  controller.text = '${controller.text}$suffix';
  await tester.pumpAndSettle();
}

bool _menuItemEnabled(WidgetTester tester, String key) =>
    tester.widget<PopupMenuItem<Object?>>(find.byKey(Key(key))).enabled;

void _expectTopToBottom(WidgetTester tester, List<String> keys) {
  final List<double> ys = <double>[
    for (final String key in keys) tester.getTopLeft(find.byKey(Key(key))).dy,
  ];
  for (int i = 1; i < ys.length; i++) {
    expect(ys[i], greaterThan(ys[i - 1]), reason: '${keys[i]} out of order');
  }
}

void main() {
  group('⋯ overflow menu', () {
    testWidgets('lists the four script actions in order', (tester) async {
      await _pump(tester);
      await _select(tester, _script);
      await _openMenu(tester, _moreMenu);
      for (final String key in _scriptMoreItems) {
        expect(find.byKey(Key(key)), findsOneWidget, reason: key);
        expect(_menuItemEnabled(tester, key), isTrue, reason: key);
      }
      _expectTopToBottom(tester, _scriptMoreItems);
    });

    testWidgets('documents get no Run, Console, or Schedule', (tester) async {
      await _pump(tester);
      await _select(tester, _doc);
      expect(find.byKey(_runButton), findsNothing);
      expect(
          find.byKey(const Key('file_preview_mode_tab_console')), findsNothing);
      await _openMenu(tester, _moreMenu);
      expect(
          find.byKey(const Key('file_schedule_script_button')), findsNothing);
      expect(
          find.byKey(const Key('file_forward_editor_button')), findsOneWidget);
    });

    testWidgets('Comment on a line opens the line comment sheet',
        (tester) async {
      await _pump(tester);
      await _select(tester, _script);
      await _chooseFromMenu(
          tester, _moreMenu, 'file_preview_add_line_comment_button');
      expect(find.byKey(const Key('file_line_comment_sheet')), findsOneWidget);
    });

    testWidgets(
        'Automate with agent attaches the script and routes to Chat composer',
        (tester) async {
      final h = await _pump(tester);
      await _select(tester, _script);
      await _chooseFromMenu(tester, _moreMenu, 'file_schedule_script_button');

      final composer = h.container.read(composerProvider);
      expect(composer.text, contains(_script));
      expect(composer.attachments.map((a) => a.name), contains(_script));
      expect(
        h.container.read(routerProvider).currentRoute,
        AppRoute.chat,
      );
    });

    testWidgets('Open in Studio routes to Studio with the file as artifact',
        (tester) async {
      final h = await _pump(tester);
      await _select(tester, _script);
      await _chooseFromMenu(tester, _moreMenu, 'file_open_studio_button');
      expect(
        h.container.read(desktopLayoutProvider).activeTab,
        DesktopWorkbenchTab.studio,
      );
      final studio = h.container.read(studioProvider);
      expect(studio.activeArtifact?.title, _script);
      expect(studio.activeArtifact?.content, _scriptV1);
    });

    testWidgets('Open with… shows the external editor targets', (tester) async {
      await _pump(tester);
      await _select(tester, _script);
      await _chooseFromMenu(tester, _moreMenu, 'file_forward_editor_button');
      expect(find.byKey(const Key('forward_to_editor_panel')), findsOneWidget);
    });
  });

  group('Run and Add to chat', () {
    testWidgets('Run executes the saved file and opens the console',
        (tester) async {
      final h = await _pump(tester);
      await _select(tester, _script);
      await tester.tap(find.byKey(_runButton));
      await tester.pumpAndSettle();
      expect(h.runner.runRequests.single.relPath, _script);
      expect(find.byKey(const Key('script_execution_console_panel')),
          findsOneWidget);
    });

    testWidgets('Run is hidden while editing and returns in Preview',
        (tester) async {
      await _pump(tester);
      await _select(tester, _script);
      await tester.tap(find.byKey(_editTab));
      await tester.pumpAndSettle();
      expect(find.byKey(_runButton), findsNothing);
      await tester.tap(find.byKey(_previewTab));
      await tester.pumpAndSettle();
      expect(find.byKey(_runButton), findsOneWidget);
    });

    testWidgets('Add to chat attaches the file to the composer',
        (tester) async {
      final h = await _pump(tester);
      await _select(tester, _script);
      await tester.tap(find.byKey(const Key('file_add_to_chat_button')));
      await tester.pumpAndSettle();
      expect(
          h.container.read(composerProvider).attachments.single.name, _script);
    });
  });

  group('Inline editor', () {
    Future<_Harness> openEditor(WidgetTester tester) async {
      final h = await _pump(tester);
      await _select(tester, _script);
      await tester.tap(find.byKey(_editTab));
      await tester.pumpAndSettle();
      return h;
    }

    testWidgets('Save is disabled when clean, persists, and stays in Edit',
        (tester) async {
      final h = await openEditor(tester);
      expect(tester.widget<FilledButton>(find.byKey(_saveButton)).onPressed,
          isNull);
      await _appendToEditor(tester, _scriptV2Suffix);
      await tester.tap(find.byKey(_saveButton));
      await tester.pumpAndSettle();
      expect(await h.fileText(tester, _script), '$_scriptV1$_scriptV2Suffix');
      expect(find.byKey(_editorField), findsOneWidget);
      final Text dirtyBadge = tester.widget<Text>(
        find.byKey(const Key('editor_dirty_status_badge')),
      );
      expect(dirtyBadge.data, matches(RegExp(r'^v\d+$')));
      expect(h.runner.runRequests, isEmpty);
    });

    testWidgets('Revert appears only when dirty and restores the text',
        (tester) async {
      final h = await openEditor(tester);
      const Key revert = Key('editor_revert_button');
      expect(find.byKey(revert), findsNothing);
      await _appendToEditor(tester, _scriptV2Suffix);
      expect(find.byKey(revert), findsOneWidget);
      await tester.tap(find.byKey(revert));
      await tester.pumpAndSettle();
      final TextField field =
          tester.widget<TextField>(find.byKey(_editorField));
      expect(field.controller!.text, _scriptV1);
      expect(find.byKey(revert), findsNothing);
      expect(
          h.workspace.calls.where((c) => c.startsWith('writeFile')), isEmpty);
    });

    testWidgets('Save & Run writes the new buffer before running it',
        (tester) async {
      final h = await openEditor(tester);
      await _appendToEditor(tester, _scriptV2Suffix);
      await tester.tap(find.byKey(const Key('editor_save_and_run_button')));
      await tester.pumpAndSettle();
      expect(await h.fileText(tester, _script), '$_scriptV1$_scriptV2Suffix');
      expect(h.runner.runRequests.single.relPath, _script);
      expect(find.byKey(const Key('script_execution_console_panel')),
          findsOneWidget);
    });

    testWidgets('Ctrl+S saves and Ctrl+F toggles find/replace', (tester) async {
      final h = await openEditor(tester);
      await tester.tap(find.byKey(_editorField));
      await _appendToEditor(tester, _scriptV2Suffix);
      await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
      await tester.sendKeyEvent(LogicalKeyboardKey.keyS);
      await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
      await tester.pumpAndSettle();
      expect(await h.fileText(tester, _script), '$_scriptV1$_scriptV2Suffix');

      const Key findBar = Key('editor_find_replace_bar');
      expect(find.byKey(findBar), findsNothing);
      await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
      await tester.sendKeyEvent(LogicalKeyboardKey.keyF);
      await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
      await tester.pumpAndSettle();
      expect(find.byKey(findBar), findsOneWidget);
    });
  });

  group('+ add menu', () {
    testWidgets('writable root: all five items, New File creates a file',
        (tester) async {
      final h = await _pump(tester, folderToPick: _root(writable: true));
      await _openMenu(tester, _addMenu);
      for (final String key in _addItems) {
        expect(_menuItemEnabled(tester, key), isTrue, reason: key);
      }
      _expectTopToBottom(tester, _addItems);
      await tester.tap(find.byKey(const Key('workspace_add_file_button')));
      await tester.pumpAndSettle();
      await tester.enterText(find.byType(TextField).last, _newFileName);
      await tester.tap(find.text('Create'));
      await tester.pumpAndSettle();
      expect(await h.fileText(tester, _newFileName), isNotNull);
      expect(find.text(_newFileName), findsWidgets);
    });

    testWidgets('read-only root without picker: only Clone stays enabled',
        (tester) async {
      await _pump(tester, writable: false);
      await _openMenu(tester, _addMenu);
      for (final String key in _addItems) {
        final bool expected = key == 'workspace_ssh_clone_button';
        expect(_menuItemEnabled(tester, key), expected, reason: key);
        expect(_writeOnlyAddItems.contains(key) && expected, isFalse);
      }
    });

    testWidgets('Open Device Folder registers the picked root', (tester) async {
      const String pickedId = 'picked';
      final h = await _pump(
        tester,
        folderToPick: _root(writable: true, id: pickedId),
      );
      await _chooseFromMenu(tester, _addMenu, 'workspace_mount_folder_button');
      expect(h.workspace.calls, contains('pickAndRegisterFolder'));
      final roots = await tester.runAsync(h.workspace.roots);
      expect(roots!.map((r) => r.pathOrUri),
          contains('/tmp/test-store/$pickedId'));
    });

    testWidgets('Clone Repo / SSH Keys opens the SSH sheet', (tester) async {
      await _pump(tester);
      await _chooseFromMenu(tester, _addMenu, 'workspace_ssh_clone_button');
      expect(find.byType(SshKeysSettingsSheet), findsOneWidget);
    });
  });

  group('Phone layout (390 dp, real fonts)', () {
    testWidgets('mode tabs span the width and every action is reachable',
        (tester) async {
      final h = await _pump(tester, size: _phone);
      await _select(tester, _script);
      final double pillWidth = tester
          .getSize(find.byKey(const Key('file_preview_mode_selector')))
          .width;
      final double actionRowRight = tester
          .getTopRight(find.byKey(const Key('file_add_to_chat_button')))
          .dx;
      expect(pillWidth, greaterThan(_phone.width * 0.45));
      expect(actionRowRight, greaterThan(_phone.width * 0.85));
      await tester.tap(find.byKey(_runButton));
      await tester.pumpAndSettle();
      expect(h.runner.runRequests, hasLength(1));
      await _chooseFromMenu(tester, _moreMenu, 'file_forward_editor_button');
      expect(find.byKey(const Key('forward_to_editor_panel')), findsOneWidget);
    });
  });
}
