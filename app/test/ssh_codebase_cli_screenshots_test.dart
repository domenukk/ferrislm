import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/ssh_key_vault_service.dart';
import 'support/test_vault_delegate.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/project/presentation/workspace_browser.dart';
import 'package:ferrislm_app/src/features/project/providers/project_provider.dart';
import 'package:ferrislm_app/src/features/settings/ssh_keys_settings_sheet.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'features/terminal/fake_rust_terminal_ffi.dart';

const String _kEnvScreenshotOutDir = 'FLM_SCREENSHOT_OUT_DIR';
const String _kDefaultScreenshotSubdir = 'flm_screenshots';

String _resolveScreenshotOutDir() {
  return Platform.environment[_kEnvScreenshotOutDir] ??
      '${Directory.systemTemp.path}/$_kDefaultScreenshotSubdir';
}

Future<void> _loadAppFonts(WidgetTester tester) async {
  await tester.runAsync(() async {
    final String home = Platform.environment['HOME'] ??
        Platform.environment['USERPROFILE'] ??
        '';
    final List<String> candidates = <String>[
      '$home/.local/share/flutter/bin/cache/artifacts/material_fonts',
      '$home/toolchains/flutter/bin/cache/artifacts/material_fonts',
    ];
    Directory? dir;
    for (final String c in candidates) {
      final Directory d = Directory(c);
      if (d.existsSync()) {
        dir = d;
        break;
      }
    }
    if (dir == null) return;

    final Map<String, String> filesByLower = <String, String>{
      for (final FileSystemEntity e in dir.listSync())
        if (e is File) e.uri.pathSegments.last.toLowerCase(): e.path,
    };
    Future<ByteData> readFont(String filename) async {
      final String? resolved = filesByLower[filename.toLowerCase()];
      final Uint8List bytes =
          await File(resolved ?? '${dir!.path}/$filename').readAsBytes();
      return ByteData.view(bytes.buffer);
    }

    for (final String family in <String>[
      'Inter',
      'Roboto',
      '.SF Pro Text',
      '.SF UI Text',
      'Segoe UI',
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
  GlobalKey boundaryKey,
  String fileName,
) async {
  await tester.pumpAndSettle();
  await tester.runAsync(() async {
    final RenderRepaintBoundary boundary = boundaryKey.currentContext!
        .findRenderObject()! as RenderRepaintBoundary;
    final ui.Image image = await boundary.toImage(pixelRatio: 1.5);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    image.dispose();
    if (byteData == null) {
      throw StateError('Failed to encode PNG for $fileName');
    }
    final Directory dir = Directory(_resolveScreenshotOutDir());
    if (!dir.existsSync()) {
      dir.createSync(recursive: true);
    }
    final File file = File('${dir.path}/$fileName');
    await file.writeAsBytes(byteData.buffer.asUint8List(), flush: true);
  });
}

class _HermeticCliScreenshotCloneCoordinator
    extends SshVaultFfiDispatchCoordinator {
  const _HermeticCliScreenshotCloneCoordinator(this.sourceRoot);

  final Directory sourceRoot;

  @override
  Map<String, dynamic> clone({
    required String workspaceRootKey,
    required String rawUrl,
    required bool isWeb,
    required bool isMobile,
  }) {
    if (rawUrl == 'git@github.com:ferrisLM-AI/ferrisLM.git' ||
        rawUrl == 'https://github.com/ferrisLM-AI/web-repo.git') {
      final String repoName =
          rawUrl.contains('web-repo') ? 'web-repo' : 'ferrisLM';
      final Directory repoDir = Directory('${sourceRoot.path}/$repoName')
        ..createSync(recursive: true);
      Directory('${repoDir.path}/src').createSync(recursive: true);
      File('${repoDir.path}/Cargo.toml').writeAsStringSync(
        '[package]\nname = "ferrislm"\nversion = "0.2.0"\n',
      );
      File('${repoDir.path}/src/ssh_transport.rs').writeAsStringSync(
        '// curve25519-sha256 key exchange\npub struct SshUploadPackSession;\n',
      );
      final Map<String, dynamic> res = Map<String, dynamic>.from(
        super.clone(
          workspaceRootKey: workspaceRootKey,
          rawUrl: 'file://${repoDir.path}',
          isWeb: isWeb,
          isMobile: isMobile,
        ),
      );
      res['scp_string'] = rawUrl;
      return res;
    }
    return super.clone(
      workspaceRootKey: workspaceRootKey,
      rawUrl: rawUrl,
      isWeb: isWeb,
      isMobile: isMobile,
    );
  }

  @override
  Map<String, dynamic> push({
    required String workspaceRootKey,
    required String targetUrl,
    required bool isWeb,
    required bool isMobile,
    required String headChangeId,
    required String headCommitId,
  }) {
    return <String, dynamic>{
      'ok': true,
      'repo_name': targetUrl.contains('web-repo') ? 'web-repo' : 'ferrisLM',
      'transport_mode': 'in_process_pure_rust_ssh',
      'status_message':
          'Pushed $headChangeId ($headCommitId) to $targetUrl via hermetic test coordinator.',
    };
  }
}

void main() {
  testWidgets(
    'End-to-end UI + Codebase Explorer + In-App Command Line (jj/git/ssh/rg) verification & screenshots',
    (WidgetTester tester) async {
      await _loadAppFonts(tester);
      tester.view.physicalSize = const Size(1400, 960);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      final Directory tempSourceRoot =
          Directory.systemTemp.createTempSync('flm_ssh_cli_screen_test_');
      addTearDown(() {
        if (tempSourceRoot.existsSync()) {
          tempSourceRoot.deleteSync(recursive: true);
        }
      });

      final SshKeyVaultService vault = SshKeyVaultService(
        keystore: KeystoreSecureTokenStorage(
          forceVolatileTestMode: true,
          testVaultDelegate: InMemoryTestVaultDelegate(),
        ),
        coordinator: _HermeticCliScreenshotCloneCoordinator(tempSourceRoot),
      );
      final Map<String, String> sessionVfsFiles = <String, String>{};
      final FakeRustTerminalFfi fakeRustFfi = FakeRustTerminalFfi(
        onExec: ({
          required String sessionId,
          required String engineKind,
          required String cwd,
          required int blockId,
          required String command,
        }) {
          final TerminalEngineKind engine =
              TerminalEngineKind.parseWire(engineKind);
          TerminalCommandExecutionResult okOut(String out) =>
              TerminalCommandExecutionResult(
                stdout: out,
                exitCode: 0,
                elapsedMs: 6,
                updatedCwd: cwd,
                blockId: blockId,
                engine: engine,
              );
          if (command == 'ssh-add -l') {
            final String listing = vault.keys
                .map(
                  (SshKeyPublicDescriptor k) =>
                      '256 ${k.fingerprintSha256} ${k.label} (ED25519 · WRITE-ONLY VAULT)',
                )
                .join('\n');
            return okOut(listing);
          }
          if (command.startsWith('rg -n ')) {
            final String needle = command.substring('rg -n '.length).trim();
            final Map<String, String> allFiles = <String, String>{
              ...vault.clonedRepositoryFiles,
              ...sessionVfsFiles,
            };
            final List<String> hits = <String>[];
            for (final MapEntry<String, String> entry in allFiles.entries) {
              final List<String> lines = entry.value.split('\n');
              for (int i = 0; i < lines.length; i++) {
                if (lines[i].contains(needle) || entry.value.contains(needle)) {
                  hits.add('${entry.key}:${i + 1}:${lines[i]}');
                }
              }
            }
            return okOut(hits.join('\n'));
          }
          if (command.startsWith('jj git clone ')) {
            final String url = command.substring('jj git clone '.length).trim();
            final Map<String, String> prior =
                Map<String, String>.from(vault.clonedRepositoryFiles);
            final InAppGitCloneOutcome cloned =
                vault.executeInAppGitOrJjClone(url);
            for (final MapEntry<String, String> prev in prior.entries) {
              vault.upsertWorkspaceFile(prev.key, prev.value);
            }
            sessionVfsFiles.addAll(vault.clonedRepositoryFiles);
            return okOut(cloned.statusMessage);
          }
          final RegExp redirectRe =
              RegExp(r'^echo\s+"([^"]*)"\s*>\s*(\S+)\s*$');
          final RegExpMatch? redir = redirectRe.firstMatch(command);
          if (redir != null) {
            final String content = '${redir.group(1)!}\n';
            final String path = redir.group(2)!;
            vault.upsertWorkspaceFile(path, content);
            sessionVfsFiles[path] = content;
            return okOut('');
          }
          final RegExp commitRe = RegExp(r'^jj\s+commit\s+-m\s+"([^"]*)"\s*$');
          final RegExpMatch? commitMatch = commitRe.firstMatch(command);
          if (commitMatch != null) {
            final InAppVcsCommitRecord rec =
                vault.recordCommit(commitMatch.group(1)!);
            return okOut(
              'Working copy now at: ${rec.changeId} ${rec.commitId} ${rec.description}',
            );
          }
          if (command == 'jj git push') {
            final InAppGitCloneOutcome pushed = vault.executeInAppGitOrJjPush();
            return okOut(pushed.statusMessage);
          }
          if (command == 'jj log') {
            final String log = vault.commitLog
                .map(
                  (InAppVcsCommitRecord r) =>
                      '@  ${r.changeId} ${r.commitId} ${r.description}',
                )
                .join('\n');
            return okOut(log);
          }
          if (command == 'tree' || command == 'tree | grep .rs') {
            final bool onlyRs = command.contains('.rs');
            final List<String> paths = <String>{
              ...vault.clonedRepositoryFiles.keys,
              ...sessionVfsFiles.keys,
            }.where((String p) => !onlyRs || p.endsWith('.rs')).toList()
              ..sort();
            return okOut(paths.join('\n'));
          }
          return okOut('OK: $command');
        },
      );
      TerminalFrbBindings.active = fakeRustFfi.toBindings();
      addTearDown(() async {
        await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
        TerminalFrbBindings.active = null;
      });
      final GlobalKey repaintKey = GlobalKey();

      // -----------------------------------------------------------------------
      // SCENE 1: SshKeysSettingsSheet (Write-Only Vault + Transport Mode + Clone)
      // -----------------------------------------------------------------------
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            sshKeyVaultServiceProvider.overrideWith((Ref ref) => vault),
          ],
          child: MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: AppTheme.dark(),
            home: RepaintBoundary(
              key: repaintKey,
              child: const Scaffold(
                body: SingleChildScrollView(
                  child: SshKeysSettingsSheet(),
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Generate an Ed25519 key in the Write-Only Vault
      await tester.tap(find.byKey(const Key('ssh_generate_ed25519_button')));
      await tester.pumpAndSettle();
      expect(vault.keys.length, 1);

      // Clone `git@github.com:ferrisLM-AI/ferrisLM.git` into the active workspace
      await tester.tap(find.byKey(const Key('ssh_execute_clone_button')));
      await tester.pumpAndSettle();

      expect(
        vault.clonedRepositoryFiles
            .containsKey('ferrisLM/src/ssh_transport.rs'),
        isTrue,
      );
      expect(
        vault.clonedRepositoryFiles.containsKey('ferrisLM/Cargo.toml'),
        isTrue,
      );

      await _capturePng(
        tester,
        repaintKey,
        'ssh_01_vault_and_transport_sheet.png',
      );

      // -----------------------------------------------------------------------
      // SCENE 2: Desktop WorkspaceBrowser Codebase Explorer + Docked CLI Drawer
      // -----------------------------------------------------------------------
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            sshKeyVaultServiceProvider.overrideWith((Ref ref) => vault),
          ],
          child: MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: AppTheme.dark(),
            home: RepaintBoundary(
              key: repaintKey,
              child: const Scaffold(
                body: WorkspaceBrowser(),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final BuildContext wsCtx = tester.element(find.byType(WorkspaceBrowser));
      final ProviderContainer container = ProviderScope.containerOf(wsCtx);
      await container.read(projectProvider.notifier).importClonedRepository(
            'ferrisLM',
            vault.clonedRepositoryFiles,
          );
      container.read(selectedWorkspaceFilePathProvider.notifier).state =
          'ferrisLM/src/ssh_transport.rs';
      await tester.pumpAndSettle();

      // Open the docked In-App Command Line (`>_`) in WorkspaceBrowser
      await tester.tap(
        find.byKey(const Key('workspace_toggle_terminal_button')),
      );
      await tester.pumpAndSettle();

      // Submit `ssh-add -l` and `rg -n curve25519` inside the docked terminal
      final Finder dockedInput = find.byKey(
        const Key('terminal_input_workspace_cli'),
      );
      expect(dockedInput, findsOneWidget);
      await tester.enterText(dockedInput, 'ssh-add -l');
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();

      await tester.enterText(dockedInput, 'rg -n curve25519');
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();

      expect(
        find.textContaining('SshUploadPackSession'),
        findsWidgets,
      );
      expect(
        find.textContaining('WRITE-ONLY VAULT'),
        findsWidgets,
      );

      await _capturePng(
        tester,
        repaintKey,
        'ssh_02_codebase_explorer_desktop.png',
      );

      // -----------------------------------------------------------------------
      // SCENE 3: Full In-App Command Line (`jj git clone`, `echo >`, `jj commit`, `jj git push`, `tree`, `cat ~/.ssh/id_ed25519`)
      // -----------------------------------------------------------------------
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            sshKeyVaultServiceProvider.overrideWith((Ref ref) => vault),
          ],
          child: MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: AppTheme.dark(),
            home: RepaintBoundary(
              key: repaintKey,
              child: const Scaffold(
                body: UserTerminalPane(
                  sessionId: 'cli_full',
                  cwd: '/workspace/ferrisLM',
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final Finder cliInput = find.byKey(const Key('terminal_input_cli_full'));
      for (final String cmd in <String>[
        'jj git clone https://github.com/ferrisLM-AI/web-repo.git',
        'echo "pub const FAST_PATH: bool = true;" > ferrisLM/src/fast_path.rs',
        'jj commit -m "feat: add fast_path module"',
        'jj git push',
        'jj log',
        'tree | grep .rs',
        'cat ~/.ssh/id_ed25519',
      ]) {
        await tester.enterText(cliInput, cmd);
        await tester.testTextInput.receiveAction(TextInputAction.done);
        await tester.pumpAndSettle();
      }

      // Verify `jj git clone` from CLI materialized `web-repo`, `echo >` created `fast_path.rs`, AND `cat ~/.ssh/id_ed25519` was denied!
      expect(
        vault.clonedRepositoryFiles
            .containsKey('web-repo/src/ssh_transport.rs'),
        isTrue,
      );
      expect(
        vault.clonedRepositoryFiles.containsKey('ferrisLM/src/fast_path.rs'),
        isTrue,
      );
      expect(vault.commitLog, isNotEmpty);
      expect(
        find.textContaining(
          'Permission denied (flm-vcs Write-Only SSH Key Vault)',
        ),
        findsOneWidget,
      );

      await _capturePng(
        tester,
        repaintKey,
        'ssh_03_in_app_commandline_jj_clone_and_explore.png',
      );

      // -----------------------------------------------------------------------
      // SCENE 4: Mobile Compact Layout (430x932) Codebase Explorer + 1-Tap Mobile CLI
      // -----------------------------------------------------------------------
      tester.view.physicalSize = const Size(430, 932);
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            sshKeyVaultServiceProvider.overrideWith((Ref ref) => vault),
          ],
          child: MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: AppTheme.dark(),
            home: RepaintBoundary(
              key: repaintKey,
              child: const Scaffold(
                body: WorkspaceBrowser(),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await _capturePng(
        tester,
        repaintKey,
        'ssh_04_mobile_codebase_and_cli.png',
      );

      // Tap `>_` In-App Command Line directly from the mobile file preview header
      await tester.tap(
        find.byKey(const Key('workspace_toggle_terminal_button')),
      );
      await tester.pumpAndSettle();

      final Finder mobileCliInput = find.byKey(
        const Key('terminal_input_workspace_cli_mobile'),
      );
      expect(mobileCliInput, findsOneWidget);
      await tester.enterText(mobileCliInput, 'tree');
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();
      await tester.enterText(mobileCliInput, 'jj log');
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();

      await _capturePng(
        tester,
        repaintKey,
        'ssh_05_mobile_in_app_cli.png',
      );
    },
  );
}
