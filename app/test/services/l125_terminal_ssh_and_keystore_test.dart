import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge_io.dart'
    as md_bridge_io;
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/ssh_key_vault_service.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:ferrislm_app/src/rust/frb_generated.dart' show RustLib;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

Uint8List _hexToBytes(String hex) {
  final Uint8List out = Uint8List(hex.length ~/ 2);
  for (int i = 0; i < out.length; i++) {
    out[i] = int.parse(hex.substring(i * 2, i * 2 + 2), radix: 16);
  }
  return out;
}

String _bytesToHex(Uint8List bytes) {
  final StringBuffer sb = StringBuffer();
  for (final int b in bytes) {
    sb.write(b.toRadixString(16).padLeft(2, '0'));
  }
  return sb.toString();
}

Uint8List _extractEd25519Pub32FromOpenSshLine(String openSshLine) {
  final List<String> parts = openSshLine.trim().split(RegExp(r'\s+'));
  final Uint8List wire = base64.decode(parts[1]);
  final int typeLen =
      (wire[0] << 24) | (wire[1] << 16) | (wire[2] << 8) | wire[3];
  final int pubLenOffset = 4 + typeLen;
  final int pubLen = (wire[pubLenOffset] << 24) |
      (wire[pubLenOffset + 1] << 16) |
      (wire[pubLenOffset + 2] << 8) |
      wire[pubLenOffset + 3];
  return Uint8List.fromList(
    wire.sublist(pubLenOffset + 4, pubLenOffset + 4 + pubLen),
  );
}

void main() {
  setUpAll(() async {
    final extLib = resolveNativeFlmFfiExternalLibrary();
    expect(extLib, isNotNull);
    if (!RustLib.instance.initialized) {
      await RustLib.init(externalLibrary: extLib);
    }
  });
  group('L125.C.1 — SSH Vault Descriptor Shell & Clone Transport', () {
    test(
      'SshKeyVaultService.generateEd25519Keypair produces a valid OpenSSH ssh-ed25519 public key wire descriptor',
      () async {
        final Directory tempDir =
            Directory.systemTemp.createTempSync('l125_ssh_vault_');
        addTearDown(() {
          if (tempDir.existsSync()) {
            tempDir.deleteSync(recursive: true);
          }
        });

        final KeystoreSecureTokenStorage keystore = KeystoreSecureTokenStorage(
          vaultFilePath: '${tempDir.path}/vault.enc',
        );
        final SshKeyVaultService vault = SshKeyVaultService(keystore: keystore);

        final Uint8List seed = _hexToBytes(
          '4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb',
        );
        final SshVaultOperationOutcome outcome =
            await vault.generateEd25519Keypair(
          label: 'L125 Test Key',
          deterministicSeed32: seed,
          allowedHosts: const <String>['github.com'],
        );

        expect(outcome, isA<SshVaultOperationSuccess>());
        final SshKeyPublicDescriptor desc =
            (outcome as SshVaultOperationSuccess).descriptor;
        final Uint8List pub32 =
            _extractEd25519Pub32FromOpenSshLine(desc.publicKeyOpenSsh);

        expect(pub32.length, equals(32));
        expect(
          _bytesToHex(pub32),
          equals(
            '3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c',
          ),
        );
      },
    );

    test(
      'SshKeyVaultService.executeInAppGitOrJjClone throws SshCloneException on unreachable remote without fabricating fake files',
      () async {
        final SshKeyVaultService vault = SshKeyVaultService(
          keystore: KeystoreSecureTokenStorage(forceVolatileTestMode: true),
        );
        await vault.generateEd25519Keypair(
          label: 'GitHub Key',
          allowedHosts: const <String>['github.com'],
        );
        vault.setTransportMode(GitSshTransportMode.inProcessPureRustSsh);

        expect(
          () => vault.executeInAppGitOrJjClone(
            'git@github.com:nonexistent-org/unreachable-repo.git',
          ),
          throwsA(isA<SshCloneException>()),
        );
        expect(vault.clonedRepositoryFiles, isEmpty);
        expect(
          vault.clonedRepositoryFiles.containsKey(
            'unreachable-repo/src/ssh_transport.rs',
          ),
          isFalse,
        );

        await expectLater(
          () => vault.executeSmartHttpCloneAsync(
            'http://127.0.0.1:1/nonexistent-org/unreachable-repo.git',
          ),
          throwsA(isA<SshCloneException>()),
        );
      },
    );
  });

  group('L125.C.1 — KeystoreSecureTokenStorage Encrypted OS Vault Persistence',
      () {
    test(
      'KeystoreSecureTokenStorage defaults allowTestMemoryFallback to false and persists encrypted secrets across instances with 0600 permissions',
      () async {
        final Directory tempDir =
            Directory.systemTemp.createTempSync('l125_keystore_');
        addTearDown(() {
          if (tempDir.existsSync()) {
            tempDir.deleteSync(recursive: true);
          }
        });

        final String vaultPath = '${tempDir.path}/keystore_vault.enc';
        final Uint8List masterKey = Uint8List.fromList(
          List<int>.generate(32, (int i) => (i * 19 + 7) & 0xff),
        );

        final KeystoreSecureTokenStorage store1 = KeystoreSecureTokenStorage(
          customMasterKey: masterKey,
          vaultFilePath: vaultPath,
        );
        expect(store1.allowTestMemoryFallback, isFalse);
        expect(
          store1.securityMode,
          equals(StorageSecurityMode.encryptedKeystore),
        );

        await store1.writeToken(
          SecureTokenKey.hfBearerToken,
          'hf_live_secret_123',
        );
        await store1.writeCustomSecret('ssh_vault_pin', 'ed25519-secret-pin');

        final File vaultFile = File(vaultPath);
        expect(vaultFile.existsSync(), isTrue);
        final Uint8List onDiskBytes = vaultFile.readAsBytesSync();
        final String onDiskLatin1 = latin1.decode(onDiskBytes);
        expect(onDiskLatin1.contains('hf_live_secret_123'), isFalse);
        expect(onDiskLatin1.contains('ed25519-secret-pin'), isFalse);

        if (Platform.isLinux || Platform.isMacOS) {
          final FileStat stat = vaultFile.statSync();
          expect(stat.mode & 0x1ff, equals(0x180)); // 0600 octal = 0x180
        }

        // Re-instantiate with the same vault file and master key to verify persistence across restarts:
        final KeystoreSecureTokenStorage store2 = KeystoreSecureTokenStorage(
          customMasterKey: masterKey,
          vaultFilePath: vaultPath,
        );
        expect(
          await store2.readToken(SecureTokenKey.hfBearerToken),
          equals('hf_live_secret_123'),
        );
        expect(
          await store2.readCustomSecret('ssh_vault_pin'),
          equals('ed25519-secret-pin'),
        );
      },
    );
  });

  group('L125.B.1 — Native Markdown Bridge & Terminal Runner Real Execution',
      () {
    test(
      'rust_markdown_bridge_io exposes synchronous AST & syntax highlighting entrypoints',
      () {
        expect(md_bridge_io.parseMarkdownAstJson, isA<Function>());
        expect(md_bridge_io.parseMarkdownStreamingAstJson, isA<Function>());
        expect(md_bridge_io.highlightSourceFileJson, isA<Function>());
        expect(md_bridge_io.extractReaderMarkdownJson, isA<Function>());
      },
    );

    testWidgets(
      'UserTerminalPane fails loudly without canned qpvuntsm or Exit 0 (18ms) fallbacks and propagates Rust command errors',
      (WidgetTester tester) async {
        TerminalFrbBindings.active = TerminalFrbBindings(
          isInitialized: () => true,
          terminalOpen: ({required String kind}) async => 'l125-$kind-1',
          terminalExec: ({required String id, required String command}) async {
            if (command == 'jj diff') {
              return const TerminalCommandExecutionResult(
                stdout: 'Working copy is clean.',
                exitCode: 0,
                elapsedMs: 4,
                updatedCwd: '/workspace',
                engine: TerminalEngineKind.flmBox,
              );
            }
            if (command == 'jj status') {
              return const TerminalCommandExecutionResult(
                stdout: 'The working copy has no changes.',
                exitCode: 0,
                elapsedMs: 4,
                updatedCwd: '/workspace',
                engine: TerminalEngineKind.flmBox,
              );
            }
            return TerminalCommandExecutionResult(
              stdout: '',
              stderr: 'flm-sh: command not found: $command',
              exitCode: 127,
              elapsedMs: 2,
              updatedCwd: '/workspace',
              engine: TerminalEngineKind.flmBox,
            );
          },
          terminalWrite: ({required String id, required String input}) async =>
              '',
          terminalResize: ({
            required String id,
            required int cols,
            required int rows,
          }) async {},
          terminalStream: ({
            required String id,
            required BigInt sinceSeq,
          }) async =>
              const <String>[],
          terminalClose: ({required String id}) async {},
        );
        addTearDown(() async {
          await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
          TerminalFrbBindings.active = null;
        });

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 900,
                  height: 700,
                  child: UserTerminalPane(
                    sessionId: 'l125',
                    cwd: '/workspace',
                    initialEngine: TerminalEngineKind.flmBox,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder inputFinder = find.byKey(const Key('terminal_input_l125'));

        // 1. Run `jj diff` on clean workspace -> no hardcoded `crates/flm-vcs/src/ssh_transport.rs`
        await tester.enterText(inputFinder, 'jj diff');
        await tester.testTextInput.receiveAction(TextInputAction.done);
        await tester.pumpAndSettle();
        expect(
          find.textContaining('crates/flm-vcs/src/ssh_transport.rs'),
          findsNothing,
        );
        expect(
          find.textContaining('Working copy is clean'),
          findsOneWidget,
        );

        // 2. Run `jj status` on fresh workspace -> no hardcoded `qpvuntsm` or `dev@example.com`
        await tester.enterText(inputFinder, 'jj status');
        await tester.testTextInput.receiveAction(TextInputAction.done);
        await tester.pumpAndSettle();
        expect(find.textContaining('qpvuntsm'), findsNothing);
        expect(find.textContaining('dev@example.com'), findsNothing);

        // 3. Run an unknown command -> returns exit code 127 instead of `Exit 0 (18ms)`
        await tester.enterText(inputFinder, 'nonexistent_binary_xyz');
        await tester.testTextInput.receiveAction(TextInputAction.done);
        await tester.pumpAndSettle();
        expect(find.textContaining('Exit 0 (18ms)'), findsNothing);
        expect(
          find.textContaining(
              'flm-sh: command not found: nonexistent_binary_xyz'),
          findsOneWidget,
        );
      },
    );
  });
}
