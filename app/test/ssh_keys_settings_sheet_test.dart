import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/ssh_key_vault_service.dart';
import 'support/test_vault_delegate.dart';
import 'package:ferrislm_app/src/features/settings/ssh_keys_settings_sheet.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

/// Builds a valid OpenSSH `ssh-ed25519` private key PEM from the public
/// IETF RFC 8032 §7.1 Test Vector #1 (non-secret test fixture) so Rust
/// `SshKeyVault::import_private_key` verifies seed-to-public-key derivation.
String _buildRfc8032TestVector1OpenSshPem(
    {String comment = 'workstation@test'}) {
  final Uint8List seed32 = Uint8List.fromList(const <int>[
    0x9d,
    0x61,
    0xb1,
    0x9d,
    0xef,
    0xfd,
    0x5a,
    0x60,
    0xba,
    0x84,
    0x4a,
    0xf4,
    0x92,
    0xec,
    0x2c,
    0xc4,
    0x44,
    0x49,
    0xc5,
    0x69,
    0x7b,
    0x32,
    0x69,
    0x19,
    0x70,
    0x3b,
    0xac,
    0x03,
    0x1c,
    0xae,
    0x7f,
    0x60,
  ]);
  final Uint8List pub32 = Uint8List.fromList(const <int>[
    0xd7,
    0x5a,
    0x98,
    0x01,
    0x82,
    0xb1,
    0x0a,
    0xb7,
    0xd5,
    0x4b,
    0xfe,
    0xd3,
    0xc9,
    0x64,
    0x07,
    0x3a,
    0x0e,
    0xe1,
    0x72,
    0xf3,
    0xda,
    0xa6,
    0x23,
    0x25,
    0xaf,
    0x02,
    0x1a,
    0x68,
    0xf7,
    0x07,
    0x51,
    0x1a,
  ]);
  void writeSshBytes(BytesBuilder out, List<int> data) {
    final ByteData len = ByteData(4)..setUint32(0, data.length, Endian.big);
    out.add(len.buffer.asUint8List());
    out.add(data);
  }

  final BytesBuilder pubWire = BytesBuilder();
  writeSshBytes(pubWire, utf8.encode('ssh-ed25519'));
  writeSshBytes(pubWire, pub32);

  final BytesBuilder privBlob = BytesBuilder();
  final ByteData check = ByteData(4)..setUint32(0, 0x5a5a3333, Endian.big);
  final Uint8List checkBytes = check.buffer.asUint8List();
  privBlob.add(checkBytes);
  privBlob.add(checkBytes);
  writeSshBytes(privBlob, utf8.encode('ssh-ed25519'));
  writeSshBytes(privBlob, pub32);
  writeSshBytes(privBlob, <int>[...seed32, ...pub32]);
  writeSshBytes(privBlob, utf8.encode(comment));
  final int rem = privBlob.length % 8;
  if (rem != 0) {
    final int padLen = 8 - rem;
    for (int i = 1; i <= padLen; i++) {
      privBlob.addByte(i);
    }
  }

  final BytesBuilder blob = BytesBuilder();
  blob.add(utf8.encode('openssh-key-v1\x00'));
  writeSshBytes(blob, utf8.encode('none'));
  writeSshBytes(blob, utf8.encode('none'));
  writeSshBytes(blob, const <int>[]);
  final ByteData numKeys = ByteData(4)..setUint32(0, 1, Endian.big);
  blob.add(numKeys.buffer.asUint8List());
  writeSshBytes(blob, pubWire.toBytes());
  writeSshBytes(blob, privBlob.toBytes());

  final String encoded = base64Encode(blob.toBytes());
  final StringBuffer pem =
      StringBuffer('-----BEGIN OPENSSH PRIVATE KEY-----\n');
  for (int i = 0; i < encoded.length; i += 70) {
    final int end = (i + 70 < encoded.length) ? i + 70 : encoded.length;
    pem.writeln(encoded.substring(i, end));
  }
  pem.write('-----END OPENSSH PRIVATE KEY-----\n');
  return pem.toString();
}

class _HermeticLocalCloneCoordinator extends SshVaultFfiDispatchCoordinator {
  const _HermeticLocalCloneCoordinator(this.sourceRoot);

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
      File('${repoDir.path}/README.md')
          .writeAsStringSync('# $repoName\nHermetic test repository.\n');
      return super.clone(
        workspaceRootKey: workspaceRootKey,
        rawUrl: 'file://${repoDir.path}',
        isWeb: isWeb,
        isMobile: isMobile,
      );
    }
    return super.clone(
      workspaceRootKey: workspaceRootKey,
      rawUrl: rawUrl,
      isWeb: isWeb,
      isMobile: isMobile,
    );
  }
}

void main() {
  testWidgets(
    'SshKeysSettingsSheet imports private key (write-only), generates Ed25519 key, configures transport mode, and clones SSH & HTTPS repos into workspace',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1200, 1800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      final Directory tempSourceRoot =
          Directory.systemTemp.createTempSync('flm_ssh_sheet_test_');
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
        coordinator: _HermeticLocalCloneCoordinator(tempSourceRoot),
      );

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            sshKeyVaultServiceProvider.overrideWith((Ref ref) => vault),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: SshKeysSettingsSheet(),
              ),
            ),
          ),
        ),
      );

      expect(vault.keys, isEmpty);
      expect(
        find.textContaining('No in-app key matches "github.com" yet'),
        findsOneWidget,
      );

      // 1. Tap "Generate Ed25519 Key" in the app UI
      await tester.tap(find.byKey(const Key('ssh_generate_ed25519_button')));
      await tester.pumpAndSettle();

      expect(vault.keys.length, 1);
      final SshKeyPublicDescriptor generated = vault.keys.first;
      expect(generated.publicKeyOpenSsh, startsWith('ssh-ed25519 '));
      expect(generated.fingerprintSha256, startsWith('SHA256:'));
      expect(
        find.textContaining('Ready to clone "ferrisLM"'),
        findsOneWidget,
      );

      // 2. Execute in-app `jj git clone git@github.com:ferrisLM-AI/ferrisLM.git`
      await tester.tap(find.byKey(const Key('ssh_execute_clone_button')));
      await tester.pumpAndSettle();

      expect(
        vault.clonedRepositoryFiles.containsKey('ferrisLM/README.md'),
        isTrue,
      );

      // 3. Also test HTTPS Smart-Git clone (`https://github.com/ferrisLM-AI/web-repo.git`)
      await tester.enterText(
        find.byKey(const Key('ssh_clone_url_preview_field')),
        'https://github.com/ferrisLM-AI/web-repo.git',
      );
      await tester.pumpAndSettle();
      expect(
        find.textContaining('Ready to clone "web-repo" via Smart-HTTPS PACKv2'),
        findsOneWidget,
      );
      await tester.tap(find.byKey(const Key('ssh_execute_clone_button')));
      await tester.pumpAndSettle();
      expect(
        vault.clonedRepositoryFiles.containsKey('web-repo/README.md'),
        isTrue,
      );

      // 4. Reject a truncated OpenSSH PEM without silent fallback, then import
      // a valid Ed25519 keypair (RFC 8032 §7.1 TV #1) and verify the PEM field clears on save.
      await tester.enterText(
        find.byKey(const Key('ssh_key_label_field')),
        'Workstation Key',
      );
      await tester.enterText(
        find.byKey(const Key('ssh_private_key_pem_field')),
        '-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAABG5vbmU=\n-----END OPENSSH PRIVATE KEY-----',
      );
      await tester.tap(
        find.byKey(const Key('ssh_import_private_key_button')),
      );
      await tester.pumpAndSettle();
      expect(vault.keys.length, 1);

      await tester.enterText(
        find.byKey(const Key('ssh_private_key_pem_field')),
        _buildRfc8032TestVector1OpenSshPem(),
      );
      await tester.tap(
        find.byKey(const Key('ssh_import_private_key_button')),
      );
      await tester.pumpAndSettle();

      expect(vault.keys.length, 2);
      final TextField pemField = tester.widget<TextField>(
        find.byKey(const Key('ssh_private_key_pem_field')),
      );
      expect(pemField.controller?.text, isEmpty);

      // 5. Verify canonical transport mode parsing & synonym rejection
      for (final String canonical in GitSshTransportMode.allWireNames) {
        expect(GitSshTransportMode.fromWireName(canonical).wireName, canonical);
      }
      for (final String synonym in <String>[
        'rust',
        'host',
        'https',
        'auto',
        ''
      ]) {
        expect(GitSshTransportMode.tryFromWireName(synonym), isNull);
        expect(
          () => GitSshTransportMode.fromWireName(synonym),
          throwsA(isA<FormatException>()),
        );
      }

      // 6. Verify fail-loud SshCloneException on invalid URL or unauthorized host
      expect(
        () => vault.executeInAppGitOrJjClone('not-a-valid-git-url'),
        throwsA(isA<SshCloneException>()),
      );
      expect(
        () => vault.executeInAppGitOrJjClone(
            'git@unauthorized.example.com:org/repo.git'),
        throwsA(isA<SshCloneException>()),
      );
    },
  );
}
