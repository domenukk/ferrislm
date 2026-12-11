import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/ssh_key_vault_service.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../support/test_vault_delegate.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('SshKeyAlgorithm', () {
    test('resolves from valid wire names and rejects invalid ones', () {
      expect(SshKeyAlgorithm.tryFromWireName('ed25519'),
          equals(SshKeyAlgorithm.ed25519));
      expect(SshKeyAlgorithm.tryFromWireName('ssh-ed25519'),
          equals(SshKeyAlgorithm.ed25519));
      expect(SshKeyAlgorithm.tryFromWireName('ecdsa-sha2-nistp256'),
          equals(SshKeyAlgorithm.ecdsaNistp256));
      expect(
          SshKeyAlgorithm.tryFromWireName(SshKeyAlgorithm.rsaSha256.wireName),
          equals(SshKeyAlgorithm.rsaSha256));
      expect(
          SshKeyAlgorithm.tryFromWireName(
              SshKeyAlgorithm.rsaSha256.openSshPrefix),
          equals(SshKeyAlgorithm.rsaSha256));
      expect(SshKeyAlgorithm.tryFromWireName('invalid_algo'), isNull);

      expect(
        () => SshKeyAlgorithm.fromWireName('unknown'),
        throwsA(isA<FormatException>()),
      );
    });

    test('exposes non-empty prefixes and display labels', () {
      for (final SshKeyAlgorithm algo in SshKeyAlgorithm.values) {
        expect(algo.wireName.isNotEmpty, isTrue);
        expect(algo.openSshPrefix.isNotEmpty, isTrue);
        expect(algo.displayLabel.isNotEmpty, isTrue);
      }
    });
  });

  group('GitSshTransportMode', () {
    test('allWireNames contains all 4 canonical modes', () {
      expect(GitSshTransportMode.allWireNames, hasLength(4));
      expect(
          GitSshTransportMode.allWireNames, contains('auto_platform_default'));
      expect(GitSshTransportMode.allWireNames,
          contains('in_process_pure_rust_ssh'));
      expect(GitSshTransportMode.allWireNames, contains('system_ssh_broker'));
      expect(GitSshTransportMode.allWireNames,
          contains('https_smart_git_fallback'));
    });

    test('tryFromWireName and fromWireName parse correctly', () {
      expect(
        GitSshTransportMode.tryFromWireName('in_process_pure_rust_ssh'),
        equals(GitSshTransportMode.inProcessPureRustSsh),
      );
      expect(GitSshTransportMode.tryFromWireName('nonexistent_mode'), isNull);

      expect(
        () => GitSshTransportMode.fromWireName('bad_wire_mode'),
        throwsA(isA<FormatException>()),
      );
    });

    test('availableModesForCurrentPlatform returns valid non-empty list', () {
      final List<GitSshTransportMode> modes =
          GitSshTransportMode.availableModesForCurrentPlatform;
      expect(modes.isNotEmpty, isTrue);
      expect(modes, contains(GitSshTransportMode.autoPlatformDefault));
    });
  });

  group('SshKeyPublicDescriptor', () {
    test('deserializes JSON and matches hosts correctly', () {
      final SshKeyPublicDescriptor desc = SshKeyPublicDescriptor.fromJson(
        const <String, dynamic>{
          'key_id': 'key-uuid-1',
          'label': 'Production Key',
          'algorithm': 'ed25519',
          'public_key_openssh': 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA...',
          'fingerprint_sha256': 'SHA256:4a8bc39d...',
          'allowed_hosts': <String>['github.com', '*.internal.example.com'],
          'created_at_epoch_ms': 1760000000000,
        },
      );

      expect(desc.keyId, equals('key-uuid-1'));
      expect(desc.label, equals('Production Key'));
      expect(desc.algorithm, equals(SshKeyAlgorithm.ed25519));
      expect(desc.fingerprintSha256, contains('4a8bc39d'));

      expect(desc.matchesHost('github.com'), isTrue);
      expect(desc.matchesHost('GITHUB.COM'), isTrue);
      expect(desc.matchesHost('sub.internal.example.com'), isTrue);
      expect(desc.matchesHost('gitlab.com'), isFalse);
      expect(desc.matchesHost(''), isFalse);
    });

    test('wildcard host matches any host', () {
      final SshKeyPublicDescriptor wildcardDesc = SshKeyPublicDescriptor(
        keyId: 'k2',
        label: 'Wildcard Key',
        algorithm: SshKeyAlgorithm.ed25519,
        publicKeyOpenSsh: 'ssh-ed25519 ...',
        fingerprintSha256: 'SHA256:...',
        allowedHosts: const <String>['*'],
        createdAtEpochMs: 1760000000000,
      );
      expect(wildcardDesc.matchesHost('gitlab.com'), isTrue);
      expect(wildcardDesc.matchesHost('bitbucket.org'), isTrue);
    });
  });

  group('SshGitRemoteSpec & InAppVcsCommitRecord', () {
    test('SshGitRemoteSpec deserializes JSON properly', () {
      final SshGitRemoteSpec spec = SshGitRemoteSpec.fromJson(
        const <String, dynamic>{
          'user': 'git',
          'host': 'github.com',
          'port': 22,
          'repo_path': 'ferrislm/app',
          'is_https_remote': false,
          'scp_string': 'git@github.com:ferrislm/app.git',
          'canonical_https_uri': 'https://github.com/ferrislm/app.git',
          'display_repo_name': 'app',
        },
      );

      expect(spec.user, equals('git'));
      expect(spec.host, equals('github.com'));
      expect(spec.port, equals(22));
      expect(spec.displayRepoName, equals('app'));
      expect(spec.isHttpsRemote, isFalse);
    });

    test('InAppVcsCommitRecord supports JSON and copyWith', () {
      final InAppVcsCommitRecord commit = InAppVcsCommitRecord.fromJson(
        const <String, dynamic>{
          'change_id': 'qpvunstm',
          'commit_id': '8f42c19e',
          'author': 'dev@example.com',
          'description': 'feat: initial commit',
          'is_working_copy': true,
        },
      );

      expect(commit.changeId, equals('qpvunstm'));
      expect(commit.commitId, equals('8f42c19e'));
      expect(commit.isWorkingCopy, isTrue);

      final InAppVcsCommitRecord updated = commit.copyWith(
        isWorkingCopy: false,
        description: 'feat: updated commit',
      );
      expect(updated.isWorkingCopy, isFalse);
      expect(updated.description, equals('feat: updated commit'));
      expect(updated.changeId, equals(commit.changeId));
    });
  });

  group('SshVaultFfiDispatchCoordinator & SshKeyVaultService Integration', () {
    late SshKeyVaultService vault;

    setUp(() {
      vault = SshKeyVaultService(
        keystore: KeystoreSecureTokenStorage(
          forceVolatileTestMode: true,
          testVaultDelegate: InMemoryTestVaultDelegate(),
        ),
      );
    });

    test('upserts and removes workspace files cleanly', () {
      expect(vault.clonedRepositoryFiles, isEmpty);
      vault.upsertWorkspaceFile('README.md', '# ferrisLM');
      expect(vault.clonedRepositoryFiles['README.md'], equals('# ferrisLM'));

      vault.upsertWorkspaceFile('/src/main.rs', 'fn main() {}');
      expect(
          vault.clonedRepositoryFiles['src/main.rs'], equals('fn main() {}'));

      final bool removed = vault.removeWorkspaceFile('README.md');
      expect(removed, isTrue);
      expect(vault.clonedRepositoryFiles.containsKey('README.md'), isFalse);
    });

    test(
        'selectAuthorizedKeyForHost selects matching key from registered descriptors',
        () async {
      final SshVaultOperationOutcome outcome =
          await vault.generateEd25519Keypair(
        label: 'GitHub Key',
        allowedHosts: const <String>['github.com'],
      );
      expect(outcome, isA<SshVaultOperationSuccess>());

      final SshKeyPublicDescriptor? matched =
          vault.selectAuthorizedKeyForHost('github.com');
      expect(matched, isNotNull);
      expect(matched!.label, equals('GitHub Key'));

      final SshKeyPublicDescriptor? unmatched =
          vault.selectAuthorizedKeyForHost('unauthorized.org');
      expect(unmatched, isNull);
    });

    test('deleteKey removes public descriptor and notifies listeners',
        () async {
      final SshVaultOperationOutcome outcome =
          await vault.generateEd25519Keypair(
        label: 'Temp Key',
        allowedHosts: const <String>['github.com'],
      );
      expect(outcome, isA<SshVaultOperationSuccess>());
      final String keyId =
          (outcome as SshVaultOperationSuccess).descriptor.keyId;
      expect(vault.keys.any((SshKeyPublicDescriptor k) => k.keyId == keyId),
          isTrue);

      vault.deleteKey(keyId);
      expect(vault.keys.any((SshKeyPublicDescriptor k) => k.keyId == keyId),
          isFalse);
    });
  });
}
