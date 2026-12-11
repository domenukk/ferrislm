import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../utils/platform_utils.dart';
import 'secure_token_storage.dart';
import 'ssh_vault_ffi_dispatch_coordinator.dart';
import 'ssh_vault_models.dart';

export 'ssh_vault_ffi_dispatch_coordinator.dart';
export 'ssh_vault_models.dart';

/// Keystore extension exposing `writeSecret`, `readSecret`, and `deleteSecret`
/// aliases over [KeystoreSecureTokenStorage]'s encrypted custom secret vault.
extension SshKeyVaultKeystoreExt on KeystoreSecureTokenStorage {
  Future<void> writeSecret(String wireKey, String secret) =>
      writeCustomSecret(wireKey, secret);

  Future<String?> readSecret(String wireKey) => readCustomSecret(wireKey);

  Future<void> deleteSecret(String wireKey) => deleteCustomSecret(wireKey);
}

/// Thin UI/FFI shell for the write-only SSH key vault (`crates/flm-vcs` + `crates/flm-box`).
///
/// All Ed25519 cryptography (`ring::signature::Ed25519KeyPair`), OpenSSH wire format encoding,
/// `SSH-2.0-flm_vcs_1.0` handshakes, URL parsing, and `PACKv2` unpacking live in Rust.
class SshKeyVaultService extends ChangeNotifier {
  static const String defaultVaultRootKey = '/workspace/default_ssh_vault';
  static const String sshKeySecretPrefix = 'ssh_key_';

  SshKeyVaultService({
    KeystoreSecureTokenStorage? keystore,
    String? localWorkspacePath,
    SshVaultFfiDispatchCoordinator coordinator =
        const SshVaultFfiDispatchCoordinator(),
  })  : _keystore = keystore ??
            KeystoreSecureTokenStorage(
              forceVolatileTestMode: PlatformUtils.isTestEnvironment,
            ),
        _localWorkspacePath = localWorkspacePath,
        _coordinator = coordinator,
        _vaultRootKey =
            (localWorkspacePath != null && localWorkspacePath.trim().isNotEmpty)
                ? localWorkspacePath.trim()
                : defaultVaultRootKey;

  final KeystoreSecureTokenStorage _keystore;
  final String? _localWorkspacePath;
  final String _vaultRootKey;
  final SshVaultFfiDispatchCoordinator _coordinator;

  final List<SshKeyPublicDescriptor> _publicDescriptors =
      <SshKeyPublicDescriptor>[];
  final Map<String, String> _clonedRepositoryFiles = <String, String>{};
  GitSshTransportMode _configuredTransportMode =
      GitSshTransportMode.autoPlatformDefault;
  String _lastClonedRemoteUrl = '';
  final List<InAppVcsCommitRecord> _commitLog = <InAppVcsCommitRecord>[];

  StorageSecurityMode get securityMode => _keystore.securityMode;
  String? get localWorkspacePath => _localWorkspacePath;

  Map<String, String> get clonedRepositoryFiles =>
      Map<String, String>.unmodifiable(_clonedRepositoryFiles);

  Map<String, String> get workspaceFiles => clonedRepositoryFiles;

  GitSshTransportMode get configuredTransportMode => _configuredTransportMode;

  GitSshTransportMode get effectiveTransportMode =>
      _configuredTransportMode.resolveForCurrentPlatform(
        hasInAppPrivateKey: _publicDescriptors.isNotEmpty,
      );

  List<SshKeyPublicDescriptor> get keys =>
      List<SshKeyPublicDescriptor>.unmodifiable(_publicDescriptors);

  List<InAppVcsCommitRecord> get commitLog =>
      List<InAppVcsCommitRecord>.unmodifiable(_commitLog);

  void setTransportMode(GitSshTransportMode mode) {
    final GitSshTransportMode targetMode;
    if (kIsWeb && mode != GitSshTransportMode.httpsSmartGitFallback) {
      targetMode = GitSshTransportMode.httpsSmartGitFallback;
    } else if (GitSshTransportMode.isMobilePlatform &&
        mode == GitSshTransportMode.systemSshBroker) {
      targetMode = GitSshTransportMode.inProcessPureRustSsh;
    } else {
      targetMode = mode;
    }

    final GitSshTransportMode? resolved = _coordinator.setTransportMode(
      workspaceRootKey: _vaultRootKey,
      targetMode: targetMode,
    );
    _configuredTransportMode = resolved ?? targetMode;
    notifyListeners();
  }

  Future<SshVaultOperationOutcome> importPrivateKey({
    required String label,
    required String privateKeyPem,
    String? publicKeyOpenSsh,
    List<String>? allowedHosts,
  }) async {
    final List<String> effectiveHosts =
        allowedHosts ?? <String>[SshVaultConstants.defaultGitHubHost];

    final SshVaultOperationOutcome outcome = _coordinator.importPrivateKey(
      workspaceRootKey: _vaultRootKey,
      label: label,
      privateKeyPem: privateKeyPem,
      publicKeyOpenSsh: publicKeyOpenSsh,
      effectiveHosts: effectiveHosts,
    );

    if (outcome is SshVaultOperationSuccess) {
      final SshKeyPublicDescriptor descriptor = outcome.descriptor;
      final String normalizedPem = privateKeyPem.trim();
      await _keystore.writeSecret(
        '$sshKeySecretPrefix${descriptor.keyId}',
        normalizedPem,
      );
      _publicDescriptors.removeWhere(
        (SshKeyPublicDescriptor existing) => existing.keyId == descriptor.keyId,
      );
      _publicDescriptors.add(descriptor);
      notifyListeners();
    }
    return outcome;
  }

  Future<SshVaultOperationOutcome> generateEd25519Keypair({
    required String label,
    Uint8List? deterministicSeed32,
    List<String>? allowedHosts,
  }) async {
    final List<String> effectiveHosts =
        allowedHosts ?? <String>[SshVaultConstants.defaultGitHubHost];

    final SshVaultOperationOutcome outcome =
        _coordinator.generateEd25519Keypair(
      workspaceRootKey: _vaultRootKey,
      label: label,
      effectiveHosts: effectiveHosts,
      deterministicSeed32: deterministicSeed32,
    );

    if (outcome is SshVaultOperationSuccess) {
      final SshKeyPublicDescriptor descriptor = outcome.descriptor;
      final String vaultKeyHandle = jsonEncode(<String, Object?>{
        'key_id': descriptor.keyId,
        'label': descriptor.label,
        'algorithm': descriptor.algorithm.wireName,
        'fingerprint_sha256': descriptor.fingerprintSha256,
        'public_key_openssh': descriptor.publicKeyOpenSsh,
        'allowed_hosts': descriptor.allowedHosts,
        'created_at_epoch_ms': descriptor.createdAtEpochMs,
        'rust_vault_root': _vaultRootKey,
      });
      await _keystore.writeSecret(
        '$sshKeySecretPrefix${descriptor.keyId}',
        vaultKeyHandle,
      );
      _publicDescriptors.removeWhere(
        (SshKeyPublicDescriptor existing) => existing.keyId == descriptor.keyId,
      );
      _publicDescriptors.add(descriptor);
      notifyListeners();
    }
    return outcome;
  }

  /// Executes an in-app `jj git clone` / `git clone` via Rust `flm-vcs`.
  /// Throws [SshCloneException] on invalid URL, unauthorized host, or unreachable remote.
  InAppGitCloneOutcome executeInAppGitOrJjClone(String rawUrl) {
    final Map<String, dynamic> resp = _coordinator.clone(
      workspaceRootKey: _vaultRootKey,
      rawUrl: rawUrl,
      isWeb: kIsWeb,
      isMobile: GitSshTransportMode.isMobilePlatform,
    );
    final GitSshTransportMode modeAttempted = resp['transport_mode'] is String
        ? GitSshTransportMode.fromWireName(resp['transport_mode'] as String)
        : effectiveTransportMode;
    if (resp['ok'] != true) {
      throw SshCloneException(
        message: (resp['error'] as String?) ?? 'Clone failed.',
        transportModeAttempted: modeAttempted,
        remoteUrl: rawUrl,
      );
    }
    final Map<String, dynamic> rawFiles =
        (resp['materialized_files'] as Map<String, dynamic>?) ??
            const <String, dynamic>{};
    final Map<String, String> files = <String, String>{
      for (final MapEntry<String, dynamic> entry in rawFiles.entries)
        entry.key: entry.value.toString(),
    };
    _clonedRepositoryFiles
      ..clear()
      ..addAll(files);
    _lastClonedRemoteUrl = (resp['scp_string'] as String?) ?? rawUrl;

    if (resp['commit_record'] is Map<String, dynamic>) {
      final InAppVcsCommitRecord record = InAppVcsCommitRecord.fromJson(
        resp['commit_record'] as Map<String, dynamic>,
      );
      _commitLog.insert(0, record);
      for (int i = 1; i < _commitLog.length; i++) {
        _commitLog[i] = _commitLog[i].copyWith(isWorkingCopy: false);
      }
    }
    notifyListeners();

    return InAppGitCloneOutcome(
      succeeded: true,
      repoName: resp['repo_name'] as String,
      transportModeUsed: modeAttempted,
      statusMessage: resp['status_message'] as String,
      materializedFiles: files,
      authenticatedKeyFingerprint:
          resp['authenticated_key_fingerprint'] as String?,
    );
  }

  Future<InAppGitCloneOutcome> executeSmartHttpCloneAsync(String rawUrl) async {
    return executeInAppGitOrJjClone(rawUrl);
  }

  InAppVcsCommitRecord recordCommit(String message) {
    final Map<String, dynamic> resp = _coordinator.recordCommit(
      workspaceRootKey: _vaultRootKey,
      message: message,
      seq: _commitLog.length,
    );
    if (resp['ok'] != true || resp['commit_record'] is! Map<String, dynamic>) {
      throw StateError(
        resp['error']?.toString() ?? 'Failed to record commit in VCS.',
      );
    }
    for (int i = 0; i < _commitLog.length; i++) {
      _commitLog[i] = _commitLog[i].copyWith(isWorkingCopy: false);
    }
    final InAppVcsCommitRecord record = InAppVcsCommitRecord.fromJson(
      resp['commit_record'] as Map<String, dynamic>,
    );
    _commitLog.insert(0, record);
    notifyListeners();
    return record;
  }

  void upsertWorkspaceFile(String path, String content) {
    final String clean = path.replaceFirst(RegExp(r'^/+'), '');
    _clonedRepositoryFiles[clean] = content;
    notifyListeners();
  }

  bool removeWorkspaceFile(String path) {
    final String clean = path.replaceFirst(RegExp(r'^/+'), '');
    final bool removed = _clonedRepositoryFiles.remove(clean) != null;
    if (removed) {
      notifyListeners();
    }
    return removed;
  }

  InAppGitCloneOutcome executeInAppGitOrJjPush({String? remoteUrl}) {
    final String targetUrl = (remoteUrl == null || remoteUrl.trim().isEmpty)
        ? _lastClonedRemoteUrl
        : remoteUrl.trim();
    final String headChangeId =
        _commitLog.isNotEmpty ? _commitLog.first.changeId : 'kkkkkkkk';
    final String headCommitId =
        _commitLog.isNotEmpty ? _commitLog.first.commitId : '00000000';
    final Map<String, dynamic> resp = _coordinator.push(
      workspaceRootKey: _vaultRootKey,
      targetUrl: targetUrl,
      isWeb: kIsWeb,
      isMobile: GitSshTransportMode.isMobilePlatform,
      headChangeId: headChangeId,
      headCommitId: headCommitId,
    );
    final GitSshTransportMode modeUsed = resp['transport_mode'] is String
        ? GitSshTransportMode.fromWireName(resp['transport_mode'] as String)
        : effectiveTransportMode;
    if (resp['ok'] != true || resp['status_message'] is! String) {
      throw StateError(
        resp['error']?.toString() ??
            resp['status_message']?.toString() ??
            'Failed to push commits to remote.',
      );
    }
    return InAppGitCloneOutcome(
      succeeded: true,
      repoName: (resp['repo_name'] as String?) ?? '',
      transportModeUsed: modeUsed,
      statusMessage: resp['status_message'] as String,
      materializedFiles: _clonedRepositoryFiles,
      authenticatedKeyFingerprint:
          resp['authenticated_key_fingerprint'] as String?,
    );
  }

  Future<void> deleteKey(String keyId) async {
    _coordinator.deleteKey(
      workspaceRootKey: _vaultRootKey,
      keyId: keyId,
    );
    _publicDescriptors.removeWhere(
      (SshKeyPublicDescriptor item) => item.keyId == keyId,
    );
    notifyListeners();
    await _keystore.deleteSecret('$sshKeySecretPrefix$keyId');
  }

  SshKeyPublicDescriptor? selectAuthorizedKeyForHost(String host) {
    final String cleanHost = host.trim().toLowerCase();
    if (cleanHost.isEmpty || cleanHost == '*' || cleanHost.startsWith('.')) {
      return null;
    }
    for (final SshKeyPublicDescriptor item in _publicDescriptors) {
      if (item.allowedHosts.any(
        (String h) => h.trim().toLowerCase() == cleanHost,
      )) {
        return item;
      }
    }
    for (final SshKeyPublicDescriptor item in _publicDescriptors) {
      if (item.matchesHost(host)) {
        return item;
      }
    }
    return null;
  }
}

final ChangeNotifierProvider<SshKeyVaultService> sshKeyVaultServiceProvider =
    ChangeNotifierProvider<SshKeyVaultService>((Ref ref) {
  return SshKeyVaultService();
});
