import 'package:flutter/foundation.dart';

import 'ssh_vault_ffi_stub.dart'
    if (dart.library.io) 'ssh_vault_ffi_io.dart'
    if (dart.library.js_interop) 'ssh_vault_ffi_web.dart';
import 'ssh_vault_models.dart';

/// Pure coordinator dispatching strongly-typed FFI JSON requests to the Rust
/// `flm_ffi_ssh_vault_dispatch` subsystem in `crates/flm-ffi` and `crates/flm-vcs`.
class SshVaultFfiDispatchCoordinator {
  const SshVaultFfiDispatchCoordinator();

  /// Sets the active Git / Jujutsu transport mode in the Rust workspace vault.
  GitSshTransportMode? setTransportMode({
    required String workspaceRootKey,
    required GitSshTransportMode targetMode,
  }) {
    final Map<String, dynamic> resp = dispatchRustSshVaultJson(
      <String, dynamic>{
        'op': 'set_transport_mode',
        'workspace_root': workspaceRootKey,
        'mode': targetMode.wireName,
      },
    );
    if (resp['ok'] == true && resp['transport_mode'] is String) {
      return GitSshTransportMode.fromWireName(
        resp['transport_mode'] as String,
      );
    }
    return null;
  }

  /// Imports an existing OpenSSH, PKCS#8, RSA, or EC private key PEM into the vault.
  SshVaultOperationOutcome importPrivateKey({
    required String workspaceRootKey,
    required String label,
    required String privateKeyPem,
    String? publicKeyOpenSsh,
    required List<String> effectiveHosts,
  }) {
    final Map<String, dynamic> resp = dispatchRustSshVaultJson(
      <String, dynamic>{
        'op': 'import_private_key',
        'workspace_root': workspaceRootKey,
        'label': label,
        'private_key_pem': privateKeyPem,
        'public_key_openssh': publicKeyOpenSsh,
        'allowed_hosts': effectiveHosts,
      },
    );
    if (resp['ok'] != true || resp['descriptor'] == null) {
      return SshVaultOperationFailure(
        reason: (resp['error'] as String?) ?? 'SSH private key import failed.',
      );
    }
    final SshKeyPublicDescriptor descriptor = SshKeyPublicDescriptor.fromJson(
      resp['descriptor'] as Map<String, dynamic>,
    );
    return SshVaultOperationSuccess(
      descriptor: descriptor,
      statusMessage: (resp['status_message'] as String?) ??
          'SSH key imported successfully.',
    );
  }

  /// Generates a new hardware-sealed Ed25519 keypair in the vault.
  SshVaultOperationOutcome generateEd25519Keypair({
    required String workspaceRootKey,
    required String label,
    required List<String> effectiveHosts,
    Uint8List? deterministicSeed32,
  }) {
    if (deterministicSeed32 != null && deterministicSeed32.length != 32) {
      throw ArgumentError.value(
        deterministicSeed32.length,
        'deterministicSeed32',
        'Ed25519 deterministic seed must be exactly 32 bytes.',
      );
    }
    String? seedHex;
    if (deterministicSeed32 != null) {
      final StringBuffer sb = StringBuffer();
      for (int i = 0; i < 32; i++) {
        sb.write(deterministicSeed32[i].toRadixString(16).padLeft(2, '0'));
      }
      seedHex = sb.toString();
    }
    final Map<String, dynamic> resp = dispatchRustSshVaultJson(
      <String, dynamic>{
        'op': 'generate_ed25519',
        'workspace_root': workspaceRootKey,
        'label': label.trim().isEmpty ? 'ferrisLM App Key' : label.trim(),
        'allowed_hosts': effectiveHosts,
        'seed_hex': seedHex,
      },
    );
    if (resp['ok'] != true || resp['descriptor'] == null) {
      return SshVaultOperationFailure(
        reason: (resp['error'] as String?) ?? 'Ed25519 key generation failed.',
      );
    }
    final SshKeyPublicDescriptor descriptor = SshKeyPublicDescriptor.fromJson(
      resp['descriptor'] as Map<String, dynamic>,
    );
    return SshVaultOperationSuccess(
      descriptor: descriptor,
      statusMessage: (resp['status_message'] as String?) ??
          'Ed25519 keypair generated successfully.',
    );
  }

  /// Clones a remote Git or Jujutsu repository.
  Map<String, dynamic> clone({
    required String workspaceRootKey,
    required String rawUrl,
    required bool isWeb,
    required bool isMobile,
  }) {
    return dispatchRustSshVaultJson(
      <String, dynamic>{
        'op': 'clone',
        'workspace_root': workspaceRootKey,
        'url': rawUrl,
        'is_web': isWeb,
        'is_mobile': isMobile,
      },
    );
  }

  /// Pushes commits to a remote Git or Jujutsu repository.
  Map<String, dynamic> push({
    required String workspaceRootKey,
    required String targetUrl,
    required bool isWeb,
    required bool isMobile,
    required String headChangeId,
    required String headCommitId,
  }) {
    return dispatchRustSshVaultJson(
      <String, dynamic>{
        'op': 'push',
        'workspace_root': workspaceRootKey,
        'url': targetUrl,
        'is_web': isWeb,
        'is_mobile': isMobile,
        'head_change_id': headChangeId,
        'head_commit_id': headCommitId,
      },
    );
  }

  /// Records a commit into the revision DAG log.
  Map<String, dynamic> recordCommit({
    required String workspaceRootKey,
    required String message,
    required int seq,
  }) {
    return dispatchRustSshVaultJson(
      <String, dynamic>{
        'op': 'record_commit',
        'workspace_root': workspaceRootKey,
        'message': message,
        'seq': seq,
      },
    );
  }

  /// Deletes a key from the vault by ID.
  void deleteKey({
    required String workspaceRootKey,
    required String keyId,
  }) {
    dispatchRustSshVaultJson(
      <String, dynamic>{
        'op': 'delete_key',
        'workspace_root': workspaceRootKey,
        'key_id': keyId,
      },
    );
  }
}
