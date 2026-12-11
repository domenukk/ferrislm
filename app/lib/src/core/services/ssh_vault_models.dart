import 'package:flutter/foundation.dart';

import 'ssh_vault_ffi_stub.dart'
    if (dart.library.io) 'ssh_vault_ffi_io.dart'
    if (dart.library.js_interop) 'ssh_vault_ffi_web.dart';

Map<String, dynamic>? _cachedRustSshSchema;

Map<String, dynamic> rustSshSchema() {
  return _cachedRustSshSchema ??= dispatchRustSshVaultJson(
    const <String, dynamic>{'op': 'schema'},
  );
}

Map<String, dynamic> rustAlgoDescriptorAt(int index) {
  final List<dynamic> list = rustSshSchema()['algorithms'] as List<dynamic>;
  return list[index] as Map<String, dynamic>;
}

Map<String, dynamic> rustTransportDescriptorAt(int index) {
  final List<dynamic> list =
      rustSshSchema()['transport_modes'] as List<dynamic>;
  return list[index] as Map<String, dynamic>;
}

/// Supported SSH public/private key algorithms.
///
/// All metadata (`wireName`, `openSshPrefix`, `displayLabel`) is sourced from
/// `flm_vcs::SshKeyAlgorithm::descriptors()` in `crates/flm-vcs/src/ssh.rs` via FFI.
enum SshKeyAlgorithm {
  ed25519,
  ecdsaNistp256,
  rsaSha256;

  String get wireName => rustAlgoDescriptorAt(index)['wire_name'] as String;

  String get openSshPrefix =>
      rustAlgoDescriptorAt(index)['openssh_prefix'] as String;

  String get displayLabel =>
      rustAlgoDescriptorAt(index)['display_label'] as String;

  /// Resolves an algorithm from its canonical wire name or OpenSSH prefix from Rust, or returns `null`.
  static SshKeyAlgorithm? tryFromWireName(String raw) {
    final String clean = raw.trim();
    for (final SshKeyAlgorithm candidate in SshKeyAlgorithm.values) {
      if (candidate.wireName == clean || candidate.openSshPrefix == clean) {
        return candidate;
      }
    }
    return null;
  }

  /// Resolves an algorithm from its canonical wire name or throws [FormatException] (no silent fallbacks).
  static SshKeyAlgorithm fromWireName(String raw) {
    final SshKeyAlgorithm? parsed = tryFromWireName(raw);
    if (parsed == null) {
      throw FormatException('Unsupported SSH key algorithm: "$raw"');
    }
    return parsed;
  }
}

/// Configurable Git/Jujutsu (`jj git clone`) SSH & HTTPS transport modes.
///
/// All metadata (`wireName`, `displayLabel`, `subtitle`) and platform resolution logic
/// come from `flm_config::GitSshTransportMode` in `crates/flm-config/src/ext_registry.rs` via FFI.
enum GitSshTransportMode {
  autoPlatformDefault,
  inProcessPureRustSsh,
  systemSshBroker,
  httpsSmartGitFallback;

  String get wireName =>
      rustTransportDescriptorAt(index)['wire_name'] as String;

  String get displayLabel =>
      rustTransportDescriptorAt(index)['display_label'] as String;

  String get subtitle => rustTransportDescriptorAt(index)['subtitle'] as String;

  /// All canonical wire names in declaration order from Rust.
  static List<String> get allWireNames => GitSshTransportMode.values
      .map((GitSshTransportMode m) => m.wireName)
      .toList(growable: false);

  /// Parses a canonical wire name, returning `null` on unknown or synonym values.
  static GitSshTransportMode? tryFromWireName(String raw) {
    final String clean = raw.trim();
    for (final GitSshTransportMode mode in GitSshTransportMode.values) {
      if (mode.wireName == clean) {
        return mode;
      }
    }
    return null;
  }

  /// Parses a canonical wire name or throws [FormatException] (no silent fallbacks or synonyms).
  static GitSshTransportMode fromWireName(String raw) {
    final GitSshTransportMode? parsed = tryFromWireName(raw);
    if (parsed == null) {
      throw FormatException(
        'Invalid GitSshTransportMode "$raw" (expected one of: ${allWireNames.join(", ")})',
      );
    }
    return parsed;
  }

  /// Returns `true` if the current runtime is a mobile OS sandbox (iOS or Android).
  static bool get isMobilePlatform =>
      !kIsWeb &&
      (defaultTargetPlatform == TargetPlatform.iOS ||
          defaultTargetPlatform == TargetPlatform.android);

  /// Returns `true` if out-of-sandbox `systemSshBroker` is supported on the current platform.
  static bool get isSystemSshSupportedOnPlatform =>
      !kIsWeb && !isMobilePlatform;

  /// Returns the selectable transport modes for the current platform.
  static List<GitSshTransportMode> get availableModesForCurrentPlatform {
    if (kIsWeb) {
      return const <GitSshTransportMode>[
        GitSshTransportMode.autoPlatformDefault,
        GitSshTransportMode.httpsSmartGitFallback,
      ];
    }
    if (isMobilePlatform) {
      return const <GitSshTransportMode>[
        GitSshTransportMode.autoPlatformDefault,
        GitSshTransportMode.inProcessPureRustSsh,
        GitSshTransportMode.httpsSmartGitFallback,
      ];
    }
    return GitSshTransportMode.values;
  }

  /// Resolves `autoPlatformDefault` to the effective transport mode in Rust (`flm_config::GitSshTransportMode::resolve_for_platform_with_key`).
  GitSshTransportMode resolveForCurrentPlatform({
    required bool hasInAppPrivateKey,
  }) {
    final Map<String, dynamic> resp = dispatchRustSshVaultJson(
      <String, dynamic>{
        'op': 'resolve_transport',
        'mode': wireName,
        'is_web': kIsWeb,
        'is_mobile': isMobilePlatform,
        'has_in_app_private_key': hasInAppPrivateKey,
      },
    );
    return GitSshTransportMode.fromWireName(
      resp['resolved_mode'] as String,
    );
  }
}

/// Centralized constants for the SSH Key Vault UI shell sourced from Rust `schema` FFI.
abstract final class SshVaultConstants {
  static String get defaultGitHubHost =>
      rustSshSchema()['default_github_host'] as String;
  static String get wildcardHost => rustSshSchema()['wildcard_host'] as String;
  static int get defaultSshPort =>
      (rustSshSchema()['default_ssh_port'] as num).toInt();

  static String get openSshPrivateKeyHeader =>
      (rustSshSchema()['pem_headers'] as Map<String, dynamic>)['openssh']
          as String;
  static String get pkcs8PrivateKeyHeader =>
      (rustSshSchema()['pem_headers'] as Map<String, dynamic>)['pkcs8']
          as String;
  static String get rsaPrivateKeyHeader =>
      (rustSshSchema()['pem_headers'] as Map<String, dynamic>)['rsa'] as String;
  static String get ecPrivateKeyHeader =>
      (rustSshSchema()['pem_headers'] as Map<String, dynamic>)['ec'] as String;

  static String get securityBannerTitle =>
      rustSshSchema()['security_banner_title'] as String;
  static String get securityBannerDescription =>
      rustSshSchema()['security_banner_description'] as String;
}

/// Public-only metadata for an imported or generated SSH key.
///
/// Deserialized directly from `flm_vcs::SshKeyMetadata` in `crates/flm-vcs/src/ssh.rs`.
@immutable
class SshKeyPublicDescriptor {
  const SshKeyPublicDescriptor({
    required this.keyId,
    required this.label,
    required this.algorithm,
    required this.publicKeyOpenSsh,
    required this.fingerprintSha256,
    required this.allowedHosts,
    required this.createdAtEpochMs,
  });

  factory SshKeyPublicDescriptor.fromJson(Map<String, dynamic> json) {
    final List<dynamic> rawHosts =
        (json['allowed_hosts'] as List<dynamic>?) ?? const <dynamic>[];
    return SshKeyPublicDescriptor(
      keyId: json['key_id'] as String,
      label: json['label'] as String,
      algorithm: SshKeyAlgorithm.fromWireName(json['algorithm'] as String),
      publicKeyOpenSsh: json['public_key_openssh'] as String,
      fingerprintSha256: json['fingerprint_sha256'] as String,
      allowedHosts: rawHosts.map((dynamic e) => e.toString()).toList(),
      createdAtEpochMs: (json['created_at_epoch_ms'] as num).toInt(),
    );
  }

  final String keyId;
  final String label;
  final SshKeyAlgorithm algorithm;
  final String publicKeyOpenSsh;
  final String fingerprintSha256;
  final List<String> allowedHosts;
  final int createdAtEpochMs;

  bool matchesHost(String candidateHost) {
    final String normalized = candidateHost.trim().toLowerCase();
    if (normalized.isEmpty || normalized == '*' || normalized.startsWith('.')) {
      return false;
    }
    for (final String pattern in allowedHosts) {
      final String p = pattern.trim().toLowerCase();
      if (p == SshVaultConstants.wildcardHost || p == normalized) {
        return true;
      }
      if (p.startsWith('*.') &&
          normalized.length > p.length - 1 &&
          normalized.endsWith(p.substring(1))) {
        return true;
      }
    }
    return false;
  }
}

/// Parsed SSH or HTTPS Git remote URL (`git@github.com:owner/repo.git`, `ssh://`, `https://`)
/// produced by `flm_vcs::SshGitRemoteUrl::parse_ssh_or_https` in Rust.
@immutable
class SshGitRemoteSpec {
  const SshGitRemoteSpec({
    required this.user,
    required this.host,
    required this.port,
    required this.repoPath,
    required this.scpString,
    required this.canonicalHttpsUri,
    required this.displayRepoName,
    this.isHttpsRemote = false,
  });

  factory SshGitRemoteSpec.fromJson(Map<String, dynamic> json) {
    return SshGitRemoteSpec(
      user: json['user'] as String,
      host: json['host'] as String,
      port: (json['port'] as num).toInt(),
      repoPath: json['repo_path'] as String,
      isHttpsRemote: json['is_https_remote'] as bool,
      scpString: json['scp_string'] as String,
      canonicalHttpsUri: json['canonical_https_uri'] as String,
      displayRepoName: json['display_repo_name'] as String,
    );
  }

  final String user;
  final String host;
  final int port;
  final String repoPath;
  final bool isHttpsRemote;
  final String scpString;
  final String canonicalHttpsUri;
  final String displayRepoName;

  static SshGitRemoteSpec? tryParse(String rawUrl) {
    final SshGitRemoteSpec? parsed = tryParseSshOrHttps(rawUrl);
    if (parsed == null || parsed.isHttpsRemote) {
      return null;
    }
    return parsed;
  }

  static SshGitRemoteSpec? tryParseSshOrHttps(String rawUrl) {
    final Map<String, dynamic> resp = dispatchRustSshVaultJson(
      <String, dynamic>{
        'op': 'parse_remote',
        'url': rawUrl,
      },
    );
    if (resp['ok'] != true || resp['spec'] == null) {
      return null;
    }
    return SshGitRemoteSpec.fromJson(resp['spec'] as Map<String, dynamic>);
  }
}

/// Outcome of an in-app `jj git clone` / `git clone` operation.
@immutable
class InAppGitCloneOutcome {
  const InAppGitCloneOutcome({
    required this.succeeded,
    required this.repoName,
    required this.transportModeUsed,
    required this.statusMessage,
    required this.materializedFiles,
    this.authenticatedKeyFingerprint,
  });

  final bool succeeded;
  final String repoName;
  final GitSshTransportMode transportModeUsed;
  final String statusMessage;
  final Map<String, String> materializedFiles;
  final String? authenticatedKeyFingerprint;
}

/// Typed exception thrown when an in-app SSH or Smart-HTTPS clone fails.
class SshCloneException implements Exception {
  const SshCloneException({
    required this.message,
    required this.transportModeAttempted,
    this.remoteUrl,
  });

  final String message;
  final GitSshTransportMode transportModeAttempted;
  final String? remoteUrl;

  @override
  String toString() =>
      'SshCloneException(${transportModeAttempted.wireName}): $message';
}

/// Immutable commit entry in the in-app Jujutsu / Git revision log.
@immutable
class InAppVcsCommitRecord {
  const InAppVcsCommitRecord({
    required this.changeId,
    required this.commitId,
    required this.author,
    required this.description,
    required this.isWorkingCopy,
  });

  factory InAppVcsCommitRecord.fromJson(Map<String, dynamic> json) {
    return InAppVcsCommitRecord(
      changeId: json['change_id'] as String,
      commitId: json['commit_id'] as String,
      author: json['author'] as String,
      description: json['description'] as String,
      isWorkingCopy: json['is_working_copy'] as bool,
    );
  }

  final String changeId;
  final String commitId;
  final String author;
  final String description;
  final bool isWorkingCopy;

  InAppVcsCommitRecord copyWith({bool? isWorkingCopy, String? description}) {
    return InAppVcsCommitRecord(
      changeId: changeId,
      commitId: commitId,
      author: author,
      description: description ?? this.description,
      isWorkingCopy: isWorkingCopy ?? this.isWorkingCopy,
    );
  }
}

/// Sealed result hierarchy for SSH vault operations.
sealed class SshVaultOperationOutcome {
  const SshVaultOperationOutcome();
}

final class SshVaultOperationSuccess extends SshVaultOperationOutcome {
  const SshVaultOperationSuccess({
    required this.descriptor,
    required this.statusMessage,
  });

  final SshKeyPublicDescriptor descriptor;
  final String statusMessage;
}

final class SshVaultOperationFailure extends SshVaultOperationOutcome {
  const SshVaultOperationFailure({required this.reason});

  final String reason;
}
