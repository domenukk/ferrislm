/// Shared pure-Dart security policy for `flm://open` deep-link path validation,
/// workspace secret blocklisting, and Windows/POSIX root & containment checks.
abstract final class DeepLinkSecurityPolicy {
  static const String _kSlash = '/';
  static const String _kBackslash = r'\';
  static const String _kColon = ':';
  static const String _kDot = '.';
  static const String _kWinExtendedUncPrefixLower = '//?/unc/';
  static const String _kWinExtendedPrefixLower = '//?/';
  static const String _kUncDoubleSlash = '//';
  static const String _kUncDoubleBackslash = r'\\';
  static const String _kEnvExact = '.env';
  static const String _kEnvDotPrefix = '.env.';
  static const String _kEnvExample = '.env.example';
  static const String _kEnvSample = '.env.sample';
  static const String _kSshVaultDotPrefix = 'ssh_vault.';

  static final RegExp _kWindowsDriveRootPattern = RegExp(r'^[a-zA-Z]:$');
  static final RegExp _kUncShareRootPattern = RegExp(r'^\\\\[^\\]+\\[^\\]+$');

  static const List<String> _kBlockedSystemPrefixes = <String>[
    '/etc/passwd',
    '/etc/shadow',
    '/private/etc/passwd',
    '/private/etc/shadow',
    '/proc/',
    '/dev/',
    '/private/dev/',
    '/sys/',
  ];

  static const Set<String> _kBlockedExactSystemPaths = <String>{
    '/proc',
    '/dev',
    '/private/dev',
    '/sys',
  };

  static const Set<String> _kBlockedExactSegments = <String>{
    'agent.local.toml',
    'secrets.toml',
    '.ferrislm',
    '.flm',
    '.git',
    '.ssh',
    '.aws',
    '.gnupg',
    '.kube',
    '.docker',
    '.netrc',
    '.git-credentials',
    '.npmrc',
    '.pypirc',
    'ssh_vault',
    '.envrc',
    '.env',
  };

  static const List<String> _kBlockedKeyPrefixes = <String>[
    'id_rsa',
    'id_ed25519',
    'id_ecdsa',
    'id_dsa',
  ];

  static const List<String> _kBlockedSecretSuffixes = <String>[
    '.env',
    '.pem',
    '.key',
    '.p12',
    '.pfx',
  ];

  /// Strips Windows extended-length path prefixes (`\\?\UNC\` -> `\\`, `\\?\` -> `''`).
  static String stripWindowsExtendedPrefix(String rawPath) {
    final String unifiedLower =
        rawPath.replaceAll(_kBackslash, _kSlash).toLowerCase();
    if (unifiedLower.startsWith(_kWinExtendedUncPrefixLower)) {
      final String remainder =
          rawPath.substring(_kWinExtendedUncPrefixLower.length);
      return rawPath.contains(_kBackslash)
          ? '$_kUncDoubleBackslash$remainder'
          : '$_kUncDoubleSlash$remainder';
    }
    if (unifiedLower.startsWith(_kWinExtendedPrefixLower)) {
      return rawPath.substring(_kWinExtendedPrefixLower.length);
    }
    return rawPath;
  }

  /// Strips trailing `/` and `\` separators while preserving `/` or Windows drive `C:`.
  static String stripTrailingSeparators(String rawPath) {
    String out = rawPath;
    while (out.length > 1 &&
        (out.endsWith(_kSlash) || out.endsWith(_kBackslash))) {
      out = out.substring(0, out.length - 1);
    }
    return out;
  }

  /// Returns `true` when [rawPath] resolves to POSIX `/`, a Windows drive root (`C:\`),
  /// or a Windows UNC share root (`\\server\share`).
  static bool isFilesystemOrShareRoot(String rawPath) {
    final String stripped = stripTrailingSeparators(
      stripWindowsExtendedPrefix(rawPath.trim()),
    );
    if (stripped.isEmpty || stripped == _kSlash || stripped == _kBackslash) {
      return true;
    }
    if (_kWindowsDriveRootPattern.hasMatch(stripped)) {
      return true;
    }
    final String unifiedBackslash = stripped.replaceAll(_kSlash, _kBackslash);
    if (_kUncShareRootPattern.hasMatch(unifiedBackslash)) {
      return true;
    }
    return false;
  }

  /// Normalizes a canonical filesystem path for containment comparison.
  static String normalizeComparisonPath(
    String rawPath, {
    required bool isWindows,
  }) {
    if (!isWindows) {
      return stripTrailingSeparators(rawPath);
    }
    final String stripped = stripTrailingSeparators(
      stripWindowsExtendedPrefix(rawPath.trim()).replaceAll(
        _kBackslash,
        _kSlash,
      ),
    );
    return stripped.toLowerCase();
  }

  /// Verifies that [canonicalTarget] resides strictly inside [canonicalRoot].
  static bool isPathStrictlyInsideWorkspace({
    required String canonicalTarget,
    required String canonicalRoot,
    required bool isWindows,
  }) {
    if (isFilesystemOrShareRoot(canonicalRoot)) {
      return false;
    }
    final String normRoot = normalizeComparisonPath(
      canonicalRoot,
      isWindows: isWindows,
    );
    final String normTarget = normalizeComparisonPath(
      canonicalTarget,
      isWindows: isWindows,
    );
    if (normRoot.isEmpty || normTarget == normRoot) {
      return false;
    }
    final String separator = isWindows ? _kSlash : _kSlash;
    final String unifiedTarget =
        isWindows ? normTarget : normTarget.replaceAll(_kBackslash, _kSlash);
    final String unifiedRoot =
        isWindows ? normRoot : normRoot.replaceAll(_kBackslash, _kSlash);
    return unifiedTarget != unifiedRoot &&
        unifiedTarget.startsWith('$unifiedRoot$separator');
  }

  /// Returns the offending path or segment if [candidatePath] touches a blocked
  /// system file, workspace config secret, VCS credential store, or private key.
  static String? detectSensitivePathViolation(String candidatePath) {
    final String normalized = stripWindowsExtendedPrefix(candidatePath.trim())
        .replaceAll(_kBackslash, _kSlash)
        .toLowerCase();
    if (_kBlockedExactSystemPaths.contains(normalized)) {
      return candidatePath;
    }
    for (final String prefix in _kBlockedSystemPrefixes) {
      if (normalized == prefix || normalized.startsWith(prefix)) {
        return candidatePath;
      }
    }
    final List<String> segments = normalized.split(_kSlash);
    for (int i = 0; i < segments.length; i++) {
      String seg = segments[i].trim();
      if (seg.isEmpty) {
        continue;
      }
      if (!(i == 0 && _kWindowsDriveRootPattern.hasMatch(seg)) &&
          seg.contains(_kColon)) {
        seg = seg.split(_kColon).first;
      }
      while (seg.endsWith(_kDot) && seg.length > 1 && seg != '..') {
        seg = seg.substring(0, seg.length - 1);
      }
      if (seg.isEmpty) {
        continue;
      }
      if (_kBlockedExactSegments.contains(seg) ||
          seg.startsWith(_kSshVaultDotPrefix)) {
        return seg;
      }
      for (final String keyPrefix in _kBlockedKeyPrefixes) {
        if (seg.startsWith(keyPrefix)) {
          return seg;
        }
      }
      if (seg == _kEnvExact ||
          (seg.startsWith(_kEnvDotPrefix) &&
              seg != _kEnvExample &&
              seg != _kEnvSample)) {
        return seg;
      }
      for (final String secretSuffix in _kBlockedSecretSuffixes) {
        if (seg.endsWith(secretSuffix)) {
          return seg;
        }
      }
    }
    return null;
  }
}
