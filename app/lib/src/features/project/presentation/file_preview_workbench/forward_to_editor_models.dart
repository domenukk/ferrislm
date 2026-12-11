import 'dart:io' show Directory;

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';

/// Line and column appended to editor URIs so the file opens at its first line.
const int kEditorUriLine = 1;

/// Column appended to editor URIs.
const int kEditorUriColumn = 1;

/// Authority for the Android `FileProvider` / iOS Document Provider URI bridge.
const String kContentProviderAuthority = 'dev.ferrislm.app.fileprovider';

/// Returns `true` when [rootPath] is the virtual `/workspace` sandbox root
/// rather than a real directory on the host filesystem.
bool isVirtualWorkspaceRoot(String rootPath) {
  final trimmed = rootPath.trim().replaceAll(RegExp(r'/+$'), '');
  return trimmed.isEmpty ||
      trimmed == '/workspace' ||
      trimmed.startsWith('/workspace/');
}

/// Resolves virtual `/workspace` roots to a real, writable host directory so
/// external editors (`vscode://`, `zed://`, `cursor://`, `file://`) never
/// receive a non-existent `/workspace/...` path.
String resolveMaterializedHostRoot(String rootPath) {
  final trimmed = rootPath.trim().replaceAll(RegExp(r'/+$'), '');
  if (isVirtualWorkspaceRoot(trimmed)) {
    if (kIsWeb) return '/tmp/ferrislm_workspace';
    try {
      return '${Directory.systemTemp.path}/ferrislm_workspace';
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[ForwardToEditorPanel] Fallback to /tmp/ferrislm_workspace: $err\n$stackTrace',
      );
      return '/tmp/ferrislm_workspace';
    }
  }
  return trimmed;
}

/// Desktop and OS editors reachable through a registered URI scheme handler.
enum ExternalEditorTarget {
  systemDefault(
    name: 'Default Application',
    scheme: 'file',
    badge: 'file',
    icon: Icons.open_in_browser_rounded,
  ),
  vscode(
    name: 'Visual Studio Code',
    scheme: 'vscode',
    badge: 'vscode',
    icon: Icons.code_rounded,
  ),
  zed(
    name: 'Zed (Rust GPU IDE)',
    scheme: 'zed',
    badge: 'zed',
    icon: Icons.bolt_rounded,
  ),
  cursor(
    name: 'Cursor AI Editor',
    scheme: 'cursor',
    badge: 'cursor',
    icon: Icons.auto_fix_high_rounded,
  );

  final String name;
  final String scheme;
  final String badge;
  final IconData icon;

  const ExternalEditorTarget({
    required this.name,
    required this.scheme,
    required this.badge,
    required this.icon,
  });

  /// Builds the `<scheme>://file<abs path>:line:col` or `file://<abs path>` URI
  /// for [relPath] below [rootPath], automatically materializing virtual
  /// `/workspace` roots to a real host directory.
  Uri buildUri(String rootPath, String relPath) {
    final normalizedRoot = resolveMaterializedHostRoot(rootPath);
    final normalizedFile = relPath.replaceAll(RegExp(r'^/+'), '');
    final rawFullPath = normalizedRoot.endsWith('/')
        ? '$normalizedRoot$normalizedFile'
        : '$normalizedRoot/$normalizedFile';
    final fullPath = rawFullPath.replaceAll('\\', '/');
    if (this == ExternalEditorTarget.systemDefault) {
      return Uri.file(rawFullPath);
    }
    final encodedPath = Uri.encodeFull(fullPath);
    final leadingSlash = encodedPath.startsWith('/') ? '' : '/';
    return Uri.parse(
      '$scheme://file$leadingSlash$encodedPath'
      ':$kEditorUriLine:$kEditorUriColumn',
    );
  }
}

/// Outcome of the last forward attempt, rendered as a notice above the targets.
sealed class EditorForwardResult {
  final ExternalEditorTarget target;
  final Uri uri;

  const EditorForwardResult({required this.target, required this.uri});

  String get message;
}

/// The platform accepted the URI and handed it to the registered handler.
final class EditorForwardLaunched extends EditorForwardResult {
  const EditorForwardLaunched({required super.target, required super.uri});

  @override
  String get message => 'Launched ${target.name}: $uri';
}

/// No application on this device handles the scheme.
final class EditorForwardNoHandler extends EditorForwardResult {
  const EditorForwardNoHandler({required super.target, required super.uri});

  @override
  String get message =>
      'No application is registered for ${target.badge} on this device.';
}

/// The platform launcher raised an error.
final class EditorForwardFailed extends EditorForwardResult {
  final String detail;

  const EditorForwardFailed({
    required super.target,
    required super.uri,
    required this.detail,
  });

  @override
  String get message => 'Launching ${target.name} failed: $detail';
}

/// The URI was copied to the clipboard instead of launched.
final class EditorForwardCopied extends EditorForwardResult {
  const EditorForwardCopied({required super.target, required super.uri});

  @override
  String get message => 'Copied ${target.badge} URI to the clipboard.';
}

/// Why no editor target can be offered for the active root.
enum EditorForwardUnavailableReason {
  noActiveRoot(
    'No workspace root is active, so there is no file path to forward.',
  ),
  platformDocumentTree(
    'This root is a platform document tree (content:// URI); use the System '
    'Share Sheet / ContentProvider action above to open it in external apps.',
  );

  final String description;

  const EditorForwardUnavailableReason(this.description);
}
