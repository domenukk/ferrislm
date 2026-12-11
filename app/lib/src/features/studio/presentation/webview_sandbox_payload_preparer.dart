import 'package:flutter/foundation.dart';

import 'webview_sandbox_scripts.dart';

/// Static utility bridge for sandboxed HTML preparation, URI building, and event parsing.
abstract final class WebViewSandboxBridge {
  /// Transforms raw HTML by auto-injecting viewport meta tags, volatile opaque-origin
  /// storage polyfill, touch-action CSS, telemetry, and custom JS hooks.
  static String prepareHtmlPayload(
    String rawHtml, {
    bool injectViewport = true,
    bool injectTouchAction = true,
    bool injectTelemetry = true,
    bool injectStoragePolyfill = true,
    List<String> customJsBootstrapScripts = const <String>[],
  }) {
    var out = rawHtml;
    if (injectViewport &&
        !out.contains('name="viewport"') &&
        !out.contains("name='viewport'")) {
      out = _injectIntoHead(out, kViewportMetaTag);
    }
    if (injectTelemetry && !out.contains('__flm_observer')) {
      final safeShim = _sanitizeScriptContent(kObserverShimJs);
      final scriptTag = '<script id="flm-observer-shim">\n$safeShim\n</script>';
      out = _injectIntoHead(out, scriptTag);
    }
    if (injectStoragePolyfill && !out.contains(kOpaqueStoragePolyfillId)) {
      final safeStorage = _sanitizeScriptContent(kOpaqueStoragePolyfillJs);
      final storageTag =
          '<script id="$kOpaqueStoragePolyfillId">\n$safeStorage\n</script>';
      out = _injectIntoHead(out, storageTag);
    }
    if (customJsBootstrapScripts.isNotEmpty &&
        !out.contains('id="flm-custom-js-hooks"')) {
      final joined = customJsBootstrapScripts
          .map((s) => s.trim())
          .where((s) => s.isNotEmpty)
          .join('\n');
      if (joined.isNotEmpty) {
        final safeJoined = _sanitizeScriptContent(joined);
        final hookTag =
            '<script id="flm-custom-js-hooks">\n$safeJoined\n</script>';
        out = _injectBeforeHeadClose(out, hookTag);
      }
    }
    if (injectTouchAction && !out.contains('id="flm-touch-action"')) {
      out = _injectBeforeHeadClose(out, kTouchActionCss);
    }
    return out;
  }

  static String _sanitizeScriptContent(String script) {
    return script.replaceAllMapped(
      RegExp(r'</(script|style)', caseSensitive: false),
      (Match m) => '<\\/${m.group(1)}',
    );
  }

  static String _injectIntoHead(String html, String snippet) {
    final headMatch =
        RegExp(r'<head(?:\s[^>]*)?>', caseSensitive: false).firstMatch(html);
    if (headMatch != null) {
      final insertPos = headMatch.end;
      return '${html.substring(0, insertPos)}\n  $snippet\n${html.substring(insertPos)}';
    }
    return _injectFallbackWithoutHead(html, snippet, preferBeforeBody: false);
  }

  static String _injectBeforeHeadClose(String html, String snippet) {
    final closeMatch =
        RegExp(r'</head\s*>', caseSensitive: false).firstMatch(html);
    if (closeMatch != null) {
      final closeIdx = closeMatch.start;
      return '${html.substring(0, closeIdx)}\n  $snippet\n${html.substring(closeIdx)}';
    }
    return _injectFallbackWithoutHead(html, snippet, preferBeforeBody: true);
  }

  static String _injectFallbackWithoutHead(
    String html,
    String snippet, {
    required bool preferBeforeBody,
  }) {
    if (preferBeforeBody) {
      final bodyMatch =
          RegExp(r'<body(?:\s[^>]*)?>', caseSensitive: false).firstMatch(html);
      if (bodyMatch != null) {
        final insertPos = bodyMatch.start;
        return '${html.substring(0, insertPos)}\n  $snippet\n${html.substring(insertPos)}';
      }
      final shimMatch = RegExp(
        r'<script id="flm-observer-shim">[\s\S]*?</script>',
        caseSensitive: false,
      ).firstMatch(html);
      if (shimMatch != null) {
        final insertPos = shimMatch.end;
        return '${html.substring(0, insertPos)}\n  $snippet\n${html.substring(insertPos)}';
      }
    }
    final htmlMatch =
        RegExp(r'<html(?:\s[^>]*)?>', caseSensitive: false).firstMatch(html);
    if (htmlMatch != null) {
      final insertPos = htmlMatch.end;
      return '${html.substring(0, insertPos)}\n  $snippet\n${html.substring(insertPos)}';
    }
    final doctypeMatch =
        RegExp(r'<!doctype[^>]*>', caseSensitive: false).firstMatch(html);
    if (doctypeMatch != null) {
      final insertPos = doctypeMatch.end;
      return '${html.substring(0, insertPos)}\n  $snippet\n${html.substring(insertPos)}';
    }
    return '$snippet\n$html';
  }

  /// Builds platform-conforming virtual asset URI for offline asset loading.
  static Uri buildSandboxUri({
    required String projectId,
    String relativePath = 'index.html',
    TargetPlatform? platform,
  }) {
    final cleanProj =
        projectId.startsWith('project-') ? projectId : 'project-$projectId';
    final cleanPath =
        relativePath.startsWith('/') ? relativePath.substring(1) : relativePath;

    final plat = platform ?? defaultTargetPlatform;
    if (plat == TargetPlatform.android) {
      return Uri.parse('https://$kAndroidSandboxHost/$cleanProj/$cleanPath');
    }
    return Uri.parse('$kSandboxCustomScheme://$cleanProj/$cleanPath');
  }

  /// Parses a sandbox URI returning `(projectId, relativePath)`.
  static ({String projectId, String relativePath})? parseSandboxUri(Uri uri) {
    final scheme = uri.scheme;
    final host = uri.host;
    final path = uri.path;

    if (scheme == kSandboxCustomScheme) {
      final proj = host.startsWith('project-')
          ? host.substring('project-'.length)
          : host;
      final rel = path.startsWith('/') ? path.substring(1) : path;
      return (
        projectId: proj.isEmpty ? 'default' : proj,
        relativePath: rel.isEmpty ? 'index.html' : rel,
      );
    } else if (scheme == 'https' && host == kAndroidSandboxHost) {
      final segments = uri.pathSegments;
      if (segments.isEmpty) return null;
      final projRaw = segments.first;
      final proj = projRaw.startsWith('project-')
          ? projRaw.substring('project-'.length)
          : projRaw;
      final rel =
          segments.length > 1 ? segments.sublist(1).join('/') : 'index.html';
      return (projectId: proj, relativePath: rel);
    }
    return null;
  }
}
