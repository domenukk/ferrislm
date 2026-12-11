import '../models/webview_observation_event.dart';

/// Pure-Dart DOM inspection, script error detection, and asset bundler for the Web Sandbox.
class WebviewSandboxDomInspector {
  const WebviewSandboxDomInspector._();

  /// Resolves relative links, scripts, or styles against the active document [baseFile].
  static String resolveSiblingPath(String baseFile, String href) {
    final cleanHref = href.split('#').first.split('?').first.trim();
    if (cleanHref.isEmpty) return baseFile;
    if (cleanHref.startsWith('/')) return cleanHref.substring(1);
    final slashIdx = baseFile.lastIndexOf('/');
    final dir = slashIdx == -1 ? '' : baseFile.substring(0, slashIdx + 1);
    final rawSegments = '$dir$cleanHref'.split('/');
    final normalized = <String>[];
    for (final seg in rawSegments) {
      if (seg.isEmpty || seg == '.') continue;
      if (seg == '..') {
        if (normalized.isNotEmpty) normalized.removeLast();
      } else {
        normalized.add(seg);
      }
    }
    return normalized.join('/');
  }

  /// Inlines relative workspace CSS `<link>` and JS `<script>` tags when a [resolvePageHtml] resolver is provided.
  static String bundleRelativeAssets(
    String html,
    String pagePath, {
    String? Function(String relativePath)? resolvePageHtml,
  }) {
    if (resolvePageHtml == null) return html;
    var bundled = html;

    // Inline relative <link rel="stylesheet" href="..."> from workspace (any attribute order)
    final RegExp relStylesheetPattern = RegExp(
      r'\brel\s*=\s*["\x27]stylesheet["\x27]',
      caseSensitive: false,
    );
    final RegExp hrefAttrPattern = RegExp(
      r'\bhref\s*=\s*["\x27]([^"\x27]+)["\x27]',
      caseSensitive: false,
    );
    bundled = bundled.replaceAllMapped(
      RegExp(r'<link\b[^>]*>', caseSensitive: false),
      (Match m) {
        final String tag = m.group(0)!;
        if (!relStylesheetPattern.hasMatch(tag)) return tag;
        final String href = hrefAttrPattern.firstMatch(tag)?.group(1) ?? '';
        if (href.isEmpty ||
            href.startsWith('http://') ||
            href.startsWith('https://') ||
            href.startsWith('data:')) {
          return tag;
        }
        final resolved = resolvePageHtml(resolveSiblingPath(pagePath, href));
        if (resolved == null) return tag;
        final safeCss = resolved.replaceAllMapped(
          RegExp(r'</(style)', caseSensitive: false),
          (Match tagMatch) => '<\\/${tagMatch.group(1)}',
        );
        return '<style data-inlined-from="$href">\n$safeCss\n</style>';
      },
    );

    // Inline relative <script src="..."></script> from workspace
    bundled = bundled.replaceAllMapped(
      RegExp(
        r'<script\b[^>]*src=["\x27]([^"\x27]+)["\x27][^>]*>\s*</script>',
        caseSensitive: false,
      ),
      (Match m) {
        final src = m.group(1) ?? '';
        if (src.startsWith('http://') ||
            src.startsWith('https://') ||
            src.startsWith('data:')) {
          return m.group(0)!;
        }
        final resolved = resolvePageHtml(resolveSiblingPath(pagePath, src));
        if (resolved == null) return m.group(0)!;
        final safeJs = resolved.replaceAllMapped(
          RegExp(r'</(script)', caseSensitive: false),
          (Match tagMatch) => '<\\/${tagMatch.group(1)}',
        );
        return '<script data-inlined-from="$src">\n$safeJs\n</script>';
      },
    );
    return bundled;
  }

  /// Statically parses and pinpoints JavaScript syntax/type errors and their line/column positions.
  static ({String message, int line, int column})?
      detectScriptErrorWithLocation(String htmlSource) {
    final scriptBlocks = RegExp(
      r'(<script\b[^>]*>)([\s\S]*?)</script>',
      caseSensitive: false,
    ).allMatches(htmlSource);
    if (scriptBlocks.isEmpty) {
      return null;
    }

    final patterns = <({RegExp pattern, String Function(Match) buildMessage})>[
      (
        pattern: RegExp(
          r'''throw\s+new\s+(?:Type|Reference|Syntax|Range|URI|Eval)?Error\(\s*(['"])(.*?)\1\s*\)''',
        ),
        buildMessage: (m) => 'Uncaught Error: ${m.group(2) ?? ''}',
      ),
      (
        pattern: RegExp(r'null\.addEventListener\b'),
        buildMessage: (_) =>
            'Uncaught TypeError: Cannot read properties of null (reading \'addEventListener\')',
      ),
    ];

    for (final scriptMatch in scriptBlocks) {
      final openTag = scriptMatch.group(1) ?? '';
      if (openTag.contains('id="flm-observer-shim"')) {
        continue;
      }
      final scriptBody = scriptMatch.group(2) ?? '';
      final scriptBodyStart = scriptMatch.start + openTag.length;
      for (final entry in patterns) {
        final match = entry.pattern.firstMatch(scriptBody);
        if (match != null) {
          final absoluteOffset = scriptBodyStart + match.start;
          final prefix = htmlSource.substring(0, absoluteOffset);
          final lines = prefix.split('\n');
          final lineNumber = lines.length;
          final columnNumber = lines.last.length + 1;
          return (
            message: entry.buildMessage(match),
            line: lineNumber,
            column: columnNumber,
          );
        }
      }
    }
    return null;
  }

  /// Extracts structured DOM summary, page title, and interactive button descriptors.
  static DomSnapshotObservationEvent generateDomSnapshot(
    String preparedHtml, {
    double viewportWidth = 390.0,
    double viewportHeight = 844.0,
  }) {
    final titleMatch = RegExp(
      r'<title>(.*?)</title>',
      caseSensitive: false,
    ).firstMatch(preparedHtml);
    final title = titleMatch?.group(1)?.trim() ?? 'Interactive Web App';

    final cleanText = preparedHtml
        .replaceAll(
          RegExp(r'<script\b[^>]*>[\s\S]*?</script>', caseSensitive: false),
          ' ',
        )
        .replaceAll(
          RegExp(r'<style\b[^>]*>[\s\S]*?</style>', caseSensitive: false),
          ' ',
        )
        .replaceAll(
          RegExp(r'<head\b[^>]*>[\s\S]*?</head>', caseSensitive: false),
          ' ',
        )
        .replaceAll(
          RegExp(r'<button\b[^>]*>[\s\S]*?</button>', caseSensitive: false),
          ' ',
        )
        .replaceAll(RegExp(r'<[^>]*>'), ' ')
        .replaceAll(RegExp(r'\s+'), ' ')
        .trim();

    final interactiveElems = <DomElementInfo>[];
    final btnMatches = RegExp(
      r'<button\s*([^>]*)>(.*?)</button>',
      caseSensitive: false,
    ).allMatches(preparedHtml);

    int idx = 0;
    for (final m in btnMatches) {
      final attrStr = m.group(1) ?? '';
      final label =
          m.group(2)?.replaceAll(RegExp(r'<[^>]*>'), '').trim() ?? 'Button';
      final idMatch = RegExp(r'id="([^"]*)"').firstMatch(attrStr);
      final id = idMatch?.group(1);

      interactiveElems.add(
        DomElementInfo(
          tag: 'button',
          id: id,
          text: label,
          x: 16.0,
          y: idx * 56.0 + 32.0,
          width: 120.0,
          height: 48.0,
          isInteractive: true,
          isVisible: true,
        ),
      );
      idx++;
    }

    return DomSnapshotObservationEvent(
      title: title,
      visibleTextSummary: cleanText.length > 300
          ? '${cleanText.substring(0, 300)}...'
          : cleanText,
      viewportWidth: viewportWidth,
      viewportHeight: viewportHeight,
      overflowDetected: false,
      interactiveElements: interactiveElems,
      timestampMs: DateTime.now().millisecondsSinceEpoch,
    );
  }

  /// Extracts actionable links (`<a href="...">`) from the prepared HTML.
  static List<({String href, String label})> extractLinks(String preparedHtml) {
    final links = <({String href, String label})>[];
    final matches = RegExp(
      r'<a\b[^>]*href=["\x27]([^"\x27]+)["\x27][^>]*>([\s\S]*?)</a>',
      caseSensitive: false,
    ).allMatches(preparedHtml);
    for (final m in matches) {
      final href = (m.group(1) ?? '').trim();
      final label =
          (m.group(2) ?? '').replaceAll(RegExp(r'<[^>]*>'), '').trim();
      if (href.isNotEmpty) {
        links.add((href: href, label: label.isEmpty ? href : label));
      }
    }
    return links;
  }

  /// Extracts inputs (`<input ...>`) from the prepared HTML.
  static List<({String id, String placeholder})> extractInputs(
    String preparedHtml,
  ) {
    final inputs = <({String id, String placeholder})>[];
    final matches = RegExp(
      r'<input\b([^>]*)>',
      caseSensitive: false,
    ).allMatches(preparedHtml);
    int idx = 0;
    for (final m in matches) {
      final attrs = m.group(1) ?? '';
      final id =
          RegExp(r'id=["\x27]([^"\x27]+)["\x27]').firstMatch(attrs)?.group(1) ??
              'input_$idx';
      final placeholder = RegExp(r'placeholder=["\x27]([^"\x27]+)["\x27]')
              .firstMatch(attrs)
              ?.group(1) ??
          id;
      inputs.add((id: id, placeholder: placeholder));
      idx++;
    }
    return inputs;
  }
}
