import 'package:flutter/material.dart';

import '../../features/studio/models/webview_observation_event.dart';
import '../../features/studio/presentation/local_html_preview_server_stub.dart'
    if (dart.library.io) '../../features/studio/presentation/local_html_preview_server_io.dart';
import '../../features/studio/presentation/webview_iframe_stub.dart'
    if (dart.library.js_interop) '../../features/studio/presentation/webview_iframe_web.dart'
    if (dart.library.io) '../../features/studio/presentation/webview_iframe_io.dart';
import '../../features/studio/presentation/webview_sandbox_payload_preparer.dart';
import '../constants/layout_constants.dart';
import '../constants/theme_constants.dart';
import '../services/url_launcher_service.dart';

/// Pure helpers for identifying previewable HTML/SVG fences and preparing them
/// for opaque-origin sandboxed rendering.
abstract final class HtmlFencePreviewHelper {
  static const String _langSvg = 'svg';
  static const String _svgExt = '.svg';
  static const String _svgOpen = '<svg';
  static const String _svgClose = '</svg';
  static const String _htmlOpen = '<html';
  static const String _doctype = '<!doctype';
  static const String _filenameDotDelimiter = '.';
  static const String _tagOpenDelimiter = '<';
  static const String _tagCloseDelimiter = '>';
  static const String _htmlTitle = 'HTML Preview';
  static const String _svgTitle = 'SVG Preview';
  static const Set<String> _languages = <String>{'html', 'htm', _langSvg};
  static const List<String> _exts = <String>['.html', '.htm', _svgExt];
  static const List<String> _markers = <String>[
    _doctype,
    _htmlOpen,
    '<body',
    _svgOpen,
    '<canvas',
    '</',
  ];
  static final RegExp _delimRe = RegExp(r'[\s·:]');
  static final RegExp _tagRe =
      RegExp(r'<[a-zA-Z]|<!doctype\b', caseSensitive: false);
  static final RegExp _selfSvgRe =
      RegExp(r'<svg\b[^>]*/>', caseSensitive: false);

  static String _norm(String raw) {
    final String lower = raw.trim().toLowerCase();
    return lower.isEmpty ? '' : lower.split(_delimRe).first;
  }

  static bool _isSvg(String t) => t == _langSvg || t.endsWith(_svgExt);

  /// Returns `true` only when [language] is HTML/HTM/SVG (or matching filename)
  /// and [code] looks like a complete, non-empty markup snippet.
  static bool isPreviewableHtml(
      {required String language, required String code}) {
    final String token = _norm(language);
    if (token.isEmpty ||
        (!_languages.contains(token) && !_exts.any(token.endsWith))) {
      return false;
    }
    final String trimmed = code.trim();
    final int open = trimmed.indexOf(_tagOpenDelimiter);
    final int close =
        open >= 0 ? trimmed.indexOf(_tagCloseDelimiter, open + 1) : -1;
    if (trimmed.isEmpty || open < 0 || close <= open + 1) return false;
    final String lower = trimmed.toLowerCase();
    if (_isSvg(token)) {
      return lower.contains(_svgOpen) &&
          (lower.contains(_svgClose) || _selfSvgRe.hasMatch(lower));
    }
    return _tagRe.hasMatch(trimmed) && _markers.any(lower.contains);
  }

  /// Derives a concise modal title from a fence language or filename.
  static String resolveModalTitle(String filenameOrLang) {
    final String trimmed = filenameOrLang.trim();
    if (trimmed.isEmpty) return _htmlTitle;
    if (trimmed.contains(_filenameDotDelimiter)) return trimmed;
    return _isSvg(_norm(trimmed)) ? _svgTitle : _htmlTitle;
  }

  /// Wraps standalone `<svg>` snippets in an HTML5 shell and applies shared
  /// sandbox viewport/touch-action preparation before opaque-origin rendering.
  static String prepareSandboxedHtml(String rawHtml) {
    final String trimmed = rawHtml.trim();
    final String lower = trimmed.toLowerCase();
    final bool standaloneSvg = lower.startsWith(_svgOpen) &&
        !lower.contains(_htmlOpen) &&
        !lower.contains(_doctype);
    final String doc = standaloneSvg
        ? '''<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{margin:0;padding:16px;display:flex;align-items:center;justify-content:center;min-height:100vh;box-sizing:border-box;background:#fff;}
svg{max-width:100%;height:auto;}
</style></head><body>$trimmed</body></html>'''
        : trimmed;
    return WebViewSandboxBridge.prepareHtmlPayload(
      doc,
      injectViewport: true,
      injectTouchAction: true,
      injectTelemetry: false,
    );
  }
}

/// Opens a clean modal displaying sandboxed HTML/SVG output for an in-chat fence.
Future<void> showHtmlFencePreviewModal(
  BuildContext context, {
  required String html,
  required String title,
}) =>
    showDialog<void>(
      context: context,
      builder: (BuildContext _) =>
          HtmlFencePreviewModal(html: html, title: title),
    );

/// Minimal borderless modal hosting an opaque-origin sandboxed iframe on Web or
/// an explicit unavailability notice on platforms without a live WebView.
class HtmlFencePreviewModal extends StatefulWidget {
  final String html;
  final String title;

  const HtmlFencePreviewModal(
      {super.key, required this.html, required this.title});

  @override
  State<HtmlFencePreviewModal> createState() => _HtmlFencePreviewModalState();
}

class _HtmlFencePreviewModalState extends State<HtmlFencePreviewModal> {
  static const Key _modalKey = Key('html_fence_preview_modal');
  static const Key _closeKey = Key('html_fence_preview_close_button');
  static const Key _unavailKey = Key('html_fence_preview_unavailable_notice');
  static const double _elevation = 0.0;
  static const double _minW = 280.0;
  static const double _maxW = 920.0;
  static const double _minH = 320.0;
  static const double _wFrac = 0.90;
  static const double _hFrac = 0.80;
  static const double _noticeMaxW = 380.0;
  static const Key _openBrowserKey =
      Key('html_fence_preview_open_browser_button');
  static const String _closeTip = 'Close preview';
  static const String _keyPrefix = 'html_fence_preview_';
  static const String _openBrowserLabel = 'Open in browser';
  static const String _unavailTitle =
      'Inline HTML preview is unavailable on this platform';
  static const String _unavailBodyWeb =
      'Sandboxed HTML rendering requires a live WebView or browser iframe. '
      'Open this snippet in the web app to render it live.';
  static const String _unavailBodyLoopback =
      'Inline WebView rendering is not enabled on this platform build yet. '
      'Open it in your system browser via a local loopback preview.';
  static const String _launchFailedPrefix = 'Failed to open browser preview: ';

  final WebIframeBridgeHandle _handle = WebIframeBridgeHandle();
  late String _prepared =
      HtmlFencePreviewHelper.prepareSandboxedHtml(widget.html);
  late final String _viewKey = '$_keyPrefix${identityHashCode(this)}';
  String? _launchError;

  Future<void> _openInExternalBrowser() async {
    setState(() => _launchError = null);
    try {
      final Uri uri =
          await LocalHtmlPreviewServer.shared.publishHtml(_prepared);
      final bool launched = await UrlLauncherService.launch(
        uri,
        mode: UrlLaunchMode.externalApplication,
      );
      if (!launched && mounted) {
        setState(() => _launchError = '$_launchFailedPrefix$uri');
      }
    } on Exception catch (err, st) {
      debugPrint('[HtmlFencePreviewModal] Browser launch failed: $err\n$st');
      if (mounted) {
        setState(() => _launchError = '$_launchFailedPrefix$err');
      }
    }
  }

  @override
  void didUpdateWidget(covariant HtmlFencePreviewModal oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.html != widget.html) {
      _prepared = HtmlFencePreviewHelper.prepareSandboxedHtml(widget.html);
      _handle.updateSrcDoc(_prepared);
    }
  }

  @override
  void dispose() {
    _handle.dispose();
    super.dispose();
  }

  void _onEvent(WebViewObservationEvent event) {
    if (event is RuntimeErrorObservationEvent) {
      debugPrint('[HtmlFencePreviewModal] Sandbox error: ${event.message}');
    }
  }

  static double _bound(double extent, double frac, double min, double max) {
    final double hi = extent < max ? extent : max;
    return (extent * frac).clamp(hi < min ? hi : min, hi);
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    final Size vp = MediaQuery.sizeOf(context);
    final String title = widget.title.trim().isEmpty
        ? HtmlFencePreviewHelper.resolveModalTitle('')
        : widget.title.trim();
    return Dialog(
      key: _modalKey,
      backgroundColor: colors.surface,
      elevation: _elevation,
      insetPadding: const EdgeInsets.all(LayoutConstants.spacingLarge),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
      ),
      clipBehavior: Clip.antiAlias,
      child: SizedBox(
        width: _bound(vp.width, _wFrac, _minW, _maxW),
        height: _bound(vp.height, _hFrac, _minH, vp.height),
        child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingLarge,
                  vertical: LayoutConstants.spacingSmall,
                ),
                child: Row(children: <Widget>[
                  Expanded(
                    child: Text(
                      title,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.titleSmall
                          ?.copyWith(fontWeight: FontWeight.w600),
                    ),
                  ),
                  IconButton(
                    key: _closeKey,
                    tooltip: _closeTip,
                    visualDensity: VisualDensity.compact,
                    icon: Icon(
                      Icons.close_rounded,
                      size: LayoutConstants.iconSizeSmallMedium,
                      color: colors.onSurfaceVariant,
                    ),
                    onPressed: () => Navigator.of(context).pop(),
                  ),
                ]),
              ),
              Divider(
                height: LayoutConstants.resizeDividerWidth,
                thickness: LayoutConstants.resizeDividerWidth,
                color: colors.outlineVariant
                    .withValues(alpha: ThemeConstants.dividerOpacity),
              ),
              Expanded(
                child: kSupportsRealIframeWebView
                    ? buildPlatformWebIframe(
                        viewKey: _viewKey,
                        preparedHtml: _prepared,
                        handle: _handle,
                        onObservationEvent: _onEvent,
                      )
                    : Container(
                        key: _unavailKey,
                        color: colors.surfaceContainerLow,
                        alignment: Alignment.center,
                        padding:
                            const EdgeInsets.all(LayoutConstants.spacingXLarge),
                        child: ConstrainedBox(
                          constraints:
                              const BoxConstraints(maxWidth: _noticeMaxW),
                          child: Column(
                              mainAxisSize: MainAxisSize.min,
                              children: <Widget>[
                                Icon(
                                  Icons.web_asset_off_outlined,
                                  size: LayoutConstants.iconSizeLarge,
                                  color: colors.onSurfaceVariant,
                                ),
                                const SizedBox(
                                    height: LayoutConstants.spacingMedium),
                                Text(
                                  _unavailTitle,
                                  textAlign: TextAlign.center,
                                  style: theme.textTheme.titleSmall
                                      ?.copyWith(fontWeight: FontWeight.w600),
                                ),
                                const SizedBox(
                                    height: LayoutConstants.spacingSmall),
                                Text(
                                  kSupportsLocalHtmlPreviewServer
                                      ? _unavailBodyLoopback
                                      : _unavailBodyWeb,
                                  textAlign: TextAlign.center,
                                  style: theme.textTheme.bodySmall?.copyWith(
                                      color: colors.onSurfaceVariant),
                                ),
                                if (kSupportsLocalHtmlPreviewServer) ...<Widget>[
                                  const SizedBox(
                                      height: LayoutConstants.spacingMedium),
                                  TextButton.icon(
                                    key: _openBrowserKey,
                                    onPressed: _openInExternalBrowser,
                                    icon: Icon(
                                      Icons.open_in_new_rounded,
                                      size: LayoutConstants.iconSizeSmall,
                                      color: colors.onSurface,
                                    ),
                                    label: Text(
                                      _openBrowserLabel,
                                      style:
                                          theme.textTheme.labelMedium?.copyWith(
                                        color: colors.onSurface,
                                        fontWeight: FontWeight.w600,
                                      ),
                                    ),
                                  ),
                                ],
                                if (_launchError != null) ...<Widget>[
                                  const SizedBox(
                                      height: LayoutConstants.spacingSmall),
                                  Text(
                                    _launchError!,
                                    textAlign: TextAlign.center,
                                    style: theme.textTheme.bodySmall
                                        ?.copyWith(color: colors.error),
                                  ),
                                ],
                              ]),
                        ),
                      ),
              ),
            ]),
      ),
    );
  }
}
