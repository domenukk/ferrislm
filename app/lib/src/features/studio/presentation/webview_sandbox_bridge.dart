import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/services/url_launcher_service.dart';
import '../models/web_sandbox_config.dart';
import '../models/webview_observation_event.dart';
import '../providers/studio_provider.dart';
import 'local_html_preview_server_stub.dart'
    if (dart.library.io) 'local_html_preview_server_io.dart';
import 'webview_iframe_stub.dart'
    if (dart.library.js_interop) 'webview_iframe_web.dart'
    if (dart.library.io) 'webview_iframe_io.dart';
import 'webview_sandbox_controller.dart';
import 'webview_sandbox_dom_inspector.dart';
import 'webview_sandbox_header.dart';
import 'webview_sandbox_payload_preparer.dart';
import 'webview_sandbox_simulated_dom_view.dart';

export '../models/web_sandbox_config.dart';
export 'webview_sandbox_controller.dart';
export 'webview_sandbox_dom_inspector.dart';
export 'webview_sandbox_header.dart';
export 'webview_sandbox_payload_preparer.dart';
export 'webview_sandbox_scripts.dart';
export 'webview_sandbox_simulated_dom_view.dart';

/// Sandboxed interactive WebView widget embedding and observing an `ArtifactKind.interactiveWebApp` or workspace `.html` bundle.
class WebViewSandboxBridgeWidget extends StatefulWidget {
  final String htmlContent;
  final String projectId;
  final String artifactId;
  final String initialPath;
  final String? Function(String relativePath)? resolvePageHtml;
  final ValueChanged<WebViewObservationEvent>? onObservationEvent;
  final WebViewSandboxController? controller;
  final bool showHeader;

  const WebViewSandboxBridgeWidget({
    super.key,
    required this.htmlContent,
    this.projectId = 'default',
    this.artifactId = 'artifact',
    this.initialPath = '',
    this.resolvePageHtml,
    this.onObservationEvent,
    this.controller,
    this.showHeader = true,
  });

  @override
  State<WebViewSandboxBridgeWidget> createState() =>
      _WebViewSandboxBridgeWidgetState();
}

class _WebViewSandboxBridgeWidgetState
    extends State<WebViewSandboxBridgeWidget> {
  late String _rawActiveHtml;
  late String _preparedHtml;
  late String _currentPath;
  final List<({String path, String html})> _history =
      <({String path, String html})>[];
  int _historyIndex = 0;
  final Map<String, String> _inputValues = <String, String>{};
  late WebViewSandboxController _localController;
  bool _ownsController = false;
  final WebIframeBridgeHandle _iframeHandle = WebIframeBridgeHandle();
  bool _hasParsedSimulatedApp = false;

  String get _defaultEntryPath => widget.initialPath.isNotEmpty
      ? widget.initialPath
      : '${widget.artifactId}.html';

  bool get _canGoBack => _historyIndex > 0;
  bool get _canGoForward => _historyIndex + 1 < _history.length;

  @override
  void initState() {
    super.initState();
    _ownsController = widget.controller == null;
    _localController = widget.controller ?? WebViewSandboxController();
    _setupControllerHandlers();
    _currentPath = _defaultEntryPath;
    _rawActiveHtml = WebviewSandboxDomInspector.bundleRelativeAssets(
      widget.htmlContent,
      _currentPath,
      resolvePageHtml: widget.resolvePageHtml,
    );
    _history.add((path: _currentPath, html: _rawActiveHtml));
    _historyIndex = 0;
    _updateHtml(_rawActiveHtml);
  }

  @override
  void dispose() {
    if (_ownsController) {
      _localController.dispose();
    } else {
      _clearControllerHandlers(_localController);
    }
    _iframeHandle.dispose();
    super.dispose();
  }

  @override
  void didUpdateWidget(WebViewSandboxBridgeWidget oldWidget) {
    super.didUpdateWidget(oldWidget);
    final controllerChanged = oldWidget.controller != widget.controller;
    if (controllerChanged) {
      if (_ownsController) {
        _localController.dispose();
      } else {
        _clearControllerHandlers(_localController);
      }
      _ownsController = widget.controller == null;
      _localController = widget.controller ?? WebViewSandboxController();
      _setupControllerHandlers();
    }
    if (oldWidget.htmlContent != widget.htmlContent ||
        oldWidget.initialPath != widget.initialPath) {
      _currentPath = _defaultEntryPath;
      _rawActiveHtml = WebviewSandboxDomInspector.bundleRelativeAssets(
        widget.htmlContent,
        _currentPath,
        resolvePageHtml: widget.resolvePageHtml,
      );
      _history
        ..clear()
        ..add((path: _currentPath, html: _rawActiveHtml));
      _historyIndex = 0;
      _updateHtml(_rawActiveHtml);
    } else if (controllerChanged) {
      _updateHtml(_rawActiveHtml);
    }
  }

  void _navigateToHref(String href) {
    final trimmed = href.trim();
    if (trimmed.isEmpty) return;
    final lower = trimmed.toLowerCase();
    if (trimmed.startsWith('#') ||
        lower.startsWith('mailto:') ||
        lower.startsWith('javascript:') ||
        lower.startsWith('tel:')) {
      return;
    }
    if (lower.startsWith('http://') || lower.startsWith('https://')) {
      final uri = Uri.tryParse(trimmed);
      if (uri != null) {
        unawaited(
          UrlLauncherService.launch(
            uri,
            mode: UrlLaunchMode.externalApplication,
          ),
        );
      }
      return;
    }
    final targetPath =
        WebviewSandboxDomInspector.resolveSiblingPath(_currentPath, trimmed);
    final resolvedHtml = widget.resolvePageHtml?.call(targetPath);
    if (resolvedHtml != null) {
      final bundled = WebviewSandboxDomInspector.bundleRelativeAssets(
        resolvedHtml,
        targetPath,
        resolvePageHtml: widget.resolvePageHtml,
      );
      if (_historyIndex + 1 < _history.length) {
        _history.removeRange(_historyIndex + 1, _history.length);
      }
      _history.add((path: targetPath, html: bundled));
      _historyIndex = _history.length - 1;
      setState(() {
        _currentPath = targetPath;
        _rawActiveHtml = bundled;
        _updateHtml(bundled);
      });
      _emitEvent(
        ConsoleLogObservationEvent(
          level: LogLevel.info,
          message: 'Navigated to $targetPath',
          timestampMs: DateTime.now().millisecondsSinceEpoch,
        ),
      );
    }
  }

  void _goBack() {
    if (!_canGoBack) return;
    setState(() {
      _historyIndex -= 1;
      final entry = _history[_historyIndex];
      _currentPath = entry.path;
      _rawActiveHtml = entry.html;
      _updateHtml(entry.html);
    });
  }

  void _goForward() {
    if (!_canGoForward) return;
    setState(() {
      _historyIndex += 1;
      final entry = _history[_historyIndex];
      _currentPath = entry.path;
      _rawActiveHtml = entry.html;
      _updateHtml(entry.html);
    });
  }

  Future<void> _openInSystemBrowser() async {
    final Uri? loopbackUri =
        StudioNotifier.extractLiveLoopbackUri(_rawActiveHtml);
    if (loopbackUri != null) {
      await UrlLauncherService.launch(
        loopbackUri,
        mode: UrlLaunchMode.externalApplication,
      );
      return;
    }
    if (kSupportsLocalHtmlPreviewServer) {
      final Uri previewUri =
          await LocalHtmlPreviewServer.shared.publishHtml(_preparedHtml);
      final bool launched = await UrlLauncherService.launch(
        previewUri,
        mode: UrlLaunchMode.externalApplication,
      );
      if (!launched) {
        _emitEvent(
          RuntimeErrorObservationEvent(
            message: 'Unable to open browser preview at $previewUri',
            sourceLine: 0,
            sourceColumn: 0,
            sourceUrl: _currentPath,
            stackTrace: StackTrace.current.toString(),
            timestampMs: DateTime.now().millisecondsSinceEpoch,
          ),
        );
      }
      return;
    }
    final Uri dataUri = Uri.dataFromString(
      _rawActiveHtml,
      mimeType: 'text/html',
      encoding: utf8,
    );
    await UrlLauncherService.launch(
      dataUri,
      mode: UrlLaunchMode.externalApplication,
    );
  }

  void _clearControllerHandlers(WebViewSandboxController controller) {
    controller.onConfigChanged = null;
    controller.setExecutionHandlers();
  }

  void _handleReload() {
    if (mounted) {
      setState(() {
        _updateHtml(_rawActiveHtml);
        _hasParsedSimulatedApp = true;
      });
    } else {
      _updateHtml(_rawActiveHtml);
      _hasParsedSimulatedApp = true;
    }
    _evaluateAndReportTelemetry();
  }

  void _setupControllerHandlers() {
    _iframeHandle.postCommand(<String, Object?>{
      'flm_internal_set_rpc_handler': _localController.handleHostRpcPayload,
    });
    _localController.onConfigChanged = (_) {
      if (mounted) {
        setState(() {
          _updateHtml(_rawActiveHtml);
        });
      }
    };
    _localController.setExecutionHandlers(
      loadHtmlHandler: (html) {
        final bundled = WebviewSandboxDomInspector.bundleRelativeAssets(
          html,
          _currentPath,
          resolvePageHtml: widget.resolvePageHtml,
        );
        setState(() {
          _rawActiveHtml = bundled;
          _updateHtml(bundled);
        });
      },
      reloadHandler: () async {
        _handleReload();
      },
      clickHandler: (sel) async => _simulateClick(sel),
      inputHandler: (sel, val) async => _simulateInput(sel, val),
      inspectDomHandler: () async {
        _iframeHandle.postCommand(
          const <String, Object?>{'flm_cmd': 'inspect_dom'},
        );
        return WebviewSandboxDomInspector.generateDomSnapshot(_preparedHtml);
      },
      evalHandler: (script) async {
        _iframeHandle.postCommand(<String, Object?>{
          'flm_cmd': 'eval',
          'script': script,
        });
        return script;
      },
    );
  }

  void _updateHtml(String raw) {
    final bootstrapScripts = <String>[
      ..._localController.buildCustomJsBootstrapScripts(),
      ..._localController.config.initScripts,
    ];
    _preparedHtml = WebViewSandboxBridge.prepareHtmlPayload(
      raw,
      customJsBootstrapScripts: bootstrapScripts,
    );
    _iframeHandle.updateSrcDoc(_preparedHtml);
    _hasParsedSimulatedApp = false;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted && !_hasParsedSimulatedApp) {
        _hasParsedSimulatedApp = true;
        _evaluateAndReportTelemetry();
      }
    });
  }

  void _evaluateAndReportTelemetry() {
    _iframeHandle.postCommand(
      const <String, Object?>{'flm_cmd': 'inspect_dom'},
    );
    final detectedError =
        WebviewSandboxDomInspector.detectScriptErrorWithLocation(
            _rawActiveHtml);
    if (detectedError != null) {
      _emitEvent(
        RuntimeErrorObservationEvent(
          message: detectedError.message,
          sourceLine: detectedError.line,
          sourceColumn: detectedError.column,
          sourceUrl: _currentPath,
          stackTrace:
              '${detectedError.message}\n    at <script> ($_currentPath:${detectedError.line}:${detectedError.column})',
          timestampMs: DateTime.now().millisecondsSinceEpoch,
        ),
      );
    } else {
      _emitEvent(
        ConsoleLogObservationEvent(
          level: LogLevel.info,
          message: 'Interactive app sandbox initialized cleanly (0 errors)',
          timestampMs: DateTime.now().millisecondsSinceEpoch,
        ),
      );
    }

    final snap = WebviewSandboxDomInspector.generateDomSnapshot(_preparedHtml);
    _emitEvent(snap);
  }

  bool _simulateClick(String selector) {
    _iframeHandle.postCommand(<String, Object?>{
      'flm_cmd': 'click',
      'selector': selector,
    });
    _emitEvent(
      ConsoleLogObservationEvent(
        level: LogLevel.log,
        message: 'Synthetic touch dispatched on $selector',
        timestampMs: DateTime.now().millisecondsSinceEpoch,
      ),
    );
    return true;
  }

  bool _simulateInput(String selector, String value) {
    final cleanId = selector.startsWith('#') ? selector.substring(1) : selector;
    _inputValues[cleanId] = value;
    _iframeHandle.postCommand(<String, Object?>{
      'flm_cmd': 'input',
      'selector': selector,
      'value': value,
    });
    _emitEvent(
      ConsoleLogObservationEvent(
        level: LogLevel.log,
        message: 'Synthetic input set "$value" on $selector',
        timestampMs: DateTime.now().millisecondsSinceEpoch,
      ),
    );
    return true;
  }

  void _emitEvent(WebViewObservationEvent event) {
    if (event is NavigationRequestObservationEvent) {
      _navigateToHref(event.href);
    }
    widget.onObservationEvent?.call(event);
    _localController.postEvent(event);
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final isDark = theme.brightness == Brightness.dark;
    final useIframe = kSupportsRealIframeWebView &&
        _localController.backendMode != WebSandboxBackendMode.embeddedDomEngine;
    final snap = useIframe
        ? null
        : WebviewSandboxDomInspector.generateDomSnapshot(_preparedHtml);
    final links = useIframe
        ? const <({String href, String label})>[]
        : WebviewSandboxDomInspector.extractLinks(_preparedHtml);
    final inputs = useIframe
        ? const <({String id, String placeholder})>[]
        : WebviewSandboxDomInspector.extractInputs(_preparedHtml);

    return Container(
      width: double.infinity,
      height: double.infinity,
      color: isDark ? ThemeConstants.darkSurfaceLowest : Colors.white,
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          if (widget.showHeader)
            WebViewSandboxHeader(
              projectId: widget.projectId,
              currentPath: _currentPath,
              canGoBack: _canGoBack,
              canGoForward: _canGoForward,
              onBack: _goBack,
              onForward: _goForward,
              onReload: _handleReload,
              onOpenExternal: _openInSystemBrowser,
              controller: _localController,
              onBackendModeChanged: (WebSandboxBackendMode mode) {
                _localController.setBackendMode(mode);
              },
            ),
          Expanded(
            child: Container(
              width: double.infinity,
              decoration: BoxDecoration(
                color:
                    isDark ? ThemeConstants.darkCardColor : Colors.grey.shade50,
                borderRadius: BorderRadius.circular(
                  LayoutConstants.radiusMedium,
                ),
                border: Border.all(
                  color: theme.colorScheme.outline.withValues(
                    alpha: ThemeConstants.borderOpacitySubtle,
                  ),
                ),
              ),
              clipBehavior: Clip.antiAlias,
              padding: useIframe
                  ? EdgeInsets.zero
                  : const EdgeInsets.all(LayoutConstants.spacingMedium),
              child: useIframe
                  ? buildPlatformWebIframe(
                      viewKey:
                          '${widget.projectId}-${widget.artifactId}-$_currentPath',
                      preparedHtml: _preparedHtml,
                      handle: _iframeHandle,
                      onObservationEvent: _emitEvent,
                    )
                  : WebViewSandboxSimulatedDomView(
                      snapshot: snap!,
                      links: links,
                      inputs: inputs,
                      onNavigate: _navigateToHref,
                      onInputChanged: (sel, val) => _simulateInput(sel, val),
                      onElementClick: (sel) => _simulateClick(sel),
                    ),
            ),
          ),
        ],
      ),
    );
  }
}
