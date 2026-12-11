import 'dart:developer' as developer;
import 'dart:js_interop';
import 'dart:ui_web' as ui_web;

import 'package:flutter/widgets.dart';
import 'package:web/web.dart' as web;

import '../models/webview_observation_event.dart';
import 'webview_iframe_security_policy.dart';

export 'webview_iframe_security_policy.dart'
    show
        WebIframeSecurityPolicy,
        kAllowedWebSandboxIframeTokens,
        kForbiddenWebSandboxIframeTokens,
        kOpaqueSandboxOrigin,
        kWebSandboxIframeAllowFlags;

/// Whether the current platform embeds a live HTML5 `<iframe srcdoc>` element.
const bool kSupportsRealIframeWebView = true;

const String _kEventMessage = 'message';
const String _kTagIframe = 'iframe';
const String _kAttrSandbox = 'sandbox';
const String _kStyleBorderNone = 'none';
const String _kStyleFullExtent = '100%';
const String _kStyleWhiteBackground = '#ffffff';
const String _kViewTypePrefix = 'flm-sandbox-iframe-';
const String _kWildcardTargetOrigin = '*';
const String _kLoggerName = 'ferrislm.webview_iframe_web';

int _iframeViewCounter = 0;

/// Handle for dispatching commands to a live `<iframe srcdoc>` on Flutter Web (JS & Wasm).
class WebIframeBridgeHandle {
  web.HTMLIFrameElement? _iframe;
  web.EventListener? _messageListener;
  Future<Map<String, Object?>> Function(Map<String, Object?> rpcRequest)?
      _rpcHandler;

  /// Attaches [iframe] and [onObservationEvent] directly in browser unit tests.
  @visibleForTesting
  void attachForTesting(
    web.HTMLIFrameElement iframe,
    ValueChanged<WebViewObservationEvent> onObservationEvent,
  ) {
    _attach(iframe, onObservationEvent);
  }

  void _attach(
    web.HTMLIFrameElement iframe,
    ValueChanged<WebViewObservationEvent> onObservationEvent,
  ) {
    dispose();
    _iframe = iframe;
    final web.EventListener listener = ((web.Event rawEvent) {
      _handleMessageEvent(rawEvent, onObservationEvent);
    }).toJS;
    _messageListener = listener;
    web.window.addEventListener(_kEventMessage, listener);
  }

  void _handleMessageEvent(
    web.Event rawEvent,
    ValueChanged<WebViewObservationEvent> onObservationEvent,
  ) {
    try {
      final web.MessageEvent msgEvent = rawEvent as web.MessageEvent;
      final web.Window? expectedWindow = _iframe?.contentWindow;
      final bool sourceMatches = expectedWindow != null &&
          msgEvent.source == expectedWindow &&
          msgEvent.source.strictEquals(expectedWindow).toDart;
      if (!WebIframeSecurityPolicy.isTrustedIframeMessage(
        hasExpectedWindow: expectedWindow != null,
        sourceMatchesExpectedWindow: sourceMatches,
        origin: msgEvent.origin,
      )) {
        return;
      }
      final Object? dartData = msgEvent.data.dartify();
      WebIframeSecurityPolicy.routeVerifiedIframeMessage(
        dartData: dartData,
        onObservationEvent: onObservationEvent,
        onHostRpc: _dispatchHostRpc,
      );
    } catch (e, st) {
      developer.log(
        'Failed to process iframe postMessage event',
        name: _kLoggerName,
        error: e,
        stackTrace: st,
      );
    }
  }

  Future<void> _dispatchHostRpc(Map<String, Object?> rpcPayload) async {
    try {
      await WebIframeSecurityPolicy.dispatchHostRpcSafely(
        rpcPayload: rpcPayload,
        handler: _rpcHandler,
        postCommand: postCommand,
      );
    } catch (e, st) {
      developer.log(
        'Unexpected error during sandbox host RPC dispatch',
        name: _kLoggerName,
        error: e,
        stackTrace: st,
      );
    }
  }

  /// Updates the `srcdoc` payload of the active iframe.
  void updateSrcDoc(String preparedHtml) {
    final web.HTMLIFrameElement? iframe = _iframe;
    if (iframe != null) {
      iframe.srcdoc = preparedHtml.toJS;
    }
  }

  /// Sends a structured command (`click`, `input`, `inspect_dom`, `eval`, or RPC result) to the iframe.
  void postCommand(Map<String, Object?> command) {
    final Object? internalHandler = command[kIframeInternalSetRpcHandlerKey];
    if (internalHandler is Future<Map<String, Object?>> Function(
        Map<String, Object?>)) {
      _rpcHandler = internalHandler;
      return;
    }
    try {
      final JSAny? payload = command.jsify();
      _iframe?.contentWindow?.postMessage(
        payload,
        _kWildcardTargetOrigin.toJS,
      );
    } catch (e, st) {
      developer.log(
        'Failed to post command to sandbox iframe',
        name: _kLoggerName,
        error: e,
        stackTrace: st,
      );
    }
  }

  /// Releases any subscriptions held by this handle.
  void dispose() {
    final web.EventListener? listener = _messageListener;
    if (listener != null) {
      web.window.removeEventListener(_kEventMessage, listener);
      _messageListener = null;
    }
    _iframe = null;
  }
}

/// Builds a live `<iframe sandbox="allow-scripts allow-forms allow-popups" srcdoc="...">` on Web.
Widget buildPlatformWebIframe({
  required String viewKey,
  required String preparedHtml,
  required WebIframeBridgeHandle handle,
  required ValueChanged<WebViewObservationEvent> onObservationEvent,
}) {
  return _PlatformWebIframeView(
    key: ValueKey<String>(viewKey),
    preparedHtml: preparedHtml,
    handle: handle,
    onObservationEvent: onObservationEvent,
  );
}

class _PlatformWebIframeView extends StatefulWidget {
  final String preparedHtml;
  final WebIframeBridgeHandle handle;
  final ValueChanged<WebViewObservationEvent> onObservationEvent;

  const _PlatformWebIframeView({
    super.key,
    required this.preparedHtml,
    required this.handle,
    required this.onObservationEvent,
  });

  @override
  State<_PlatformWebIframeView> createState() => _PlatformWebIframeViewState();
}

class _PlatformWebIframeViewState extends State<_PlatformWebIframeView> {
  late final String _viewType;

  @override
  void initState() {
    super.initState();
    assert(
      WebIframeSecurityPolicy.validateSandboxAllowFlags(
        kWebSandboxIframeAllowFlags,
      ),
      'Invalid sandbox attribute configuration: $kWebSandboxIframeAllowFlags',
    );
    _iframeViewCounter += 1;
    _viewType = '$_kViewTypePrefix$_iframeViewCounter';
    final web.HTMLIFrameElement iframe =
        web.document.createElement(_kTagIframe) as web.HTMLIFrameElement;
    iframe.style
      ..border = _kStyleBorderNone
      ..width = _kStyleFullExtent
      ..height = _kStyleFullExtent
      ..backgroundColor = _kStyleWhiteBackground;
    iframe.setAttribute(
      _kAttrSandbox,
      kWebSandboxIframeAllowFlags,
    );
    iframe.srcdoc = widget.preparedHtml.toJS;

    widget.handle._attach(iframe, widget.onObservationEvent);
    ui_web.platformViewRegistry.registerViewFactory(
      _viewType,
      (int viewId) => iframe,
    );
  }

  @override
  void didUpdateWidget(covariant _PlatformWebIframeView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.preparedHtml != widget.preparedHtml) {
      widget.handle.updateSrcDoc(widget.preparedHtml);
    }
  }

  @override
  Widget build(BuildContext context) {
    return HtmlElementView(viewType: _viewType);
  }
}
