import 'package:flutter/widgets.dart';

import '../models/webview_observation_event.dart';

/// Whether the current platform embeds a live HTML5 `<iframe srcdoc>` element.
const bool kSupportsRealIframeWebView = false;

/// Handle for dispatching commands to a live `<iframe srcdoc>` on Flutter Web.
class WebIframeBridgeHandle {
  /// Updates the `srcdoc` payload of the active iframe.
  void updateSrcDoc(String preparedHtml) {}

  /// Sends a structured command (`click`, `input`, `inspect_dom`, `eval`) to the iframe.
  void postCommand(Map<String, Object?> command) {}

  /// Releases any subscriptions held by this handle.
  void dispose() {}
}

/// Builds a live `<iframe sandbox="allow-scripts" srcdoc="...">` when running on Web.
Widget buildPlatformWebIframe({
  required String viewKey,
  required String preparedHtml,
  required WebIframeBridgeHandle handle,
  required ValueChanged<WebViewObservationEvent> onObservationEvent,
}) {
  return const SizedBox.shrink();
}
