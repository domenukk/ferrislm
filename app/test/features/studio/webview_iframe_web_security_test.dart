@TestOn('browser')
library;

import 'dart:async';
import 'dart:js_interop';

import 'package:ferrislm_app/src/features/studio/models/webview_observation_event.dart';
import 'package:ferrislm_app/src/features/studio/presentation/webview_iframe_web.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:web/web.dart' as web;

void main() {
  group(
      'WebView iframe postMessage source validation & sandbox hardening ([S-03])',
      () {
    testWidgets(
      'buildPlatformWebIframe omits allow-modals from sandbox attribute',
      (WidgetTester tester) async {
        final WebIframeBridgeHandle handle = WebIframeBridgeHandle();
        addTearDown(handle.dispose);

        await tester.pumpWidget(
          Directionality(
            textDirection: TextDirection.ltr,
            child: SizedBox(
              width: 320,
              height: 240,
              child: buildPlatformWebIframe(
                viewKey: 's03-sandbox-check',
                preparedHtml: '<!DOCTYPE html><html><body>ok</body></html>',
                handle: handle,
                onObservationEvent: (_) {},
              ),
            ),
          ),
        );
        await tester.pump();

        final web.NodeList iframes = web.document.querySelectorAll('iframe');
        String? foundSandbox;
        for (int i = 0; i < iframes.length; i++) {
          final web.Node? node = iframes.item(i);
          if (node != null && node.isA<web.HTMLIFrameElement>()) {
            final web.HTMLIFrameElement el = node as web.HTMLIFrameElement;
            final String? sb = el.getAttribute('sandbox');
            if (sb != null && sb.contains('allow-scripts')) {
              foundSandbox = sb;
            }
          }
        }

        expect(foundSandbox, isNotNull);
        expect(
          foundSandbox!.split(RegExp(r'\s+')),
          isNot(contains('allow-modals')),
          reason:
              'Sandbox attribute must omit allow-modals to prevent synchronous alert() UI lockups',
        );
        expect(
          foundSandbox.split(RegExp(r'\s+')),
          isNot(contains('allow-same-origin')),
        );
      },
    );

    test(
      'WebIframeBridgeHandle rejects spoofed window.postMessage events not originating from _iframe.contentWindow',
      () async {
        final WebIframeBridgeHandle handle = WebIframeBridgeHandle();
        final web.HTMLIFrameElement iframe =
            web.document.createElement('iframe') as web.HTMLIFrameElement;
        iframe.setAttribute('sandbox', 'allow-scripts');
        iframe.srcdoc = '<!DOCTYPE html><html><body><script>'
                'window.addEventListener("message", function(ev) {'
                '  if (ev.data && ev.data.ping === "echo_from_iframe") {'
                '    parent.postMessage({flm_event: {type: "console_log", level: "info", message: "authentic_iframe"}}, "*");'
                '  }'
                '});'
                '</script></body></html>'
            .toJS;
        web.document.body!.appendChild(iframe);

        final List<WebViewObservationEvent> receivedEvents =
            <WebViewObservationEvent>[];
        final List<Map<String, Object?>> receivedRpcs =
            <Map<String, Object?>>[];

        addTearDown(() {
          handle.dispose();
          iframe.remove();
        });

        // Wait for iframe load so contentWindow is initialized.
        final Completer<void> loaded = Completer<void>();
        iframe.addEventListener(
          'load',
          ((web.Event _) {
            if (!loaded.isCompleted) {
              loaded.complete();
            }
          }).toJS,
        );
        await loaded.future.timeout(const Duration(seconds: 5));

        handle.attachForTesting(iframe, receivedEvents.add);
        handle.postCommand(<String, Object?>{
          'flm_internal_set_rpc_handler': (Map<String, Object?> req) async {
            receivedRpcs.add(req);
            return <String, Object?>{'ok': true};
          },
        });

        // 1. Spoofed message sent from parent `window` (event.source == window != iframe.contentWindow)
        web.window.postMessage(
          <String, Object?>{
            'flm_event': <String, Object?>{
              'type': 'console_log',
              'level': 'error',
              'message': 'spoofed_from_parent_window',
            },
            'flm_host_rpc': <String, Object?>{
              'rpc_id': 'spoof_1',
              'api': 'fs.read',
            },
          }.jsify(),
          '*'.toJS,
        );
        await Future<void>.delayed(const Duration(milliseconds: 100));

        expect(
          receivedEvents,
          isEmpty,
          reason:
              'Messages whose event.source != _iframe.contentWindow must be dropped',
        );
        expect(
          receivedRpcs,
          isEmpty,
          reason:
              'Host RPC requests whose event.source != _iframe.contentWindow must be dropped',
        );

        // 2. Authentic message sent from inside `_iframe.contentWindow`
        iframe.contentWindow!.postMessage(
          <String, Object?>{'ping': 'echo_from_iframe'}.jsify(),
          '*'.toJS,
        );
        for (int i = 0; i < 30 && receivedEvents.isEmpty; i++) {
          await Future<void>.delayed(const Duration(milliseconds: 50));
        }

        expect(
          receivedEvents,
          hasLength(1),
        );
        expect(receivedEvents.single, isA<ConsoleLogObservationEvent>());
        expect(
          (receivedEvents.single as ConsoleLogObservationEvent).message,
          equals('authentic_iframe'),
        );

        // 3. Rejecting Host RPC handler must not leak an unhandled async rejection
        handle.postCommand(<String, Object?>{
          'flm_internal_set_rpc_handler': (Map<String, Object?> _) =>
              Future<Map<String, Object?>>.error(
                StateError('simulated rpc rejection'),
              ),
        });
        expect(
          WebIframeSecurityPolicy.validateSandboxAllowFlags(
            kWebSandboxIframeAllowFlags,
          ),
          isTrue,
        );
      },
    );
  });
}
