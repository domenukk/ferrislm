import 'dart:convert';
import 'dart:io';

import 'package:ferrislm_app/src/core/markdown/html_fence_preview_modal.dart';
import 'package:ferrislm_app/src/features/studio/models/webview_observation_event.dart';
import 'package:ferrislm_app/src/features/studio/presentation/local_html_preview_server_io.dart';
import 'package:ferrislm_app/src/features/studio/presentation/webview_iframe_io.dart';
import 'package:ferrislm_app/src/features/studio/presentation/webview_sandbox_payload_preparer.dart';
import 'package:ferrislm_app/src/features/studio/presentation/webview_sandbox_scripts.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

final class _PassthroughHttpOverrides extends HttpOverrides {}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('LocalHtmlPreviewServer', () {
    test(
      'serves published HTML on loopback with strict security headers, rejects wrong tokens & POST, and rotates token',
      () => HttpOverrides.runWithHttpOverrides(() async {
        final LocalHtmlPreviewServer server = LocalHtmlPreviewServer();
        final HttpClient client = HttpClient();
        addTearDown(() async {
          client.close(force: true);
          await server.close();
        });

        const String sampleHtml =
            '<!doctype html><html><body><canvas id="game"></canvas></body></html>';
        final Uri firstUri = await server.publishHtml(sampleHtml);
        expect(firstUri.scheme, 'http');
        expect(firstUri.host, '127.0.0.1');
        expect(firstUri.port, greaterThan(0));

        final HttpClientRequest getReq = await client.getUrl(firstUri);
        final HttpClientResponse getResp = await getReq.close();
        final String body = await utf8.decodeStream(getResp);
        expect(getResp.statusCode, HttpStatus.ok);
        expect(body, sampleHtml);
        expect(getResp.headers.value('x-content-type-options'), 'nosniff');
        expect(getResp.headers.value('cache-control'), 'no-store');
        expect(getResp.headers.value('referrer-policy'), 'no-referrer');
        final String? csp = getResp.headers.value('content-security-policy');
        expect(csp, isNotNull);
        expect(csp, contains("frame-ancestors 'none'"));

        // Wrong token returns 404.
        final Uri wrongUri =
            firstUri.replace(path: '/preview/0000000000000000/');
        final HttpClientRequest wrongReq = await client.getUrl(wrongUri);
        final HttpClientResponse wrongResp = await wrongReq.close();
        await wrongResp.drain<void>();
        expect(wrongResp.statusCode, HttpStatus.notFound);

        // Non-GET/HEAD returns 405.
        final HttpClientRequest postReq = await client.postUrl(firstUri);
        final HttpClientResponse postResp = await postReq.close();
        await postResp.drain<void>();
        expect(postResp.statusCode, HttpStatus.methodNotAllowed);

        // Republishing rotates the token and invalidates the old URI.
        final Uri secondUri = await server.publishHtml('<p>v2</p>');
        expect(secondUri.path, isNot(firstUri.path));
        final HttpClientRequest staleReq = await client.getUrl(firstUri);
        final HttpClientResponse staleResp = await staleReq.close();
        await staleResp.drain<void>();
        expect(staleResp.statusCode, HttpStatus.notFound);
      }, _PassthroughHttpOverrides()),
    );
  });

  group('Opaque-origin storage polyfill', () {
    test(
        'prepareHtmlPayload injects storage polyfill idempotently even when telemetry is off',
        () {
      const String raw =
          '<!doctype html><html><head><title>Snake</title></head><body><script>localStorage.setItem("hi","1");</script></body></html>';
      final String prepared = WebViewSandboxBridge.prepareHtmlPayload(
        raw,
        injectTelemetry: false,
      );
      expect(prepared, contains(kOpaqueStoragePolyfillId));
      expect(
        prepared.indexOf(kOpaqueStoragePolyfillId),
        lessThan(prepared.indexOf('localStorage.setItem')),
      );
      final String twice = WebViewSandboxBridge.prepareHtmlPayload(
        prepared,
        injectTelemetry: false,
      );
      expect(
        RegExp(kOpaqueStoragePolyfillId).allMatches(twice).length,
        1,
      );
    });
  });

  group('Native WebIframeBridgeHandle & PlatformView routing', () {
    test(
        'queues commands until Android PlatformView attaches and routes observer events',
        () async {
      debugEmbeddedAndroidWebViewOverride = true;
      addTearDown(() => debugEmbeddedAndroidWebViewOverride = null);
      const int testViewId = 77;
      final MethodChannel channel = MethodChannel(
        '${SandboxWebViewChannelConfig.channelPrefix}$testViewId',
      );
      final List<MethodCall> outgoing = <MethodCall>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, (MethodCall call) async {
        outgoing.add(call);
        return true;
      });
      addTearDown(() {
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(channel, null);
      });

      final List<WebViewObservationEvent> events = <WebViewObservationEvent>[];
      final WebIframeBridgeHandle handle = WebIframeBridgeHandle();
      handle.updateSrcDoc('<html><body>queued</body></html>');
      handle.postCommand(<String, Object?>{'flm_cmd': 'inspect_dom'});
      expect(outgoing, isEmpty);

      handle.attachPlatformView(
        testViewId,
        onObservationEvent: events.add,
      );
      await Future<void>.delayed(Duration.zero);

      expect(outgoing.map((MethodCall c) => c.method), <String>[
        'updateSrcDoc',
        'postCommand',
      ]);

      final ByteData encodedCall = const StandardMethodCodec().encodeMethodCall(
        MethodCall(
          SandboxWebViewChannelConfig.callbackObserverEvent,
          jsonEncode(<String, Object?>{
            'event_type': 'console_log',
            'level': 'info',
            'message': 'game loop ready',
            'timestamp_ms': 1234,
          }),
        ),
      );
      await TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .handlePlatformMessage(channel.name, encodedCall, (ByteData? _) {});

      expect(events, hasLength(1));
      expect(events.single, isA<ConsoleLogObservationEvent>());
      expect(
        (events.single as ConsoleLogObservationEvent).message,
        'game loop ready',
      );

      handle.dispose();
      await Future<void>.delayed(Duration.zero);
      expect(outgoing.last.method, 'dispose');
    });

    testWidgets(
      'buildPlatformWebIframe renders AndroidView when native Android WebView is enabled',
      (WidgetTester tester) async {
        debugEmbeddedAndroidWebViewOverride = true;
        addTearDown(() => debugEmbeddedAndroidWebViewOverride = null);
        expect(kSupportsRealIframeWebView, isTrue);

        final WebIframeBridgeHandle handle = WebIframeBridgeHandle();
        addTearDown(handle.dispose);
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: buildPlatformWebIframe(
                viewKey: 'test-android-game',
                preparedHtml: '<html><body>hi</body></html>',
                handle: handle,
                onObservationEvent: (_) {},
              ),
            ),
          ),
        );
        final AndroidView view =
            tester.widget<AndroidView>(find.byType(AndroidView));
        expect(view.viewType, SandboxWebViewChannelConfig.viewType);
      },
    );

    testWidgets(
      'HtmlFencePreviewModal exposes Open in browser action on non-embedded IO host',
      (WidgetTester tester) async {
        debugEmbeddedAndroidWebViewOverride = false;
        addTearDown(() => debugEmbeddedAndroidWebViewOverride = null);
        expect(kSupportsRealIframeWebView, isFalse);

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Builder(
                builder: (BuildContext ctx) => TextButton(
                  onPressed: () => showHtmlFencePreviewModal(
                    ctx,
                    html:
                        '<!doctype html><html><body><canvas></canvas></body></html>',
                    title: 'snake.html',
                  ),
                  child: const Text('Open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.text('Open'));
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('html_fence_preview_unavailable_notice')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('html_fence_preview_open_browser_button')),
          findsOneWidget,
        );
      },
    );
  });
}
