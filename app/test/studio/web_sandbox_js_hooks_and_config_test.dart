import 'package:ferrislm_app/src/features/studio/models/webview_observation_event.dart';
import 'package:ferrislm_app/src/features/studio/presentation/webview_sandbox_bridge.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('L136.A.1 & L136.B.1 Web Sandbox Backend Config & Custom JS Host Hooks',
      () {
    test(
        'WebSandboxBackendMode parses wire names and WebSandboxUserConfig updates cleanly',
        () {
      expect(
        WebSandboxBackendMode.fromWireName('playwright_headless'),
        equals(WebSandboxBackendMode.playwrightHeadless),
      );
      expect(
        WebSandboxBackendMode.fromWireName('native_platform_webview'),
        equals(WebSandboxBackendMode.nativePlatformWebView),
      );
      expect(
        WebSandboxBackendMode.fromWireName('web_iframe_srcdoc'),
        equals(WebSandboxBackendMode.webIframeSrcDoc),
      );
      expect(
        WebSandboxBackendMode.fromWireName('embedded_dom_engine'),
        equals(WebSandboxBackendMode.embeddedDomEngine),
      );
      expect(
        WebSandboxBackendMode.fromWireName('unknown_value'),
        equals(WebSandboxBackendMode.auto),
      );

      const initial = WebSandboxUserConfig();
      final updated = initial.copyWith(
        preferredBackend: WebSandboxBackendMode.playwrightHeadless,
        cdpEndpoint: 'ws://127.0.0.1:9222/devtools/browser/1',
        headless: false,
        viewportWidth: 1440,
        viewportHeight: 900,
        initScripts: const <String>['window.__ready = true;'],
      );
      expect(
          updated.preferredBackend, WebSandboxBackendMode.playwrightHeadless);
      expect(updated.cdpEndpoint, 'ws://127.0.0.1:9222/devtools/browser/1');
      expect(updated.headless, isFalse);
      expect(updated.viewportWidth, 1440);
      expect(updated.viewportHeight, 900);
      expect(updated.initScripts, contains('window.__ready = true;'));
    });

    test(
        'WebViewSandboxController registers JS host APIs, generates bootstrap JS, and resolves RPCs',
        () async {
      final controller = WebViewSandboxController();
      final observedEvents = <WebViewObservationEvent>[];
      final sub = controller.onObservationEvent.listen(observedEvents.add);

      controller.registerJsHostApi(
        'workspace.Echo',
        (Map<String, dynamic> args) async {
          return <String, Object?>{
            'echoed': args['msg'],
            'count': (args['count'] as int? ?? 0) + 1,
          };
        },
        jsWrapperScript:
            'window.myEcho = (msg, count) => window.flmHost.invoke("workspace.Echo", { msg, count });',
      );

      expect(controller.registeredHostApis, contains('workspace.Echo'));

      final bootstrapScripts = controller.buildCustomJsBootstrapScripts();
      final preparedHtml = WebViewSandboxBridge.prepareHtmlPayload(
        '<!DOCTYPE html><html><head><title>Hook Test</title></head><body></body></html>',
        customJsBootstrapScripts: bootstrapScripts,
      );
      expect(preparedHtml, contains('id="flm-observer-shim"'));
      expect(preparedHtml, contains('window.flmHost'));
      expect(preparedHtml, contains('id="flm-custom-js-hooks"'));
      expect(
        preparedHtml,
        contains('window.flmHost.registerHook("workspace.Echo");'),
      );
      expect(preparedHtml, contains('window.myEcho ='));

      // Invoke via evaluateJs('await window.flmHost.invoke(...)')
      final evalRes = await controller.evaluateJs(
        'await window.flmHost.invoke("workspace.Echo", {"msg": "hello-dart", "count": 41})',
      );
      expect(
        evalRes,
        equals(<String, Object?>{'echoed': 'hello-dart', 'count': 42}),
      );
      expect(
        controller.lastHostRpcResult,
        equals(<String, Object?>{'echoed': 'hello-dart', 'count': 42}),
      );

      // Invoke via structured iframe/WebView postMessage RPC payload
      final rpcResp = await controller.handleHostRpcPayload(<String, Object?>{
        'rpc_id': 7,
        'api': 'workspace.Echo',
        'args': <String, Object?>{'msg': 'from-iframe', 'count': 9},
      });
      expect(rpcResp['rpc_id'], equals(7));
      expect(rpcResp['ok'], isTrue);
      expect(
        rpcResp['result'],
        equals(<String, Object?>{'echoed': 'from-iframe', 'count': 10}),
      );

      // Disabling allowCustomHostApis rejects host RPC calls
      controller.updateConfig(
        controller.config.copyWith(allowCustomHostApis: false),
      );
      final deniedResp =
          await controller.handleHostRpcPayload(<String, Object?>{
        'rpc_id': 8,
        'api': 'workspace.Echo',
        'args': <String, Object?>{'msg': 'blocked'},
      });
      expect(deniedResp['rpc_id'], equals(8));
      expect(deniedResp['ok'], isFalse);
      expect(deniedResp['error'].toString(), contains('disabled'));

      await sub.cancel();
      controller.dispose();
    });

    testWidgets(
      'WebViewSandboxBridgeWidget switches backend mode via selector and reports real script error line/column',
      (WidgetTester tester) async {
        final controller = WebViewSandboxController();
        final events = <WebViewObservationEvent>[];

        const htmlWithErrorOnLine5 = '<!DOCTYPE html>\n'
            '<html>\n'
            '<head><title>Error Line Test</title></head>\n'
            '<body>\n'
            '  <script>   throw new Error("Boom on line 5");</script>\n'
            '</body>\n'
            '</html>';

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 800,
                height: 600,
                child: WebViewSandboxBridgeWidget(
                  htmlContent: htmlWithErrorOnLine5,
                  projectId: 'proj1',
                  artifactId: 'app',
                  initialPath: 'app.html',
                  controller: controller,
                  onObservationEvent: events.add,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final runtimeErrors =
            events.whereType<RuntimeErrorObservationEvent>().toList();
        expect(runtimeErrors, isNotEmpty);
        final firstErr = runtimeErrors.first;
        expect(firstErr.message, contains('Boom on line 5'));
        expect(firstErr.sourceLine, equals(5));
        expect(firstErr.sourceColumn, equals(14));
        expect(firstErr.stackTrace, contains('app.html:5:14'));

        // Switch backend mode using the toolbar selector
        expect(controller.backendMode, equals(WebSandboxBackendMode.auto));
        await tester
            .tap(find.byKey(const Key('webview_backend_mode_selector')));
        await tester.pumpAndSettle();

        await tester.tap(
          find.byKey(const Key('webview_backend_mode_embedded_dom_engine')),
        );
        await tester.pumpAndSettle();

        expect(
          controller.backendMode,
          equals(WebSandboxBackendMode.embeddedDomEngine),
        );
        expect(
          find.byKey(const Key('webview_backend_mode_label')),
          findsOneWidget,
        );
        expect(find.text('Embedded DOM'), findsOneWidget);

        controller.dispose();
      },
    );
  });
}
