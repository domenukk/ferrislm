import 'dart:async';
import 'dart:io';

import 'package:ferrislm_app/src/features/studio/models/webview_observation_event.dart';
import 'package:ferrislm_app/src/features/studio/presentation/webview_iframe_security_policy.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kAppRelativeIframeWebPath =
    'lib/src/features/studio/presentation/webview_iframe_web.dart';
const String _kRepoRelativeIframeWebPath =
    'app/lib/src/features/studio/presentation/webview_iframe_web.dart';
const int _kMaxParentWalkDepth = 6;

File _resolveWebViewIframeWebFile() {
  Directory current = Directory.current.absolute;
  for (int depth = 0; depth <= _kMaxParentWalkDepth; depth++) {
    final File fromAppRoot =
        File('${current.path}/$_kAppRelativeIframeWebPath');
    if (fromAppRoot.existsSync()) {
      return fromAppRoot;
    }
    final File fromRepoRoot =
        File('${current.path}/$_kRepoRelativeIframeWebPath');
    if (fromRepoRoot.existsSync()) {
      return fromRepoRoot;
    }
    final Directory parent = current.parent;
    if (parent.path == current.path) {
      break;
    }
    current = parent;
  }
  throw StateError(
    'Unable to locate $_kAppRelativeIframeWebPath from ${Directory.current.path}',
  );
}

void main() {
  group('WebIframeSecurityPolicy behavioral security tests ([S-03])', () {
    test(
      'validateSandboxAllowFlags accepts hardened policy and rejects dangerous sandbox tokens',
      () {
        expect(
          WebIframeSecurityPolicy.validateSandboxAllowFlags(
            kWebSandboxIframeAllowFlags,
          ),
          isTrue,
        );
        expect(
          WebIframeSecurityPolicy.validateSandboxAllowFlags('allow-scripts'),
          isTrue,
        );
        expect(
          WebIframeSecurityPolicy.validateSandboxAllowFlags(''),
          isFalse,
        );
        expect(
          WebIframeSecurityPolicy.validateSandboxAllowFlags('   '),
          isFalse,
        );
        expect(
          WebIframeSecurityPolicy.validateSandboxAllowFlags('allow-forms'),
          isFalse,
          reason: 'Must require allow-scripts token',
        );
        expect(
          WebIframeSecurityPolicy.validateSandboxAllowFlags(
            'allow-scripts allow-modals',
          ),
          isFalse,
          reason:
              'Must reject allow-modals to prevent alert()/prompt() UI lockup',
        );
        expect(
          WebIframeSecurityPolicy.validateSandboxAllowFlags(
            'allow-scripts allow-same-origin',
          ),
          isFalse,
          reason:
              'Must reject allow-same-origin to preserve opaque null origin',
        );
        expect(
          WebIframeSecurityPolicy.validateSandboxAllowFlags(
            'allow-scripts ALLOW-SAME-ORIGIN',
          ),
          isFalse,
          reason:
              'Case-insensitive sandbox token check must reject allow-same-origin',
        );
        expect(
          WebIframeSecurityPolicy.validateSandboxAllowFlags(
            'allow-scripts allow-top-navigation',
          ),
          isFalse,
        );
        expect(
          WebIframeSecurityPolicy.validateSandboxAllowFlags(
            'allow-scripts allow-popups-to-escape-sandbox',
          ),
          isFalse,
        );
        expect(
          WebIframeSecurityPolicy.validateSandboxAllowFlags(
            'allow-scripts allow-unknown-capability',
          ),
          isFalse,
        );
      },
    );

    test(
      'isTrustedIframeMessage rejects missing contentWindow, mismatched source, and non-opaque origins',
      () {
        expect(
          WebIframeSecurityPolicy.isTrustedIframeMessage(
            hasExpectedWindow: false,
            sourceMatchesExpectedWindow: false,
            origin: kOpaqueSandboxOrigin,
          ),
          isFalse,
        );
        expect(
          WebIframeSecurityPolicy.isTrustedIframeMessage(
            hasExpectedWindow: false,
            sourceMatchesExpectedWindow: true,
            origin: kOpaqueSandboxOrigin,
          ),
          isFalse,
        );
        expect(
          WebIframeSecurityPolicy.isTrustedIframeMessage(
            hasExpectedWindow: true,
            sourceMatchesExpectedWindow: false,
            origin: kOpaqueSandboxOrigin,
          ),
          isFalse,
          reason: 'Spoofed parent/sibling window message must be rejected',
        );
        expect(
          WebIframeSecurityPolicy.isTrustedIframeMessage(
            hasExpectedWindow: true,
            sourceMatchesExpectedWindow: true,
            origin: 'https://evil.example',
          ),
          isFalse,
          reason:
              'Non-opaque origin must be rejected for sandboxed srcdoc iframe',
        );
        expect(
          WebIframeSecurityPolicy.isTrustedIframeMessage(
            hasExpectedWindow: true,
            sourceMatchesExpectedWindow: true,
            origin: 'http://localhost:8080',
          ),
          isFalse,
        );
        expect(
          WebIframeSecurityPolicy.isTrustedIframeMessage(
            hasExpectedWindow: true,
            sourceMatchesExpectedWindow: true,
            origin: kOpaqueSandboxOrigin,
          ),
          isTrue,
        );
      },
    );

    test(
      'routeVerifiedIframeMessage routes structured telemetry and RPCs while surviving malformed JSON',
      () async {
        final List<WebViewObservationEvent> observed =
            <WebViewObservationEvent>[];
        final List<Map<String, Object?>> rpcs = <Map<String, Object?>>[];

        WebIframeSecurityPolicy.routeVerifiedIframeMessage(
          dartData: <String, Object?>{
            kIframeEventKey: <String, Object?>{
              'event_type': 'console_log',
              'level': 'info',
              'message': 'hello_from_sandbox',
            },
            kIframeHostRpcKey: <String, Object?>{
              'rpc_id': 7,
              'api': 'kv.get',
              'args': <String, Object?>{'key': 'theme'},
            },
          },
          onObservationEvent: observed.add,
          onHostRpc: (Map<String, Object?> payload) async {
            rpcs.add(payload);
          },
        );

        WebIframeSecurityPolicy.routeVerifiedIframeMessage(
          dartData: '{"rpc_id": 8, "api": "kv.list"}',
          onObservationEvent: observed.add,
          onHostRpc: (Map<String, Object?> payload) async {
            rpcs.add(payload);
          },
        );

        // Malformed JSON starting with '{' is caught and logged cleanly without throwing.
        WebIframeSecurityPolicy.routeVerifiedIframeMessage(
          dartData: '{malformed_json!!!',
          onObservationEvent: observed.add,
          onHostRpc: (Map<String, Object?> payload) async {
            rpcs.add(payload);
          },
        );

        expect(observed, hasLength(1));
        expect(observed.single, isA<ConsoleLogObservationEvent>());
        expect(
          (observed.single as ConsoleLogObservationEvent).message,
          equals('hello_from_sandbox'),
        );
        expect(rpcs, hasLength(2));
        expect(rpcs[0]['rpc_id'], equals(7));
        expect(rpcs[1]['rpc_id'], equals(8));
      },
    );

    test(
      'dispatchHostRpcSafely catches synchronous throws and async Future rejections without leaking unhandled errors',
      () async {
        final List<Object> unhandledZoneErrors = <Object>[];
        final List<Object> loggedErrors = <Object>[];
        final List<Map<String, Object?>> postedCommands =
            <Map<String, Object?>>[];
        final Completer<void> done = Completer<void>();

        runZonedGuarded<void>(() {
          unawaited(() async {
            await WebIframeSecurityPolicy.dispatchHostRpcSafely(
              rpcPayload: const <String, Object?>{'rpc_id': 1, 'api': 'ok_api'},
              handler: (Map<String, Object?> req) async =>
                  <String, Object?>{'rpc_id': req['rpc_id'], 'ok': true},
              postCommand: postedCommands.add,
              onError: (Object err, StackTrace _) => loggedErrors.add(err),
            );

            await WebIframeSecurityPolicy.dispatchHostRpcSafely(
              rpcPayload: const <String, Object?>{
                'rpc_id': 2,
                'api': 'async_reject',
              },
              handler: (Map<String, Object?> _) =>
                  Future<Map<String, Object?>>.error(
                StateError('simulated async host RPC failure'),
              ),
              postCommand: postedCommands.add,
              onError: (Object err, StackTrace _) => loggedErrors.add(err),
            );

            await WebIframeSecurityPolicy.dispatchHostRpcSafely(
              rpcPayload: const <String, Object?>{
                'rpc_id': 3,
                'api': 'sync_throw',
              },
              handler: (Map<String, Object?> _) {
                throw ArgumentError('simulated sync host RPC throw');
              },
              postCommand: postedCommands.add,
              onError: (Object err, StackTrace _) => loggedErrors.add(err),
            );

            await Future<void>.delayed(const Duration(milliseconds: 20));
            if (!done.isCompleted) {
              done.complete();
            }
          }());
        }, (Object error, StackTrace _) {
          unhandledZoneErrors.add(error);
          if (!done.isCompleted) {
            done.complete();
          }
        });

        await done.future.timeout(const Duration(seconds: 5));

        expect(
          unhandledZoneErrors,
          isEmpty,
          reason:
              '_dispatchHostRpc / dispatchHostRpcSafely must never leak unhandled async rejections to the zone',
        );
        expect(postedCommands, hasLength(1));
        expect(
          postedCommands.single[kIframeHostRpcResultKey],
          equals(const <String, Object?>{'rpc_id': 1, 'ok': true}),
        );
        expect(loggedErrors, hasLength(2));
        expect(loggedErrors[0], isA<StateError>());
        expect(loggedErrors[1], isA<ArgumentError>());
      },
    );

    test(
      'webview_iframe_web.dart delegates DOM wiring to WebIframeSecurityPolicy via ancestor-resolved path',
      () {
        final File webBindingFile = _resolveWebViewIframeWebFile();
        final String source = webBindingFile.readAsStringSync();
        expect(
          source,
          contains('WebIframeSecurityPolicy.isTrustedIframeMessage'),
        );
        expect(
          source,
          contains('WebIframeSecurityPolicy.routeVerifiedIframeMessage'),
        );
        expect(
          source,
          contains('WebIframeSecurityPolicy.dispatchHostRpcSafely'),
        );
        expect(source, contains('kWebSandboxIframeAllowFlags'));
      },
    );
  });
}
