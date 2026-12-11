import 'dart:async';
import 'dart:js_interop';

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:web/web.dart' as web;

import 'remote_endpoint_probe.dart';

const String _kProbeHttpMethodGet = 'GET';
const String _kFetchRedirectError = 'error';

Future<EndpointProbeOutcome> performPlatformHttpProbe({
  required Uri uri,
  required Map<String, String> headers,
  required Duration timeout,
}) async {
  final Stopwatch stopwatch = Stopwatch()..start();
  final web.AbortController abortController = web.AbortController();
  final Timer timer = Timer(timeout, () => abortController.abort());
  try {
    final web.Headers jsHeaders = web.Headers();
    headers.forEach((String k, String v) => jsHeaders.set(k, v));
    final web.RequestInit init = web.RequestInit(
      method: _kProbeHttpMethodGet,
      headers: jsHeaders,
      redirect: _kFetchRedirectError,
      signal: abortController.signal,
    );
    final web.Response response =
        await web.window.fetch(uri.toString().toJS, init).toDart.timeout(
              timeout,
            );
    stopwatch.stop();
    return EndpointProbeOutcome(
      reachable: true,
      statusCode: response.status,
      latencyMs: stopwatch.elapsedMilliseconds,
    );
  } on TimeoutException {
    abortController.abort();
    stopwatch.stop();
    return EndpointProbeOutcome(
      reachable: false,
      latencyMs: stopwatch.elapsedMilliseconds,
      errorMessage: 'Connection timed out',
    );
  } catch (err, stackTrace) {
    debugPrint('Remote endpoint web probe failed for $uri: $err\n$stackTrace');
    stopwatch.stop();
    return EndpointProbeOutcome(
      reachable: false,
      latencyMs: stopwatch.elapsedMilliseconds,
      errorMessage: 'Unreachable ($err)',
    );
  } finally {
    timer.cancel();
  }
}

Future<bool> platformExecutableExists(String command) async => false;
