import 'dart:async';
import 'dart:io';

import 'remote_endpoint_probe.dart';

Future<EndpointProbeOutcome> performPlatformHttpProbe({
  required Uri uri,
  required Map<String, String> headers,
  required Duration timeout,
}) async {
  final HttpClient client = HttpClient()..connectionTimeout = timeout;
  final Stopwatch stopwatch = Stopwatch()..start();
  try {
    final HttpClientRequest request = await client.getUrl(uri).timeout(timeout);
    request.followRedirects = false;
    headers.forEach(request.headers.set);
    final HttpClientResponse response = await request.close().timeout(timeout);
    await response.drain<void>().timeout(timeout);
    stopwatch.stop();
    return EndpointProbeOutcome(
      reachable: true,
      statusCode: response.statusCode,
      latencyMs: stopwatch.elapsedMilliseconds,
    );
  } on TimeoutException {
    stopwatch.stop();
    return EndpointProbeOutcome(
      reachable: false,
      latencyMs: stopwatch.elapsedMilliseconds,
      errorMessage: 'Connection timed out',
    );
  } on SocketException catch (err) {
    stopwatch.stop();
    return EndpointProbeOutcome(
      reachable: false,
      latencyMs: stopwatch.elapsedMilliseconds,
      errorMessage: err.message.isNotEmpty ? err.message : 'Unreachable host',
    );
  } on HttpException catch (err) {
    stopwatch.stop();
    return EndpointProbeOutcome(
      reachable: false,
      latencyMs: stopwatch.elapsedMilliseconds,
      errorMessage: err.message,
    );
  } on HandshakeException catch (err) {
    stopwatch.stop();
    return EndpointProbeOutcome(
      reachable: false,
      latencyMs: stopwatch.elapsedMilliseconds,
      errorMessage:
          err.message.isNotEmpty ? err.message : 'TLS handshake failed',
    );
  } on Object catch (err) {
    stopwatch.stop();
    return EndpointProbeOutcome(
      reachable: false,
      latencyMs: stopwatch.elapsedMilliseconds,
      errorMessage: err.toString(),
    );
  } finally {
    client.close(force: true);
  }
}

String _readHostPathEnv() {
  if (!Platform.isWindows) {
    return Platform.environment['PATH'] ?? '';
  }
  for (final MapEntry<String, String> entry in Platform.environment.entries) {
    if (entry.key.toUpperCase() == 'PATH' && entry.value.isNotEmpty) {
      return entry.value;
    }
  }
  return '';
}

Future<bool> platformExecutableExists(String command) async {
  final String trimmed = command.trim();
  if (trimmed.isEmpty) return false;
  if (trimmed.contains('/') || trimmed.contains(r'\')) {
    return File(trimmed).existsSync();
  }
  final String pathEnv = _readHostPathEnv();
  final String separator = Platform.isWindows ? ';' : ':';
  final List<String> extensions = Platform.isWindows
      ? const <String>['', '.exe', '.cmd', '.bat']
      : const <String>[''];
  for (final String dir in pathEnv.split(separator)) {
    final String cleanDir = dir.trim().replaceAll('"', '');
    if (cleanDir.isEmpty) continue;
    for (final String ext in extensions) {
      final File candidate = File(
        '$cleanDir${Platform.pathSeparator}$trimmed$ext',
      );
      if (candidate.existsSync()) {
        return true;
      }
    }
  }
  return false;
}
