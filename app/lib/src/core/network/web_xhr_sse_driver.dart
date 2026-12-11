import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'http_transport.dart';

/// Platform-neutral interface over browser `XMLHttpRequest` enabling deterministic
/// unit testing of W3C synchronous `abort()` -> `onloadend` and `HEADERS_RECEIVED` semantics.
abstract interface class WebXhrAdapter {
  static const int readyStateHeadersReceived = 2;

  int get readyState;
  int get status;
  String get responseText;
  set timeoutMs(int milliseconds);

  String getAllResponseHeaders();
  void open(String method, String url);
  void setRequestHeader(String name, String value);
  void send(String? body);
  void abort();

  set onReadyStateChange(void Function()? handler);
  set onProgress(void Function()? handler);
  set onLoad(void Function()? handler);
  set onLoadEnd(void Function()? handler);
  set onError(void Function()? handler);
  set onAbort(void Function()? handler);
  set onTimeout(void Function()? handler);
}

/// Optional raw-binary payload extension for [WebXhrAdapter].
abstract interface class BinaryWebXhrAdapter implements WebXhrAdapter {
  void sendBytes(Uint8List bodyBytes);
}

/// Parses raw CRLF/LF HTTP response header lines into lowercase header keys.
Map<String, String> parseRawXhrResponseHeaders(String raw) {
  final Map<String, String> out = <String, String>{};
  if (raw.trim().isEmpty) return out;
  for (final String line in const LineSplitter().convert(raw)) {
    final int colon = line.indexOf(':');
    if (colon > 0) {
      final String k = line.substring(0, colon).trim().toLowerCase();
      final String v = line.substring(colon + 1).trim();
      if (k.isNotEmpty) {
        out[k] = v;
      }
    }
  }
  return out;
}

/// Drives non-streaming HTTP requests over [WebXhrAdapter] with explicit `onabort` handling.
abstract final class WebXhrRequestDriver {
  static Future<HttpResponseData> sendWithBody({
    required WebXhrAdapter Function() createXhr,
    required String method,
    required Uri uri,
    required Duration connectTimeout,
    required Map<String, String>? headers,
    required String? body,
  }) {
    final Completer<HttpResponseData> completer = Completer<HttpResponseData>();
    final WebXhrAdapter xhr = createXhr();
    xhr.open(method, uri.toString());
    xhr.timeoutMs = connectTimeout.inMilliseconds;
    headers?.forEach(xhr.setRequestHeader);

    xhr.onLoad = () {
      if (!completer.isCompleted) {
        completer.complete(
          HttpResponseData(
            statusCode: xhr.status,
            body: xhr.responseText,
            headers: parseRawXhrResponseHeaders(xhr.getAllResponseHeaders()),
          ),
        );
      }
    };

    xhr.onTimeout = () {
      if (!completer.isCompleted) {
        completer.completeError(
          TimeoutException('HTTP $method $uri timed out', connectTimeout),
        );
      }
    };

    xhr.onAbort = () {
      if (!completer.isCompleted) {
        completer.completeError(
          HttpTransportException('HTTP request aborted: $method $uri'),
        );
      }
    };

    xhr.onError = () {
      if (!completer.isCompleted) {
        completer.completeError(
          HttpTransportException('Network error $method $uri'),
        );
      }
    };

    xhr.send(body);
    return completer.future;
  }

  static Future<HttpResponseData> sendWithBytes({
    required WebXhrAdapter Function() createXhr,
    required String method,
    required Uri uri,
    required Duration connectTimeout,
    required Map<String, String>? headers,
    required Uint8List bodyBytes,
  }) {
    final Completer<HttpResponseData> completer = Completer<HttpResponseData>();
    final WebXhrAdapter xhr = createXhr();
    if (xhr is! BinaryWebXhrAdapter) {
      return Future<HttpResponseData>.error(
        UnsupportedError(
          'WebXhrAdapter does not support raw binary sendBytes() payloads.',
        ),
      );
    }
    xhr.open(method, uri.toString());
    xhr.timeoutMs = connectTimeout.inMilliseconds;
    headers?.forEach(xhr.setRequestHeader);

    xhr.onLoad = () {
      if (!completer.isCompleted) {
        completer.complete(
          HttpResponseData(
            statusCode: xhr.status,
            body: xhr.responseText,
            headers: parseRawXhrResponseHeaders(xhr.getAllResponseHeaders()),
          ),
        );
      }
    };

    xhr.onTimeout = () {
      if (!completer.isCompleted) {
        completer.completeError(
          TimeoutException('HTTP $method $uri timed out', connectTimeout),
        );
      }
    };

    xhr.onAbort = () {
      if (!completer.isCompleted) {
        completer.completeError(
          HttpTransportException('HTTP request aborted: $method $uri'),
        );
      }
    };

    xhr.onError = () {
      if (!completer.isCompleted) {
        completer.completeError(
          HttpTransportException('Network error $method $uri'),
        );
      }
    };

    xhr.sendBytes(bodyBytes);
    return completer.future;
  }
}

/// Drives Server-Sent Events (SSE) streaming over [WebXhrAdapter] with:
/// - `settled` guard preventing W3C synchronous `xhr.abort()` -> `onloadend` `StateError`s,
/// - `HEADERS_RECEIVED` (`readyState == 2`, `2xx`) transition from [connectTimeout] to [chunkIdleTimeout].
abstract final class WebXhrSseLifecycleDriver {
  static const String _kMethodPost = 'POST';
  static const String _kHeaderAccept = 'Accept';
  static const String _kMimeEventStream = 'text/event-stream';

  static Stream<String> streamSse({
    required WebXhrAdapter Function() createXhr,
    required Uri uri,
    required Duration connectTimeout,
    required Duration chunkIdleTimeout,
    required Map<String, String>? headers,
    required String? body,
  }) {
    final StreamController<String> controller = StreamController<String>();
    final WebXhrAdapter xhr = createXhr();
    Timer? connectOrChunkTimer;
    bool settled = false;

    void armWatchdog(Duration timeout) {
      connectOrChunkTimer?.cancel();
      connectOrChunkTimer = Timer(timeout, () {
        if (settled || controller.isClosed) {
          return;
        }
        settled = true;
        controller.addError(
          TimeoutException('SSE stream timed out on $uri', timeout),
        );
        unawaited(controller.close());
        xhr.abort();
      });
    }

    controller.onCancel = () {
      settled = true;
      connectOrChunkTimer?.cancel();
      xhr.abort();
    };

    xhr.open(_kMethodPost, uri.toString());
    xhr.setRequestHeader(_kHeaderAccept, _kMimeEventStream);
    headers?.forEach(xhr.setRequestHeader);
    armWatchdog(connectTimeout);

    int processedLength = 0;
    String remainder = '';

    xhr.onReadyStateChange = () {
      if (settled || controller.isClosed) {
        return;
      }
      if (xhr.readyState == WebXhrAdapter.readyStateHeadersReceived &&
          xhr.status >= 200 &&
          xhr.status < 300) {
        armWatchdog(chunkIdleTimeout);
      }
    };

    xhr.onProgress = () {
      if (settled || controller.isClosed) {
        return;
      }
      armWatchdog(chunkIdleTimeout);
      final String currentText = xhr.responseText;
      if (currentText.length > processedLength) {
        final String newChunk =
            remainder + currentText.substring(processedLength);
        processedLength = currentText.length;
        final List<String> lines = const LineSplitter().convert(newChunk);
        if (newChunk.endsWith('\n') || newChunk.endsWith('\r')) {
          remainder = '';
          for (final String line in lines) {
            if (!settled && !controller.isClosed) {
              controller.add(line);
            }
          }
        } else if (lines.isNotEmpty) {
          remainder = lines.last;
          for (int i = 0; i < lines.length - 1; i++) {
            if (!settled && !controller.isClosed) {
              controller.add(lines[i]);
            }
          }
        }
      }
    };

    xhr.onLoadEnd = () {
      connectOrChunkTimer?.cancel();
      if (settled || controller.isClosed) {
        return;
      }
      settled = true;
      final int status = xhr.status;
      if (status < 200 || status >= 300) {
        controller.addError(
          HttpResponseStatusException(
            uri: uri,
            statusCode: status,
            body: xhr.responseText,
            headers: parseRawXhrResponseHeaders(xhr.getAllResponseHeaders()),
          ),
        );
        unawaited(controller.close());
        return;
      }
      if (remainder.isNotEmpty) {
        controller.add(remainder);
        remainder = '';
      }
      unawaited(controller.close());
    };

    xhr.onAbort = () {
      connectOrChunkTimer?.cancel();
      if (settled || controller.isClosed) {
        return;
      }
      settled = true;
      controller.addError(
        HttpTransportException('SSE request aborted: $_kMethodPost $uri'),
      );
      unawaited(controller.close());
    };

    xhr.onError = () {
      connectOrChunkTimer?.cancel();
      if (settled || controller.isClosed) {
        return;
      }
      settled = true;
      controller.addError(
        HttpTransportException('Network error connecting to $uri'),
      );
      unawaited(controller.close());
    };

    xhr.send(body);
    return controller.stream;
  }
}
