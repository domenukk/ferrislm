import 'dart:async' show TimeoutException;
import 'dart:typed_data';

import 'http_transport_stub.dart'
    if (dart.library.io) 'http_transport_io.dart'
    if (dart.library.js_interop) 'http_transport_web.dart';

export 'web_xhr_sse_driver.dart'
    show
        BinaryWebXhrAdapter,
        WebXhrAdapter,
        WebXhrRequestDriver,
        WebXhrSseLifecycleDriver,
        parseRawXhrResponseHeaders;

/// Returns `true` when [error] represents a transient transport or client failure
/// (timeout, socket drop, HTTP client reset, or Web XHR network failure) safe to
/// retry with bounded backoff when replay safety holds.
bool isTransientTransportError(Object error) =>
    error is TimeoutException ||
    error is HttpTransportException ||
    isTransientPlatformTransportError(error);

/// Transport-level failure raised when an HTTP request is aborted or encounters a network error.
class HttpTransportException implements Exception {
  final String message;

  const HttpTransportException(this.message);

  @override
  String toString() => 'HttpTransportException: $message';
}

/// Non-2xx HTTP status failure preserving status code, headers (`Retry-After`), and body.
class HttpResponseStatusException implements Exception {
  final Uri uri;
  final int statusCode;
  final String body;
  final Map<String, String> headers;

  const HttpResponseStatusException({
    required this.uri,
    required this.statusCode,
    required this.body,
    this.headers = const <String, String>{},
  });

  /// Case-insensitive lookup for an HTTP response header such as `Retry-After`.
  String? headerValue(String name) {
    final String needle = name.trim().toLowerCase();
    for (final MapEntry<String, String> entry in headers.entries) {
      if (entry.key.toLowerCase() == needle) {
        return entry.value;
      }
    }
    return null;
  }

  @override
  String toString() => 'Server returned HTTP $statusCode: $body';
}

/// Lightweight HTTP response container.
class HttpResponseData {
  final int statusCode;
  final String body;
  final Map<String, String> headers;

  const HttpResponseData({
    required this.statusCode,
    required this.body,
    this.headers = const <String, String>{},
  });

  bool get isSuccess => statusCode >= 200 && statusCode < 300;

  /// Case-insensitive lookup for an HTTP response header such as `Retry-After`.
  String? headerValue(String name) {
    final String needle = name.trim().toLowerCase();
    for (final MapEntry<String, String> entry in headers.entries) {
      if (entry.key.toLowerCase() == needle) {
        return entry.value;
      }
    }
    return null;
  }
}

/// Abstract contract for HTTP transport operations across Web and Native.
abstract interface class HttpTransport {
  static const Duration defaultConnectTimeout = Duration(seconds: 15);
  static const Duration defaultChunkIdleTimeout = Duration(seconds: 45);

  /// Factory instantiating platform-appropriate transport.
  factory HttpTransport() => createHttpTransport();

  /// Performs an HTTP GET request.
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers});

  /// Performs an HTTP POST request with JSON or text body.
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  });

  /// Performs an HTTP PUT request with JSON or text body.
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  });

  /// Performs an HTTP POST request streaming Server-Sent Event (SSE) data lines.
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  });
}

/// Optional raw-binary HTTP POST capability for lossless `multipart/form-data` uploads.
abstract interface class BinaryHttpTransport implements HttpTransport {
  /// Performs an HTTP POST request sending [bodyBytes] verbatim without UTF-8 transcoding.
  Future<HttpResponseData> postBytes(
    Uri uri, {
    Map<String, String>? headers,
    required Uint8List bodyBytes,
  });
}

/// Optional lifecycle contract for transports holding pooled sockets or client resources.
abstract interface class CloseableHttpTransport implements HttpTransport {
  /// Releases underlying HTTP client connections and resources.
  void close();
}
