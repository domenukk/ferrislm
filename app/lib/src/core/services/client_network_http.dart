import 'client_network_http_io.dart'
    if (dart.library.js_interop) 'client_network_http_web.dart';

/// Cross-platform bounded HTTP GET response for client-side agent tools.
final class ClientHttpGetResponse {
  const ClientHttpGetResponse({
    required this.statusCode,
    required this.finalUrl,
    required this.contentType,
    required this.body,
    required this.bytesRead,
    required this.truncated,
    required this.redirectCount,
  });

  final int statusCode;
  final String finalUrl;
  final String contentType;
  final String body;
  final int bytesRead;
  final bool truncated;
  final int redirectCount;
}

/// Typed network error raised by [performClientHttpGet].
final class ClientHttpGetException implements Exception {
  const ClientHttpGetException(this.code, this.message);

  final String code;
  final String message;

  @override
  String toString() => message;
}

/// Performs a bounded, SSRF-checked HTTP GET request across IO and Web targets.
Future<ClientHttpGetResponse> performClientHttpGet({
  required Uri uri,
  Map<String, String> headers = const <String, String>{},
  Duration timeout = const Duration(seconds: 10),
  int maxBytes = 1024 * 1024,
  int maxRedirects = 5,
}) =>
    performPlatformClientHttpGet(
      uri: uri,
      headers: headers,
      timeout: timeout,
      maxBytes: maxBytes,
      maxRedirects: maxRedirects,
    );
