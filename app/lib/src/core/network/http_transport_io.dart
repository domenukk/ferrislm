import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'http_transport.dart';

/// Factory function returning IO implementation.
HttpTransport createHttpTransport() => IoHttpTransport();

/// Returns `true` when [error] is a transient native `dart:io` network/HTTP
/// transport error (`SocketException` or `HttpException`) safe to retry.
bool isTransientPlatformTransportError(Object error) =>
    error is SocketException || error is HttpException;

/// Native and CLI Dart VM HTTP transport implementation backed by `dart:io`.
class IoHttpTransport implements BinaryHttpTransport, CloseableHttpTransport {
  final HttpClient _client;
  final Duration connectTimeout;
  final Duration chunkIdleTimeout;

  IoHttpTransport({
    HttpClient? client,
    this.connectTimeout = HttpTransport.defaultConnectTimeout,
    this.chunkIdleTimeout = HttpTransport.defaultChunkIdleTimeout,
  }) : _client = (client ?? HttpClient())..connectionTimeout = connectTimeout;

  static Map<String, String> _extractHeaders(HttpHeaders rawHeaders) {
    final Map<String, String> out = <String, String>{};
    rawHeaders.forEach((String name, List<String> values) {
      if (values.isNotEmpty) {
        out[name.toLowerCase()] = values.join(', ');
      }
    });
    return out;
  }

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) async {
    final HttpClientRequest request =
        await _client.getUrl(uri).timeout(connectTimeout);
    headers?.forEach(request.headers.set);
    final HttpClientResponse response =
        await request.close().timeout(connectTimeout);
    final String body =
        await response.transform(utf8.decoder).timeout(chunkIdleTimeout).join();
    return HttpResponseData(
      statusCode: response.statusCode,
      body: body,
      headers: _extractHeaders(response.headers),
    );
  }

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      _sendWithBody(
        _client.postUrl(uri).timeout(connectTimeout),
        headers: headers,
        body: body,
      );

  @override
  Future<HttpResponseData> postBytes(
    Uri uri, {
    Map<String, String>? headers,
    required Uint8List bodyBytes,
  }) async {
    final HttpClientRequest request =
        await _client.postUrl(uri).timeout(connectTimeout);
    headers?.forEach(request.headers.set);
    request.contentLength = bodyBytes.length;
    request.add(bodyBytes);
    final HttpClientResponse response =
        await request.close().timeout(connectTimeout);
    final String responseBody =
        await response.transform(utf8.decoder).timeout(chunkIdleTimeout).join();
    return HttpResponseData(
      statusCode: response.statusCode,
      body: responseBody,
      headers: _extractHeaders(response.headers),
    );
  }

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      _sendWithBody(
        _client.putUrl(uri).timeout(connectTimeout),
        headers: headers,
        body: body,
      );

  Future<HttpResponseData> _sendWithBody(
    Future<HttpClientRequest> pendingRequest, {
    required Map<String, String>? headers,
    required String? body,
  }) async {
    final HttpClientRequest request = await pendingRequest;
    headers?.forEach(request.headers.set);
    if (body != null) {
      request.write(body);
    }
    final HttpClientResponse response =
        await request.close().timeout(connectTimeout);
    final String responseBody =
        await response.transform(utf8.decoder).timeout(chunkIdleTimeout).join();
    return HttpResponseData(
      statusCode: response.statusCode,
      body: responseBody,
      headers: _extractHeaders(response.headers),
    );
  }

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async* {
    final HttpClient sseClient = HttpClient()
      ..connectionTimeout = connectTimeout;
    try {
      final HttpClientRequest request =
          await sseClient.postUrl(uri).timeout(connectTimeout);
      headers?.forEach(request.headers.set);
      request.headers.set('Accept', 'text/event-stream');
      if (body != null) {
        request.write(body);
      }
      final HttpClientResponse response =
          await request.close().timeout(connectTimeout);
      final Map<String, String> responseHeaders =
          _extractHeaders(response.headers);
      if (response.statusCode < 200 || response.statusCode >= 300) {
        final String errBody = await response
            .transform(utf8.decoder)
            .timeout(chunkIdleTimeout)
            .join();
        throw HttpResponseStatusException(
          uri: uri,
          statusCode: response.statusCode,
          body: errBody,
          headers: responseHeaders,
        );
      }

      final Stream<String> lines = response
          .timeout(chunkIdleTimeout)
          .transform(utf8.decoder)
          .transform(const LineSplitter());
      await for (final String line in lines) {
        yield line;
      }
    } finally {
      sseClient.close(force: true);
    }
  }

  @override
  void close() {
    _client.close(force: true);
  }
}
