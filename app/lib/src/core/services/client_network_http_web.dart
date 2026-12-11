import 'dart:async';
import 'dart:convert';
import 'dart:js_interop';
import 'dart:typed_data';

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:web/web.dart' as web;

import 'client_network_http.dart';
import 'client_network_tool_executor.dart';

const String _kMethodGet = 'GET';
const String _kRedirectFollow = 'follow';
const String _kForbiddenBrowserUserAgent = 'user-agent';
const String _kHeaderContentType = 'content-type';
const String _kDefaultContentType = 'text/plain';
const String _kErrCodeTimeout = 'timeout';
const String _kErrCodeNetwork = 'cors_or_network_error';
const String _kLogPrefix = '[ClientNetworkHttpWeb]';

Future<({Uint8List bytes, bool truncated})> _readBoundedBodyStream(
  web.ReadableStream? bodyStream, {
  required int maxBytes,
  required Duration timeout,
}) async {
  if (bodyStream == null || maxBytes <= 0) {
    return (bytes: Uint8List(0), truncated: false);
  }
  final web.ReadableStreamDefaultReader reader =
      bodyStream.getReader() as web.ReadableStreamDefaultReader;
  final BytesBuilder builder = BytesBuilder(copy: false);
  bool truncated = false;
  try {
    while (true) {
      final web.ReadableStreamReadResult chunk =
          await reader.read().toDart.timeout(timeout);
      if (chunk.done) {
        break;
      }
      final JSAny? rawValue = chunk.value;
      if (rawValue == null) {
        continue;
      }
      final Uint8List chunkBytes = (rawValue as JSUint8Array).toDart;
      if (chunkBytes.isEmpty) {
        continue;
      }
      final int remaining = maxBytes - builder.length;
      if (chunkBytes.length > remaining) {
        if (remaining > 0) {
          builder.add(chunkBytes.sublist(0, remaining));
        }
        truncated = true;
        try {
          await reader.cancel().toDart.timeout(timeout);
        } on Object catch (err, st) {
          debugPrint('$_kLogPrefix reader.cancel() failed: $err\n$st');
        }
        break;
      }
      builder.add(chunkBytes);
      if (builder.length >= maxBytes) {
        final web.ReadableStreamReadResult peek =
            await reader.read().toDart.timeout(timeout);
        if (!peek.done) {
          truncated = true;
          try {
            await reader.cancel().toDart.timeout(timeout);
          } on Object catch (err, st) {
            debugPrint(
                '$_kLogPrefix reader.cancel() after cap failed: $err\n$st');
          }
        }
        break;
      }
    }
  } finally {
    try {
      reader.releaseLock();
    } on Object catch (err, st) {
      debugPrint('$_kLogPrefix reader.releaseLock() skipped: $err\n$st');
    }
  }
  return (bytes: builder.takeBytes(), truncated: truncated);
}

Future<ClientHttpGetResponse> performPlatformClientHttpGet({
  required Uri uri,
  required Map<String, String> headers,
  required Duration timeout,
  required int maxBytes,
  required int maxRedirects,
}) async {
  ClientNetworkToolExecutor.validatePublicHttpUri(uri);
  final web.AbortController abortController = web.AbortController();
  final Timer timer = Timer(timeout, () => abortController.abort());
  try {
    final web.Headers jsHeaders = web.Headers();
    headers.forEach((String k, String v) {
      if (k.toLowerCase() == _kForbiddenBrowserUserAgent) {
        return;
      }
      jsHeaders.set(k, v);
    });
    final web.RequestInit init = web.RequestInit(
      method: _kMethodGet,
      headers: jsHeaders,
      redirect: _kRedirectFollow,
      signal: abortController.signal,
    );
    final web.Response response = await web.window
        .fetch(uri.toString().toJS, init)
        .toDart
        .timeout(timeout);
    final String finalUrl =
        response.url.isNotEmpty ? response.url : uri.toString();
    final Uri? parsedFinal = Uri.tryParse(finalUrl);
    if (parsedFinal != null) {
      ClientNetworkToolExecutor.validatePublicHttpUri(parsedFinal);
    }
    final ({Uint8List bytes, bool truncated}) bounded =
        await _readBoundedBodyStream(
      response.body,
      maxBytes: maxBytes,
      timeout: timeout,
    );
    final String bodyText = utf8.decode(bounded.bytes, allowMalformed: true);
    final String contentType =
        response.headers.get(_kHeaderContentType) ?? _kDefaultContentType;
    return ClientHttpGetResponse(
      statusCode: response.status,
      finalUrl: finalUrl,
      contentType: contentType,
      body: bodyText,
      bytesRead: bounded.bytes.length,
      truncated: bounded.truncated,
      redirectCount: response.redirected ? 1 : 0,
    );
  } on ClientHttpGetException {
    rethrow;
  } on TimeoutException {
    abortController.abort();
    throw ClientHttpGetException(
      _kErrCodeTimeout,
      'Browser fetch timed out after ${timeout.inMilliseconds}ms.',
    );
  } on Object catch (err) {
    throw ClientHttpGetException(
      _kErrCodeNetwork,
      "Browser fetch failed for '${uri.host}' (likely CORS or network block): $err",
    );
  } finally {
    timer.cancel();
  }
}
