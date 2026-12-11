import 'dart:async';
import 'dart:js_interop';
import 'dart:typed_data';

import 'package:web/web.dart' as web;

import 'http_transport.dart';

/// Factory function returning Web browser implementation.
HttpTransport createHttpTransport() => WebHttpTransport();

/// Web transport surfaces transient network failures as [HttpTransportException]
/// or [TimeoutException], handled platform-independently in `http_transport.dart`.
bool isTransientPlatformTransportError(Object error) => false;

final class _BrowserXmlHttpRequestAdapter implements BinaryWebXhrAdapter {
  final web.XMLHttpRequest _xhr = web.XMLHttpRequest();

  @override
  int get readyState => _xhr.readyState;

  @override
  int get status => _xhr.status;

  @override
  String get responseText => _xhr.responseText;

  @override
  set timeoutMs(int milliseconds) {
    _xhr.timeout = milliseconds;
  }

  @override
  String getAllResponseHeaders() => _xhr.getAllResponseHeaders();

  @override
  void open(String method, String url) => _xhr.open(method, url, true);

  @override
  void setRequestHeader(String name, String value) =>
      _xhr.setRequestHeader(name, value);

  @override
  void send(String? body) {
    if (body != null) {
      _xhr.send(body.toJS);
    } else {
      _xhr.send();
    }
  }

  @override
  void sendBytes(Uint8List bodyBytes) => _xhr.send(bodyBytes.toJS);

  @override
  void abort() => _xhr.abort();

  @override
  set onReadyStateChange(void Function()? handler) {
    _xhr.onreadystatechange =
        handler == null ? null : ((web.Event _) => handler()).toJS;
  }

  @override
  set onProgress(void Function()? handler) {
    _xhr.onprogress =
        handler == null ? null : ((web.ProgressEvent _) => handler()).toJS;
  }

  @override
  set onLoad(void Function()? handler) {
    _xhr.onload = handler == null ? null : ((web.Event _) => handler()).toJS;
  }

  @override
  set onLoadEnd(void Function()? handler) {
    _xhr.onloadend =
        handler == null ? null : ((web.ProgressEvent _) => handler()).toJS;
  }

  @override
  set onError(void Function()? handler) {
    _xhr.onerror = handler == null ? null : ((web.Event _) => handler()).toJS;
  }

  @override
  set onAbort(void Function()? handler) {
    _xhr.onabort =
        handler == null ? null : ((web.ProgressEvent _) => handler()).toJS;
  }

  @override
  set onTimeout(void Function()? handler) {
    _xhr.ontimeout =
        handler == null ? null : ((web.ProgressEvent _) => handler()).toJS;
  }
}

/// Web browser HTTP transport implementation backed by `package:web` `XMLHttpRequest`.
class WebHttpTransport implements BinaryHttpTransport, CloseableHttpTransport {
  final Duration connectTimeout;
  final Duration chunkIdleTimeout;
  final WebXhrAdapter Function() _xhrFactory;

  WebHttpTransport({
    this.connectTimeout = HttpTransport.defaultConnectTimeout,
    this.chunkIdleTimeout = HttpTransport.defaultChunkIdleTimeout,
    WebXhrAdapter Function()? xhrFactory,
  }) : _xhrFactory = xhrFactory ?? _BrowserXmlHttpRequestAdapter.new;

  static const String _kMethodGet = 'GET';
  static const String _kMethodPost = 'POST';
  static const String _kMethodPut = 'PUT';

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) =>
      _sendWithBody(_kMethodGet, uri, headers: headers, body: null);

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      _sendWithBody(_kMethodPost, uri, headers: headers, body: body);

  @override
  Future<HttpResponseData> postBytes(
    Uri uri, {
    Map<String, String>? headers,
    required Uint8List bodyBytes,
  }) =>
      WebXhrRequestDriver.sendWithBytes(
        createXhr: _xhrFactory,
        method: _kMethodPost,
        uri: uri,
        connectTimeout: connectTimeout,
        headers: headers,
        bodyBytes: bodyBytes,
      );

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      _sendWithBody(_kMethodPut, uri, headers: headers, body: body);

  Future<HttpResponseData> _sendWithBody(
    String method,
    Uri uri, {
    required Map<String, String>? headers,
    required String? body,
  }) =>
      WebXhrRequestDriver.sendWithBody(
        createXhr: _xhrFactory,
        method: method,
        uri: uri,
        connectTimeout: connectTimeout,
        headers: headers,
        body: body,
      );

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      WebXhrSseLifecycleDriver.streamSse(
        createXhr: _xhrFactory,
        uri: uri,
        connectTimeout: connectTimeout,
        chunkIdleTimeout: chunkIdleTimeout,
        headers: headers,
        body: body,
      );

  @override
  void close() {}
}
