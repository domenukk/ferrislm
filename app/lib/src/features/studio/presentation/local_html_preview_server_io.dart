import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math';

/// Whether the current platform can start an in-process loopback HTTP preview server.
const bool kSupportsLocalHtmlPreviewServer = true;

/// In-process ephemeral `127.0.0.1` HTTP server for launching standalone HTML/Canvas
/// apps in the system browser without relying on blocked `data:text/html` top-level URIs.
class LocalHtmlPreviewServer {
  LocalHtmlPreviewServer();

  /// Lazily started process-wide server instance reused across preview launches.
  static final LocalHtmlPreviewServer shared = LocalHtmlPreviewServer();

  static const int _tokenByteLength = 16;
  static const int _hexRadix = 16;
  static const int _hexByteWidth = 2;
  static const String _hexPadChar = '0';
  static const String _schemeHttp = 'http';
  static const String _previewPathPrefix = '/preview/';
  static const String _trailingSlash = '/';
  static const String _indexSuffix = 'index.html';
  static const String _methodGet = 'GET';
  static const String _methodHead = 'HEAD';
  static const String _allowHeaderValue = 'GET, HEAD';
  static const String _headerContentType = 'content-type';
  static const String _headerCacheControl = 'cache-control';
  static const String _headerXContentTypeOptions = 'x-content-type-options';
  static const String _headerReferrerPolicy = 'referrer-policy';
  static const String _headerCsp = 'content-security-policy';
  static const String _contentTypeHtmlUtf8 = 'text/html; charset=utf-8';
  static const String _cacheControlNoStore = 'no-store';
  static const String _nosniff = 'nosniff';
  static const String _referrerNoReferrer = 'no-referrer';
  static const String _sandboxCsp =
      "default-src 'self' 'unsafe-inline' 'unsafe-eval' data: blob:; "
      "frame-ancestors 'none'; base-uri 'none';";

  final Random _csprng = Random.secure();
  HttpServer? _server;
  String? _activeToken;
  List<int> _activeBodyBytes = const <int>[];

  /// Publishes [html] under a fresh 128-bit CSPRNG loopback path and returns its URI.
  ///
  /// Any previously published snapshot on this instance is replaced immediately so
  /// stale tokens return HTTP `404` and memory stays bounded to a single document.
  Future<Uri> publishHtml(String html) async {
    final HttpServer server = await _ensureStarted();
    final String token = _generateTokenHex();
    _activeToken = token;
    _activeBodyBytes = utf8.encode(html);
    return Uri(
      scheme: _schemeHttp,
      host: InternetAddress.loopbackIPv4.address,
      port: server.port,
      path: '$_previewPathPrefix$token$_trailingSlash',
    );
  }

  /// Shuts down the loopback socket and clears the buffered preview document.
  Future<void> close() async {
    final HttpServer? current = _server;
    _server = null;
    _activeToken = null;
    _activeBodyBytes = const <int>[];
    if (current != null) {
      await current.close(force: true);
    }
  }

  Future<HttpServer> _ensureStarted() async {
    final HttpServer? existing = _server;
    if (existing != null) {
      return existing;
    }
    final HttpServer bound = await HttpServer.bind(
      InternetAddress.loopbackIPv4,
      0,
    );
    _server = bound;
    unawaited(bound.forEach(_handleRequest));
    return bound;
  }

  Future<void> _handleRequest(HttpRequest request) async {
    final HttpResponse response = request.response;
    response.headers.set(_headerXContentTypeOptions, _nosniff);
    response.headers.set(_headerCacheControl, _cacheControlNoStore);
    response.headers.set(_headerReferrerPolicy, _referrerNoReferrer);

    final String method = request.method.toUpperCase();
    if (method != _methodGet && method != _methodHead) {
      response.statusCode = HttpStatus.methodNotAllowed;
      response.headers.set(HttpHeaders.allowHeader, _allowHeaderValue);
      await response.close();
      return;
    }

    final String? token = _activeToken;
    if (token == null || !_matchesActivePath(request.uri.path, token)) {
      response.statusCode = HttpStatus.notFound;
      await response.close();
      return;
    }

    response.statusCode = HttpStatus.ok;
    response.headers.set(_headerContentType, _contentTypeHtmlUtf8);
    response.headers.set(_headerCsp, _sandboxCsp);
    response.contentLength = _activeBodyBytes.length;
    if (method == _methodGet) {
      response.add(_activeBodyBytes);
    }
    await response.close();
  }

  static bool _matchesActivePath(String path, String token) {
    final String base = '$_previewPathPrefix$token';
    return _constantTimeEquals(path, base) ||
        _constantTimeEquals(path, '$base$_trailingSlash') ||
        _constantTimeEquals(path, '$base$_trailingSlash$_indexSuffix');
  }

  static bool _constantTimeEquals(String a, String b) {
    final List<int> aBytes = utf8.encode(a);
    final List<int> bBytes = utf8.encode(b);
    if (aBytes.length != bBytes.length) {
      return false;
    }
    int diff = 0;
    for (int i = 0; i < aBytes.length; i++) {
      diff |= aBytes[i] ^ bBytes[i];
    }
    return diff == 0;
  }

  String _generateTokenHex() {
    final StringBuffer buf = StringBuffer();
    for (int i = 0; i < _tokenByteLength; i++) {
      buf.write(
        _csprng
            .nextInt(256)
            .toRadixString(_hexRadix)
            .padLeft(_hexByteWidth, _hexPadChar),
      );
    }
    return buf.toString();
  }
}
