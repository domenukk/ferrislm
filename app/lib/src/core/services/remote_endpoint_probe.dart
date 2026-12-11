import 'package:flutter/foundation.dart';

import '../../features/model/presentation/cloud_tier_models.dart'
    show extractCanonicalRemoteEndpointHost;
import 'remote_endpoint_probe_stub.dart'
    if (dart.library.io) 'remote_endpoint_probe_io.dart'
    if (dart.library.js_interop) 'remote_endpoint_probe_web.dart' as impl;

/// Strongly-typed outcome of an HTTP endpoint reachability probe.
@immutable
class EndpointProbeOutcome {
  final bool reachable;
  final int? statusCode;
  final int? latencyMs;
  final String? errorMessage;

  const EndpointProbeOutcome({
    required this.reachable,
    this.statusCode,
    this.latencyMs,
    this.errorMessage,
  });
}

/// Shared HTTP/binary health probe service for remote inference servers and MCP endpoints.
abstract final class RemoteEndpointProbe {
  static const Duration defaultTimeout = Duration(seconds: 4);
  static const String _httpScheme = 'http';
  static const String _httpsScheme = 'https';
  static const String _geminiHostToken = 'generativelanguage.googleapis.com';
  static const String _anthropicHostToken = 'api.anthropic.com';
  static const String _headerAuthorization = 'Authorization';
  static const String _headerBearerPrefix = 'Bearer ';
  static const String _headerGeminiApiKey = 'x-goog-api-key';
  static const String _headerAnthropicApiKey = 'x-api-key';
  static const String _headerAnthropicVersion = 'anthropic-version';
  static const String _anthropicApiVersion = '2023-06-01';
  static const String _headerAnthropicDirectBrowser =
      'anthropic-dangerous-direct-browser-access';
  static const String _trueLiteral = 'true';
  static const String _headerAccept = 'Accept';
  static const String _acceptJsonAndSse = 'application/json, text/event-stream';
  static const String _modelsSuffix = '/models';
  static const String _v1ModelsSuffix = '/v1/models';
  static const int _httpOkMin = 200;
  static const int _httpSuccessMaxExclusive = 300;
  static const int _httpNotFound = 404;
  static const int _httpMethodNotAllowed = 405;
  static const Set<String> _blockedMetadataHostnames = <String>{
    '0.0.0.0',
    '::',
    '169.254.169.254',
    'metadata.google.internal',
    'metadata.goog',
    'metadata',
    'instance-data',
    'fd00:ec2::254',
  };

  static String _unwrapHostBracketsAndDot(String rawHost) {
    String clean = rawHost.trim().toLowerCase();
    if (clean.startsWith('[') && clean.endsWith(']') && clean.length >= 2) {
      clean = clean.substring(1, clean.length - 1);
    }
    if (clean.endsWith('.')) {
      clean = clean.substring(0, clean.length - 1);
    }
    return clean;
  }

  /// Returns `true` when [rawHost] resolves strictly to a local loopback interface
  /// (`localhost`, `127.0.0.0/8`, `::1`).
  static bool isLoopbackHost(String rawHost) {
    final String host = _unwrapHostBracketsAndDot(rawHost);
    if (host.isEmpty) return false;
    if (host == 'localhost') return true;
    try {
      final List<int> ipv4 = Uri.parseIPv4Address(host);
      return ipv4[0] == 127;
    } on FormatException {
      // Not IPv4; check IPv6 loopback below.
    }
    try {
      final List<int> ipv6 = Uri.parseIPv6Address(host);
      for (int i = 0; i < 15; i++) {
        if (ipv6[i] != 0) return false;
      }
      return ipv6[15] == 1;
    } on FormatException {
      return false;
    }
  }

  /// Returns `true` when [rawHost] targets cloud metadata, link-local (`169.254.0.0/16`, `fe80::/10`),
  /// or unspecified (`0.0.0.0`, `::`) SSRF addresses.
  static bool isBlockedSsrfOrMetadataHost(String rawHost) {
    final String rawUnwrapped = _unwrapHostBracketsAndDot(rawHost);
    if (rawUnwrapped.isEmpty) return true;
    final int zoneIdx = rawUnwrapped.indexOf('%');
    final String host =
        zoneIdx >= 0 ? rawUnwrapped.substring(0, zoneIdx) : rawUnwrapped;
    if (host.isEmpty ||
        _blockedMetadataHostnames.contains(host) ||
        host.endsWith('.metadata.google.internal') ||
        host.startsWith('fe80:')) {
      return true;
    }
    try {
      final List<int> ipv4 = Uri.parseIPv4Address(host);
      if (ipv4[0] == 0) return true;
      if (ipv4[0] == 169 && ipv4[1] == 254) return true;
      return false;
    } on FormatException {
      // Not IPv4; check IPv6 ranges below.
    }
    try {
      final List<int> ipv6 = Uri.parseIPv6Address(host);
      final bool isAllZero = ipv6.every((int b) => b == 0);
      if (isAllZero) return true;
      // IPv6 link-local fe80::/10
      if (ipv6[0] == 0xFE && (ipv6[1] & 0xC0) == 0x80) return true;
      // AWS EC2 IPv6 IMDS fd00:ec2::254
      if (ipv6[0] == 0xFD &&
          ipv6[1] == 0x00 &&
          ipv6[2] == 0x0E &&
          ipv6[3] == 0xC2 &&
          ipv6[14] == 0x02 &&
          ipv6[15] == 0x54) {
        return true;
      }
      // IPv4-mapped IPv6 ::ffff:a.b.c.d
      bool isIpv4Mapped = true;
      for (int i = 0; i < 10; i++) {
        if (ipv6[i] != 0) {
          isIpv4Mapped = false;
          break;
        }
      }
      if (isIpv4Mapped && ipv6[10] == 0xFF && ipv6[11] == 0xFF) {
        if (ipv6[12] == 0) return true;
        if (ipv6[12] == 169 && ipv6[13] == 254) return true;
      }
    } on FormatException {
      return false;
    }
    return false;
  }

  /// Validates that [rawUrl] is a well-formed `http`/`https` endpoint, is not a blocked SSRF
  /// target, and uses `https://` on all non-loopback hosts when [requireTlsUnlessLoopback] is `true`.
  static bool isSafeRemoteEndpointUrl(
    String rawUrl, {
    required bool requireTlsUnlessLoopback,
  }) {
    final String trimmed = rawUrl.trim();
    final String? canonicalHost = extractCanonicalRemoteEndpointHost(trimmed);
    if (canonicalHost == null || isBlockedSsrfOrMetadataHost(canonicalHost)) {
      return false;
    }
    final int schemeSep = trimmed.indexOf('://');
    if (schemeSep <= 0) return false;
    final String scheme = trimmed.substring(0, schemeSep).toLowerCase();
    if (scheme != _httpScheme && scheme != _httpsScheme) {
      return false;
    }
    if (requireTlsUnlessLoopback &&
        scheme == _httpScheme &&
        !isLoopbackHost(canonicalHost)) {
      return false;
    }
    return true;
  }

  /// Optional test hook overriding network socket/fetch calls in unit & widget tests.
  @visibleForTesting
  static Future<EndpointProbeOutcome> Function(
    Uri uri,
    Map<String, String> headers,
    Duration timeout,
  )? debugHttpProbeOverride;

  /// Optional test hook overriding stdio executable resolution in unit & widget tests.
  @visibleForTesting
  static Future<bool> Function(String command)? debugExecutableExistsOverride;

  /// Performs a low-level HTTP GET probe against [uri] with [headers] and [timeout].
  static Future<EndpointProbeOutcome> probeHttpUri(
    Uri uri, {
    Map<String, String> headers = const <String, String>{},
    Duration timeout = defaultTimeout,
  }) {
    final overrideFn = debugHttpProbeOverride;
    if (overrideFn != null) {
      return overrideFn(uri, headers, timeout);
    }
    return impl.performPlatformHttpProbe(
      uri: uri,
      headers: headers,
      timeout: timeout,
    );
  }

  /// Checks whether a local stdio command executable exists on the host.
  static Future<bool> executableExists(String command) {
    final String trimmed = command.trim();
    if (trimmed.isEmpty) return Future<bool>.value(false);
    final overrideFn = debugExecutableExistsOverride;
    if (overrideFn != null) {
      return overrideFn(trimmed);
    }
    return impl.platformExecutableExists(trimmed);
  }

  /// Probes a remote OpenAI-compatible or Gemini model server [endpoint] with optional [apiKey].
  ///
  /// Returns `true` only when a real HTTP response succeeds (`200..299`) without following redirects.
  static Future<bool> probeRemoteModelEndpoint(
    String endpoint,
    String apiKey, {
    Duration timeout = defaultTimeout,
  }) async {
    final String trimmed = endpoint.trim();
    final String cleanKey = apiKey.trim();
    final Uri? baseUri = Uri.tryParse(trimmed);
    if (baseUri == null ||
        (baseUri.scheme != _httpScheme && baseUri.scheme != _httpsScheme) ||
        baseUri.host.isEmpty) {
      return false;
    }
    if (!isSafeRemoteEndpointUrl(
      trimmed,
      requireTlsUnlessLoopback: cleanKey.isNotEmpty,
    )) {
      return false;
    }

    final String lowerHost = baseUri.host.toLowerCase();
    final bool isGemini = lowerHost.contains(_geminiHostToken);
    final bool isAnthropic = lowerHost.contains(_anthropicHostToken);
    final bool hasLiteralKey = cleanKey.isNotEmpty &&
        !cleanKey.startsWith('env:') &&
        !cleanKey.startsWith('vault:') &&
        !cleanKey.startsWith('keychain:');
    final Map<String, String> headers = <String, String>{
      _headerAccept: _acceptJsonAndSse,
      if (isAnthropic) ...<String, String>{
        _headerAnthropicVersion: _anthropicApiVersion,
        if (kIsWeb) _headerAnthropicDirectBrowser: _trueLiteral,
        if (hasLiteralKey) _headerAnthropicApiKey: cleanKey,
      } else if (isGemini) ...<String, String>{
        if (hasLiteralKey) _headerGeminiApiKey: cleanKey,
      } else if (hasLiteralKey) ...<String, String>{
        _headerAuthorization: '$_headerBearerPrefix$cleanKey',
      },
    };

    final String normalizedBase = trimmed.endsWith('/')
        ? trimmed.substring(0, trimmed.length - 1)
        : trimmed;
    final bool hasVersionSegment = normalizedBase.endsWith('/v1') ||
        normalizedBase.endsWith('/v1beta') ||
        normalizedBase.endsWith(_modelsSuffix);
    final Uri modelsUri = Uri.parse(
      normalizedBase.endsWith(_modelsSuffix)
          ? normalizedBase
          : (hasVersionSegment
              ? '$normalizedBase$_modelsSuffix'
              : '$normalizedBase$_v1ModelsSuffix'),
    );

    final EndpointProbeOutcome primary = await probeHttpUri(
      modelsUri,
      headers: headers,
      timeout: timeout,
    );
    if (primary.reachable &&
        primary.statusCode != null &&
        primary.statusCode! >= _httpOkMin &&
        primary.statusCode! < _httpSuccessMaxExclusive) {
      return true;
    }
    if (primary.reachable &&
        primary.statusCode == _httpNotFound &&
        modelsUri != baseUri) {
      final EndpointProbeOutcome fallback = await probeHttpUri(
        baseUri,
        headers: headers,
        timeout: timeout,
      );
      return fallback.reachable &&
          fallback.statusCode != null &&
          fallback.statusCode! >= _httpOkMin &&
          fallback.statusCode! < _httpSuccessMaxExclusive;
    }
    return false;
  }

  /// Probes a configured MCP server transport summary and returns its honest reachability outcome.
  static Future<EndpointProbeOutcome> probeMcpTransport({
    required String transportSummary,
    String? authToken,
    Duration timeout = defaultTimeout,
  }) async {
    final String? extractedUrl = _extractHttpUrl(transportSummary);
    if (extractedUrl != null) {
      final Uri? uri = Uri.tryParse(extractedUrl);
      if (uri == null || uri.host.isEmpty) {
        return const EndpointProbeOutcome(
          reachable: false,
          errorMessage: 'Invalid URL',
        );
      }
      final String cleanTok = (authToken ?? '').trim();
      final String? canonicalHost =
          extractCanonicalRemoteEndpointHost(extractedUrl);
      final String hostForCheck = canonicalHost ?? uri.host;
      if (canonicalHost == null || isBlockedSsrfOrMetadataHost(hostForCheck)) {
        return const EndpointProbeOutcome(
          reachable: false,
          errorMessage: 'Blocked unsafe or metadata host',
        );
      }
      if (uri.scheme.toLowerCase() == _httpScheme &&
          !isLoopbackHost(hostForCheck) &&
          cleanTok.isNotEmpty) {
        return const EndpointProbeOutcome(
          reachable: false,
          errorMessage:
              'Refusing to send auth token over cleartext HTTP to non-loopback host',
        );
      }
      final Map<String, String> headers = <String, String>{
        _headerAccept: _acceptJsonAndSse,
        if (cleanTok.isNotEmpty)
          _headerAuthorization: '$_headerBearerPrefix$cleanTok',
      };
      final EndpointProbeOutcome outcome = await probeHttpUri(
        uri,
        headers: headers,
        timeout: timeout,
      );
      if (!outcome.reachable) {
        return outcome;
      }
      final int code = outcome.statusCode ?? 0;
      if ((code >= _httpOkMin && code < _httpSuccessMaxExclusive) ||
          code == _httpMethodNotAllowed) {
        return EndpointProbeOutcome(
          reachable: true,
          statusCode: code,
          latencyMs: outcome.latencyMs,
        );
      }
      if (code == 401 || code == 403) {
        return EndpointProbeOutcome(
          reachable: false,
          statusCode: code,
          latencyMs: outcome.latencyMs,
          errorMessage: 'Needs Auth',
        );
      }
      return EndpointProbeOutcome(
        reachable: false,
        statusCode: code,
        latencyMs: outcome.latencyMs,
        errorMessage: 'HTTP $code',
      );
    }

    if (kIsWeb) {
      return const EndpointProbeOutcome(
        reachable: false,
        errorMessage: 'Unavailable on Web',
      );
    }

    final String command = _extractStdioCommand(transportSummary);
    if (command.isEmpty) {
      return const EndpointProbeOutcome(
        reachable: false,
        errorMessage: 'No command configured',
      );
    }
    final Stopwatch sw = Stopwatch()..start();
    final bool exists = await executableExists(command);
    sw.stop();
    if (!exists) {
      return EndpointProbeOutcome(
        reachable: false,
        latencyMs: sw.elapsedMilliseconds,
        errorMessage: 'Command not found: $command',
      );
    }
    return EndpointProbeOutcome(
      reachable: true,
      latencyMs: sw.elapsedMilliseconds,
    );
  }

  static String? _extractHttpUrl(String summary) {
    final int httpIdx = summary.indexOf('http://');
    final int httpsIdx = summary.indexOf('https://');
    final int start = httpsIdx >= 0 ? httpsIdx : httpIdx;
    if (start < 0) return null;
    final String tail = summary.substring(start).trim();
    final int space = tail.indexOf(' ');
    return space < 0 ? tail : tail.substring(0, space);
  }

  static String _extractStdioCommand(String summary) {
    String clean = summary.trim();
    for (final String prefix in const <String>[
      'stdio · ',
      'stdio:',
      'stdio ',
    ]) {
      if (clean.startsWith(prefix)) {
        clean = clean.substring(prefix.length).trim();
        break;
      }
    }
    if (clean.isEmpty) return '';
    final int space = clean.indexOf(' ');
    return space < 0 ? clean : clean.substring(0, space);
  }
}
