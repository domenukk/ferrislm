import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data' show BytesBuilder;

import 'client_network_http.dart';
import 'client_network_tool_executor.dart';

const String _kDefaultUserAgent =
    'ferrisLM-Agent/1.0 (https://ferrislm.dev; bot@ferrislm.dev)';
const String _kHeaderAcceptEncoding = 'accept-encoding';
const String _kHeaderUserAgent = 'user-agent';
const String _kEncodingIdentity = 'identity';

bool _isBlockedResolvedIp(InternetAddress addr) {
  if (addr.isLoopback || addr.isLinkLocal || addr.isMulticast) {
    return true;
  }
  final List<int> raw = addr.rawAddress;
  if (addr.type == InternetAddressType.IPv4 && raw.length == 4) {
    final int a = raw[0];
    final int b = raw[1];
    if (a == 0 || a == 10 || a == 127) return true;
    if (a == 100 && b >= 64 && b <= 127) return true;
    if (a == 169 && b == 254) return true;
    if (a == 172 && b >= 16 && b <= 31) return true;
    if (a == 192 && b == 168) return true;
    if (a >= 224) return true;
    return false;
  }
  if (addr.type == InternetAddressType.IPv6 && raw.length == 16) {
    final bool allZero = raw.every((int byte) => byte == 0);
    if (allZero) return true;
    final int first = raw[0];
    if ((first & 0xfe) == 0xfc) return true; // fc00::/7 unique local
    if (first == 0xfe && (raw[1] & 0xc0) == 0x80) return true; // fe80::/10
    final bool isIpv4Mapped = raw.take(10).every((int b) => b == 0) &&
        raw[10] == 0xff &&
        raw[11] == 0xff;
    if (isIpv4Mapped) {
      final InternetAddress mapped = InternetAddress.fromRawAddress(
        addr.rawAddress.sublist(12, 16),
      );
      return _isBlockedResolvedIp(mapped);
    }
  }
  return false;
}

Future<void> _verifyResolvedHostPublic(Uri uri, Duration remaining) async {
  ClientNetworkToolExecutor.validatePublicHttpUri(uri);
  final List<InternetAddress> addrs =
      await InternetAddress.lookup(uri.host).timeout(remaining);
  if (addrs.isEmpty) {
    throw ClientHttpGetException(
      'dns_empty',
      "No IP addresses resolved for '${uri.host}'.",
    );
  }
  for (final InternetAddress addr in addrs) {
    if (_isBlockedResolvedIp(addr)) {
      throw ClientHttpGetException(
        'ssrf_blocked',
        "SSRF policy blocked resolved address '${addr.address}' for '${uri.host}'.",
      );
    }
  }
}

Duration _remainingBudget(DateTime deadline) {
  final Duration rem = deadline.difference(DateTime.now());
  if (rem <= Duration.zero) {
    throw const ClientHttpGetException('timeout', 'HTTP request timed out.');
  }
  return rem;
}

Future<ClientHttpGetResponse> performPlatformClientHttpGet({
  required Uri uri,
  required Map<String, String> headers,
  required Duration timeout,
  required int maxBytes,
  required int maxRedirects,
}) async {
  final DateTime deadline = DateTime.now().add(timeout);
  final HttpClient client = HttpClient()
    ..connectionTimeout = timeout
    ..autoUncompress = true;
  Uri current = uri;
  int redirects = 0;
  bool sawHttps = uri.scheme == 'https';
  try {
    while (true) {
      await _verifyResolvedHostPublic(current, _remainingBudget(deadline));
      final HttpClientRequest request =
          await client.getUrl(current).timeout(_remainingBudget(deadline));
      request.followRedirects = false;
      bool hasUserAgent = false;
      headers.forEach((String k, String v) {
        if (k.toLowerCase() == _kHeaderUserAgent) {
          hasUserAgent = true;
        }
        request.headers.set(k, v);
      });
      if (!hasUserAgent) {
        request.headers.set(HttpHeaders.userAgentHeader, _kDefaultUserAgent);
      }
      request.headers.set(_kHeaderAcceptEncoding, _kEncodingIdentity);

      final HttpClientResponse response =
          await request.close().timeout(_remainingBudget(deadline));
      final int status = response.statusCode;
      if (status >= 300 && status <= 399) {
        final String? location =
            response.headers.value(HttpHeaders.locationHeader);
        await response.drain<void>().timeout(_remainingBudget(deadline));
        if (location == null || location.trim().isEmpty) {
          throw ClientHttpGetException(
            'invalid_redirect',
            'HTTP $status redirect missing Location header.',
          );
        }
        redirects += 1;
        if (redirects > maxRedirects) {
          throw ClientHttpGetException(
            'too_many_redirects',
            'Exceeded maximum redirects limit ($maxRedirects).',
          );
        }
        final Uri next = current.resolve(location.trim());
        if (sawHttps && next.scheme == 'http') {
          throw const ClientHttpGetException(
            'protocol_downgrade',
            'HTTPS-to-HTTP redirect downgrade is forbidden.',
          );
        }
        sawHttps = sawHttps || next.scheme == 'https';
        current = next;
        continue;
      }

      final BytesBuilder buffer = BytesBuilder(copy: false);
      bool truncated = false;
      await for (final List<int> chunk
          in response.timeout(_remainingBudget(deadline))) {
        final int remainingBytes = maxBytes - buffer.length;
        if (chunk.length > remainingBytes) {
          if (remainingBytes > 0) {
            buffer.add(chunk.sublist(0, remainingBytes));
          }
          truncated = true;
          break;
        }
        buffer.add(chunk);
      }
      final List<int> rawBytes = buffer.takeBytes();
      final String bodyText = utf8.decode(rawBytes, allowMalformed: true);
      final String contentType =
          response.headers.contentType?.toString() ?? 'text/plain';
      return ClientHttpGetResponse(
        statusCode: status,
        finalUrl: current.toString(),
        contentType: contentType,
        body: bodyText,
        bytesRead: rawBytes.length,
        truncated: truncated,
        redirectCount: redirects,
      );
    }
  } on ClientHttpGetException {
    rethrow;
  } on TimeoutException {
    throw ClientHttpGetException(
      'timeout',
      'HTTP request timed out after ${timeout.inMilliseconds}ms.',
    );
  } on SocketException catch (err) {
    throw ClientHttpGetException(
      'network_unavailable',
      "Network connection failed for '${current.host}': ${err.message}",
    );
  } on HandshakeException catch (err) {
    throw ClientHttpGetException(
      'tls_error',
      "TLS handshake failed for '${current.host}': ${err.message}",
    );
  } on HttpException catch (err) {
    throw ClientHttpGetException('http_error', err.message);
  } finally {
    client.close(force: true);
  }
}
