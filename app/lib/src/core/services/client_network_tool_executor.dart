import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint;

import 'client_network_http.dart';
import 'client_network_tool_wire.dart';

export 'client_network_tool_wire.dart';

typedef _ClientHttpGetFetcher = Future<ClientHttpGetResponse> Function({
  required Uri uri,
  Map<String, String> headers,
  Duration timeout,
  int maxBytes,
});

/// Cross-platform async network executor for `web_search`, `wikipedia`,
/// `http_fetch`, and `web_fetch` when running outside the native Rust `flm-chat`
/// runtime (browser WebGPU worker mode and remote OpenAI/Ollama client mode).
abstract final class ClientNetworkToolExecutor {
  static const Duration defaultTimeout = Duration(seconds: 10);
  static const int defaultSearchLimit = 5;
  static const int maxSearchLimit = 10;
  static const int maxQueryChars = 1000;
  static const int defaultMaxFetchBytes = 256 * 1024;
  static const int maxFetchBytesLimit = 1024 * 1024;
  static const String wikipediaApiUserAgent =
      'ferrisLM-Agent/1.0 (https://ferrislm.dev; bot@ferrislm.dev)';

  /// Whether [toolName] should be handled asynchronously by this executor.
  static bool handlesTool(String toolName) =>
      ClientNetworkTool.tryFromWire(toolName) != null;

  /// Executes [toolName] with [params] using [httpGet] (overrideable in tests).
  static Future<Map<String, Object?>> execute({
    required String toolName,
    required Map<String, Object?> params,
    Future<ClientHttpGetResponse> Function({
      required Uri uri,
      Map<String, String> headers,
      Duration timeout,
      int maxBytes,
    })? httpGet,
    Duration timeout = defaultTimeout,
  }) async {
    final String norm = toolName.trim().toLowerCase();
    final ClientNetworkTool? tool = ClientNetworkTool.tryFromWire(norm);
    if (tool == null) {
      return _errorPayload(
        norm,
        ClientNetworkErrorCode.unsupportedTool.wireName,
        ClientNetworkWireDefaults.unsupportedToolError(norm),
      );
    }
    final _ClientHttpGetFetcher fetcher = httpGet ?? _defaultHttpGet;

    return switch (tool) {
      ClientNetworkTool.webSearch =>
        _executeWebSearch(params, fetcher, timeout),
      ClientNetworkTool.wikipedia =>
        _executeWikipedia(params, fetcher, timeout),
      ClientNetworkTool.httpFetch =>
        _executeHttpFetch(params, fetcher, timeout),
      ClientNetworkTool.webFetch ||
      ClientNetworkTool.wget =>
        _executeWebFetch(tool, params, fetcher, timeout),
    };
  }

  static Future<ClientHttpGetResponse> _defaultHttpGet({
    required Uri uri,
    Map<String, String> headers = const <String, String>{},
    Duration timeout = defaultTimeout,
    int maxBytes = defaultMaxFetchBytes,
  }) =>
      performClientHttpGet(
        uri: uri,
        headers: headers,
        timeout: timeout,
        maxBytes: maxBytes,
      );

  /// Validates that [uri] uses `http`/`https` and does not target loopback or
  /// private/link-local host literals.
  static void validatePublicHttpUri(Uri uri) {
    if (ClientNetworkHttpScheme.tryFromWire(uri.scheme) == null) {
      throw ClientHttpGetException(
        ClientNetworkErrorCode.invalidScheme.wireName,
        ClientNetworkWireDefaults.invalidSchemeError(uri.scheme),
      );
    }
    final String rawHost = uri.host.trim().toLowerCase();
    final String host = rawHost.endsWith(ClientNetworkSsrfPolicy.hostDot)
        ? rawHost.substring(0, rawHost.length - 1)
        : rawHost;
    if (host.isEmpty) {
      throw ClientHttpGetException(
        ClientNetworkErrorCode.invalidUrl.wireName,
        ClientNetworkWireDefaults.emptyHostError,
      );
    }
    if (ClientNetworkSsrfPolicy.blockedExactHosts.contains(host) ||
        ClientNetworkSsrfPolicy.blockedHostSuffixes.any(host.endsWith)) {
      throw ClientHttpGetException(
        ClientNetworkErrorCode.ssrfBlocked.wireName,
        ClientNetworkWireDefaults.blockedHostnameError(host),
      );
    }
    if (_isPrivateIpv4Literal(host) || _isPrivateIpv6Literal(host)) {
      throw ClientHttpGetException(
        ClientNetworkErrorCode.ssrfBlocked.wireName,
        ClientNetworkWireDefaults.blockedIpError(host),
      );
    }
  }

  static bool _isPrivateIpv4Literal(String host) {
    final List<String> parts = host.split(ClientNetworkSsrfPolicy.hostDot);
    if (parts.length != ClientNetworkSsrfPolicy.ipv4OctetCount) return false;
    final List<int?> octets = parts.map(int.tryParse).toList(growable: false);
    if (octets.any(
      (int? o) =>
          o == null ||
          o < ClientNetworkSsrfPolicy.ipv4OctetMin ||
          o > ClientNetworkSsrfPolicy.ipv4OctetMax,
    )) {
      return false;
    }
    final int a = octets[0]!;
    final int b = octets[1]!;
    if (a == ClientNetworkSsrfPolicy.ipv4UnspecifiedFirst ||
        a == ClientNetworkSsrfPolicy.ipv4PrivateClassAFirst ||
        a == ClientNetworkSsrfPolicy.ipv4LoopbackFirst ||
        a >= ClientNetworkSsrfPolicy.ipv4MulticastFirstMin) {
      return true;
    }
    if (a == ClientNetworkSsrfPolicy.ipv4CgnatFirst &&
        b >= ClientNetworkSsrfPolicy.ipv4CgnatSecondMin &&
        b <= ClientNetworkSsrfPolicy.ipv4CgnatSecondMax) {
      return true;
    }
    if (a == ClientNetworkSsrfPolicy.ipv4LinkLocalFirst &&
        b == ClientNetworkSsrfPolicy.ipv4LinkLocalSecond) {
      return true;
    }
    if (a == ClientNetworkSsrfPolicy.ipv4PrivateClassBFirst &&
        b >= ClientNetworkSsrfPolicy.ipv4PrivateClassBSecondMin &&
        b <= ClientNetworkSsrfPolicy.ipv4PrivateClassBSecondMax) {
      return true;
    }
    if (a == ClientNetworkSsrfPolicy.ipv4PrivateClassCFirst &&
        b == ClientNetworkSsrfPolicy.ipv4PrivateClassCSecond) {
      return true;
    }
    return false;
  }

  static bool _isPrivateIpv6Literal(String host) {
    if (!host.contains(ClientNetworkSsrfPolicy.ipv6Colon)) return false;
    final String clean =
        host.startsWith(ClientNetworkSsrfPolicy.ipv6OpenBracket) &&
                host.endsWith(ClientNetworkSsrfPolicy.ipv6CloseBracket)
            ? host.substring(1, host.length - 1)
            : host;
    return ClientNetworkSsrfPolicy.blockedIpv6Prefixes.any(clean.startsWith);
  }

  static Future<Map<String, Object?>> _executeWebSearch(
    Map<String, Object?> params,
    _ClientHttpGetFetcher fetcher,
    Duration timeout,
  ) async {
    final String rawQuery = (params[ClientNetworkParamKeys.query] ??
            ClientNetworkWireDefaults.empty)
        .toString()
        .trim();
    if (rawQuery.isEmpty) {
      return _errorPayload(
        ClientNetworkTool.webSearch.wireName,
        ClientNetworkErrorCode.invalidArgs.wireName,
        ClientNetworkWireDefaults.emptyQueryError,
      );
    }
    if (rawQuery.length > maxQueryChars) {
      return _errorPayload(
        ClientNetworkTool.webSearch.wireName,
        ClientNetworkErrorCode.invalidArgs.wireName,
        ClientNetworkWireDefaults.queryTooLongError(maxQueryChars),
      );
    }
    final int? parsedLimit = switch (params[ClientNetworkParamKeys.limit]) {
      final int v => v,
      final num v => v.toInt(),
      final String s => int.tryParse(s.trim()),
      _ => null,
    };
    final int limit = (parsedLimit ?? defaultSearchLimit).clamp(
      ClientNetworkWireDefaults.minSearchLimit,
      maxSearchLimit,
    );

    final Uri wikiUri = Uri.https(
      ClientNetworkMediaWikiWire.hostForLang(
        ClientNetworkMediaWikiWire.defaultLang,
      ),
      ClientNetworkMediaWikiWire.apiPath,
      <String, String>{
        ClientNetworkMediaWikiWire.paramAction:
            ClientNetworkMediaWikiAction.query.wireName,
        ClientNetworkMediaWikiWire.paramList:
            ClientNetworkMediaWikiWire.listSearch,
        ClientNetworkMediaWikiWire.paramFormat:
            ClientNetworkApiFormat.json.wireName,
        ClientNetworkMediaWikiWire.paramFormatVersion:
            ClientNetworkMediaWikiWire.formatVersion2,
        ClientNetworkMediaWikiWire.paramErrorFormat:
            ClientNetworkApiFormat.plaintext.wireName,
        ClientNetworkMediaWikiWire.paramOrigin:
            ClientNetworkMediaWikiWire.wildcardOrigin,
        ClientNetworkMediaWikiWire.paramSrSearch: rawQuery,
        ClientNetworkMediaWikiWire.paramSrLimit: '$limit',
      },
    );
    final Uri ddgUri = Uri.https(
      ClientNetworkDdgWire.apiHost,
      ClientNetworkDdgWire.apiPath,
      <String, String>{
        ClientNetworkDdgWire.paramQuery: rawQuery,
        ClientNetworkDdgWire.paramFormat: ClientNetworkApiFormat.json.wireName,
        ClientNetworkDdgWire.paramNoHtml: ClientNetworkWireDefaults.flagEnabled,
        ClientNetworkDdgWire.paramSkipDisambig:
            ClientNetworkWireDefaults.flagEnabled,
      },
    );

    String? wikiErr;
    String? ddgErr;
    List<Map<String, String>> wikiHits = const <Map<String, String>>[];
    List<Map<String, String>> ddgPrimary = const <Map<String, String>>[];
    List<Map<String, String>> ddgRelated = const <Map<String, String>>[];

    await Future.wait<void>(<Future<void>>[
      () async {
        try {
          final ClientHttpGetResponse resp = await fetcher(
            uri: wikiUri,
            headers: <String, String>{
              ClientNetworkHeader.apiUserAgent.wireName: wikipediaApiUserAgent,
            },
            timeout: timeout,
            maxBytes: defaultMaxFetchBytes,
          );
          if (resp.statusCode >=
              ClientNetworkWireDefaults.httpErrorStatusThreshold) {
            wikiErr = ClientNetworkWireDefaults.wikipediaApiHttpStatus(
                resp.statusCode);
            return;
          }
          wikiHits = _parseWikipediaSearchHits(resp.body, limit);
        } on Object catch (err) {
          wikiErr = err.toString();
          debugPrint(ClientNetworkWireDefaults.wikipediaSearchErrorLog(err));
        }
      }(),
      () async {
        try {
          final ClientHttpGetResponse resp = await fetcher(
            uri: ddgUri,
            headers: const <String, String>{},
            timeout: timeout,
            maxBytes: defaultMaxFetchBytes,
          );
          if (resp.statusCode >=
              ClientNetworkWireDefaults.httpErrorStatusThreshold) {
            ddgErr = ClientNetworkWireDefaults.duckDuckGoApiHttpStatus(
              resp.statusCode,
            );
            return;
          }
          final ({
            List<Map<String, String>> primary,
            List<Map<String, String>> related,
          }) parsed = _parseDuckDuckGoInstantAnswer(resp.body, limit);
          ddgPrimary = parsed.primary;
          ddgRelated = parsed.related;
        } on Object catch (err) {
          ddgErr = err.toString();
          debugPrint(ClientNetworkWireDefaults.duckDuckGoApiErrorLog(err));
        }
      }(),
    ]);

    final String? resolvedWikiErr = wikiErr;
    final String? resolvedDdgErr = ddgErr;
    if (resolvedWikiErr != null && resolvedDdgErr != null) {
      return _errorPayload(
        ClientNetworkTool.webSearch.wireName,
        ClientNetworkErrorCode.networkUnavailable.wireName,
        ClientNetworkWireDefaults.webSearchProvidersFailedError(
          resolvedWikiErr,
          resolvedDdgErr,
        ),
      );
    }

    final List<Map<String, String>> merged = <Map<String, String>>[];
    final Set<String> seenKeys = <String>{};
    void addUnique(Iterable<Map<String, String>> items) {
      for (final Map<String, String> item in items) {
        if (merged.length >= limit) return;
        final String urlKey = (item[ClientNetworkPayloadKeys.url] ??
                ClientNetworkWireDefaults.empty)
            .trim()
            .toLowerCase();
        final String key = urlKey.isNotEmpty
            ? urlKey
            : (item[ClientNetworkPayloadKeys.title] ??
                    ClientNetworkWireDefaults.empty)
                .trim()
                .toLowerCase();
        if (key.isEmpty || !seenKeys.add(key)) continue;
        merged.add(item);
      }
    }

    addUnique(ddgPrimary);
    addUnique(wikiHits);
    addUnique(ddgRelated);

    return <String, Object?>{
      ClientNetworkPayloadKeys.status: ClientNetworkToolStatus.ok.wireName,
      ClientNetworkPayloadKeys.tool: ClientNetworkTool.webSearch.wireName,
      ClientNetworkPayloadKeys.query: rawQuery,
      ClientNetworkPayloadKeys.count: merged.length,
      ClientNetworkPayloadKeys.results: merged,
    };
  }

  static List<Map<String, String>> _parseWikipediaSearchHits(
    String body,
    int limit,
  ) {
    final Object? decoded = jsonDecode(body);
    if (decoded is! Map<String, Object?>) return const <Map<String, String>>[];
    return _extractWikipediaSearchHits(decoded, limit);
  }

  static List<Map<String, String>> _extractWikipediaSearchHits(
    Map<String, Object?> decoded,
    int limit,
  ) {
    final Object? queryObj = decoded[ClientNetworkMediaWikiWire.keyQuery];
    if (queryObj is! Map<String, Object?>) return const <Map<String, String>>[];
    final Object? searchList = queryObj[ClientNetworkMediaWikiWire.keySearch];
    if (searchList is! List<Object?>) return const <Map<String, String>>[];
    final List<Map<String, String>> out = <Map<String, String>>[];
    for (final Object? entry in searchList) {
      if (out.length >= limit) break;
      if (entry is! Map<String, Object?>) continue;
      final String title = (entry[ClientNetworkMediaWikiWire.keyTitle] ??
              ClientNetworkWireDefaults.empty)
          .toString()
          .trim();
      if (title.isEmpty) continue;
      final String snippet = _stripHtmlTags(
        (entry[ClientNetworkMediaWikiWire.keySnippet] ??
                ClientNetworkWireDefaults.empty)
            .toString(),
      );
      out.add(<String, String>{
        ClientNetworkPayloadKeys.title: title,
        ClientNetworkPayloadKeys.url: ClientNetworkMediaWikiWire.articleUrl(
          ClientNetworkMediaWikiWire.defaultLang,
          title,
        ),
        ClientNetworkPayloadKeys.snippet: snippet,
      });
    }
    return out;
  }

  static ({
    List<Map<String, String>> primary,
    List<Map<String, String>> related,
  }) _parseDuckDuckGoInstantAnswer(String body, int limit) {
    final Object? decoded = jsonDecode(body);
    if (decoded is! Map<String, Object?>) {
      return (
        primary: const <Map<String, String>>[],
        related: const <Map<String, String>>[],
      );
    }
    final List<Map<String, String>> primary = <Map<String, String>>[];
    final List<Map<String, String>> related = <Map<String, String>>[];

    final String heading = (decoded[ClientNetworkDdgWire.keyHeading] ??
            ClientNetworkWireDefaults.empty)
        .toString()
        .trim();
    final String abstractText =
        (decoded[ClientNetworkDdgWire.keyAbstractText] ??
                ClientNetworkWireDefaults.empty)
            .toString()
            .trim();
    final String abstractUrl = (decoded[ClientNetworkDdgWire.keyAbstractUrl] ??
            ClientNetworkWireDefaults.empty)
        .toString()
        .trim();
    if (abstractText.isNotEmpty && abstractUrl.isNotEmpty) {
      primary.add(<String, String>{
        ClientNetworkPayloadKeys.title:
            heading.isNotEmpty ? heading : abstractUrl,
        ClientNetworkPayloadKeys.url: abstractUrl,
        ClientNetworkPayloadKeys.snippet: abstractText,
      });
    }

    final Object? results = decoded[ClientNetworkDdgWire.keyResults];
    if (results is List<Object?>) {
      for (final Object? item in results) {
        if (primary.length >= limit) break;
        if (item is! Map<String, Object?>) continue;
        final String url = (item[ClientNetworkDdgWire.keyFirstUrl] ??
                ClientNetworkWireDefaults.empty)
            .toString()
            .trim();
        final String text = (item[ClientNetworkDdgWire.keyText] ??
                ClientNetworkWireDefaults.empty)
            .toString()
            .trim();
        if (url.isEmpty || text.isEmpty) continue;
        primary.add(<String, String>{
          ClientNetworkPayloadKeys.title: _splitDdgTitle(text),
          ClientNetworkPayloadKeys.url: url,
          ClientNetworkPayloadKeys.snippet: text,
        });
      }
    }

    void collectTopics(Object? node) {
      if (node is! List<Object?> || related.length >= limit) return;
      for (final Object? item in node) {
        if (related.length >= limit) return;
        if (item is! Map<String, Object?>) continue;
        final Object? nestedTopics = item[ClientNetworkDdgWire.keyTopics];
        if (nestedTopics is List<Object?>) {
          collectTopics(nestedTopics);
          continue;
        }
        final String url = (item[ClientNetworkDdgWire.keyFirstUrl] ??
                ClientNetworkWireDefaults.empty)
            .toString()
            .trim();
        final String text = (item[ClientNetworkDdgWire.keyText] ??
                ClientNetworkWireDefaults.empty)
            .toString()
            .trim();
        if (url.isEmpty || text.isEmpty) continue;
        related.add(<String, String>{
          ClientNetworkPayloadKeys.title: _splitDdgTitle(text),
          ClientNetworkPayloadKeys.url: url,
          ClientNetworkPayloadKeys.snippet: text,
        });
      }
    }

    collectTopics(decoded[ClientNetworkDdgWire.keyRelatedTopics]);
    return (primary: primary, related: related);
  }

  static String _splitDdgTitle(String text) {
    final int dashIdx = text.indexOf(ClientNetworkDdgWire.titleSeparator);
    if (dashIdx > 0 && dashIdx <= ClientNetworkDdgWire.maxSeparatorTitleIndex) {
      return text.substring(0, dashIdx).trim();
    }
    return text.length > ClientNetworkDdgWire.fallbackTitleMaxChars
        ? '${text.substring(0, ClientNetworkDdgWire.fallbackTitleMaxChars)}'
            '${ClientNetworkDdgWire.ellipsis}'
        : text;
  }

  static Future<Map<String, Object?>> _executeWikipedia(
    Map<String, Object?> params,
    _ClientHttpGetFetcher fetcher,
    Duration timeout,
  ) async {
    final String rawAction = (params[ClientNetworkParamKeys.action] ??
            ClientNetworkWikipediaAction.search.wireName)
        .toString()
        .trim()
        .toLowerCase();
    final String query = (params[ClientNetworkParamKeys.query] ??
            ClientNetworkWireDefaults.empty)
        .toString()
        .trim();
    if (query.isEmpty) {
      return _errorPayload(
        ClientNetworkTool.wikipedia.wireName,
        ClientNetworkErrorCode.invalidArgs.wireName,
        ClientNetworkWireDefaults.emptyQueryError,
      );
    }
    final ClientNetworkWikipediaAction? action =
        ClientNetworkWikipediaAction.tryFromWire(rawAction);
    if (action == null) {
      return _errorPayload(
        ClientNetworkTool.wikipedia.wireName,
        ClientNetworkErrorCode.invalidArgs.wireName,
        ClientNetworkWireDefaults.unsupportedWikipediaActionError(rawAction),
      );
    }

    final String rawLang = (params[ClientNetworkParamKeys.lang] ??
            ClientNetworkMediaWikiWire.defaultLang)
        .toString()
        .trim()
        .toLowerCase();
    final String lang = ClientNetworkMediaWikiWire.langPattern.hasMatch(rawLang)
        ? rawLang
        : ClientNetworkMediaWikiWire.defaultLang;
    final int limit = switch (params[ClientNetworkParamKeys.limit]) {
      final num v => v.toInt().clamp(
            ClientNetworkWireDefaults.minSearchLimit,
            ClientNetworkWireDefaults.maxWikipediaSearchLimit,
          ),
      final String s => (int.tryParse(s) ?? defaultSearchLimit).clamp(
          ClientNetworkWireDefaults.minSearchLimit,
          ClientNetworkWireDefaults.maxWikipediaSearchLimit,
        ),
      _ => defaultSearchLimit,
    };

    final Map<String, String> qp = <String, String>{
      ClientNetworkMediaWikiWire.paramFormat:
          ClientNetworkApiFormat.json.wireName,
      ClientNetworkMediaWikiWire.paramFormatVersion:
          ClientNetworkMediaWikiWire.formatVersion2,
      ClientNetworkMediaWikiWire.paramErrorFormat:
          ClientNetworkApiFormat.plaintext.wireName,
      ClientNetworkMediaWikiWire.paramOrigin:
          ClientNetworkMediaWikiWire.wildcardOrigin,
    };
    switch (action) {
      case ClientNetworkWikipediaAction.search:
        qp[ClientNetworkMediaWikiWire.paramAction] =
            ClientNetworkMediaWikiAction.query.wireName;
        qp[ClientNetworkMediaWikiWire.paramList] =
            ClientNetworkMediaWikiWire.listSearch;
        qp[ClientNetworkMediaWikiWire.paramSrSearch] = query;
        qp[ClientNetworkMediaWikiWire.paramSrLimit] = '$limit';
      case ClientNetworkWikipediaAction.summary:
        qp[ClientNetworkMediaWikiWire.paramAction] =
            ClientNetworkMediaWikiAction.query.wireName;
        qp[ClientNetworkMediaWikiWire.paramProp] =
            ClientNetworkMediaWikiProp.extracts.wireName;
        qp[ClientNetworkMediaWikiWire.paramExIntro] =
            ClientNetworkWireDefaults.flagEnabled;
        qp[ClientNetworkMediaWikiWire.paramExplainText] =
            ClientNetworkWireDefaults.flagEnabled;
        qp[ClientNetworkMediaWikiWire.paramRedirects] =
            ClientNetworkWireDefaults.flagEnabled;
        qp[ClientNetworkMediaWikiWire.paramTitles] = query;
      case ClientNetworkWikipediaAction.fullArticle:
        qp[ClientNetworkMediaWikiWire.paramAction] =
            ClientNetworkMediaWikiAction.query.wireName;
        qp[ClientNetworkMediaWikiWire.paramProp] =
            ClientNetworkMediaWikiProp.extracts.wireName;
        qp[ClientNetworkMediaWikiWire.paramExplainText] =
            ClientNetworkWireDefaults.flagEnabled;
        qp[ClientNetworkMediaWikiWire.paramRedirects] =
            ClientNetworkWireDefaults.flagEnabled;
        qp[ClientNetworkMediaWikiWire.paramTitles] = query;
      case ClientNetworkWikipediaAction.outline:
        qp[ClientNetworkMediaWikiWire.paramAction] =
            ClientNetworkMediaWikiAction.parse.wireName;
        qp[ClientNetworkMediaWikiWire.paramProp] =
            ClientNetworkMediaWikiProp.sections.wireName;
        qp[ClientNetworkMediaWikiWire.paramRedirects] =
            ClientNetworkWireDefaults.flagEnabled;
        qp[ClientNetworkMediaWikiWire.paramPage] = query;
      case ClientNetworkWikipediaAction.section:
        final String sectionIdx =
            (params[ClientNetworkParamKeys.sectionIndex] ??
                    ClientNetworkWireDefaults.empty)
                .toString()
                .trim();
        if (sectionIdx.isEmpty) {
          return _errorPayload(
            ClientNetworkTool.wikipedia.wireName,
            ClientNetworkErrorCode.invalidArgs.wireName,
            ClientNetworkWireDefaults.missingSectionIndexError,
          );
        }
        qp[ClientNetworkMediaWikiWire.paramAction] =
            ClientNetworkMediaWikiAction.parse.wireName;
        qp[ClientNetworkMediaWikiWire.paramProp] =
            ClientNetworkMediaWikiProp.wikitext.wireName;
        qp[ClientNetworkMediaWikiWire.paramRedirects] =
            ClientNetworkWireDefaults.flagEnabled;
        qp[ClientNetworkMediaWikiWire.paramPage] = query;
        qp[ClientNetworkMediaWikiWire.paramSection] = sectionIdx;
    }

    final Uri apiUri = Uri.https(
      ClientNetworkMediaWikiWire.hostForLang(lang),
      ClientNetworkMediaWikiWire.apiPath,
      qp,
    );
    try {
      final ClientHttpGetResponse resp = await fetcher(
        uri: apiUri,
        headers: <String, String>{
          ClientNetworkHeader.apiUserAgent.wireName: wikipediaApiUserAgent,
        },
        timeout: timeout,
        maxBytes: maxFetchBytesLimit,
      );
      if (resp.statusCode >=
          ClientNetworkWireDefaults.httpErrorStatusThreshold) {
        return _errorPayload(
          ClientNetworkTool.wikipedia.wireName,
          ClientNetworkErrorCode.httpError.wireName,
          ClientNetworkWireDefaults.wikipediaHttpFailedError(resp.statusCode),
        );
      }
      final Object? decoded = jsonDecode(resp.body);
      if (decoded is! Map<String, Object?>) {
        return _errorPayload(
          ClientNetworkTool.wikipedia.wireName,
          ClientNetworkErrorCode.invalidResponse.wireName,
          ClientNetworkWireDefaults.wikipediaInvalidJsonError,
        );
      }
      switch (action) {
        case ClientNetworkWikipediaAction.search:
          final List<Map<String, String>> hits =
              _extractWikipediaSearchHits(decoded, limit);
          return <String, Object?>{
            ClientNetworkPayloadKeys.status:
                ClientNetworkToolStatus.ok.wireName,
            ClientNetworkPayloadKeys.tool: ClientNetworkTool.wikipedia.wireName,
            ClientNetworkPayloadKeys.action: action.wireName,
            ClientNetworkPayloadKeys.query: query,
            ClientNetworkPayloadKeys.lang: lang,
            ClientNetworkPayloadKeys.apiUrl: apiUri.toString(),
            ClientNetworkPayloadKeys.searchHits: hits,
          };
        case ClientNetworkWikipediaAction.summary:
        case ClientNetworkWikipediaAction.fullArticle:
          final Object? queryObj = decoded[ClientNetworkMediaWikiWire.keyQuery];
          final Object? pages = queryObj is Map<String, Object?>
              ? queryObj[ClientNetworkMediaWikiWire.keyPages]
              : null;
          final Object? firstEntry =
              pages is List<Object?> && pages.isNotEmpty ? pages.first : null;
          final Map<String, Object?>? firstPage =
              firstEntry is Map<String, Object?> ? firstEntry : null;
          final String title =
              (firstPage?[ClientNetworkMediaWikiWire.keyTitle] ?? query)
                  .toString()
                  .trim();
          final String extract =
              (firstPage?[ClientNetworkMediaWikiWire.keyExtract] ??
                      ClientNetworkWireDefaults.empty)
                  .toString();
          return <String, Object?>{
            ClientNetworkPayloadKeys.status:
                ClientNetworkToolStatus.ok.wireName,
            ClientNetworkPayloadKeys.tool: ClientNetworkTool.wikipedia.wireName,
            ClientNetworkPayloadKeys.action: action.wireName,
            ClientNetworkPayloadKeys.query: query,
            ClientNetworkPayloadKeys.lang: lang,
            ClientNetworkPayloadKeys.apiUrl: apiUri.toString(),
            ClientNetworkPayloadKeys.canonicalUrl:
                ClientNetworkMediaWikiWire.articleUrl(lang, title),
            ClientNetworkPayloadKeys.content: extract,
          };
        case ClientNetworkWikipediaAction.outline:
          final Object? parseObj = decoded[ClientNetworkMediaWikiWire.keyParse];
          final Object? sections = parseObj is Map<String, Object?>
              ? parseObj[ClientNetworkMediaWikiWire.keySections]
              : const <Object?>[];
          return <String, Object?>{
            ClientNetworkPayloadKeys.status:
                ClientNetworkToolStatus.ok.wireName,
            ClientNetworkPayloadKeys.tool: ClientNetworkTool.wikipedia.wireName,
            ClientNetworkPayloadKeys.action: action.wireName,
            ClientNetworkPayloadKeys.query: query,
            ClientNetworkPayloadKeys.lang: lang,
            ClientNetworkPayloadKeys.apiUrl: apiUri.toString(),
            ClientNetworkPayloadKeys.sections: sections ?? const <Object?>[],
          };
        case ClientNetworkWikipediaAction.section:
          final Object? parseObj = decoded[ClientNetworkMediaWikiWire.keyParse];
          final Object? wikitext = parseObj is Map<String, Object?>
              ? parseObj[ClientNetworkMediaWikiWire.keyWikitext]
              : null;
          final String sectionText = switch (wikitext) {
            final String s => s,
            final Map<String, Object?> m =>
              (m[ClientNetworkMediaWikiWire.keyLegacyStar] ??
                      ClientNetworkWireDefaults.empty)
                  .toString(),
            _ => ClientNetworkWireDefaults.empty,
          };
          return <String, Object?>{
            ClientNetworkPayloadKeys.status:
                ClientNetworkToolStatus.ok.wireName,
            ClientNetworkPayloadKeys.tool: ClientNetworkTool.wikipedia.wireName,
            ClientNetworkPayloadKeys.action: action.wireName,
            ClientNetworkPayloadKeys.query: query,
            ClientNetworkPayloadKeys.lang: lang,
            ClientNetworkPayloadKeys.apiUrl: apiUri.toString(),
            ClientNetworkPayloadKeys.content: sectionText,
          };
      }
    } on Object catch (err) {
      return _errorPayload(
        ClientNetworkTool.wikipedia.wireName,
        ClientNetworkErrorCode.networkUnavailable.wireName,
        err.toString(),
      );
    }
  }

  static Future<Map<String, Object?>> _executeHttpFetch(
    Map<String, Object?> params,
    _ClientHttpGetFetcher fetcher,
    Duration timeout,
  ) async {
    final String rawUrl =
        (params[ClientNetworkParamKeys.url] ?? ClientNetworkWireDefaults.empty)
            .toString()
            .trim();
    final Uri? uri = Uri.tryParse(rawUrl);
    if (rawUrl.isEmpty || uri == null || !uri.hasScheme) {
      return _errorPayload(
        ClientNetworkTool.httpFetch.wireName,
        ClientNetworkErrorCode.invalidArgs.wireName,
        ClientNetworkWireDefaults.invalidUrlArgError,
      );
    }
    final int maxBytes = switch (params[ClientNetworkParamKeys.maxBytes]) {
      final num v => v.toInt().clamp(
            ClientNetworkWireDefaults.minFetchBytes,
            maxFetchBytesLimit,
          ),
      _ => defaultMaxFetchBytes,
    };
    final Map<String, String> reqHeaders = <String, String>{};
    final Object? rawHeaders = params[ClientNetworkParamKeys.headers];
    if (rawHeaders is Map<Object?, Object?>) {
      rawHeaders.forEach((Object? k, Object? v) {
        if (k != null && v != null) {
          reqHeaders[k.toString()] = v.toString();
        }
      });
    }
    try {
      validatePublicHttpUri(uri);
      final ClientHttpGetResponse resp = await fetcher(
        uri: uri,
        headers: reqHeaders,
        timeout: timeout,
        maxBytes: maxBytes,
      );
      return <String, Object?>{
        ClientNetworkPayloadKeys.status: ClientNetworkToolStatus.ok.wireName,
        ClientNetworkPayloadKeys.tool: ClientNetworkTool.httpFetch.wireName,
        ClientNetworkPayloadKeys.url: resp.finalUrl,
        ClientNetworkPayloadKeys.statusCode: resp.statusCode,
        ClientNetworkPayloadKeys.contentType: resp.contentType,
        ClientNetworkPayloadKeys.content: resp.body,
        ClientNetworkPayloadKeys.bytesRead: resp.bytesRead,
        ClientNetworkPayloadKeys.truncated: resp.truncated,
        ClientNetworkPayloadKeys.redirectCount: resp.redirectCount,
      };
    } on ClientHttpGetException catch (err) {
      return _errorPayload(
        ClientNetworkTool.httpFetch.wireName,
        err.code,
        err.message,
      );
    } on Object catch (err) {
      return _errorPayload(
        ClientNetworkTool.httpFetch.wireName,
        ClientNetworkErrorCode.networkUnavailable.wireName,
        err.toString(),
      );
    }
  }

  static Future<Map<String, Object?>> _executeWebFetch(
    ClientNetworkTool tool,
    Map<String, Object?> params,
    _ClientHttpGetFetcher fetcher,
    Duration timeout,
  ) async {
    final String rawUrl =
        (params[ClientNetworkParamKeys.url] ?? ClientNetworkWireDefaults.empty)
            .toString()
            .trim();
    final Uri? uri = Uri.tryParse(rawUrl);
    if (rawUrl.isEmpty || uri == null || !uri.hasScheme) {
      return _errorPayload(
        tool.wireName,
        ClientNetworkErrorCode.invalidArgs.wireName,
        ClientNetworkWireDefaults.invalidUrlArgError,
      );
    }
    final bool rawMode = params[ClientNetworkParamKeys.raw] == true;
    final int maxBytes = switch (params[ClientNetworkParamKeys.maxBytes]) {
      final num v => v.toInt().clamp(
            ClientNetworkWireDefaults.minFetchBytes,
            maxFetchBytesLimit,
          ),
      _ => defaultMaxFetchBytes,
    };
    try {
      validatePublicHttpUri(uri);
      final ClientHttpGetResponse resp = await fetcher(
        uri: uri,
        headers: const <String, String>{},
        timeout: timeout,
        maxBytes: maxBytes,
      );
      if (resp.statusCode >=
          ClientNetworkWireDefaults.httpErrorStatusThreshold) {
        return _errorPayload(
          tool.wireName,
          ClientNetworkErrorCode.httpError.wireName,
          ClientNetworkWireDefaults.httpRequestFailedError(resp.statusCode),
        );
      }
      final String content = rawMode ? resp.body : _stripHtmlTags(resp.body);
      final String domain = Uri.tryParse(resp.finalUrl)?.host ?? uri.host;
      final int words = content
          .split(ClientNetworkWireDefaults.whitespacePattern)
          .where((String w) => w.isNotEmpty)
          .length;
      return <String, Object?>{
        ClientNetworkPayloadKeys.status: ClientNetworkToolStatus.ok.wireName,
        ClientNetworkPayloadKeys.tool: tool.wireName,
        ClientNetworkPayloadKeys.url: resp.finalUrl,
        ClientNetworkPayloadKeys.domain: domain,
        ClientNetworkPayloadKeys.content: content,
        ClientNetworkPayloadKeys.wordCount: words,
        ClientNetworkPayloadKeys.bytesFetched: resp.bytesRead,
      };
    } on ClientHttpGetException catch (err) {
      return _errorPayload(tool.wireName, err.code, err.message);
    } on Object catch (err) {
      return _errorPayload(
        tool.wireName,
        ClientNetworkErrorCode.networkUnavailable.wireName,
        err.toString(),
      );
    }
  }

  static String _stripHtmlTags(String input) {
    final String noScripts = input
        .replaceAll(
          ClientNetworkWireDefaults.htmlScriptBlockPattern,
          ClientNetworkWireDefaults.singleSpace,
        )
        .replaceAll(
          ClientNetworkWireDefaults.htmlStyleBlockPattern,
          ClientNetworkWireDefaults.singleSpace,
        );
    final StringBuffer out = StringBuffer();
    bool inTag = false;
    for (int i = 0; i < noScripts.length; i++) {
      final int code = noScripts.codeUnitAt(i);
      if (code == ClientNetworkWireDefaults.openAngleBracketCodeUnit) {
        inTag = true;
      } else if (code == ClientNetworkWireDefaults.closeAngleBracketCodeUnit) {
        inTag = false;
      } else if (!inTag) {
        out.writeCharCode(code);
      }
    }
    String text = out.toString();
    for (final ClientNetworkHtmlEntity entity
        in ClientNetworkHtmlEntity.values) {
      text = text.replaceAll(entity.wireName, entity.replacement);
    }
    return text.trim();
  }

  static Map<String, Object?> _errorPayload(
    String tool,
    String code,
    String message,
  ) =>
      <String, Object?>{
        ClientNetworkPayloadKeys.status: ClientNetworkToolStatus.error.wireName,
        ClientNetworkPayloadKeys.tool: tool,
        ClientNetworkPayloadKeys.errorCode: code,
        ClientNetworkPayloadKeys.error: message,
      };
}
