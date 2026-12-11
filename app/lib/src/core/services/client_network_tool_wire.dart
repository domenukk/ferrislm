/// Contract for wire enums that serialize to a canonical string token.
abstract interface class ClientNetworkWireToken {
  /// Canonical wire representation.
  String get wireName;
}

Map<String, T> _buildWireIndex<T extends ClientNetworkWireToken>(
  List<T> entries, {
  bool lowercase = false,
}) =>
    <String, T>{
      for (final T entry in entries)
        (lowercase ? entry.wireName.toLowerCase() : entry.wireName): entry,
    };

/// Tools handled asynchronously by `ClientNetworkToolExecutor`.
enum ClientNetworkTool implements ClientNetworkWireToken {
  webSearch('web_search'),
  wikipedia('wikipedia'),
  httpFetch('http_fetch'),
  webFetch('web_fetch'),
  wget('wget');

  const ClientNetworkTool(this.wireName);

  @override
  final String wireName;

  static final Map<String, ClientNetworkTool> _byWireName =
      _buildWireIndex(values);

  static ClientNetworkTool? tryFromWire(String raw) =>
      _byWireName[raw.trim().toLowerCase()];
}

/// Allowed public HTTP URI schemes for client network tool requests.
enum ClientNetworkHttpScheme implements ClientNetworkWireToken {
  http('http'),
  https('https');

  const ClientNetworkHttpScheme(this.wireName);

  @override
  final String wireName;

  static final Map<String, ClientNetworkHttpScheme> _byWireName =
      _buildWireIndex(values);

  static ClientNetworkHttpScheme? tryFromWire(String raw) =>
      _byWireName[raw.toLowerCase()];
}

/// Supported actions for the `wikipedia` client network tool.
enum ClientNetworkWikipediaAction implements ClientNetworkWireToken {
  search('search'),
  summary('summary'),
  fullArticle('full_article'),
  outline('outline'),
  section('section');

  const ClientNetworkWikipediaAction(this.wireName);

  @override
  final String wireName;

  static final Map<String, ClientNetworkWikipediaAction> _byWireName =
      _buildWireIndex(values);

  static ClientNetworkWikipediaAction? tryFromWire(String raw) =>
      _byWireName[raw.trim().toLowerCase()];
}

/// MediaWiki API `action` parameter values.
enum ClientNetworkMediaWikiAction implements ClientNetworkWireToken {
  query('query'),
  parse('parse');

  const ClientNetworkMediaWikiAction(this.wireName);

  @override
  final String wireName;

  static final Map<String, ClientNetworkMediaWikiAction> _byWireName =
      _buildWireIndex(values);

  static ClientNetworkMediaWikiAction? tryFromWire(String raw) =>
      _byWireName[raw.trim().toLowerCase()];
}

/// MediaWiki API `prop` parameter values.
enum ClientNetworkMediaWikiProp implements ClientNetworkWireToken {
  extracts('extracts'),
  sections('sections'),
  wikitext('wikitext');

  const ClientNetworkMediaWikiProp(this.wireName);

  @override
  final String wireName;

  static final Map<String, ClientNetworkMediaWikiProp> _byWireName =
      _buildWireIndex(values);

  static ClientNetworkMediaWikiProp? tryFromWire(String raw) =>
      _byWireName[raw.trim().toLowerCase()];
}

/// Upstream API response and error serialization format names.
enum ClientNetworkApiFormat implements ClientNetworkWireToken {
  json('json'),
  plaintext('plaintext');

  const ClientNetworkApiFormat(this.wireName);

  @override
  final String wireName;

  static final Map<String, ClientNetworkApiFormat> _byWireName =
      _buildWireIndex(values);

  static ClientNetworkApiFormat? tryFromWire(String raw) =>
      _byWireName[raw.trim().toLowerCase()];
}

/// HTTP request header names sent by `ClientNetworkToolExecutor`.
enum ClientNetworkHeader implements ClientNetworkWireToken {
  apiUserAgent('Api-User-Agent');

  const ClientNetworkHeader(this.wireName);

  @override
  final String wireName;

  static final Map<String, ClientNetworkHeader> _byLowerWireName =
      _buildWireIndex(values, lowercase: true);

  static ClientNetworkHeader? tryFromWire(String raw) =>
      _byLowerWireName[raw.trim().toLowerCase()];
}

/// Envelope `status` values emitted by `ClientNetworkToolExecutor`.
enum ClientNetworkToolStatus implements ClientNetworkWireToken {
  ok('ok'),
  error('error');

  const ClientNetworkToolStatus(this.wireName);

  @override
  final String wireName;

  static final Map<String, ClientNetworkToolStatus> _byWireName =
      _buildWireIndex(values);

  static ClientNetworkToolStatus? tryFromWire(String raw) =>
      _byWireName[raw.trim().toLowerCase()];
}

/// Structured `error_code` values emitted by `ClientNetworkToolExecutor`.
enum ClientNetworkErrorCode implements ClientNetworkWireToken {
  unsupportedTool('unsupported_tool'),
  invalidScheme('invalid_scheme'),
  invalidUrl('invalid_url'),
  ssrfBlocked('ssrf_blocked'),
  invalidArgs('invalid_args'),
  networkUnavailable('network_unavailable'),
  httpError('http_error'),
  invalidResponse('invalid_response');

  const ClientNetworkErrorCode(this.wireName);

  @override
  final String wireName;

  static final Map<String, ClientNetworkErrorCode> _byWireName =
      _buildWireIndex(values);

  static ClientNetworkErrorCode? tryFromWire(String raw) =>
      _byWireName[raw.trim().toLowerCase()];
}

/// HTML entities decoded during tag stripping, applied in declaration order.
enum ClientNetworkHtmlEntity implements ClientNetworkWireToken {
  quot('&quot;', '"'),
  amp('&amp;', '&'),
  lt('&lt;', '<'),
  gt('&gt;', '>'),
  apos('&#39;', "'"),
  nbsp('&nbsp;', ' ');

  const ClientNetworkHtmlEntity(this.wireName, this.replacement);

  @override
  final String wireName;
  final String replacement;

  static final Map<String, ClientNetworkHtmlEntity> _byWireName =
      _buildWireIndex(values);

  static ClientNetworkHtmlEntity? tryFromWire(String raw) => _byWireName[raw];
}

/// Input tool argument keys accepted in `ClientNetworkToolExecutor.execute`.
abstract final class ClientNetworkParamKeys {
  static const String query = 'query';
  static const String limit = 'limit';
  static const String action = 'action';
  static const String lang = 'lang';
  static const String sectionIndex = 'section_index';
  static const String url = 'url';
  static const String maxBytes = 'max_bytes';
  static const String headers = 'headers';
  static const String raw = 'raw';
}

/// Output JSON payload keys emitted by `ClientNetworkToolExecutor`.
abstract final class ClientNetworkPayloadKeys {
  static const String status = 'status';
  static const String tool = 'tool';
  static const String errorCode = 'error_code';
  static const String error = 'error';
  static const String query = 'query';
  static const String count = 'count';
  static const String results = 'results';
  static const String title = 'title';
  static const String url = 'url';
  static const String snippet = 'snippet';
  static const String action = 'action';
  static const String lang = 'lang';
  static const String apiUrl = 'api_url';
  static const String searchHits = 'search_hits';
  static const String canonicalUrl = 'canonical_url';
  static const String content = 'content';
  static const String sections = 'sections';
  static const String statusCode = 'status_code';
  static const String contentType = 'content_type';
  static const String bytesRead = 'bytes_read';
  static const String truncated = 'truncated';
  static const String redirectCount = 'redirect_count';
  static const String domain = 'domain';
  static const String wordCount = 'word_count';
  static const String bytesFetched = 'bytes_fetched';
}

/// MediaWiki API endpoints, query parameter keys, and JSON response keys.
abstract final class ClientNetworkMediaWikiWire {
  static const String defaultLang = 'en';
  static const String hostSuffix = '.wikipedia.org';
  static const String apiPath = '/w/api.php';
  static const String wikiArticlePathPrefix = '/wiki/';
  static const String formatVersion2 = '2';
  static const String wildcardOrigin = '*';
  static const String listSearch = 'search';
  static const String titleSpace = ' ';
  static const String titleUnderscore = '_';

  static final RegExp langPattern = RegExp(r'^[a-z]{2,12}(-[a-z0-9]{1,8})?$');

  static const String paramAction = 'action';
  static const String paramList = 'list';
  static const String paramFormat = 'format';
  static const String paramFormatVersion = 'formatversion';
  static const String paramErrorFormat = 'errorformat';
  static const String paramOrigin = 'origin';
  static const String paramSrSearch = 'srsearch';
  static const String paramSrLimit = 'srlimit';
  static const String paramProp = 'prop';
  static const String paramExIntro = 'exintro';
  static const String paramExplainText = 'explaintext';
  static const String paramRedirects = 'redirects';
  static const String paramTitles = 'titles';
  static const String paramPage = 'page';
  static const String paramSection = 'section';

  static const String keyQuery = 'query';
  static const String keySearch = 'search';
  static const String keyTitle = 'title';
  static const String keySnippet = 'snippet';
  static const String keyPages = 'pages';
  static const String keyExtract = 'extract';
  static const String keyParse = 'parse';
  static const String keySections = 'sections';
  static const String keyWikitext = 'wikitext';
  static const String keyLegacyStar = '*';

  /// Returns the Wikipedia API host for [lang] (e.g. `en.wikipedia.org`).
  static String hostForLang(String lang) => '$lang$hostSuffix';

  /// Builds the canonical Wikipedia article URL for [lang] and [title].
  static String articleUrl(String lang, String title) {
    final String slug = Uri.encodeComponent(
      title.replaceAll(titleSpace, titleUnderscore),
    );
    return '${ClientNetworkHttpScheme.https.wireName}://'
        '${hostForLang(lang)}$wikiArticlePathPrefix$slug';
  }
}

/// DuckDuckGo Instant Answer API endpoints, query keys, response keys, and
/// title formatting constants.
abstract final class ClientNetworkDdgWire {
  static const String apiHost = 'api.duckduckgo.com';
  static const String apiPath = '/';

  static const String paramQuery = 'q';
  static const String paramFormat = 'format';
  static const String paramNoHtml = 'no_html';
  static const String paramSkipDisambig = 'skip_disambig';

  static const String keyHeading = 'Heading';
  static const String keyAbstractText = 'AbstractText';
  static const String keyAbstractUrl = 'AbstractURL';
  static const String keyResults = 'Results';
  static const String keyFirstUrl = 'FirstURL';
  static const String keyText = 'Text';
  static const String keyTopics = 'Topics';
  static const String keyRelatedTopics = 'RelatedTopics';

  static const String titleSeparator = ' - ';
  static const String ellipsis = '…';
  static const int maxSeparatorTitleIndex = 80;
  static const int fallbackTitleMaxChars = 72;
}

/// SSRF host and private/reserved IP literal policy tables.
abstract final class ClientNetworkSsrfPolicy {
  static const String hostDot = '.';
  static const String ipv6Colon = ':';
  static const String ipv6OpenBracket = '[';
  static const String ipv6CloseBracket = ']';

  static const Set<String> blockedExactHosts = <String>{
    'localhost',
    'metadata.google.internal',
    '::1',
    '0:0:0:0:0:0:0:1',
    '::',
  };
  static const List<String> blockedHostSuffixes = <String>[
    '.localhost',
    '.local',
    '.internal',
  ];
  static const List<String> blockedIpv6Prefixes = <String>[
    'fc',
    'fd',
    'fe8',
    'fe9',
    'fea',
    'feb',
    '::ffff:127.',
    '::ffff:10.',
    '::ffff:192.168.',
    '::ffff:169.254.',
  ];

  static const int ipv4OctetCount = 4;
  static const int ipv4OctetMin = 0;
  static const int ipv4OctetMax = 255;
  static const int ipv4UnspecifiedFirst = 0;
  static const int ipv4PrivateClassAFirst = 10;
  static const int ipv4LoopbackFirst = 127;
  static const int ipv4MulticastFirstMin = 224;
  static const int ipv4CgnatFirst = 100;
  static const int ipv4CgnatSecondMin = 64;
  static const int ipv4CgnatSecondMax = 127;
  static const int ipv4LinkLocalFirst = 169;
  static const int ipv4LinkLocalSecond = 254;
  static const int ipv4PrivateClassBFirst = 172;
  static const int ipv4PrivateClassBSecondMin = 16;
  static const int ipv4PrivateClassBSecondMax = 31;
  static const int ipv4PrivateClassCFirst = 192;
  static const int ipv4PrivateClassCSecond = 168;
}

/// Shared wire primitives, bounds, compiled regexes, and diagnostic message
/// builders used by `ClientNetworkToolExecutor`.
abstract final class ClientNetworkWireDefaults {
  static const String empty = '';
  static const String singleSpace = ' ';
  static const String flagEnabled = '1';
  static const String logTag = '[ClientNetworkToolExecutor]';

  static const int minSearchLimit = 1;
  static const int maxWikipediaSearchLimit = 20;
  static const int minFetchBytes = 1;
  static const int httpErrorStatusThreshold = 400;
  static const int openAngleBracketCodeUnit = 0x3C;
  static const int closeAngleBracketCodeUnit = 0x3E;

  static final RegExp whitespacePattern = RegExp(r'\s+');
  static final RegExp htmlScriptBlockPattern = RegExp(
    r'<script\b[^>]*>[\s\S]*?</script>',
    caseSensitive: false,
  );
  static final RegExp htmlStyleBlockPattern = RegExp(
    r'<style\b[^>]*>[\s\S]*?</style>',
    caseSensitive: false,
  );

  static const String emptyHostError = 'URL must include a non-empty hostname.';
  static const String emptyQueryError = "Argument 'query' cannot be empty.";
  static const String missingSectionIndexError =
      "Argument 'section_index' is required when action is 'section'.";
  static const String invalidUrlArgError = "Invalid or empty 'url' argument.";
  static const String wikipediaInvalidJsonError =
      'Invalid JSON object returned by Wikipedia API.';

  static String unsupportedToolError(String norm) =>
      "Tool '$norm' is not handled by ClientNetworkToolExecutor.";
  static String invalidSchemeError(String scheme) =>
      "Only http and https URLs are allowed (got '$scheme').";
  static String blockedHostnameError(String host) =>
      "SSRF policy blocked restricted hostname '$host'.";
  static String blockedIpError(String host) =>
      "SSRF policy blocked restricted IP address '$host'.";
  static String queryTooLongError(int maxChars) =>
      "Argument 'query' exceeds maximum length of $maxChars characters.";
  static String wikipediaApiHttpStatus(int statusCode) =>
      'Wikipedia API HTTP $statusCode';
  static String duckDuckGoApiHttpStatus(int statusCode) =>
      'DuckDuckGo API HTTP $statusCode';
  static String webSearchProvidersFailedError(String wikiErr, String ddgErr) =>
      '${ClientNetworkTool.webSearch.wireName} failed across both providers '
      '(Wikipedia: $wikiErr; DuckDuckGo: $ddgErr).';
  static String unsupportedWikipediaActionError(String action) =>
      "Unsupported wikipedia action '$action'.";
  static String wikipediaHttpFailedError(int statusCode) =>
      'Wikipedia API failed with HTTP $statusCode.';
  static String httpRequestFailedError(int statusCode) =>
      'HTTP request failed with status code $statusCode.';
  static String wikipediaSearchErrorLog(Object err) =>
      '$logTag Wikipedia search error: $err';
  static String duckDuckGoApiErrorLog(Object err) =>
      '$logTag DuckDuckGo API error: $err';
}
