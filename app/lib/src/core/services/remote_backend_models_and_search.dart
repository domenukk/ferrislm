part of 'remote_backend_service.dart';

/// Extension isolating remote model catalog inspection, availability probes, Hub search, and slash commands.
extension _RemoteBackendModelsAndSearchExt on RemoteBackendService {
  Future<List<ModelCatalogueEntry>> _listModelsImpl() async {
    final RemoteProviderDialect dialect = _resolveDialect();
    final Uri uri = RemoteProviderWireCodec.resolveRouteUri(
      _normalizedBaseUrl,
      RemoteBackendProtocol.modelsRoute,
    );
    final HttpResponseData res = await _transport.get(
      uri,
      headers: _buildHeaders(dialect: dialect),
    );
    if (!res.isSuccess) {
      throw RemoteBackendHttpException(
        uri: uri,
        statusCode: res.statusCode,
        body: res.body,
      );
    }
    final BackendCaps caps = await getCapabilities();
    return RemoteBackendProtocol.parseModelCatalog(uri, res.body, caps);
  }

  Stream<DownloadProgress> _downloadModelImpl(String id) async* {
    final String trimmedId = id.trim();
    final Completer<void> cancelCompleter = Completer<void>();
    _activeModelCheckCancels[trimmedId] = cancelCompleter;
    final RemoteProviderDialect dialect =
        _resolveDialect(modelOverride: trimmedId);
    final Uri uri = RemoteProviderWireCodec.resolveRouteUri(
      _normalizedBaseUrl,
      RemoteBackendProtocol.modelsRoute,
    );
    final HttpResponseData? res;
    try {
      res = await Future.any<HttpResponseData?>(<Future<HttpResponseData?>>[
        _transport
            .get(uri, headers: _buildHeaders(dialect: dialect))
            .then<HttpResponseData?>((HttpResponseData r) => r),
        cancelCompleter.future.then<HttpResponseData?>((_) => null),
      ]);
    } catch (err, stackTrace) {
      if (cancelCompleter.isCompleted) {
        return;
      }
      debugPrint(
        '[RemoteBackendService] Model availability check failed for $id ($uri): $err\n$stackTrace',
      );
      yield DownloadProgress.failed(
        error: 'Model availability check for $id could not reach $uri: $err',
      );
      return;
    } finally {
      if (_activeModelCheckCancels[trimmedId] == cancelCompleter) {
        _activeModelCheckCancels.remove(trimmedId);
      }
    }
    if (res == null || cancelCompleter.isCompleted) {
      return;
    }
    if (!res.isSuccess) {
      yield DownloadProgress.failed(
        error: RemoteBackendHttpException(
          uri: uri,
          statusCode: res.statusCode,
          body: res.body,
        ).toString(),
      );
      return;
    }

    yield RemoteBackendProtocol.checkModelAvailability(
      uri,
      id,
      res.body,
      _normalizedBaseUrl,
    );
  }

  Future<SlashCommandOutcome> _executeSlashCommandOnBackendImpl(
    String convId,
    String cmd,
  ) async {
    final Uri uri = RemoteProviderWireCodec.resolveRouteUri(
      _normalizedBaseUrl,
      RemoteBackendProtocol.slashRoute,
    );
    final HttpResponseData res = await _transport.post(
      uri,
      headers: _buildHeaders(),
      body: jsonEncode(<String, Object?>{
        'conversation_id': convId,
        'command': cmd,
      }),
    );
    if (!res.isSuccess) {
      throw RemoteBackendHttpException(
        uri: uri,
        statusCode: res.statusCode,
        body: res.body,
      );
    }
    final Object? decoded = jsonDecode(res.body);
    if (decoded is! Map<String, dynamic>) {
      throw FormatException(
        'Expected JSON object from ${RemoteBackendProtocol.slashRoute}, got: ${res.body}',
      );
    }
    if (decoded[RemoteBackendProtocol.slashStatusKey] ==
            RemoteBackendProtocol.slashStatusErrorValue ||
        decoded[RemoteBackendProtocol.slashTypeKey] ==
            RemoteBackendProtocol.slashTerminalRpcErrorType) {
      final String reason = (decoded[RemoteBackendProtocol.chunkError] ??
              decoded[RemoteBackendProtocol.slashMessageKey] ??
              res.body)
          .toString();
      throw RemoteBackendPayloadException(
        uri: uri,
        reason: reason,
      );
    }
    final SlashCommandOutcome outcome = SlashCommandOutcome.fromJson(decoded);
    switch (outcome) {
      case SlashOutcomeClear():
        _history[convId]?.clear();
      case SlashOutcomeUndone():
        final List<RemoteHistoryMessage>? list = _history[convId];
        if (list != null && list.isNotEmpty) {
          list.removeLast();
        }
      default:
        break;
    }
    return outcome;
  }

  static const String _kHubParamSearch = 'search';
  static const String _kHubParamAuthor = 'author';
  static const String _kHubParamSize = 'size';
  static const String _kHubParamSort = 'sort';
  static const String _kHubParamDirection = 'direction';
  static const String _kHubParamDirectionDesc = '-1';
  static const String _kHubParamLimit = 'limit';
  static const String _kHubParamFull = 'full';
  static const String _kHubParamFullTrue = 'true';
  static const String _kHubModelsApiPath = '/api/models';
  static const String _kTrailingSlash = '/';
  static const int _kMinHubFetchLimit = 1;
  static const int _kMaxHubFetchLimit = 100;
  static const int _kOverfetchMultiplier = 4;
  static const int _kOverfetchMinLimit = 40;
  static const int _kOverfetchMaxLimit = 60;
  static const String _kPublicHuggingFaceModelsApi =
      'https://huggingface.co/api/models';
  static const Map<String, String> _kPublicHubHeaders = <String, String>{
    RemoteHttpHeaders.accept: RemoteMimeTypes.applicationJson,
  };

  static Uri _resolveExplicitHubModelsUri(String explicitEndpoint) {
    final Uri parsed = Uri.parse(explicitEndpoint);
    String path = parsed.path;
    while (path.endsWith(_kTrailingSlash)) {
      path = path.substring(0, path.length - 1);
    }
    if (path.endsWith(_kHubModelsApiPath)) {
      return parsed.replace(path: path);
    }
    return parsed.replace(path: '$path$_kHubModelsApiPath');
  }

  Future<List<HubModelSummaryDto>> _searchHubModelsOnBackendImpl(
    HubSearchRequestDto request,
  ) async {
    final String? explicitEndpoint = request.hubEndpoint?.trim();
    final bool hasExplicitEndpoint =
        explicitEndpoint != null && explicitEndpoint.isNotEmpty;
    final RemoteProviderDialect dialect = _resolveDialect();
    final bool targetsFlmServe = dialect.isFlmServe && !hasExplicitEndpoint;
    final Uri baseUri = hasExplicitEndpoint
        ? _resolveExplicitHubModelsUri(explicitEndpoint)
        : (targetsFlmServe
            ? RemoteProviderWireCodec.resolveRouteUri(
                _normalizedBaseUrl,
                RemoteBackendProtocol.hubSearchRoute,
              )
            : Uri.parse(_kPublicHuggingFaceModelsApi));
    final bool needsClientSideFiltering =
        request.sizeBucket != ModelSizeBucketDto.all ||
            request.compatibleOnly ||
            request.sort == HubSortOrderDto.sizeAsc ||
            request.sort == HubSortOrderDto.sizeDesc;
    final int hfFetchLimit = needsClientSideFiltering
        ? (request.limit * _kOverfetchMultiplier)
            .clamp(_kOverfetchMinLimit, _kOverfetchMaxLimit)
        : request.limit.clamp(_kMinHubFetchLimit, _kMaxHubFetchLimit);
    final Map<String, String> queryParams = targetsFlmServe
        ? <String, String>{
            if (request.query != null && request.query!.isNotEmpty)
              _kHubParamSearch: request.query!,
            if (request.author != null && request.author!.isNotEmpty)
              _kHubParamAuthor: request.author!,
            if (request.sizeBucket != ModelSizeBucketDto.all)
              _kHubParamSize: request.sizeBucket.cliKey,
            _kHubParamSort: request.sort.wireKey,
            _kHubParamLimit: '${request.limit}',
          }
        : <String, String>{
            if (request.query != null && request.query!.isNotEmpty)
              _kHubParamSearch: request.query!,
            if (request.author != null && request.author!.isNotEmpty)
              _kHubParamAuthor: request.author!,
            _kHubParamSort: request.sort.hfQueryParam,
            _kHubParamDirection: _kHubParamDirectionDesc,
            _kHubParamLimit: '$hfFetchLimit',
            _kHubParamFull: _kHubParamFullTrue,
          };
    final Uri uri = baseUri.replace(queryParameters: queryParams);
    final Map<String, String> headers =
        targetsFlmServe ? _buildHeaders(dialect: dialect) : _kPublicHubHeaders;
    try {
      final HttpResponseData res = await _transport.get(uri, headers: headers);
      if (!res.isSuccess) {
        throw RemoteBackendHttpException(
          uri: uri,
          statusCode: res.statusCode,
          body: res.body,
        );
      }
      if (res.body.trim().isEmpty) {
        return const <HubModelSummaryDto>[];
      }
      final Object? decoded = RemoteBackendProtocol.decodeJsonBody(
        uri,
        res.body,
      );
      if (decoded is! List<Object?>) {
        throw RemoteBackendPayloadException(
          uri: uri,
          reason: 'expected JSON array from Hub search endpoint',
        );
      }
      return decoded.isEmpty
          ? const <HubModelSummaryDto>[]
          : BackendServiceHubSearch.parseHubSearchJson(decoded, request);
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[RemoteBackendService] Hub search failed ($uri): $err\n$stackTrace',
      );
      rethrow;
    }
  }
}
