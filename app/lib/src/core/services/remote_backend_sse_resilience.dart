part of 'remote_backend_service.dart';

/// Extension isolating SSE framing headers, inactivity watchdogs, backoff reconnects,
/// and pause/cancel stream control probes for [RemoteBackendService].
extension _RemoteBackendSseResilienceExt on RemoteBackendService {
  static const String _kKeepaliveCompletionPrefix = 'flm-completion-id=';

  bool _tryHandleSseFrameHeader(_RemoteTurnStreamState state, String trimmed) {
    if (trimmed.startsWith(':')) {
      final String commentBody = trimmed.substring(1).trim();
      if (commentBody.startsWith(_kKeepaliveCompletionPrefix)) {
        final String keepaliveCid =
            commentBody.substring(_kKeepaliveCompletionPrefix.length).trim();
        if (keepaliveCid.isNotEmpty) {
          state.serverEmittedResumableEventId = true;
          state.completionId ??= keepaliveCid;
        }
      }
      return true;
    }
    if (trimmed.startsWith(RemoteBackendProtocol.sseIdPrefix)) {
      final String rawId =
          trimmed.substring(RemoteBackendProtocol.sseIdPrefix.length).trim();
      if (rawId.isNotEmpty) {
        final ({String? completionId, int? sequence}) parsedId =
            RemoteBackendProtocol.parseSseEventId(rawId);
        final bool hasStructuredFlmReplayCursor =
            parsedId.completionId != null && parsedId.sequence != null;
        if (state.dialect.isFlmServe || hasStructuredFlmReplayCursor) {
          state.serverEmittedResumableEventId = true;
          state.lastEventId = rawId;
          state.pendingFrameEventId = rawId;
          if (parsedId.completionId != null) {
            state.completionId = parsedId.completionId;
          }
          if (parsedId.sequence != null) {
            state.pendingFrameSeq = parsedId.sequence;
          }
        }
      }
      return true;
    }
    if (trimmed.startsWith(RemoteBackendProtocol.sseEventPrefix)) {
      state.pendingEventName =
          trimmed.substring(RemoteBackendProtocol.sseEventPrefix.length).trim();
      return true;
    }
    if (trimmed.startsWith(RemoteBackendProtocol.sseRetryPrefix)) {
      final int? parsedRetry = int.tryParse(
        trimmed.substring(RemoteBackendProtocol.sseRetryPrefix.length).trim(),
      );
      if (parsedRetry != null && parsedRetry >= 0) {
        state.serverRetryMs = parsedRetry;
      }
      return true;
    }
    return false;
  }

  Stream<TurnEvent> _evaluateReconnectOrComplete(
    _RemoteTurnStreamState state,
    Object? attemptError,
    StackTrace? attemptStackTrace,
  ) async* {
    Object? effectiveError = attemptError;
    StackTrace? effectiveStackTrace = attemptStackTrace;
    int? transientRetryAfterMs;

    if (effectiveError == null) {
      if (state.sawFinishReason ||
          !state.serverEmittedResumableEventId ||
          (state.lastEventId == null && state.completionId == null)) {
        state.sawDone = true;
        return;
      }
      effectiveError = StateError(
        'SSE stream closed prematurely before [DONE] at ${state.lastEventId ?? state.completionId}',
      );
      effectiveStackTrace = StackTrace.current;
    } else {
      if (effectiveError is UnsupportedError ||
          effectiveError is StateError ||
          effectiveError is FormatException ||
          effectiveError is ArgumentError) {
        state.encounteredFatalError = true;
        Error.throwWithStackTrace(effectiveError, effectiveStackTrace!);
      }
      final bool canRetrySafely =
          !state.sawAnyActivity || state.serverEmittedResumableEventId;
      if (effectiveError is HttpResponseStatusException) {
        if (!canRetrySafely ||
            !RemoteBackendProtocol.isTransientRetryableHttpStatus(
              effectiveError.statusCode,
            )) {
          state.encounteredFatalError = true;
          Error.throwWithStackTrace(effectiveError, effectiveStackTrace!);
        }
        transientRetryAfterMs = RemoteBackendProtocol.parseRetryAfterHeaderMs(
          effectiveError.headerValue('retry-after'),
        );
      } else if (!canRetrySafely ||
          !isTransientTransportError(effectiveError)) {
        state.encounteredFatalError = true;
        Error.throwWithStackTrace(effectiveError, effectiveStackTrace!);
      }
    }

    if (state.sawActivityInThisAttempt) {
      state.consecutiveReconnects = 0;
    }
    if (state.consecutiveReconnects >= maxReconnectAttempts) {
      state.encounteredFatalError = true;
      Error.throwWithStackTrace(effectiveError, effectiveStackTrace!);
    }
    state.consecutiveReconnects++;
    final bool isTransientStatus =
        effectiveError is HttpResponseStatusException;
    final bool isTransientTransport =
        !isTransientStatus && isTransientTransportError(effectiveError);
    final Duration backoff = RemoteBackendProtocol.computeReconnectBackoff(
      attempt: state.consecutiveReconnects,
      initialDelay: initialReconnectDelay,
      maxDelay: maxReconnectDelay,
      serverRetryMs: transientRetryAfterMs ?? state.serverRetryMs,
      withJitter: isTransientStatus || isTransientTransport,
    );
    if (isTransientStatus) {
      final int status = effectiveError.statusCode;
      yield TurnLivePhaseChanged(
        LiveRuntimePhaseSnapshot(
          modelId: '',
          runtimeFamily: 'cloud_api',
          kind: status == RemoteBackendProtocol.statusTooManyRequests
              ? LiveRuntimePhaseKind.serverRateLimited
              : LiveRuntimePhaseKind.serverBackoffRetry,
          badgeLabel: status == RemoteBackendProtocol.statusTooManyRequests
              ? 'Rate Limited'
              : 'Retrying',
          statusLine: status == RemoteBackendProtocol.statusTooManyRequests
              ? 'Rate limited (HTTP 429) — retrying…'
              : 'Server busy (HTTP $status) — retrying…',
          isDegradedOrRetrying: true,
          retryAttempt: state.consecutiveReconnects,
          maxRetryAttempts: maxReconnectAttempts,
          nextRetryInMs: backoff.inMilliseconds,
        ),
      );
    } else if (isTransientTransport) {
      yield TurnLivePhaseChanged(
        LiveRuntimePhaseSnapshot(
          modelId: '',
          runtimeFamily: 'cloud_api',
          kind: LiveRuntimePhaseKind.serverBackoffRetry,
          badgeLabel: 'Retrying',
          statusLine: 'Connection interrupted — retrying…',
          isDegradedOrRetrying: true,
          retryAttempt: state.consecutiveReconnects,
          maxRetryAttempts: maxReconnectAttempts,
          nextRetryInMs: backoff.inMilliseconds,
        ),
      );
    }
    await _waitReconnectBackoffOrStopped(
      state.turnId,
      conv: state.conv,
      delay: backoff,
    );
  }

  void _cleanupTurnResources(String turnId, String conv) {
    _cleanupSseAttempt(turnId);
    final bool ownsConvSlot = _convToActiveTurnId[conv] == null ||
        _convToActiveTurnId[conv] == turnId;
    _stoppedTurns.remove(turnId);
    if (ownsConvSlot) {
      _stoppedTurns.remove(conv);
    }
    if (_convToActiveTurnId[conv] == turnId) {
      _convToActiveTurnId.remove(conv);
    }
    final Completer<void>? abortCompleter =
        _activeTurnAbortCompleters.remove(turnId);
    if (abortCompleter != null && !abortCompleter.isCompleted) {
      abortCompleter.complete();
    }
    final Completer<void>? paused = _pausedTurns.remove(turnId);
    if (paused != null && !paused.isCompleted) {
      paused.complete();
    }
  }

  bool _isTurnStopped(String turnId, String conv) =>
      _stoppedTurns.contains(turnId) || _stoppedTurns.contains(conv);

  Stream<String> _openMonitoredSseAttempt({
    required String turnId,
    required String conv,
    required Uri uri,
    required Map<String, String> headers,
    required String body,
  }) {
    final StreamController<String> attemptLines = StreamController<String>();
    Timer? inactivityTimer;

    void armInactivityWatchdog() {
      inactivityTimer?.cancel();
      inactivityTimer = Timer(streamInactivityTimeout, () {
        if (_isTurnStopped(turnId, conv) || attemptLines.isClosed) {
          inactivityTimer?.cancel();
          return;
        }
        if (isTurnPaused(turnId) || isTurnPaused(conv)) {
          armInactivityWatchdog();
          return;
        }
        if (!attemptLines.isClosed) {
          attemptLines.addError(
            TimeoutException(
              'Remote SSE stream inactive for ${streamInactivityTimeout.inMilliseconds}ms',
              streamInactivityTimeout,
            ),
          );
          unawaited(attemptLines.close());
        }
      });
    }

    armInactivityWatchdog();
    final Stream<String> rawStream = _transport.streamSse(
      uri,
      headers: headers,
      body: body,
    );
    final StreamSubscription<String> sub = rawStream.listen(
      (String line) {
        armInactivityWatchdog();
        if (!attemptLines.isClosed) {
          attemptLines.add(line);
        }
      },
      onError: (Object err, StackTrace st) {
        inactivityTimer?.cancel();
        if (!attemptLines.isClosed) {
          attemptLines.addError(err, st);
          unawaited(attemptLines.close());
        }
      },
      onDone: () {
        inactivityTimer?.cancel();
        if (!attemptLines.isClosed) {
          unawaited(attemptLines.close());
        }
      },
      cancelOnError: true,
    );

    attemptLines.onCancel = () {
      inactivityTimer?.cancel();
      unawaited(sub.cancel());
    };

    _activeSseSubscriptions[turnId] = sub;
    _activeSseAttemptControllers[turnId] = attemptLines;
    return attemptLines.stream;
  }

  void _cleanupSseAttempt(String turnId) {
    final StreamController<String>? ctrl =
        _activeSseAttemptControllers.remove(turnId);
    if (ctrl != null && !ctrl.isClosed) {
      unawaited(ctrl.close());
    }
    final StreamSubscription<String>? sub =
        _activeSseSubscriptions.remove(turnId);
    if (sub != null) {
      unawaited(sub.cancel());
    }
  }

  Future<void> _waitReconnectBackoffOrStopped(
    String turnId, {
    required String conv,
    required Duration delay,
  }) async {
    if (delay <= Duration.zero || _isTurnStopped(turnId, conv)) {
      return;
    }
    final Completer<void> abortCompleter =
        _activeTurnAbortCompleters.putIfAbsent(turnId, Completer<void>.new);
    await Future.any<void>(<Future<void>>[
      Future<void>.delayed(delay),
      abortCompleter.future,
    ]);
  }

  Future<void> _waitWhileTurnPaused(String turnId, {String? conv}) async {
    while (true) {
      if (_stoppedTurns.contains(turnId) ||
          (conv != null && _stoppedTurns.contains(conv))) {
        return;
      }
      final Completer<void>? completer =
          _pausedTurns[turnId] ?? (conv != null ? _pausedTurns[conv] : null);
      if (completer == null || completer.isCompleted) {
        return;
      }
      final Completer<void> abortCompleter =
          _activeTurnAbortCompleters.putIfAbsent(turnId, Completer<void>.new);
      await Future.any<void>(<Future<void>>[
        completer.future,
        abortCompleter.future,
      ]);
    }
  }

  Future<void> _postStreamControl(String turnId, String action) async {
    final String trimmed = turnId.trim();
    if (trimmed.isEmpty) return;
    final RemoteProviderDialect dialect = _resolveDialect();
    if (!dialect.isFlmServe) {
      return;
    }
    try {
      final Uri uri = RemoteProviderWireCodec.resolveRouteUri(
        _normalizedBaseUrl,
        RemoteBackendProtocol.chatCompletionsControlRoute,
      );
      await _transport
          .post(
            uri,
            headers: _buildHeaders(dialect: dialect),
            body: jsonEncode(<String, String>{
              'request_id': trimmed,
              'action': action,
            }),
          )
          .timeout(RemoteBackendProtocol.stopCancelPostTimeout);
    } on Object catch (err) {
      debugPrint(
        '[RemoteBackendService] Stream control ($action on $trimmed) probe failed: $err',
      );
    }
  }
}
