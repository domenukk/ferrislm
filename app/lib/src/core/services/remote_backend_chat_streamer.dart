part of 'remote_backend_service.dart';

final class _AccumulatedToolCall {
  String id;
  String name;
  final StringBuffer argumentsBuffer = StringBuffer();

  _AccumulatedToolCall({
    required this.id,
    required this.name,
  });
}

final class _RemoteTurnStreamState {
  final String conv;
  final String turnId;
  final String messageId;
  final int stepIndex;
  final RemoteProviderDialect dialect;
  final Map<String, String> baseHeaders;
  final Uri uri;
  final String encodedBody;
  final List<RemoteHistoryMessage> history;
  final Stopwatch stopwatch;
  final StringBuffer answerBuffer = StringBuffer();
  final Map<int, _AccumulatedToolCall> streamedToolCalls =
      <int, _AccumulatedToolCall>{};
  final Set<String> seenEventIds = <String>{};
  final List<String> pendingDataLines = <String>[];

  int _nextGeminiToolIndex = 0;
  int promptTokens = 0;
  int tokenCount = 0;
  double ttftMs = 0.0;
  String? lastEventId;
  String? completionId;
  int? serverRetryMs;
  int? maxEmittedSeq;
  bool serverEmittedResumableEventId = false;
  bool sawAnyActivity = false;
  bool sawDone = false;
  bool sawFinishReason = false;
  bool encounteredFatalError = false;
  int consecutiveReconnects = 0;
  bool sawActivityInThisAttempt = false;

  String? pendingFrameEventId;
  int? pendingFrameSeq;
  String? pendingEventName;

  _RemoteTurnStreamState({
    required this.conv,
    required this.turnId,
    required this.messageId,
    required this.stepIndex,
    required this.dialect,
    required this.baseHeaders,
    required this.uri,
    required this.encodedBody,
    required this.history,
    required this.stopwatch,
  });

  int allocateGeminiToolIndex() => _nextGeminiToolIndex++;

  void resetFrameState() {
    pendingFrameEventId = null;
    pendingFrameSeq = null;
    pendingEventName = null;
    pendingDataLines.clear();
  }
}

/// Extension isolating multi-provider HTTP SSE streaming, tool-call loops, and branching.
extension _RemoteBackendChatStreamerExt on RemoteBackendService {
  static String? _nonEmptyTrimmed(String? raw) =>
      (raw != null && raw.trim().isNotEmpty) ? raw.trim() : null;

  Stream<TurnEvent> _sendImpl(String conv, UserInput input) async* {
    ensureConversationExists(conv);
    _turnCounter++;
    final String turnId = 'turn_$_turnCounter';
    final String messageId = 'msg_$_turnCounter';
    final String userMessageId =
        _nonEmptyTrimmed(input.clientMessageId) ?? 'msg_${_turnCounter}_user';
    final String? effectiveModel = _nonEmptyTrimmed(input.modelOverride) ??
        _nonEmptyTrimmed(_defaultModel);

    yield TurnStarted(turnId: turnId, messageId: messageId);

    final String? generatedTitle = _maybeAutoTitleConversation(
      conv: conv,
      promptTitle: input.text.trim(),
    );
    if (generatedTitle != null) {
      yield TitleGenerated(generatedTitle);
    }

    final List<RemoteHistoryMessage> history =
        _history.putIfAbsent(conv, () => <RemoteHistoryMessage>[]);
    final Set<String> ownedHistoryIds = <String>{};

    void rollbackFailedTurnHistory() {
      if (ownedHistoryIds.isEmpty) {
        return;
      }
      final int beforeLen = history.length;
      history.removeWhere(
        (RemoteHistoryMessage m) =>
            m.id != null && ownedHistoryIds.contains(m.id),
      );
      if (history.length != beforeLen) {
        _syncConversationMessageCount(conv, history);
      }
    }

    _stoppedTurns.remove(conv);
    _stoppedTurns.remove(turnId);
    _convToActiveTurnId[conv] = turnId;
    _activeTurnAbortCompleters[turnId] = Completer<void>();
    final Stopwatch totalStopwatch = Stopwatch()..start();
    final StringBuffer cumulativeAnswer = StringBuffer();
    final ClientAgenticLoopDetector loopDetector = ClientAgenticLoopDetector();
    int totalPromptTokens = 0;
    int totalCompletionTokens = 0;
    double firstTtftMs = 0.0;
    String targetDiagnosticUrl = (effectiveModel ?? '').trim().startsWith(
              RemoteBackendProtocol.cloudCataloguePrefix,
            )
        ? effectiveModel!.trim()
        : _baseUrl;

    try {
      final ({
        String effectiveBaseUrl,
        String effectiveToken,
        RemoteProviderDialect dialect,
      }) target = await _resolveEffectiveTarget(effectiveModel);
      targetDiagnosticUrl = target.effectiveBaseUrl;

      ownedHistoryIds.add(userMessageId);
      history.add(
        RemoteHistoryMessage(
          id: userMessageId,
          role: RemoteHistoryRole.user,
          content: input.text,
          attachments: input.attachments,
          lineComments: input.lineComments,
          modelOverride: effectiveModel,
          enableThinking: input.enableThinking,
        ),
      );

      final EffectiveTurnProfile resolvedProfile = _resolveEffectiveTurnProfile(
        convId: conv,
        modelOverride: effectiveModel,
        explicitEnableThinking: input.enableThinking,
      );

      for (int step = 0; step < maxAgenticToolSteps; step++) {
        if (_isTurnStopped(turnId, conv)) break;

        final ({Uri uri, Map<String, Object?> payload}) stepReq =
            _buildStepRequest(
          dialect: target.dialect,
          effectiveBaseUrl: target.effectiveBaseUrl,
          history: history,
          modelOverride: effectiveModel,
          profile: resolvedProfile,
        );
        final _RemoteTurnStreamState state = _RemoteTurnStreamState(
          conv: conv,
          turnId: turnId,
          messageId: messageId,
          stepIndex: step,
          dialect: target.dialect,
          baseHeaders: _buildHeaders(
            dialect: target.dialect,
            tokenOverride: target.effectiveToken,
            isSse: true,
          ),
          uri: stepReq.uri,
          encodedBody: jsonEncode(stepReq.payload),
          history: history,
          stopwatch: totalStopwatch,
        );

        while (!_isTurnStopped(turnId, conv) && !state.sawDone) {
          await _waitWhileTurnPaused(turnId, conv: conv);
          if (_isTurnStopped(turnId, conv)) break;

          await for (final TurnEvent attemptEv
              in _executeSingleSseAttempt(state)) {
            yield attemptEv;
          }
          if (state.encounteredFatalError) {
            rollbackFailedTurnHistory();
            return;
          }
          if (_isTurnStopped(turnId, conv) || state.sawDone) {
            break;
          }
        }

        if (_isTurnStopped(turnId, conv)) break;

        if (state.promptTokens > 0) {
          totalPromptTokens += state.promptTokens;
        }
        totalCompletionTokens += state.tokenCount;
        if (firstTtftMs == 0.0 && state.ttftMs > 0.0) {
          firstTtftMs = state.ttftMs;
        }

        final String stepText = state.answerBuffer.toString();
        final List<RemoteRecordedToolCall> extractedCalls =
            _collectStepToolCalls(state, stepText, step);
        if (extractedCalls.isEmpty || step + 1 >= maxAgenticToolSteps) {
          cumulativeAnswer.write(stepText);
          break;
        }

        final List<ClientParsedToolCall> parsedForDetector =
            <ClientParsedToolCall>[
          for (final RemoteRecordedToolCall tc in extractedCalls)
            ClientParsedToolCall(
              name: tc.name,
              argumentsJson: tc.argumentsJson,
              arguments: _safeDecodeArgsMap(tc.argumentsJson),
            ),
        ];
        final ({bool aborted, List<String> nudges}) loopEval =
            loopDetector.evaluateBatch(parsedForDetector);
        if (loopEval.aborted) {
          cumulativeAnswer.write(stepText);
          break;
        }

        cumulativeAnswer.write(stepText);
        final String stepHistoryId = '${messageId}_step_$step';
        ownedHistoryIds.add(stepHistoryId);
        history.add(
          RemoteHistoryMessage(
            id: stepHistoryId,
            role: RemoteHistoryRole.assistant,
            content: stepText,
            toolCalls: extractedCalls,
            modelOverride: effectiveModel,
          ),
        );

        for (int i = 0; i < extractedCalls.length; i++) {
          if (_isTurnStopped(turnId, conv)) break;
          final RemoteRecordedToolCall tc = extractedCalls[i];
          final Map<String, Object?> argsMap = parsedForDetector[i].arguments;
          yield ToolCallStarted(
            callId: tc.id,
            toolName: tc.name,
            argumentsJson: tc.argumentsJson,
          );

          final bool toolAllowed = EffectiveToolFilter.isToolAllowed(
            tc.name,
            enabledTools,
          );
          bool approved = toolAllowed;
          if (toolAllowed &&
              requireToolApproval &&
              ClientAgenticLoopDetector.isMutatingTool(tc.name)) {
            final Completer<ApprovalDecision> gate =
                Completer<ApprovalDecision>();
            _pendingApprovals[tc.id] = _PendingRemoteApproval(
              turnId: turnId,
              convId: conv,
              completer: gate,
            );
            yield ToolApprovalRequested(
              approvalId: tc.id,
              toolName: tc.name,
              formattedArguments: tc.argumentsJson,
            );
            final Completer<void> abortCompleter =
                _activeTurnAbortCompleters.putIfAbsent(
              turnId,
              Completer<void>.new,
            );
            final Object? decisionOrAbort = await Future.any<Object?>(
              <Future<Object?>>[gate.future, abortCompleter.future],
            );
            _pendingApprovals.remove(tc.id);
            approved = decisionOrAbort is ApprovalDecision &&
                decisionOrAbort != ApprovalDecision.deny;
          }

          final Stopwatch toolSw = Stopwatch()..start();
          bool succeeded = true;
          String rawOutput;
          if (!toolAllowed) {
            succeeded = false;
            rawOutput = EffectiveToolFilter.disabledToolErrorJson(tc.name);
          } else if (!approved) {
            succeeded = false;
            rawOutput = 'Tool call ${tc.name} was denied by user.';
          } else {
            try {
              final Map<String, Object?> toolResultMap =
                  ClientNetworkToolExecutor.handlesTool(tc.name)
                      ? await ClientNetworkToolExecutor.execute(
                          toolName: tc.name,
                          params: argsMap,
                        )
                      : TerminalWorkspaceCommandRunner.executeAgentToolCall(
                          toolName: tc.name,
                          params: argsMap,
                        );
              succeeded = toolResultMap['status'] != 'error';
              rawOutput = jsonEncode(toolResultMap);
            } on Object catch (err) {
              succeeded = false;
              rawOutput = 'Tool ${tc.name} failed: $err';
            }
          }
          toolSw.stop();

          _runHelper.recordToolCallTraffic(
            toolName: tc.name,
            params: argsMap,
            result: rawOutput,
            latencyMs: toolSw.elapsedMilliseconds,
          );
          if (succeeded && ClientAgenticLoopDetector.isMutatingTool(tc.name)) {
            loopDetector.recordMutation();
          }

          yield ToolCallCompleted(
            callId: tc.id,
            succeeded: succeeded,
            resultPreview: rawOutput,
            duration: toolSw.elapsed,
          );

          final String sanitized =
              ClientAgenticRunHelper.sanitizeToolObservationOutput(
            tc.name,
            rawOutput,
          );
          final String toolPayload = loopEval.nudges.isEmpty
              ? sanitized
              : '$sanitized\n${loopEval.nudges.join('\n')}';
          final String toolHistoryId = '${tc.id}_result';
          ownedHistoryIds.add(toolHistoryId);
          history.add(
            RemoteHistoryMessage(
              id: toolHistoryId,
              role: RemoteHistoryRole.tool,
              content: toolPayload,
              toolCallId: tc.id,
              toolName: tc.name,
              modelOverride: effectiveModel,
            ),
          );
        }
      }

      if (_isTurnStopped(turnId, conv) && cumulativeAnswer.isEmpty) {
        rollbackFailedTurnHistory();
        totalStopwatch.stop();
        return;
      }

      for (final TurnEvent ev in _finalizeTurnSuccess(
        conv: conv,
        messageId: messageId,
        modelId: effectiveModel,
        history: history,
        fullAnswer: cumulativeAnswer.toString(),
        stopwatch: totalStopwatch,
        promptTokens: totalPromptTokens,
        tokenCount: totalCompletionTokens,
        ttftMs: firstTtftMs,
      )) {
        yield ev;
      }
    } catch (e, stackTrace) {
      rollbackFailedTurnHistory();
      debugPrint(
        '[RemoteBackendService] Stream from inference server ($targetDiagnosticUrl) failed: $e\n$stackTrace',
      );
      totalStopwatch.stop();
      yield TurnFailed(
        'Failed to stream from inference server ($targetDiagnosticUrl): $e',
      );
    } finally {
      _cleanupTurnResources(turnId, conv);
    }
  }

  Future<
      ({
        String effectiveBaseUrl,
        String effectiveToken,
        RemoteProviderDialect dialect,
      })> _resolveEffectiveTarget(String? modelOverride) async {
    final String trimmedModel = (modelOverride ?? '').trim();
    if (trimmedModel.startsWith(RemoteBackendProtocol.cloudCataloguePrefix)) {
      final CloudModelCredentialResolver? resolver =
          cloudModelCredentialResolver;
      if (resolver == null) {
        throw StateError(
          'Missing cloud credential resolver for cloud model "$trimmedModel".',
        );
      }
      final ResolvedCloudModelCredentials? cred = await resolver(trimmedModel);
      if (cred == null) {
        throw StateError(
          'Missing credentials configuration for cloud model "$trimmedModel".',
        );
      }
      final String resolvedUrl = cred.endpointUrl.trim();
      final String resolvedToken = cred.apiKey.trim();
      final String? resolvedProvider = (cred.providerWire != null &&
              cred.providerWire!.trim().isNotEmpty)
          ? cred.providerWire!.trim()
          : CloudProviderPresetOption.tryFromRemoteProviderWire(
              trimmedModel
                  .substring(RemoteBackendProtocol.cloudCataloguePrefix.length)
                  .split('/')
                  .first,
            )?.remoteBackendProviderWire;
      final String normalizedCloudUrl =
          RemoteBackendProtocol.normalizeBaseUrl(resolvedUrl);
      if (normalizedCloudUrl.isEmpty ||
          extractCanonicalRemoteEndpointHost(normalizedCloudUrl) == null) {
        throw StateError(
          'Cloud model "$trimmedModel" has an empty or malformed endpoint URL. Configure a valid HTTPS endpoint in Cloud Models.',
        );
      }
      final RemoteProviderDialect dialect = _resolveDialect(
        baseUrlOverride: normalizedCloudUrl,
        providerOverride: resolvedProvider,
        modelOverride: trimmedModel,
      );
      return (
        effectiveBaseUrl: normalizedCloudUrl,
        effectiveToken: resolvedToken,
        dialect: dialect,
      );
    }

    final String normalizedBase = _normalizedBaseUrl;
    if (normalizedBase.isEmpty) {
      throw StateError(
        'Remote backend endpoint URL is empty. Configure a Remote Server URL in Settings.',
      );
    }
    final RemoteProviderDialect dialect = _resolveDialect(
      baseUrlOverride: normalizedBase,
      providerOverride: _providerWire,
      modelOverride: modelOverride,
    );
    return (
      effectiveBaseUrl: normalizedBase,
      effectiveToken: _bearerToken,
      dialect: dialect,
    );
  }

  String? _conversationPresetId(String convId) {
    for (final ConversationSummary summary in _conversations) {
      if (summary.id.field0 == convId) {
        return summary.preset.field0;
      }
    }
    return null;
  }

  EffectiveTurnProfile _resolveEffectiveTurnProfile({
    required String convId,
    required String? modelOverride,
    bool? explicitEnableThinking,
  }) {
    final EffectiveTurnProfileConfig? cfg = profileConfig;
    if (cfg != null) {
      final EffectiveTurnProfile resolved = cfg.resolve(
        modelId: modelOverride,
        presetId: _conversationPresetId(convId),
        explicitEnableThinking: explicitEnableThinking,
      );
      final String? overridePrompt = _nonEmptyTrimmed(systemPrompt);
      if (overridePrompt != null && resolved.systemPrompt == null) {
        return EffectiveTurnProfile(
          systemPrompt: overridePrompt,
          temperature: resolved.temperature,
          topP: resolved.topP,
          topK: resolved.topK,
          maxOutputTokens: resolved.maxOutputTokens,
          seed: resolved.seed,
          enableThinking: resolved.enableThinking,
        );
      }
      return resolved;
    }
    return EffectiveTurnProfile(
      systemPrompt: _nonEmptyTrimmed(systemPrompt),
      temperature: sampling.temperature,
      topP: sampling.topP,
      topK: sampling.topK,
      maxOutputTokens: sampling.maxOutputTokens,
      seed: sampling.seed,
      enableThinking: explicitEnableThinking,
    );
  }

  ({Uri uri, Map<String, Object?> payload}) _buildStepRequest({
    required RemoteProviderDialect dialect,
    required String effectiveBaseUrl,
    required List<RemoteHistoryMessage> history,
    required String? modelOverride,
    required EffectiveTurnProfile profile,
  }) {
    final SamplingParameters effSampling = profile.toSamplingParameters();
    switch (dialect) {
      case RemoteProviderDialect.anthropic:
        return (
          uri: RemoteProviderWireCodec.resolveRouteUri(
            effectiveBaseUrl,
            RemoteProviderWireCodec.anthropicMessagesRoute,
          ),
          payload: RemoteProviderWireCodec.buildAnthropicPayload(
            history: history,
            modelOverride: modelOverride,
            sampling: effSampling,
            systemPrompt: profile.systemPrompt,
            enableThinking: profile.enableThinking,
            enabledTools: enabledTools,
          ),
        );
      case RemoteProviderDialect.gemini:
        return (
          uri: RemoteProviderWireCodec.buildGeminiStreamUri(
            effectiveBaseUrl,
            modelOverride,
          ),
          payload: RemoteProviderWireCodec.buildGeminiPayload(
            history: history,
            modelOverride: modelOverride,
            sampling: effSampling,
            systemPrompt: profile.systemPrompt,
            enableThinking: profile.enableThinking,
            enabledTools: enabledTools,
          ),
        );
      case RemoteProviderDialect.flmServe:
      case RemoteProviderDialect.openAiCloud:
        return (
          uri: RemoteProviderWireCodec.resolveRouteUri(
            effectiveBaseUrl,
            RemoteBackendProtocol.chatCompletionsRoute,
          ),
          payload: RemoteProviderWireCodec.buildOpenAiPayload(
            dialect: dialect,
            history: history,
            modelOverride: modelOverride,
            sampling: effSampling,
            includeTools: !dialect.isFlmServe,
            enableThinking: profile.enableThinking,
            systemPrompt: profile.systemPrompt,
            enabledTools: enabledTools,
          ),
        );
    }
  }

  static Map<String, Object?> _safeDecodeArgsMap(String rawArgs) {
    final String trimmed = rawArgs.trim();
    if (trimmed.isEmpty) return const <String, Object?>{};
    try {
      final Object? decoded = jsonDecode(trimmed);
      if (decoded is Map<String, Object?>) {
        return decoded;
      }
      return <String, Object?>{'value': decoded};
    } on FormatException {
      return <String, Object?>{'raw': trimmed};
    }
  }

  static List<RemoteRecordedToolCall> _collectStepToolCalls(
    _RemoteTurnStreamState state,
    String stepText,
    int stepIndex,
  ) {
    if (state.streamedToolCalls.isNotEmpty) {
      final List<int> sortedIndices = state.streamedToolCalls.keys.toList()
        ..sort();
      return <RemoteRecordedToolCall>[
        for (final int idx in sortedIndices)
          if (state.streamedToolCalls[idx]!.name.trim().isNotEmpty)
            RemoteRecordedToolCall(
              id: state.streamedToolCalls[idx]!.id.isNotEmpty
                  ? state.streamedToolCalls[idx]!.id
                  : 'call_${stepIndex}_$idx',
              name: state.streamedToolCalls[idx]!.name.trim(),
              argumentsJson: state
                      .streamedToolCalls[idx]!.argumentsBuffer.isEmpty
                  ? '{}'
                  : state.streamedToolCalls[idx]!.argumentsBuffer.toString(),
            ),
      ];
    }
    if (state.dialect.isFlmServe) {
      return const <RemoteRecordedToolCall>[];
    }
    final List<ClientParsedToolCall> inlineCalls =
        ClientAgenticRunHelper.extractToolCalls(stepText);
    return <RemoteRecordedToolCall>[
      for (int i = 0; i < inlineCalls.length; i++)
        RemoteRecordedToolCall(
          id: 'call_${stepIndex}_$i',
          name: inlineCalls[i].name,
          argumentsJson: inlineCalls[i].argumentsJson,
        ),
    ];
  }

  Stream<TurnEvent> _executeSingleSseAttempt(
    _RemoteTurnStreamState state,
  ) async* {
    final bool includeFlmHeaders =
        state.dialect.isFlmServe || state.serverEmittedResumableEventId;
    final Map<String, String> headers =
        RemoteBackendProtocol.buildSseStreamHeaders(
      baseHeaders: state.baseHeaders,
      turnId: state.turnId,
      conversationId: state.conv,
      lastEventId:
          state.serverEmittedResumableEventId ? state.lastEventId : null,
      completionId:
          state.serverEmittedResumableEventId ? state.completionId : null,
      includeFlmHeaders: includeFlmHeaders,
    );

    state.sawActivityInThisAttempt = false;
    state.resetFrameState();
    Object? attemptError;
    StackTrace? attemptStackTrace;

    final Stream<String> attemptStream = _openMonitoredSseAttempt(
      turnId: state.turnId,
      conv: state.conv,
      uri: state.uri,
      headers: headers,
      body: state.encodedBody,
    );

    try {
      await for (final String line in attemptStream) {
        state.sawActivityInThisAttempt = true;
        await _waitWhileTurnPaused(state.turnId, conv: state.conv);
        if (_isTurnStopped(state.turnId, state.conv)) break;

        yield* _processSseAttemptLine(state, line);
        if (state.encounteredFatalError || state.sawDone) {
          break;
        }
      }
      if (!state.encounteredFatalError &&
          !_isTurnStopped(state.turnId, state.conv) &&
          state.pendingDataLines.isNotEmpty) {
        yield* _flushPendingDataLines(state);
      }
    } on Object catch (err, st) {
      attemptError = err;
      attemptStackTrace = st;
    } finally {
      _cleanupSseAttempt(state.turnId);
    }

    if (state.encounteredFatalError ||
        _isTurnStopped(state.turnId, state.conv) ||
        state.sawDone) {
      return;
    }

    yield* _evaluateReconnectOrComplete(
      state,
      attemptError,
      attemptStackTrace,
    );
  }

  Stream<TurnEvent> _processSseAttemptLine(
    _RemoteTurnStreamState state,
    String line,
  ) async* {
    final String trimmed = line.trim();
    if (trimmed.isEmpty) {
      if (state.pendingDataLines.isNotEmpty) {
        yield* _flushPendingDataLines(state);
      }
      state.pendingEventName = null;
      return;
    }
    if (trimmed.startsWith(':')) {
      return;
    }
    if (RemoteBackendProtocol.isSseDoneLine(trimmed)) {
      if (state.pendingDataLines.isNotEmpty) {
        yield* _flushPendingDataLines(state);
        if (state.encounteredFatalError) return;
      }
      state.sawDone = true;
      return;
    }
    if (_tryHandleSseFrameHeader(state, trimmed)) {
      return;
    }
    if (!trimmed.startsWith(RemoteBackendProtocol.sseDataBarePrefix)) {
      return;
    }
    if (state.pendingEventName == RemoteBackendProtocol.sseEventReplayGap) {
      state.pendingEventName = null;
      return;
    }
    final String dataPart =
        RemoteBackendProtocol.extractSseDataLine(trimmed).trim();
    if (dataPart.isEmpty) return;

    state.pendingDataLines.add(dataPart);
    final String joined = state.pendingDataLines.join('\n');
    if (RemoteBackendProtocol.isCompleteJsonObject(joined)) {
      yield* _flushPendingDataLines(state);
    }
  }

  Stream<TurnEvent> _flushPendingDataLines(
    _RemoteTurnStreamState state,
  ) async* {
    if (state.pendingDataLines.isEmpty) return;
    final String jsonStr = state.pendingDataLines.join('\n');
    state.pendingDataLines.clear();

    final ({RemoteSseDelta? delta, TurnFailed? failure}) decoded =
        _decodeSseChunkOrFail(state, jsonStr);
    if (decoded.failure != null) {
      state.encounteredFatalError = true;
      yield decoded.failure!;
      return;
    }
    final RemoteSseDelta delta = decoded.delta!;
    state.sawAnyActivity = true;
    if (delta.completionId != null && delta.completionId!.isNotEmpty) {
      state.completionId ??= delta.completionId;
    }
    if (delta.finishReason != null && delta.finishReason!.isNotEmpty) {
      state.sawFinishReason = true;
    }
    if (delta.isStreamTerminal) {
      state.sawDone = true;
    }

    final bool isDuplicateById = state.pendingFrameEventId != null &&
        state.seenEventIds.contains(state.pendingFrameEventId);
    final bool isDuplicateBySeq = state.pendingFrameSeq != null &&
        state.maxEmittedSeq != null &&
        state.pendingFrameSeq! <= state.maxEmittedSeq!;
    if (state.pendingFrameEventId != null) {
      state.seenEventIds.add(state.pendingFrameEventId!);
    }
    if (state.pendingFrameSeq != null &&
        (state.maxEmittedSeq == null ||
            state.pendingFrameSeq! > state.maxEmittedSeq!)) {
      state.maxEmittedSeq = state.pendingFrameSeq;
    }
    state.pendingFrameEventId = null;
    state.pendingFrameSeq = null;
    state.pendingEventName = null;

    if (isDuplicateById || isDuplicateBySeq) {
      return;
    }

    if (delta.promptTokens != null) state.promptTokens = delta.promptTokens!;
    for (final RemoteStreamedToolCallDelta tcDelta in delta.toolCallDeltas) {
      final _AccumulatedToolCall slot = state.streamedToolCalls.putIfAbsent(
        tcDelta.index,
        () => _AccumulatedToolCall(
          id: tcDelta.id ?? '',
          name: tcDelta.name ?? '',
        ),
      );
      if (tcDelta.id != null && tcDelta.id!.isNotEmpty) {
        slot.id = tcDelta.id!;
      }
      if (tcDelta.name != null && tcDelta.name!.isNotEmpty) {
        slot.name = tcDelta.name!;
      }
      if (tcDelta.argumentsFragment != null &&
          tcDelta.argumentsFragment!.isNotEmpty) {
        slot.argumentsBuffer.write(tcDelta.argumentsFragment!);
      }
    }
    final String? reasoning = delta.reasoning;
    if (reasoning != null && reasoning.isNotEmpty) {
      yield ReasoningDelta(reasoning);
    }
    final String? audioData = delta.audioDataBase64;
    if (audioData != null && audioData.isNotEmpty) {
      _emitStreamedAudioChunk(
        RemoteStreamedAudioChunk(
          conversationId: state.conv,
          messageId: state.messageId,
          audioId: delta.audioId,
          dataBase64: audioData,
          transcript: delta.audioTranscript,
        ),
      );
    }
    final String? content = delta.content;
    final String? effectiveText = (content != null && content.isNotEmpty)
        ? content
        : delta.audioTranscript;
    if (effectiveText != null && effectiveText.isNotEmpty) {
      if (state.tokenCount == 0) {
        state.ttftMs = state.stopwatch.elapsedMilliseconds.toDouble();
      }
      state.tokenCount++;
      state.answerBuffer.write(effectiveText);
      yield TextDelta(effectiveText);
    }
    for (final String imageDataOrUrl in delta.imageDataOrUrls) {
      final String markdown =
          RemoteBackendProtocol.formatStreamedImageMarkdown(imageDataOrUrl);
      if (markdown.isEmpty) {
        continue;
      }
      if (state.tokenCount == 0) {
        state.ttftMs = state.stopwatch.elapsedMilliseconds.toDouble();
      }
      state.tokenCount++;
      state.answerBuffer.write(markdown);
      yield TextDelta(markdown);
    }
  }

  ({RemoteSseDelta? delta, TurnFailed? failure}) _decodeSseChunkOrFail(
    _RemoteTurnStreamState state,
    String jsonStr,
  ) {
    try {
      final RemoteSseDelta delta = switch (state.dialect) {
        RemoteProviderDialect.anthropic =>
          RemoteProviderWireCodec.decodeAnthropicChunk(jsonStr),
        RemoteProviderDialect.gemini =>
          RemoteProviderWireCodec.decodeGeminiChunk(
            jsonStr,
            stepIndex: state.stepIndex,
            allocateToolIndex: state.allocateGeminiToolIndex,
          ),
        RemoteProviderDialect.flmServe ||
        RemoteProviderDialect.openAiCloud =>
          RemoteBackendProtocol.decodeSseChunk(jsonStr),
      };
      if (delta.errorMessage != null && delta.errorMessage!.isNotEmpty) {
        state.stopwatch.stop();
        return (delta: delta, failure: TurnFailed(delta.errorMessage!));
      }
      return (delta: delta, failure: null);
    } on FormatException catch (err, stackTrace) {
      debugPrint(
        '[RemoteBackendService] Malformed SSE chunk: $err\n$stackTrace',
      );
      state.stopwatch.stop();
      return (
        delta: null,
        failure: TurnFailed(
          TurnFailureMessages.malformedStreamChunk(err.message),
        ),
      );
    }
  }

  List<TurnEvent> _finalizeTurnSuccess({
    required String conv,
    required String messageId,
    required String? modelId,
    required List<RemoteHistoryMessage> history,
    required String fullAnswer,
    required Stopwatch stopwatch,
    required int promptTokens,
    required int tokenCount,
    required double ttftMs,
  }) {
    stopwatch.stop();
    _recordCompletedAssistantTurn(
      conv: conv,
      messageId: messageId,
      modelId: modelId,
      history: history,
      fullAnswer: fullAnswer,
    );
    final int elapsedMs = stopwatch.elapsedMilliseconds;
    final double tokensPerSec =
        elapsedMs > 0 ? (tokenCount * 1000.0) / elapsedMs : 0.0;
    return <TurnEvent>[
      TurnStatsSampled(
        tokensPerSecond: tokensPerSec,
        ttftMs: ttftMs,
        interTokenLatencyMs: tokenCount > 1 ? elapsedMs / tokenCount : 0.0,
      ),
      TurnCompleted(
        promptTokens: promptTokens,
        completionTokens: tokenCount,
        tokensPerSecond: tokensPerSec,
        ttftMs: ttftMs,
        modelId: modelId,
      ),
    ];
  }

  String? _maybeAutoTitleConversation({
    required String conv,
    required String promptTitle,
  }) {
    final int convIdx = _conversations.indexWhere((c) => c.id.field0 == conv);
    if (convIdx == -1 || promptTitle.isEmpty) {
      return null;
    }
    final ConversationSummary existing = _conversations[convIdx];
    final bool isDefault = existing.title == 'New Chat' ||
        existing.title == 'New Conversation' ||
        existing.title.startsWith('Conversation ') ||
        existing.title.trim().isEmpty;
    if (!isDefault) {
      return null;
    }
    _conversations[convIdx] = ConversationSummary(
      id: existing.id,
      title: promptTitle,
      createdAt: existing.createdAt,
      updatedAt: BigInt.from(DateTime.now().millisecondsSinceEpoch ~/ 1000),
      messageCount: existing.messageCount,
      activeBranch: existing.activeBranch,
      preset: existing.preset,
    );
    return promptTitle;
  }

  void _recordCompletedAssistantTurn({
    required String conv,
    required String messageId,
    required String? modelId,
    required List<RemoteHistoryMessage> history,
    required String fullAnswer,
  }) {
    history.add(
      RemoteHistoryMessage(
        id: messageId,
        role: RemoteHistoryRole.assistant,
        content: fullAnswer,
        modelOverride: modelId,
      ),
    );
    _syncConversationMessageCount(conv, history);
  }

  Stream<TurnEvent> _regenerateImpl(String conv, String msg) async* {
    final List<RemoteHistoryMessage>? history = _history[conv];
    if (history == null || history.isEmpty) {
      yield const TurnFailed(TurnFailureMessages.regenerateWithoutUserPrompt);
      return;
    }

    final RemoteHistoryMessage? poppedUser =
        RemoteBackendProtocol.popForRegenerateMessage(history, msg);
    if (poppedUser == null) {
      yield const TurnFailed(TurnFailureMessages.regenerateWithoutUserPrompt);
      return;
    }

    yield* send(
      conv,
      UserInput(
        text: poppedUser.content,
        attachments: poppedUser.attachments,
        lineComments: poppedUser.lineComments,
        enableThinking: poppedUser.enableThinking,
        modelOverride: poppedUser.modelOverride,
        inputProvenance: InputProvenance.typed,
      ).withClientMessageId(poppedUser.id),
    );
  }

  Stream<TurnEvent> _editAndBranchImpl(
    String conv,
    String msg,
    String text,
  ) async* {
    final List<RemoteHistoryMessage>? history = _history[conv];
    RemoteHistoryMessage? preserved;
    if (history != null && history.isNotEmpty) {
      preserved =
          RemoteBackendProtocol.truncateForEditPreservingContext(history, msg);
    }

    yield* send(
      conv,
      UserInput(
        text: text,
        attachments: preserved?.attachments ?? const <AttachmentRef>[],
        lineComments: preserved?.lineComments ?? const <LineCommentAnchor>[],
        enableThinking: preserved?.enableThinking,
        modelOverride: preserved?.modelOverride,
        inputProvenance: InputProvenance.typed,
      ).withClientMessageId(preserved?.id),
    );
  }

  Stream<TurnEvent> _interruptAndSendNowImpl(
    String conv,
    String queueId, {
    String? currentTurn,
  }) async* {
    final QueuedMessageItem? removed = await removeQueuedMessage(conv, queueId);
    if (removed == null) {
      yield const TurnFailed(TurnFailureMessages.queuedMessageMissing);
      return;
    }
    final String? stopTarget = currentTurn ?? _convToActiveTurnId[conv];
    if (stopTarget != null && stopTarget.isNotEmpty) {
      await stop(stopTarget);
    }
    yield* send(
      conv,
      UserInput(
        text: removed.promptText,
        attachments: const <AttachmentRef>[],
        lineComments: const <LineCommentAnchor>[],
        inputProvenance: InputProvenance.typed,
      ),
    );
  }
}
