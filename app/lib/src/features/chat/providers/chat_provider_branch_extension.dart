part of 'chat_provider.dart';

/// Conversation forking, tree branching, message regeneration, prompt editing,
/// and turn extraction extension for [ChatNotifier].
extension ChatProviderBranchAndTurnExtension on ChatNotifier {
  /// Forks the active conversation from [fromMessageId] with an optional [title] (`L158.B.1`).
  Future<String?> forkConversation({
    required String fromMessageId,
    String? title,
    String? targetConvId,
  }) async {
    final convId = targetConvId ?? _currentState.conversationId;
    if (convId == null) return null;
    try {
      final forkedId = await _backend.forkConversation(
        id: convId,
        fromMessageId: fromMessageId,
        title: title,
      );
      _ref?.read(routerProvider.notifier).openConversation(forkedId);
      await loadConversation(forkedId, pageSize: _activePageSize);
      await _ref?.read(conversationListProvider.notifier).loadConversations();
      return forkedId;
    } catch (e, st) {
      debugPrint('[ChatNotifier] forkConversation failed: $e\n$st');
      _applyStateUpdate(convId, (s) => s.copyWith(errorMessage: e.toString()));
      return null;
    }
  }

  /// Continues an interrupted, stopped, or unanswered turn without injecting a synthetic user bubble.
  Future<void> continueTurn({String? targetConvId}) async {
    final convId = targetConvId ?? _currentState.conversationId;
    if (convId == null) return;
    final targetState = _conversationStates[convId] ??
        (_currentState.conversationId == convId ? _currentState : null);
    if (targetState == null || targetState.messages.isEmpty) {
      return;
    }
    final lastMsg = targetState.messages.last;
    if (lastMsg.role.isUser) {
      await resendTurn(lastMsg.id, targetConvId: convId);
      return;
    }
    if (!lastMsg.role.isAssistant) {
      return;
    }
    final bool hasNoAssistantOutput = lastMsg.content.trim().isEmpty &&
        lastMsg.reasoning.text.trim().isEmpty &&
        lastMsg.tools.isEmpty;
    if (hasNoAssistantOutput) {
      await resendTurn(lastMsg.id, targetConvId: convId);
      return;
    }
    if (_ref != null &&
        !await ChatTurnDispatchCoordinator.ensureReadyModel(ref: _ref)) {
      _applyStateUpdate(
        convId,
        (s) =>
            s.copyWith(isStreaming: false, errorMessage: kZeroModelGuardPrompt),
      );
      return;
    }
    final restartedConvId = await _prepareStreamRestart(
      lastMsg.id,
      targetConvId: convId,
      clearExistingOutput: false,
    );
    if (restartedConvId == null) return;
    _applyStateUpdate(
      restartedConvId,
      (s) => s.copyWith(canContinue: false, isTurnPaused: false),
    );
    final composerState = _ref?.read(composerProvider);
    final resolvedBinding = ChatTurnDispatchCoordinator.resolveModelBinding(
      ref: _ref,
      prompt: lastMsg.content,
      attachments: const <AttachmentItem>[],
    );
    final input = ChatTurnDispatchCoordinator.createUserInput(
      text: 'Continue response from where it stopped.',
      attachments: const <AttachmentItem>[],
      thinkingMode: composerState?.thinkingMode ?? ThinkingMode.auto,
      modelId: resolvedBinding.modelId,
      provenance: InputProvenance.typed,
      explicitOverride: composerState?.selectedModelOverride,
    );
    _maybeStartAndroidForegroundTurnService('continue_${lastMsg.id}');
    _turnSubscriptions[restartedConvId] = _backend
        .send(restartedConvId, input)
        .listen(
          (event) =>
              _handleIncomingEvent(lastMsg.id, event, convId: restartedConvId),
          onError: (Object err, StackTrace st) {
            debugPrint('[ChatNotifier] continueTurn stream error: $err\n$st');
            _handleStreamError(err, convId: restartedConvId);
          },
          onDone: () => _handleStreamDone(lastMsg.id, convId: restartedConvId),
        );
  }

  /// Pauses the active streaming turn for [targetConvId] (or the focused conversation).
  Future<void> pauseActiveTurn({String? targetConvId}) async {
    final convId = targetConvId ?? _currentState.conversationId;
    _deltaCoalescer.flushForConversation(convId);
    final targetState =
        (convId != null ? _conversationStates[convId] : null) ?? _currentState;
    final turnId = targetState.activeTurnId ?? convId;
    if (turnId == null || turnId.isEmpty) return;
    _applyStateUpdate(convId, (s) => s.copyWith(isTurnPaused: true));
    await _backend.pauseTurn(turnId);
  }

  /// Resumes a paused streaming turn for [targetConvId] (or the focused conversation).
  Future<void> resumeActiveTurn({String? targetConvId}) async {
    final convId = targetConvId ?? _currentState.conversationId;
    final targetState =
        (convId != null ? _conversationStates[convId] : null) ?? _currentState;
    final turnId = targetState.activeTurnId ?? convId;
    if (turnId == null || turnId.isEmpty) return;
    _applyStateUpdate(convId, (s) => s.copyWith(isTurnPaused: false));
    await _backend.resumeTurn(turnId);
  }

  /// Returns `true` when the active turn for [targetConvId] (or the focused conversation) is paused.
  bool isActiveTurnPaused({String? targetConvId}) {
    final convId = targetConvId ?? _currentState.conversationId;
    final targetState =
        (convId != null ? _conversationStates[convId] : null) ?? _currentState;
    if (targetState.isTurnPaused) return true;
    final turnId = targetState.activeTurnId ?? convId;
    if (turnId == null || turnId.isEmpty) return false;
    return _backend.isTurnPaused(turnId);
  }

  MessageModelBinding? _resolveRestartModelBinding(String promptText) {
    final Ref? ref = _ref;
    if (ref == null) return null;
    final resolvedBinding = ChatTurnDispatchCoordinator.resolveModelBinding(
      ref: ref,
      prompt: promptText,
      attachments: const <AttachmentItem>[],
    );
    if (resolvedBinding.modelId.trim().isEmpty) {
      return null;
    }
    final settingsSnap = ref.read(settingsProvider);
    final bool isRemoteBackend = settingsSnap.isRemoteBackend ||
        settingsSnap.backendMode.isRemote ||
        _backend is RemoteBackendService;
    final String backendKind = resolvedBinding.modelId.startsWith('cloud:')
        ? 'cloud'
        : (isRemoteBackend ? 'remote' : 'local');
    return MessageModelBinding(
      modelId: resolvedBinding.modelId,
      backend: backendKind,
      reason: resolvedBinding.reason,
      resolvedAtMs: DateTime.now().millisecondsSinceEpoch,
    );
  }

  /// Cancels in-flight turns and cleans up state maps prior to regeneration or branching.
  Future<String?> _prepareStreamRestart(
    String msgId, {
    String? targetConvId,
    bool clearExistingOutput = true,
    MessageModelBinding? modelBinding,
  }) async {
    final convId = targetConvId ?? _currentState.conversationId;
    if (convId == null) return null;
    final currentConvState = _conversationStates[convId] ??
        (_currentState.conversationId == convId
            ? _currentState
            : ChatState(conversationId: convId));
    if (currentConvState.isStreaming ||
        currentConvState.messages.any((m) => m.isStreaming)) {
      await stopTurn(targetConvId: convId);
    }
    return ChatTurnHelpers.prepareStreamRestart(
      msgId: msgId,
      convId: convId,
      turnSubscriptions: _turnSubscriptions,
      turnUsedMicrophoneByMsgId: _turnUsedMicrophoneByMsgId,
      setLastTurnUsedSpeechOrVoice: (v) => _lastTurnUsedSpeechOrVoice = v,
      turnStartTimes: _turnStartTimes,
      completedUsages: _completedUsages,
      insideThinkTags: _insideThinkTags,
      updateConversationState: _updateConversationState,
      clearExistingOutput: clearExistingOutput,
      modelBinding: modelBinding,
    );
  }

  /// Regenerates the response for [msgId] using the active model backend.
  Future<void> regenerate(String msgId, {String? targetConvId}) async {
    final rawConvId = targetConvId ?? _currentState.conversationId;
    final ChatState? existingState = rawConvId != null
        ? (_conversationStates[rawConvId] ?? _currentState)
        : null;
    String promptText = '';
    if (existingState != null) {
      final int idx =
          existingState.messages.indexWhere((ChatMessage m) => m.id == msgId);
      if (idx > 0 && existingState.messages[idx - 1].role.isUser) {
        promptText = existingState.messages[idx - 1].content;
      }
    }
    final MessageModelBinding? refreshedBinding =
        _resolveRestartModelBinding(promptText);
    final convId = await _prepareStreamRestart(
      msgId,
      targetConvId: targetConvId,
      modelBinding: refreshedBinding,
    );
    if (convId == null) return;
    _maybeStartAndroidForegroundTurnService('regen_$msgId');
    _turnSubscriptions[convId] = _backend.regenerate(convId, msgId).listen(
          (event) => _handleIncomingEvent(msgId, event, convId: convId),
          onError: (Object err, StackTrace st) {
            debugPrint('[ChatNotifier] regenerate stream error: $err\n$st');
            _handleStreamError(err, convId: convId);
          },
          onDone: () => _handleStreamDone(msgId, convId: convId),
        );
  }

  /// Creates a new branch from [msgId] with an edited user prompt.
  Future<void> editAndBranch(
    String msgId,
    String newText, {
    String? targetConvId,
  }) async {
    final rawConvId = targetConvId ?? _currentState.conversationId;
    if (rawConvId == null) return;
    final MessageModelBinding? refreshedBinding =
        _resolveRestartModelBinding(newText);
    String streamMsgId = msgId;
    _updateConversationState(rawConvId, (ChatState s) {
      final int idx = s.messages.indexWhere((ChatMessage m) => m.id == msgId);
      if (idx < 0 || !s.messages[idx].role.isUser) return s;
      final List<ChatMessage> nextMsgs = List<ChatMessage>.of(
        s.messages.sublist(0, idx + 1),
      );
      nextMsgs[idx] = nextMsgs[idx].copyWith(
        content: newText,
        isStreaming: false,
      );
      if (idx + 1 < s.messages.length && s.messages[idx + 1].role.isAssistant) {
        final ChatMessage existingAssistant = s.messages[idx + 1];
        streamMsgId = existingAssistant.id;
        nextMsgs.add(
          existingAssistant.copyWith(
            modelBinding: refreshedBinding ?? existingAssistant.modelBinding,
          ),
        );
      } else {
        final int nowMs = DateTime.now().microsecondsSinceEpoch;
        final int seq = ++_messageSeq;
        streamMsgId = 'msg_${nowMs}_${seq}_a';
        nextMsgs.add(
          ChatMessage(
            id: streamMsgId,
            role: MessageRole.assistant,
            content: '',
            isStreaming: true,
            createdAt: DateTime.now(),
            modelBinding: refreshedBinding,
          ),
        );
      }
      return s.copyWith(messages: nextMsgs);
    });
    final convId = await _prepareStreamRestart(
      streamMsgId,
      targetConvId: rawConvId,
      modelBinding: refreshedBinding,
    );
    if (convId == null) return;
    _maybeStartAndroidForegroundTurnService('branch_$streamMsgId');
    _turnSubscriptions[convId] = _backend
        .editAndBranch(convId, msgId, newText)
        .listen(
          (event) => _handleIncomingEvent(streamMsgId, event, convId: convId),
          onError: (Object err, StackTrace st) {
            debugPrint('[ChatNotifier] editAndBranch stream error: $err\n$st');
            _handleStreamError(err, convId: convId);
          },
          onDone: () => _handleStreamDone(streamMsgId, convId: convId),
        );
  }

  /// Switches the active branch index for [msgId].
  Future<void> switchBranch(
    String msgId,
    int branchIndex, {
    String? targetConvId,
  }) async {
    final convId = targetConvId ?? _currentState.conversationId;
    final targetState =
        (convId != null ? _conversationStates[convId] : null) ?? _currentState;
    final targetBranchId = ChatTurnHelpers.resolveTargetBranchId(
      state: targetState,
      msgId: msgId,
      branchIndex: branchIndex,
    );
    _applyStateUpdate(convId, (s) => s.switchBranch(msgId, branchIndex));
    if (convId != null && targetBranchId != null && targetBranchId.isNotEmpty) {
      try {
        await _backend.setBranch(convId, targetBranchId);
        if (_currentState.conversationId == convId) {
          await loadConversation(convId, pageSize: _activePageSize);
        } else {
          final reloaded =
              await ChatProviderHelpers.resolveLoadedConversationState(
            backend: _backend,
            convId: convId,
            activePageSize: _activePageSize,
            cachedState: _conversationStates[convId],
          );
          _setConversationState(convId, reloaded);
        }
      } catch (e, st) {
        debugPrint('[ChatNotifier] switchBranch failed: $e\n$st');
        _applyStateUpdate(
            convId, (s) => s.copyWith(errorMessage: e.toString()));
      }
    }
  }

  /// Deletes the alternate branch associated with [msgId].
  void deleteBranch(String msgId, {String? targetConvId}) => _applyStateUpdate(
      targetConvId ?? _currentState.conversationId,
      (s) => s.deleteBranch(msgId));

  (ChatMessage promptMsg, ChatState nextState)? _extractAndRemoveTurn(
    String msgId, {
    bool allowNonPromptFallback = false,
    String? targetConvId,
  }) {
    final convId = targetConvId ?? _currentState.conversationId;
    final targetState =
        (convId != null ? _conversationStates[convId] : null) ?? _currentState;
    return ChatProviderHelpers.extractAndRemoveTurn(
      targetState,
      msgId,
      allowNonPromptFallback: allowNonPromptFallback,
    );
  }

  void _commitExtractedState(ChatState next, {String? targetConvId}) {
    final convId = targetConvId ?? next.conversationId;
    if (convId != null) {
      _setConversationState(convId, next);
    } else {
      _currentState = next;
    }
  }

  Future<String?> _rewindOrResolveDanglingBackendUserNode(
    String convId,
    ChatMessage promptMsg,
    String targetMsgId,
  ) async {
    final BackendService backend = _backend;
    if (backend is RemoteBackendService) {
      backend.rewindFromMessage(
        convId,
        promptMsg.id,
        fallbackPromptText: promptMsg.content,
      );
      return null;
    }
    if (backend is WebGpuWorkerBackendService) {
      backend.rewindFromMessage(
        convId,
        promptMsg.id,
        fallbackPromptText: promptMsg.content,
      );
      return null;
    }
    if (backend is! FrbBackendService) {
      return null;
    }
    try {
      final TrajectoryPage page = await backend.loadMessagesPage(
        convId,
        limit: 6,
      );
      for (int i = page.messages.length - 1; i >= 0; i--) {
        final TrajectoryMessage node = page.messages[i];
        if (node.role == Role.user) {
          return node.id.field0;
        }
        if (node.role == Role.assistant) {
          final bool emptyOrFailed =
              node.executionStatus == TurnExecutionStatus.failed ||
                  node.content.every(
                    (ContentPart p) =>
                        p is ContentPart_Text && p.field0.isEmpty,
                  );
          if (!emptyOrFailed && node.id.field0 != targetMsgId) {
            break;
          }
        }
      }
    } on Object catch (err, st) {
      debugPrint(
        '[ChatNotifier] _rewindOrResolveDanglingBackendUserNode($convId) skipped: $err\n$st',
      );
    }
    return null;
  }

  /// Re-sends the prompt and attachments for the turn containing [msgId] without duplicating backend user turns.
  Future<void> resendTurn(String msgId, {String? targetConvId}) async {
    final String? convId = targetConvId ?? _currentState.conversationId;
    final (ChatMessage, ChatState)? extracted =
        _extractAndRemoveTurn(msgId, targetConvId: convId);
    if (extracted == null) {
      return regenerate(msgId, targetConvId: convId);
    }
    final ChatMessage promptMsg = extracted.$1;
    if (convId != null) {
      final String? backendUserNodeId =
          await _rewindOrResolveDanglingBackendUserNode(
        convId,
        promptMsg,
        msgId,
      );
      if (backendUserNodeId != null) {
        _updateConversationState(convId, (ChatState s) {
          final int idx = s.messages.indexWhere(
            (ChatMessage m) => m.id == promptMsg.id,
          );
          if (idx < 0) return s;
          final List<ChatMessage> updated = List<ChatMessage>.of(s.messages);
          updated[idx] = updated[idx].copyWith(id: backendUserNodeId);
          return s.copyWith(messages: updated, clearError: true);
        });
        return editAndBranch(
          backendUserNodeId,
          promptMsg.content,
          targetConvId: convId,
        );
      }
    }
    _commitExtractedState(extracted.$2, targetConvId: convId);
    if (convId == null || convId == _currentState.conversationId) {
      await sendMessage(promptMsg.content, promptMsg.attachments);
    } else {
      await sendMessageToConversation(
        promptMsg.content,
        promptMsg.attachments,
        targetConvId: convId,
      );
    }
  }

  /// Modifies the prompt of the turn containing [msgId] and re-sends without duplicating backend user turns.
  Future<void> editTurnPrompt(
    String msgId,
    String newText, {
    String? targetConvId,
  }) async {
    final String trimmed = newText.trim();
    if (trimmed.isEmpty) {
      return;
    }
    final String? convId = targetConvId ?? _currentState.conversationId;
    final (ChatMessage, ChatState)? extracted =
        _extractAndRemoveTurn(msgId, targetConvId: convId);
    if (extracted == null) {
      if (convId == null || convId == _currentState.conversationId) {
        return sendMessage(trimmed, const <AttachmentItem>[]);
      }
      return sendMessageToConversation(
        trimmed,
        const <AttachmentItem>[],
        targetConvId: convId,
      );
    }
    final ChatMessage promptMsg = extracted.$1;
    if (convId != null) {
      final String? backendUserNodeId =
          await _rewindOrResolveDanglingBackendUserNode(
        convId,
        promptMsg,
        msgId,
      );
      if (backendUserNodeId != null) {
        _updateConversationState(convId, (ChatState s) {
          final int idx = s.messages.indexWhere(
            (ChatMessage m) => m.id == promptMsg.id,
          );
          if (idx < 0) return s;
          final List<ChatMessage> updated = List<ChatMessage>.of(s.messages);
          updated[idx] = updated[idx].copyWith(id: backendUserNodeId);
          return s.copyWith(messages: updated, clearError: true);
        });
        return editAndBranch(
          backendUserNodeId,
          trimmed,
          targetConvId: convId,
        );
      }
    }
    _commitExtractedState(extracted.$2, targetConvId: convId);
    if (convId == null || convId == _currentState.conversationId) {
      await sendMessage(trimmed, promptMsg.attachments);
    } else {
      await sendMessageToConversation(
        trimmed,
        promptMsg.attachments,
        targetConvId: convId,
      );
    }
  }

  /// Moves the turn prompt back to the composer input area for manual editing.
  void moveTurnPromptToComposer(String msgId, {String? targetConvId}) {
    final convId = targetConvId ?? _currentState.conversationId;
    final extracted = _extractAndRemoveTurn(
      msgId,
      allowNonPromptFallback: true,
      targetConvId: convId,
    );
    if (extracted == null) {
      return;
    }
    _commitExtractedState(extracted.$2, targetConvId: convId);
    _ref?.read(composerProvider.notifier).movePromptToInput(
          extracted.$1.content,
          attachments: extracted.$1.attachments,
        );
  }
}
