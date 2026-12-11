part of 'mock_backend_service.dart';

/// Extension on [MockBackendService] housing Trajectory recording, human prompt
/// anchor snippet extraction, and trajectory page pagination.
extension MockBackendServiceTrajectoriesExt on MockBackendService {
  /// Character cap of a prompt anchor snippet, mirroring
  /// `flm_chat::trajectory_view::MAX_PROMPT_ANCHOR_SNIPPET_CHARS`.
  static const int kPromptAnchorSnippetMaxChars = 80;

  /// Suffix appended when a snippet is cut at [kPromptAnchorSnippetMaxChars].
  static const String kPromptAnchorSnippetEllipsis = '...';

  /// Replaces the recorded trajectory for [conv] (test seeding hook).
  void _seedTrajectoryImpl(String conv, List<TrajectoryMessage> messages) {
    _trajectories[conv] = List<TrajectoryMessage>.from(messages);
  }

  /// Steps back [turns] conversational turns in the mock trajectory for [conv]
  /// (`Assistant + User` pairs, or single messages when unpaired).
  void stepBackTrajectoryTurns(String conv, int turns) {
    final List<TrajectoryMessage>? list = _trajectories[conv];
    if (list == null || list.isEmpty) return;
    int idx = list.length;
    for (int t = 0; t < turns && idx > 0; t++) {
      while (idx > 0 && list[idx - 1].role == Role.system) {
        idx--;
      }
      if (idx <= 0) break;
      final TrajectoryMessage tail = list[idx - 1];
      idx--;
      if (tail.role == Role.assistant &&
          idx > 0 &&
          list[idx - 1].role == Role.user) {
        idx--;
      }
    }
    _trajectories[conv] = list.sublist(0, idx.clamp(0, list.length));
    _persistBrowserStore();
  }

  /// Clears all messages in the mock trajectory for [conv].
  void clearTrajectory(String conv) {
    _trajectories[conv] = <TrajectoryMessage>[];
    _persistBrowserStore();
  }

  TrajectoryMessage _userRecord(String text, List<AttachmentRef> attachments) {
    _turnCounter += 1;
    return MockBackendFixtures.buildUserRecord(
      turnIndex: _turnCounter,
      text: text,
      attachments: attachments,
    );
  }

  void _recordUserMessage(
    String conv,
    String text,
    List<AttachmentRef> attachments,
  ) {
    _trajectories
        .putIfAbsent(conv, () => <TrajectoryMessage>[])
        .add(_userRecord(text, attachments));
    final SessionState? prev = _sessionState;
    _sessionState = SessionState(
      activeConversationId: ConversationId(field0: conv),
      scrollAnchor: prev?.scrollAnchor,
      composerDraft: prev?.composerDraft ?? '',
      backlog: prev?.backlog ?? const <String>[],
      modelOverride: prev?.modelOverride,
      sessionModeOverride: prev?.sessionModeOverride,
      workbenchLayout: prev?.workbenchLayout,
      inFlight: prev?.inFlight,
    );
    _persistBrowserStore();
  }

  void _recordAssistantMessage({
    required String conv,
    required String messageId,
    required MockInferenceScript script,
    required String toolCallId,
    required int completionTokens,
    required TurnExecutionStatus status,
  }) {
    _trajectories.putIfAbsent(conv, () => <TrajectoryMessage>[]).add(
          _assistantRecord(
            messageId: messageId,
            script: script,
            toolCallId: toolCallId,
            completionTokens: completionTokens,
            status: status,
          ),
        );
    _persistBrowserStore();
  }

  /// Builds the trajectory entry for a completed scripted assistant turn.
  TrajectoryMessage _assistantRecord({
    required String messageId,
    required MockInferenceScript script,
    required String toolCallId,
    required int completionTokens,
    required TurnExecutionStatus status,
  }) =>
      MockBackendFixtures.buildAssistantRecord(
        messageId: messageId,
        script: script,
        toolCallId: toolCallId,
        completionTokens: completionTokens,
        status: status,
        modelName: activeExecutionPath.name,
        timestampSecs: MockBackendFixtures.nowSecs(),
      );

  Future<TrajectoryPage> _loadMessagesPageImpl(
    String conv, {
    int? beforeIndex,
    required int limit,
  }) async {
    final List<TrajectoryMessage> all =
        _trajectories[conv] ?? const <TrajectoryMessage>[];
    final int total = all.length;
    final int effectiveLimit = limit < 1 ? 1 : limit;
    final int end = (beforeIndex ?? total).clamp(0, total);
    final int start = end - effectiveLimit < 0 ? 0 : end - effectiveLimit;
    final List<HumanPromptAnchor> anchors = <HumanPromptAnchor>[];
    int turnNumber = 0;
    for (int i = 0; i < all.length; i++) {
      final TrajectoryMessage m = all[i];
      if (m.role != Role.user) continue;
      turnNumber += 1;
      anchors.add(
        HumanPromptAnchor(
          messageId: m.id,
          turnNumber: turnNumber,
          messageIndex: BigInt.from(i),
          snippet: _promptSnippet(m),
          followingToolSteps: 0,
        ),
      );
    }
    final List<TrajectoryMessage> pageMessages = all.sublist(start, end);
    final int totalTokens = pageMessages.fold<int>(
      0,
      (int sum, TrajectoryMessage m) => sum + m.effectiveTokens,
    );
    return TrajectoryPage(
      messages: pageMessages,
      totalMessages: BigInt.from(total),
      startIndex: BigInt.from(start),
      endIndex: BigInt.from(end),
      hasOlder: start > 0,
      humanPromptAnchors: anchors,
      totalTokens: totalTokens,
    );
  }

  static String _promptSnippet(TrajectoryMessage message) {
    final String fullText = message.content
        .whereType<ContentPart_Text>()
        .map((ContentPart_Text part) => part.field0)
        .join();
    final String firstLine = fullText.split('\n').first.trim();
    if (firstLine.length <= kPromptAnchorSnippetMaxChars) {
      return firstLine;
    }
    final int keep =
        kPromptAnchorSnippetMaxChars - kPromptAnchorSnippetEllipsis.length;
    return '${firstLine.substring(0, keep)}$kPromptAnchorSnippetEllipsis';
  }

  Future<TrajectoryMessage?> _loadMessageFullPayloadImpl(
    String conv,
    String messageId,
  ) async {
    final List<TrajectoryMessage> all =
        _trajectories[conv] ?? const <TrajectoryMessage>[];
    return all
        .where((TrajectoryMessage m) => m.id.field0 == messageId)
        .firstOrNull;
  }
}
