import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../chat/models/chat_state.dart';
import '../../chat/models/message_role.dart';
import '../../chat/providers/chat_provider.dart';
import '../models/ferris_game_models.dart';
import 'ferris_game_provider.dart';

/// Lightweight chat-state controller watched by [`FerrisGameNotifier`] so the
/// game feature can also be driven without global router dependencies in tests.
class FerrisObservedChatNotifier extends StateNotifier<ChatState> {
  FerrisObservedChatNotifier([super.initial = const ChatState()]);

  void emitState(ChatState nextState) {
    state = nextState;
  }
}

/// Decoupled chat-state provider observed by the Ferris Sanctuary & Game Portal.
final ferrisObservedChatStateProvider =
    StateNotifierProvider<FerrisObservedChatNotifier, ChatState>(
  (ref) => FerrisObservedChatNotifier(),
);

/// Throttled production bridge forwarding [chatProvider] transitions into
/// [ferrisObservedChatStateProvider] with zero mid-stream Riverpod churn when
/// the game overlay is closed, and 4 Hz banner updates when open.
class FerrisChatBridgeCoordinator {
  static const int minStreamingEmitIntervalMs = 250;

  bool _seeded = false;
  int _lastStreamingEmitMs = 0;

  /// Binds `ref.listen` listeners inside `ChatScreen.build` so real LLM turns,
  /// tool approvals, questions, and streaming progress reach the game portal.
  void bindListeners(WidgetRef ref) {
    if (!_seeded) {
      _seeded = true;
      final ChatState initial = ref.read(chatProvider);
      Future<void>.microtask(() {
        try {
          ref.read(ferrisGameProvider.notifier).seedInitialChatState(initial);
        } on StateError catch (err) {
          debugPrint(
            '[FerrisChatBridgeCoordinator] microtask skipped on disposed container: $err',
          );
        }
      });
    }

    ref.listen<ChatState>(chatProvider, (ChatState? previous, ChatState next) {
      final bool isOpen = ref.read(ferrisGameProvider).isOverlayOpen;
      forwardTransition(
        previous: previous,
        next: next,
        isGameOverlayOpen: isOpen,
        target: ref.read(ferrisObservedChatStateProvider.notifier),
      );
    });

    ref.listen<bool>(
      ferrisGameProvider.select((FerrisGameState s) => s.isOverlayOpen),
      (bool? wasOpen, bool isOpen) {
        if (isOpen && wasOpen != true) {
          final ChatState liveChat = ref.read(chatProvider);
          if (liveChat.isStreaming ||
              liveChat.activeTurnId != null ||
              liveChat.pendingApproval != null ||
              liveChat.pendingQuestion != null) {
            _lastStreamingEmitMs = DateTime.now().millisecondsSinceEpoch;
            ref
                .read(ferrisObservedChatStateProvider.notifier)
                .emitState(liveChat);
          }
        }
      },
    );
  }

  /// Evaluates whether a [ChatState] transition should be forwarded immediately,
  /// throttled at 4 Hz (when streaming inside the open game), or skipped (when
  /// streaming with the game closed).
  void forwardTransition({
    required ChatState? previous,
    required ChatState next,
    required bool isGameOverlayOpen,
    required FerrisObservedChatNotifier target,
    int? nowEpochMsOverride,
  }) {
    final bool lifecycleChanged = previous == null ||
        previous.isStreaming != next.isStreaming ||
        previous.activeTurnId != next.activeTurnId ||
        previous.conversationId != next.conversationId ||
        !identical(previous.pendingApproval, next.pendingApproval) ||
        !identical(previous.pendingQuestion, next.pendingQuestion) ||
        previous.messages.length != next.messages.length;

    if (lifecycleChanged) {
      _lastStreamingEmitMs =
          nowEpochMsOverride ?? DateTime.now().millisecondsSinceEpoch;
      target.emitState(next);
      return;
    }

    if (!isGameOverlayOpen || !next.isStreaming) {
      return;
    }

    final int nowMs =
        nowEpochMsOverride ?? DateTime.now().millisecondsSinceEpoch;
    if (nowMs - _lastStreamingEmitMs >= minStreamingEmitIntervalMs) {
      _lastStreamingEmitMs = nowMs;
      target.emitState(next);
    }
  }
}

/// What the sanctuary should do in response to an observed chat-state change.
sealed class FerrisChatActivitySignal {
  const FerrisChatActivitySignal();
}

/// Nothing worth surfacing happened; leave the overlay untouched.
final class FerrisChatQuiet extends FerrisChatActivitySignal {
  const FerrisChatQuiet();
}

/// Show [banner] but do not award reef progress.
final class FerrisChatBannerUpdate extends FerrisChatActivitySignal {
  const FerrisChatBannerUpdate(this.banner);

  final FerrisOverlayBannerState banner;
}

/// An agent turn (or background action) finished: show [banner], award reef
/// progress and let Ferris celebrate. [summary] doubles as the status ticker.
final class FerrisChatTurnCompleted extends FerrisChatActivitySignal {
  const FerrisChatTurnCompleted({required this.banner, required this.summary});

  final FerrisOverlayBannerState banner;
  final String summary;
}

/// Folds raw [ChatState] transitions into [FerrisChatActivitySignal]s.
///
/// Extracted from `FerrisGameNotifier` so the notifier stays focused on game
/// state: this class owns every "what did the agent just do?" heuristic and
/// all of the bookkeeping counters those heuristics need.
class FerrisChatActivityWatcher {
  static const int _snippetMaxChars = 96;
  static const int _argsPreviewMaxChars = 56;
  static const int _questionPreviewMaxChars = 64;
  static const int _modelIdMaxChars = 24;
  static const int _conversationTitleMaxChars = 22;
  static const int _utf16HighSurrogateStart = 0xD800;
  static const int _utf16HighSurrogateEnd = 0xDBFF;
  static const int _utf16LowSurrogateStart = 0xDC00;
  static const int _utf16LowSurrogateEnd = 0xDFFF;
  static const String _snippetEllipsis = '…';
  static const String _defaultConversationTitle = 'New Conversation';
  static const String _streamingFallback = 'Agent working & streaming tokens…';
  static const String _backgroundActionSummary =
      'Agent finished a background action in Chat!';
  static const String _turnFinishedFallback =
      'Chat turn finished! Your response is ready in Chat.';
  static const String _questionBannerTitle = 'Agent Asked a Question in Chat';
  static const String _questionBannerSubtitle =
      'Ferris has a question waiting for your answer in Chat.';

  /// Truncates [text] to at most [maxCodeUnits] UTF-16 code units without ever
  /// splitting a UTF-16 surrogate pair across the boundary.
  static String truncateUtf16Safe(
    String text,
    int maxCodeUnits, {
    String suffix = '',
  }) {
    if (maxCodeUnits <= 0) {
      return suffix;
    }
    if (text.length <= maxCodeUnits) {
      return text;
    }
    int end = maxCodeUnits;
    if (end > 0 && end < text.length) {
      final int lastUnit = text.codeUnitAt(end - 1);
      final int nextUnit = text.codeUnitAt(end);
      if (lastUnit >= _utf16HighSurrogateStart &&
          lastUnit <= _utf16HighSurrogateEnd &&
          nextUnit >= _utf16LowSurrogateStart &&
          nextUnit <= _utf16LowSurrogateEnd) {
        end -= 1;
      }
    }
    return '${text.substring(0, end)}$suffix';
  }

  bool _hasSeeded = false;
  bool _wasStreaming = false;
  String? _lastConversationId;
  String? _lastActiveTurnId;
  int _lastAssistantMessages = 0;
  int _lastTools = 0;
  int _lastCompletedTools = 0;
  int _lastArtifacts = 0;

  /// Captures the baseline counters so the first [observe] call does not
  /// mistake pre-existing history for brand new agent activity.
  void seed(ChatState chat) {
    _hasSeeded = true;
    _wasStreaming = chat.isStreaming;
    _lastConversationId = chat.conversationId;
    _lastActiveTurnId = chat.activeTurnId;
    _lastAssistantMessages = _assistantMessageCount(chat);
    _lastTools = _toolCount(chat);
    _lastCompletedTools = _completedToolCount(chat);
    _lastArtifacts = _artifactCount(chat);
  }

  FerrisChatActivitySignal observe(ChatState next) {
    if (!_hasSeeded || next.conversationId != _lastConversationId) {
      seed(next);
      final String agentName = _resolveAgentName(next);
      final FerrisChatBannerUpdate? attentionBanner =
          _checkAttentionBanner(next, agentName);
      if (attentionBanner != null) {
        return attentionBanner;
      }
      if (next.isStreaming || next.activeTurnId != null) {
        final String activity = describeLatestActivity(next);
        return FerrisChatBannerUpdate(
          InferenceStreamingBanner(
            agentName: agentName,
            tokenCount: next.totalTokens,
            previewSnippet: activity.isEmpty ? _streamingFallback : activity,
          ),
        );
      }
      return const FerrisChatQuiet();
    }
    final String agentName = _resolveAgentName(next);
    final FerrisChatBannerUpdate? attentionBanner =
        _checkAttentionBanner(next, agentName);
    if (attentionBanner != null) {
      return attentionBanner;
    }

    final int assistantMessages = _assistantMessageCount(next);
    final int tools = _toolCount(next);
    final int completedTools = _completedToolCount(next);
    final int artifacts = _artifactCount(next);
    final String activity = describeLatestActivity(next);

    if (next.isStreaming || next.activeTurnId != null) {
      _wasStreaming = true;
      _lastActiveTurnId = next.activeTurnId;
      _lastTools = tools;
      _lastCompletedTools = completedTools;
      _lastArtifacts = artifacts;
      return FerrisChatBannerUpdate(
        InferenceStreamingBanner(
          agentName: agentName,
          tokenCount: next.totalTokens,
          previewSnippet: activity.isEmpty ? _streamingFallback : activity,
        ),
      );
    }

    final bool finishedStreaming = _wasStreaming && !next.isStreaming;
    final bool turnIdCompleted =
        _lastActiveTurnId != null && next.activeTurnId == null;
    final bool newAssistantMessage = assistantMessages > _lastAssistantMessages;
    final bool agentDidStuff = tools > _lastTools ||
        completedTools > _lastCompletedTools ||
        artifacts > _lastArtifacts;

    _wasStreaming = next.isStreaming;
    _lastActiveTurnId = next.activeTurnId;
    _lastAssistantMessages = assistantMessages;
    _lastTools = tools;
    _lastCompletedTools = completedTools;
    _lastArtifacts = artifacts;

    if (!finishedStreaming &&
        !turnIdCompleted &&
        !newAssistantMessage &&
        !agentDidStuff) {
      return const FerrisChatQuiet();
    }

    final String summary = _buildTurnCompletedSummary(
      next,
      activity: activity,
      tools: tools,
      agentDidStuff: agentDidStuff,
      finishedStreaming: finishedStreaming,
      newAssistantMessage: newAssistantMessage,
    );

    return FerrisChatTurnCompleted(
      banner: InferenceCompletedBanner(
        agentName: agentName,
        previewSnippet: summary,
        totalTokens: next.totalTokens,
      ),
      summary: '$agentName • $summary',
    );
  }

  FerrisChatBannerUpdate? _checkAttentionBanner(
    ChatState next,
    String agentName,
  ) {
    final approval = next.pendingApproval;
    if (approval != null) {
      final String rawArgs =
          approval.formattedArgs.replaceAll('\n', ' ').trim();
      final String argsPreview = truncateUtf16Safe(
        rawArgs,
        _argsPreviewMaxChars,
        suffix: _snippetEllipsis,
      );
      return FerrisChatBannerUpdate(
        InferenceAttentionBanner(
          agentName: agentName,
          title: '$agentName needs permission: "${approval.toolName}"',
          subtitle: argsPreview.isNotEmpty
              ? 'Args: $argsPreview • Tap Open to approve'
              : 'Agent paused to ask approval for "${approval.toolName}". Tap Open to respond.',
          isQuestion: false,
        ),
      );
    }

    final question = next.pendingQuestion;
    if (question != null) {
      final String qText = question.question.replaceAll('\n', ' ').trim();
      final String cleanQ = qText.isEmpty
          ? _questionBannerTitle
          : truncateUtf16Safe(
              qText,
              _questionPreviewMaxChars,
              suffix: _snippetEllipsis,
            );
      final List<String> opts = question.options.isNotEmpty
          ? question.options
          : question.optionSpecs.map((o) => o.label).toList(growable: false);
      final String optsText = opts.isNotEmpty
          ? 'Choices: ${opts.take(3).join(" · ")}'
          : _questionBannerSubtitle;
      return FerrisChatBannerUpdate(
        InferenceAttentionBanner(
          agentName: agentName,
          title: 'Question from $agentName: "$cleanQ"',
          subtitle: optsText,
          isQuestion: true,
        ),
      );
    }

    final String error = next.errorMessage?.trim() ?? '';
    if (error.isNotEmpty) {
      return FerrisChatBannerUpdate(
        InferenceAttentionBanner(
          agentName: agentName,
          title: '$agentName Alert in Chat',
          subtitle: error,
        ),
      );
    }
    return null;
  }

  String _buildTurnCompletedSummary(
    ChatState next, {
    required String activity,
    required int tools,
    required bool agentDidStuff,
    required bool finishedStreaming,
    required bool newAssistantMessage,
  }) {
    final String snippet = latestAssistantSnippet(next);
    if (agentDidStuff && !finishedStreaming && !newAssistantMessage) {
      return activity.isEmpty ? _backgroundActionSummary : activity;
    }
    if (tools > 0 && activity.isNotEmpty) {
      return 'Turn finished • $activity';
    }
    return snippet.isEmpty
        ? _turnFinishedFallback
        : 'Turn finished: "$snippet"';
  }

  String _resolveAgentName(ChatState chat) {
    for (int i = chat.messages.length - 1; i >= 0; i--) {
      final msg = chat.messages[i];
      if (msg.role != MessageRole.assistant) continue;
      final String? rawModelId = msg.effectiveModelBinding?.modelId.trim();
      if (rawModelId != null && rawModelId.isNotEmpty) {
        final String shortId = rawModelId.split('/').last;
        return truncateUtf16Safe(shortId, _modelIdMaxChars);
      }
      if (msg.tools.isNotEmpty) {
        return 'Ferris Tool Agent';
      }
    }
    final String title = chat.conversationTitle.trim();
    if (title.isNotEmpty && title != _defaultConversationTitle) {
      return truncateUtf16Safe(
        title,
        _conversationTitleMaxChars,
        suffix: _snippetEllipsis,
      );
    }
    return 'Ferris Agent';
  }

  /// One-line human description of whatever the agent most recently did.
  String describeLatestActivity(ChatState chat) {
    for (int i = chat.messages.length - 1; i >= 0; i--) {
      final msg = chat.messages[i];
      if (msg.role != MessageRole.assistant) continue;
      if (msg.tools.isNotEmpty) {
        final latestTool = msg.tools.last;
        final String verb =
            latestTool.lifecycle.isInFlight ? 'running' : 'completed';
        final String snippet = latestAssistantSnippet(chat);
        return snippet.isEmpty
            ? 'Agent $verb tool "${latestTool.name}"'
            : 'Agent $verb "${latestTool.name}" • $snippet';
      }
      if (msg.allArtifacts.isNotEmpty) {
        return 'Agent updated artifact "${msg.allArtifacts.last.title}"';
      }
      final snippet = latestAssistantSnippet(chat);
      if (snippet.isNotEmpty) return snippet;
    }
    return '';
  }

  /// Newest assistant prose (or reasoning), flattened and length-capped.
  String latestAssistantSnippet(ChatState chat) {
    for (int i = chat.messages.length - 1; i >= 0; i--) {
      final msg = chat.messages[i];
      if (msg.role != MessageRole.assistant) continue;
      final raw = msg.content.trim().isNotEmpty
          ? msg.content.trim()
          : msg.reasoning.text.trim();
      if (raw.isEmpty) continue;
      final clean = raw.replaceAll('\n', ' ');
      return truncateUtf16Safe(
        clean,
        _snippetMaxChars,
        suffix: _snippetEllipsis,
      );
    }
    return '';
  }

  int _assistantMessageCount(ChatState chat) => chat.messages
      .where((m) =>
          m.role == MessageRole.assistant &&
          (m.content.trim().isNotEmpty ||
              m.tools.isNotEmpty ||
              m.allArtifacts.isNotEmpty ||
              m.reasoning.text.trim().isNotEmpty))
      .length;

  int _toolCount(ChatState chat) =>
      chat.messages.fold(0, (sum, m) => sum + m.tools.length);

  int _completedToolCount(ChatState chat) => chat.messages.fold(
        0,
        (sum, m) => sum + m.tools.where((t) => !t.lifecycle.isInFlight).length,
      );

  int _artifactCount(ChatState chat) =>
      chat.messages.fold(0, (sum, m) => sum + m.allArtifacts.length);
}
