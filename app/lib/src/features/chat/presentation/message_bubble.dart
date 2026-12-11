import 'dart:async' show unawaited;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/services/slash_command_evaluator.dart'
    show SlashCommandOutcome, SlashOutcomeMessage;
import '../../../core/widgets/separated_selection_scope.dart';
import '../../../rust/api/chat.dart' as rust_chat;
import '../../composer/models/line_review_comment.dart';
import '../../composer/models/trajectory_quote_link.dart';
import '../../composer/models/trajectory_ref.dart';
import '../../composer/providers/composer_provider.dart';
import '../../project/providers/project_provider.dart';
import '../../reasoning/models/reasoning_state.dart';
import '../../reasoning/presentation/reasoning_card.dart';
import '../../studio/models/artifact.dart';
import '../../studio/presentation/artifact_mini_card.dart';
import '../../tool/presentation/trajectory_step_group_card.dart';
import '../models/chat_message.dart';
import '../providers/chat_provider.dart';
import '../widgets/resource_pill.dart';
import 'message_actions_bar.dart';
import 'widgets/compaction_card.dart';
import 'widgets/ferris_avatar.dart';
import 'widgets/inbox_wakeup_banner.dart';
import 'widgets/message_bubble_assistant_header.dart';
import 'widgets/message_bubble_content_container.dart';
import 'widgets/message_bubble_media_and_badges.dart';
import 'widgets/swipe_to_reply_wrapper.dart';

export '../../../core/constants/message_bubble_constants.dart';
export 'widgets/message_bubble.dart' show MessageBubbleHeaderAndResourceStrip;
export 'widgets/message_bubble_assistant_header.dart';
export 'widgets/message_bubble_content_container.dart';
export 'widgets/message_bubble_media_and_badges.dart';
export 'widgets/web_citation_pill.dart';

/// Message bubble widget wrapping user/assistant turns, reasoning blocks, tools, artifacts, trajectory media, and actions (`L102.G.1`).
class MessageBubble extends ConsumerStatefulWidget {
  final ChatMessage message;
  final int? turnNumber;
  final int? promptNumber;
  final bool isLatestAssistant;
  final bool isLastMessage;
  final bool? showActions;
  final ValueChanged<bool>? onActionsChanged;
  final VoidCallback? onExpandedContent;
  final String? associatedUserPrompt;
  final VoidCallback? onRegenerate;
  final VoidCallback? onResendPrompt;
  final ValueChanged<String>? onEditPrompt;
  final VoidCallback? onMovePromptToComposer;
  final ValueChanged<int>? onSwitchBranch;
  final ValueChanged<String>? onEditAndBranch;
  final ValueChanged<String>? onQuoteReply;
  final VoidCallback? onDeleteBranch;
  final bool Function()? isSelectionActive;
  final ResourceNavigationController? resourceNavigationController;

  const MessageBubble({
    super.key,
    required this.message,
    this.turnNumber,
    this.promptNumber,
    this.isLatestAssistant = true,
    this.isLastMessage = false,
    this.showActions,
    this.onActionsChanged,
    this.onExpandedContent,
    this.associatedUserPrompt,
    this.onRegenerate,
    this.onResendPrompt,
    this.onEditPrompt,
    this.onMovePromptToComposer,
    this.onSwitchBranch,
    this.onEditAndBranch,
    this.onQuoteReply,
    this.onDeleteBranch,
    this.isSelectionActive,
    this.resourceNavigationController,
  });

  @override
  ConsumerState<MessageBubble> createState() => _MessageBubbleState();
}

class _MessageBubbleState extends ConsumerState<MessageBubble> {
  bool _showActions = false;
  Offset? _pointerDownPos;
  Duration? _pointerDownTime;
  int? _outsidePointerDownId;
  Offset? _outsidePointerDownPos;
  double? _outsidePointerDownScrollPixels;

  bool get _effectiveShowActions => widget.showActions ?? _showActions;

  @override
  void didUpdateWidget(covariant MessageBubble oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.isLatestAssistant &&
        !widget.isLatestAssistant &&
        widget.showActions == null) {
      _showActions = false;
    }
  }

  void _setShowActions(bool next) {
    if (_effectiveShowActions == next && _showActions == next) {
      return;
    }
    setState(() {
      _showActions = next;
    });
    widget.onActionsChanged?.call(next);
    if (next) {
      _notifyExpanded();
    }
  }

  void _toggleShowActions() {
    _setShowActions(!_effectiveShowActions);
  }

  void _handleTapOutsideDown(PointerDownEvent event) {
    if (!_effectiveShowActions) {
      return;
    }
    // Synthetic dismissal from ChatScreenPanels.dismissLevel1Overlay (System Back).
    if (event.pointer == 0 &&
        event.position == Offset.zero &&
        event.timeStamp == Duration.zero) {
      _setShowActions(false);
      return;
    }
    _outsidePointerDownId = event.pointer;
    _outsidePointerDownPos = event.position;
    final ScrollableState? scrollable = Scrollable.maybeOf(context);
    _outsidePointerDownScrollPixels =
        (scrollable != null && scrollable.position.hasPixels)
            ? scrollable.position.pixels
            : null;
  }

  void _handleTapOutsideUp(PointerUpEvent event) {
    final int? downId = _outsidePointerDownId;
    final Offset? downPos = _outsidePointerDownPos;
    final double? downScroll = _outsidePointerDownScrollPixels;
    _outsidePointerDownId = null;
    _outsidePointerDownPos = null;
    _outsidePointerDownScrollPixels = null;
    if (!_effectiveShowActions || downId != event.pointer || downPos == null) {
      return;
    }
    if ((event.position - downPos).distance >
        LayoutConstants.messageListScrollTouchSlop) {
      return;
    }
    final ScrollableState? scrollable = Scrollable.maybeOf(context);
    if (downScroll != null &&
        scrollable != null &&
        scrollable.position.hasPixels &&
        (scrollable.position.pixels - downScroll).abs() > 0.5) {
      return;
    }
    _setShowActions(false);
  }

  void _notifyExpanded() {
    if (widget.onExpandedContent != null) {
      widget.onExpandedContent!();
      return;
    }
    if (!widget.isLastMessage) {
      return;
    }
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      Scrollable.ensureVisible(
        context,
        duration: ThemeConstants.animationFast,
        curve: Curves.easeOutCubic,
        alignmentPolicy: ScrollPositionAlignmentPolicy.keepVisibleAtEnd,
      );
    });
    Future<void>.delayed(
      ThemeConstants.animationFast + const Duration(milliseconds: 30),
      () {
        if (!mounted) return;
        Scrollable.ensureVisible(
          context,
          duration: const Duration(milliseconds: 120),
          curve: Curves.easeOutCubic,
          alignmentPolicy: ScrollPositionAlignmentPolicy.keepVisibleAtEnd,
        );
      },
    );
  }

  ChatMessage get message => widget.message;
  int? get turnNumber => widget.turnNumber;
  int? get promptNumber => widget.promptNumber;
  bool get isLatestAssistant => widget.isLatestAssistant;
  String? get associatedUserPrompt => widget.associatedUserPrompt;
  VoidCallback? get onRegenerate => widget.onRegenerate;
  VoidCallback? get onResendPrompt => widget.onResendPrompt;
  ValueChanged<String>? get onEditPrompt => widget.onEditPrompt;
  VoidCallback? get onMovePromptToComposer => widget.onMovePromptToComposer;
  ValueChanged<int>? get onSwitchBranch => widget.onSwitchBranch;
  ValueChanged<String>? get onEditAndBranch => widget.onEditAndBranch;
  ValueChanged<String>? get onQuoteReply => widget.onQuoteReply;
  VoidCallback? get onDeleteBranch => widget.onDeleteBranch;

  @override
  Widget build(BuildContext context) {
    final compaction = message.resolvedCompactionInfo;
    if (compaction != null) {
      return RepaintBoundary(child: CompactionCard.fromInfo(info: compaction));
    }
    if (message.role.isUser && message.attachments.isEmpty) {
      final InboxWakeupBatch? wakeup = InboxWakeupBatch.tryParse(
        message.content,
      );
      if (wakeup != null) {
        return RepaintBoundary(child: InboxWakeupBanner(batch: wakeup));
      }
    }

    final bool isUser = message.role.isUser;
    final List<ArtifactRecord> artifacts = message.allArtifacts;
    final (String displayContent, ReasoningState effectiveReasoning) = isUser
        ? (
            stripSttSystemTagForDisplay(message.content),
            message.reasoning,
          )
        : extractAssistantDisplayAndReasoning(message);
    final bool hasUserLineComments = isUser &&
        LineReviewComment.parseFromPromptBlock(message.content).isNotEmpty;
    final bool showBubble = displayContent.isNotEmpty ||
        hasUserLineComments ||
        (message.isStreaming &&
            artifacts.isEmpty &&
            effectiveReasoning.isEmpty &&
            message.tools.isEmpty) ||
        message.isFailed ||
        message.isStopped ||
        (message.isEmptyCompleted &&
            effectiveReasoning.isEmpty &&
            message.tools.isEmpty) ||
        message.attachments.isNotEmpty ||
        message.resourceLinks.isNotEmpty ||
        (isUser && message.effectiveModelBinding != null);

    final bool isMobile =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    final bool showActions = _effectiveShowActions;

    return RepaintBoundary(
      child: Padding(
        padding: EdgeInsets.only(
          left: isMobile
              ? LayoutConstants.spacingFine
              : LayoutConstants.spacingSmall,
          right: isMobile
              ? LayoutConstants.spacingFine
              : LayoutConstants.spacingSmall,
          top: LayoutConstants.spacingTiny,
          bottom: LayoutConstants.spacingTiny,
        ),
        child: Row(
          mainAxisAlignment:
              isUser ? MainAxisAlignment.end : MainAxisAlignment.start,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            if (!isUser)
              Padding(
                padding: const EdgeInsets.only(
                  right: LayoutConstants.spacingSmall,
                  top: 3.0,
                ),
                child: SelectionContainer.disabled(
                  child: FerrisAvatar(
                    size: isMobile
                        ? MessageBubbleConstants.assistantAvatarSizeMobile
                        : MessageBubbleConstants.assistantAvatarSizeDesktop,
                    isStreaming: message.isStreaming,
                    isLatestAssistant: isLatestAssistant,
                    onTap: _toggleShowActions,
                  ),
                ),
              ),
            Flexible(
              child: TapRegion(
                onTapOutside: _handleTapOutsideDown,
                onTapUpOutside: _handleTapOutsideUp,
                child: SeparatedSelectionScope(
                  separator: '\n',
                  child: Column(
                    crossAxisAlignment: isUser
                        ? CrossAxisAlignment.end
                        : CrossAxisAlignment.start,
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      if (!isUser)
                        SelectionContainer.disabled(
                          child: MessageBubbleAssistantHeader(
                            message: message,
                            turnNumber: turnNumber,
                            isLatestAssistant: isLatestAssistant,
                            isMobile: isMobile,
                            displayContent: displayContent,
                            showMetadata: showActions,
                            onToggleActions: _toggleShowActions,
                          ),
                        ),
                      ..._buildReasoningAndToolsCards(
                        effectiveReasoning,
                        displayContent,
                      ),
                      if (showBubble)
                        _buildSwipableContentBubble(
                          displayContent,
                          isUser: isUser,
                        ),
                      if (artifacts.isNotEmpty)
                        ...artifacts
                            .map((art) => ArtifactMiniCard(artifact: art)),
                      if (!message.isStreaming &&
                          !((message.isFailed || message.isEmptyCompleted) &&
                              displayContent.isEmpty))
                        _buildBottomTurnActions(context, isUser: isUser),
                    ],
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  List<Widget> _buildReasoningAndToolsCards(
    ReasoningState effectiveReasoning,
    String displayContent,
  ) {
    return <Widget>[
      if (!effectiveReasoning.isEmpty)
        ReasoningCard(
          reasoning: effectiveReasoning,
          onToggle: _notifyExpanded,
          onReference: () {
            ref.read(composerProvider.notifier).addReference(
                  TrajectoryRef.thought(
                    messageId: message.id,
                    turnNumber: turnNumber,
                    reasoningText: effectiveReasoning.text,
                  ),
                );
          },
        ),
      if (message.tools.isNotEmpty)
        TrajectoryStepGroupCard(
          tools: message.tools,
          alwaysShowHeader: message.tools.length > 1,
          isTurnActiveToolsPhase: message.isStreaming &&
              message.tools.isNotEmpty &&
              displayContent.isEmpty,
          initiallyExpanded: true,
          onExpanded: _notifyExpanded,
          onStopToolCall: (String toolCallId) {
            final String? convId = ref.read(chatProvider).conversationId;
            if (convId != null && convId.isNotEmpty) {
              unawaited(
                rust_chat
                    .cancelToolCall(conv: convId, callId: toolCallId)
                    .then<void>(
                  (_) {},
                  onError: (Object err, StackTrace st) {
                    debugPrint(
                      '[MessageBubble] cancelToolCall($toolCallId) failed: $err\n$st',
                    );
                  },
                ),
              );
            }
            ref.read(chatProvider.notifier).stopTurn();
          },
          onRevertFile: _revertSingleWorkspaceFile,
          onReferenceTool: (t) {
            ref.read(composerProvider.notifier).addReference(
                  TrajectoryRef.toolCall(
                    toolCallId: t.id,
                    toolName: t.name,
                    summary: t.resultPreview ?? t.rawArgs,
                  ),
                );
          },
        ),
    ];
  }

  Future<void> _revertSingleWorkspaceFile(String filePath) async {
    final String cleaned = filePath.trim();
    if (cleaned.isEmpty) {
      throw StateError('Cannot revert an empty file path.');
    }
    final SlashCommandOutcome outcome =
        await ref.read(chatProvider.notifier).executeSlashCommand(
              '/revert $cleaned',
              targetConvId: ref.read(chatProvider).conversationId,
            );
    if (outcome is SlashOutcomeMessage) {
      final String lower = outcome.text.toLowerCase();
      if (lower.contains('error') ||
          lower.contains('unavailable') ||
          lower.contains('failed')) {
        throw StateError(outcome.text);
      }
    }
    final ProjectNotifier projectNotifier = ref.read(projectProvider.notifier);
    await projectNotifier.refreshCurrentDirectoryOrRoots();
    await projectNotifier.loadFileContent(cleaned);
  }

  Widget _buildSwipableContentBubble(
    String displayContent, {
    required bool isUser,
  }) {
    return SwipeToReplyWrapper(
      key: Key(MessageBubbleConstants.swipeToReplyKey(message.id)),
      messageId: message.id,
      isSelectionActive: widget.isSelectionActive,
      onReply: () {
        final String quoteText =
            displayContent.isNotEmpty ? displayContent : message.content;
        ref.read(composerProvider.notifier).insertTrajectoryQuote(
              TrajectoryQuoteLink.fromSelection(
                messageId: message.id,
                turnNumber: turnNumber,
                roleName: message.role.displayName,
                selectedText: quoteText,
              ),
            );
        onQuoteReply?.call(quoteText);
      },
      child: Listener(
        key: Key(MessageBubbleConstants.toggleActionsKey(message.id)),
        behavior: HitTestBehavior.translucent,
        onPointerDown: (PointerDownEvent event) {
          _pointerDownPos = event.position;
          _pointerDownTime = event.timeStamp;
        },
        onPointerUp: (PointerUpEvent event) {
          final Offset? startPos = _pointerDownPos;
          final Duration? startTime = _pointerDownTime;
          _pointerDownPos = null;
          _pointerDownTime = null;
          if (startPos == null || startTime == null) return;
          final double dist = (event.position - startPos).distance;
          final Duration elapsed = event.timeStamp - startTime;
          if (dist <= LayoutConstants.messageListScrollTouchSlop &&
              elapsed <= MessageBubbleConstants.maxTapDuration) {
            _toggleShowActions();
          }
        },
        onPointerCancel: (_) {
          _pointerDownPos = null;
          _pointerDownTime = null;
        },
        child: MessageBubbleContentContainer(
          message: message,
          content: displayContent,
          isUser: isUser,
          hasTrailingCompanion: !isUser && isLatestAssistant,
          associatedUserPrompt: associatedUserPrompt,
          onRegenerate: onRegenerate,
          onResendPrompt: onResendPrompt,
          onEditPrompt: onEditPrompt,
          onMovePromptToComposer: onMovePromptToComposer,
          onExpandedContent: _notifyExpanded,
          resourceNavigationController: widget.resourceNavigationController,
        ),
      ),
    );
  }

  Widget _buildBottomTurnActions(
    BuildContext context, {
    required bool isUser,
  }) {
    if (_effectiveShowActions) {
      return SelectionContainer.disabled(
        child: AnimatedSize(
          duration: ThemeConstants.animationFast,
          curve: Curves.easeOutCubic,
          alignment: isUser ? Alignment.topRight : Alignment.topLeft,
          child: Padding(
            padding: const EdgeInsets.only(top: 1.0),
            child: MessageActionsBar(
              compact: false,
              message: message,
              onRegenerate: isUser
                  ? null
                  : ((message.isFailed || message.isStopped)
                      ? (onResendPrompt ?? onRegenerate)
                      : (onRegenerate ?? onResendPrompt)),
              onMovePromptToComposer: onMovePromptToComposer ??
                  () {
                    final promptToMove =
                        associatedUserPrompt ?? message.content;
                    ref.read(composerProvider.notifier).movePromptToInput(
                          promptToMove,
                          attachments: message.attachments,
                        );
                  },
              onSwitchBranch: onSwitchBranch,
              onEditAndBranch: onEditPrompt ?? onEditAndBranch,
              onQuoteReply: (quote) {
                ref.read(composerProvider.notifier).addReference(
                      TrajectoryRef.message(
                        messageId: message.id,
                        turnNumber: turnNumber,
                        roleName: message.role.displayName,
                        content: message.content,
                      ),
                    );
                onQuoteReply?.call(quote);
              },
              onDeleteBranch: onDeleteBranch,
              onForkBranch: () => ref
                  .read(chatProvider.notifier)
                  .forkConversation(fromMessageId: message.id),
            ),
          ),
        ),
      );
    }
    return const SizedBox.shrink();
  }
}
