import 'dart:async';

import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/app_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/widgets/flm_commentable_selection_area.dart';
import '../../../core/widgets/separated_selection_scope.dart';
import '../../composer/models/trajectory_quote_link.dart';
import '../../composer/providers/composer_provider.dart';
import '../models/chat_message.dart';
import '../providers/chat_provider.dart';
import '../providers/scroll_anchor_provider.dart';
import 'empty_chat_view.dart';
import 'message_bubble.dart';
import 'widgets/swipe_to_reply_wrapper.dart';
import 'widgets/trajectory_selection_toolbar.dart';

part 'message_list_view_overlays.dart';

/// Virtualized message list with stable keys, RepaintBoundary, and floating jump pills.
class MessageListView extends ConsumerStatefulWidget {
  final List<ChatMessage> messages;
  final ScrollController scrollController;
  final ValueChanged<String>? onQuoteReply;
  final bool hideFloatingOverlays;

  const MessageListView({
    super.key,
    required this.messages,
    required this.scrollController,
    this.onQuoteReply,
    this.hideFloatingOverlays = false,
  });

  @override
  ConsumerState<MessageListView> createState() => _MessageListViewState();
}

final class _CachedMessageTileEntry {
  final ChatMessage message;
  final int turnNumber;
  final int? promptNumber;
  final bool isLatestAssistant;
  final bool isLastMessage;
  final bool showActions;
  final String? associatedUserPrompt;
  final ValueChanged<String>? onQuoteReply;
  final Widget subtree;

  const _CachedMessageTileEntry({
    required this.message,
    required this.turnNumber,
    required this.promptNumber,
    required this.isLatestAssistant,
    required this.isLastMessage,
    required this.showActions,
    required this.associatedUserPrompt,
    required this.onQuoteReply,
    required this.subtree,
  });

  bool matches({
    required ChatMessage nextMessage,
    required int nextTurnNumber,
    required int? nextPromptNumber,
    required bool nextIsLatestAssistant,
    required bool nextIsLastMessage,
    required bool nextShowActions,
    required String? nextAssociatedUserPrompt,
    required ValueChanged<String>? nextOnQuoteReply,
  }) =>
      identical(message, nextMessage) &&
      turnNumber == nextTurnNumber &&
      promptNumber == nextPromptNumber &&
      isLatestAssistant == nextIsLatestAssistant &&
      isLastMessage == nextIsLastMessage &&
      showActions == nextShowActions &&
      associatedUserPrompt == nextAssociatedUserPrompt &&
      onQuoteReply == nextOnQuoteReply;
}

class _MessageListViewState extends ConsumerState<MessageListView> {
  static const int kMaxRetainedMessageGlobalKeys = 128;
  static const double _kTopPaginationScrollThreshold = 240.0;
  final Map<String, GlobalKey> _messageKeys = <String, GlobalKey>{};
  final Map<String, _CachedMessageTileEntry> _cachedMessageTiles =
      <String, _CachedMessageTileEntry>{};
  final Set<String> _expandedActionMessageIds = <String>{};
  final GlobalKey _selectionToolbarKey =
      GlobalKey(debugLabel: 'trajectory_selection_toolbar');
  SelectableRegionState? _selectableRegionState;
  Offset? _pointerDownPosition;
  bool _isScrollingOrDragging = false;
  bool _hadSelectionAtPointerDown = false;
  bool _scrollPostFramePending = false;
  bool _prependScrollPostFramePending = false;
  double _pendingPrependDistanceFromBottom = 0.0;

  @override
  void initState() {
    super.initState();
    widget.scrollController.addListener(_onScroll);
  }

  void _scheduleScrollToBottomPostFrame() {
    if (_scrollPostFramePending) {
      return;
    }
    _scrollPostFramePending = true;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      _scrollPostFramePending = false;
      if (mounted && widget.scrollController.hasClients) {
        _scrollToBottom();
      }
    });
  }

  @override
  void didUpdateWidget(covariant MessageListView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.scrollController != widget.scrollController) {
      oldWidget.scrollController.removeListener(_onScroll);
      widget.scrollController.addListener(_onScroll);
    }
    final bool prependedOlderMessages =
        widget.messages.length > oldWidget.messages.length &&
            oldWidget.messages.isNotEmpty &&
            widget.messages.first.id != oldWidget.messages.first.id;

    if (prependedOlderMessages && widget.scrollController.hasClients) {
      _pendingPrependDistanceFromBottom =
          widget.scrollController.position.maxScrollExtent -
              widget.scrollController.offset;
      if (!_prependScrollPostFramePending) {
        _prependScrollPostFramePending = true;
        WidgetsBinding.instance.addPostFrameCallback((_) {
          _prependScrollPostFramePending = false;
          if (mounted && widget.scrollController.hasClients) {
            final double newMaxScroll =
                widget.scrollController.position.maxScrollExtent;
            final double targetOffset =
                (newMaxScroll - _pendingPrependDistanceFromBottom)
                    .clamp(0.0, newMaxScroll);
            widget.scrollController.jumpTo(targetOffset);
          }
        });
      }
      return;
    }

    final ScrollAnchorState anchor = ref.read(scrollAnchorProvider);
    final bool canAutoFollow = !_isScrollingOrDragging &&
        !anchor.isScrolledUp &&
        anchor.autoScrollEnabled;
    final bool addedTrailingMessage =
        widget.messages.length > oldWidget.messages.length &&
            oldWidget.messages.isNotEmpty &&
            widget.messages.first.id == oldWidget.messages.first.id;
    final bool isStreamingUpdate = widget.messages.isNotEmpty &&
        widget.messages.last.isStreaming &&
        canAutoFollow;
    final bool finishedStreamingTurn = widget.messages.isNotEmpty &&
        oldWidget.messages.isNotEmpty &&
        oldWidget.messages.last.isStreaming &&
        !widget.messages.last.isStreaming &&
        canAutoFollow;
    if ((addedTrailingMessage && !_isScrollingOrDragging) ||
        isStreamingUpdate ||
        finishedStreamingTurn) {
      _scheduleScrollToBottomPostFrame();
    }
  }

  @override
  void dispose() {
    widget.scrollController.removeListener(_onScroll);
    _cachedMessageTiles.clear();
    super.dispose();
  }

  GlobalKey _keyForMessage(String id) {
    final existing = _messageKeys.remove(id);
    if (existing != null) {
      _messageKeys[id] = existing;
      return existing;
    }
    while (_messageKeys.length >= kMaxRetainedMessageGlobalKeys) {
      _messageKeys.remove(_messageKeys.keys.first);
    }
    final created = GlobalKey(debugLabel: 'msg_$id');
    _messageKeys[id] = created;
    return created;
  }

  /// Plain text of the current selection inside the list-level [SelectionArea].
  String _selectedText = '';

  bool _isProgrammaticScrollInFlight = false;

  void _onScroll() {
    if (!widget.scrollController.hasClients) return;
    final maxScroll = widget.scrollController.position.maxScrollExtent;
    final currentScroll = widget.scrollController.offset;
    final distanceFromBottom = maxScroll - currentScroll;

    if (!_isProgrammaticScrollInFlight) {
      ref.read(scrollAnchorProvider.notifier).handleScrollDelta(
            distanceFromBottom,
            AppConstants.scrollThresholdJumpButton,
          );
    }

    if (currentScroll <= _kTopPaginationScrollThreshold) {
      final chatState = ref.read(chatProvider);
      if (chatState.hasMoreOlderMessages && !chatState.isLoadingOlderMessages) {
        ref.read(chatProvider.notifier).loadOlderMessagesPage();
      }
    }
  }

  void _scrollToBottom({bool forceUserJump = false}) {
    if (!widget.scrollController.hasClients) return;
    if (!forceUserJump && _isScrollingOrDragging) return;
    final double target = widget.scrollController.position.maxScrollExtent;
    if (!forceUserJump && target <= 0.0) {
      ref.read(scrollAnchorProvider.notifier).resetToBottom();
      return;
    }
    _isProgrammaticScrollInFlight = true;
    ref.read(scrollAnchorProvider.notifier).resetToBottom();
    final bool isStreaming =
        widget.messages.isNotEmpty && widget.messages.last.isStreaming;
    if (isStreaming && !forceUserJump) {
      widget.scrollController.jumpTo(target);
      _isProgrammaticScrollInFlight = false;
    } else {
      widget.scrollController
          .animateTo(
        target,
        duration: const Duration(milliseconds: 220),
        curve: Curves.easeOutCubic,
      )
          .whenComplete(() {
        _isProgrammaticScrollInFlight = false;
        if (!mounted || !widget.scrollController.hasClients) return;
        final ScrollAnchorState anchor = ref.read(scrollAnchorProvider);
        if (!forceUserJump &&
            (_isScrollingOrDragging || !anchor.autoScrollEnabled)) {
          return;
        }
        widget.scrollController.jumpTo(
          widget.scrollController.position.maxScrollExtent,
        );
        ref.read(scrollAnchorProvider.notifier).resetToBottom();
      });
    }
  }

  void _revealLastMessageExpansion() {
    if (!widget.scrollController.hasClients) return;
    _scheduleScrollToBottomPostFrame();
    Future<void>.delayed(
      ThemeConstants.animationFast + const Duration(milliseconds: 30),
      () {
        if (!mounted || !widget.scrollController.hasClients) return;
        _scrollToBottom();
      },
    );
  }

  int _cachedMessagesLen = -1;
  String? _cachedFirstMsgId;
  String? _cachedLastMsgId;
  String? _cachedLastUserContent;
  int _cachedLastAssistantIndex = -1;
  int _cachedLastUserIdx = -1;
  Map<String, int> _cachedPromptNumbersById = const <String, int>{};
  Map<String, String> _cachedPrecedingPromptByMsgId = const <String, String>{};

  void _ensureMessageMetadataCached() {
    final int len = widget.messages.length;
    final String? firstId = len > 0 ? widget.messages.first.id : null;
    final String? lastId = len > 0 ? widget.messages.last.id : null;
    final String? currentLastUserContent =
        _cachedLastUserIdx >= 0 && _cachedLastUserIdx < len
            ? widget.messages[_cachedLastUserIdx].content
            : null;
    if (_cachedMessagesLen == len &&
        _cachedFirstMsgId == firstId &&
        _cachedLastMsgId == lastId &&
        _cachedLastUserContent == currentLastUserContent) {
      return;
    }
    _cachedMessagesLen = len;
    _cachedFirstMsgId = firstId;
    _cachedLastMsgId = lastId;

    int lastAssistantIndex = -1;
    for (int i = len - 1; i >= 0; i--) {
      if (!widget.messages[i].role.isUser) {
        lastAssistantIndex = i;
        break;
      }
    }
    _cachedLastAssistantIndex = lastAssistantIndex;
    _cachedLastUserIdx = widget.messages.lastIndexWhere((m) => m.role.isUser);
    _cachedLastUserContent = _cachedLastUserIdx >= 0
        ? widget.messages[_cachedLastUserIdx].content
        : null;

    final Map<String, int> promptNumbersById = <String, int>{};
    final Map<String, String> precedingPromptByMsgId = <String, String>{};
    int userPromptCounter = 0;
    String? currentHumanPrompt;
    for (final msg in widget.messages) {
      if (msg.role.isUser) {
        userPromptCounter += 1;
        promptNumbersById[msg.id] = userPromptCounter;
        currentHumanPrompt = msg.content;
      } else if (currentHumanPrompt != null) {
        precedingPromptByMsgId[msg.id] = currentHumanPrompt;
      }
    }
    _cachedPromptNumbersById = promptNumbersById;
    _cachedPrecedingPromptByMsgId = precedingPromptByMsgId;
  }

  @override
  Widget build(BuildContext context) {
    final bool isScrolledUp = ref.watch(
      scrollAnchorProvider.select((ScrollAnchorState s) => s.isScrolledUp),
    );
    final (
      hasMoreOlderMessages,
      isLoadingOlderMessages,
      oldestLoadedMessageIndex,
    ) = ref.watch(
      chatProvider.select(
        (s) => (
          s.hasMoreOlderMessages,
          s.isLoadingOlderMessages,
          s.oldestLoadedMessageIndex,
        ),
      ),
    );

    if (widget.messages.isEmpty) {
      return const EmptyChatView();
    }

    _ensureMessageMetadataCached();
    final int lastAssistantIndex = _cachedLastAssistantIndex;
    final int lastUserIdx = _cachedLastUserIdx;
    final bool hasHumanPrompt = lastUserIdx >= 0;
    final Map<String, int> promptNumbersById = _cachedPromptNumbersById;
    final Map<String, String> precedingPromptByMsgId =
        _cachedPrecedingPromptByMsgId;

    final bool showOlderHeader = hasMoreOlderMessages;
    final int headerOffset = showOlderHeader ? 1 : 0;
    final int baseMessageIndex = oldestLoadedMessageIndex;

    final MediaQueryData baseMediaQuery = MediaQuery.of(context);
    return Stack(
      children: <Widget>[
        MediaQuery(
          data: baseMediaQuery.copyWith(
            gestureSettings: const DeviceGestureSettings(
              touchSlop: LayoutConstants.selectionAreaStationaryTouchSlop,
            ),
          ),
          child: SelectionArea(
            onSelectionChanged: (selected) {
              if (_isScrollingOrDragging) {
                _selectedText = '';
                _selectableRegionState?.clearSelection();
                _selectableRegionState?.hideToolbar();
                return;
              }
              _selectedText = selected?.plainText ?? '';
            },
            contextMenuBuilder: (
              BuildContext menuContext,
              SelectableRegionState selectableRegionState,
            ) =>
                _buildSelectionToolbar(
              menuContext,
              selectableRegionState,
              baseMessageIndex,
            ),
            child: Builder(
              builder: (BuildContext selectionInnerContext) {
                _selectableRegionState = selectionInnerContext
                    .findAncestorStateOfType<SelectableRegionState>();
                return _buildScrollableList(
                  baseMediaQuery: baseMediaQuery,
                  showOlderHeader: showOlderHeader,
                  isLoadingOlderMessages: isLoadingOlderMessages,
                  headerOffset: headerOffset,
                  baseMessageIndex: baseMessageIndex,
                  lastAssistantIndex: lastAssistantIndex,
                  promptNumbersById: promptNumbersById,
                  precedingPromptByMsgId: precedingPromptByMsgId,
                );
              },
            ),
          ),
        ),
        ..._buildFloatingOverlays(
          context,
          baseMediaQuery: baseMediaQuery,
          isScrolledUp: isScrolledUp,
          hasHumanPrompt: hasHumanPrompt,
        ),
      ],
    );
  }

  List<Widget> _buildFloatingOverlays(
    BuildContext context, {
    required MediaQueryData baseMediaQuery,
    required bool isScrolledUp,
    required bool hasHumanPrompt,
  }) {
    final bool isKeyboardOpenOnPhone =
        baseMediaQuery.size.width < LayoutConstants.phoneBreakpoint &&
            baseMediaQuery.viewInsets.bottom > 0;
    if (widget.hideFloatingOverlays || isKeyboardOpenOnPhone) {
      return const <Widget>[];
    }
    return <Widget>[
      if (isScrolledUp)
        Positioned(
          bottom: LayoutConstants.spacingMedium + 8.0,
          right: LayoutConstants.spacingMedium,
          child: _buildFloatingJumpPills(
            context,
            hasHumanPrompt: hasHumanPrompt,
          ),
        ),
    ];
  }

  Widget _buildSelectionToolbar(
    BuildContext menuContext,
    SelectableRegionState selectableRegionState,
    int baseMessageIndex,
  ) {
    _selectableRegionState = selectableRegionState;
    if (_isScrollingOrDragging) {
      return const SizedBox.shrink();
    }
    final _QuoteTarget? target = _resolveQuoteTarget(
      selectableRegionState.contextMenuAnchors.primaryAnchor,
      baseMessageIndex,
    );
    final String effectiveSelection = _selectedText.trim().isNotEmpty
        ? _selectedText
        : (target?.message.content ?? '');
    return TrajectorySelectionToolbar(
      key: _selectionToolbarKey,
      selectableRegionState: selectableRegionState,
      selectedText: effectiveSelection,
      messageId: target?.message.id,
      turnNumber: target?.turnNumber,
      roleName: target?.message.role.displayName,
      onQuoteSelection: () =>
          _quoteSelection(menuContext, target, effectiveSelection),
      onCommentSelection: () =>
          _commentSelection(context, target, effectiveSelection),
    );
  }

  Widget _buildScrollableList({
    required MediaQueryData baseMediaQuery,
    required bool showOlderHeader,
    required bool isLoadingOlderMessages,
    required int headerOffset,
    required int baseMessageIndex,
    required int lastAssistantIndex,
    required Map<String, int> promptNumbersById,
    required Map<String, String> precedingPromptByMsgId,
  }) {
    return MediaQuery(
      data: baseMediaQuery.copyWith(
        gestureSettings: const DeviceGestureSettings(
          touchSlop: LayoutConstants.messageListScrollTouchSlop,
        ),
      ),
      child: NotificationListener<ScrollNotification>(
        onNotification: _handleScrollNotification,
        child: Listener(
          behavior: HitTestBehavior.translucent,
          onPointerDown: (PointerDownEvent event) {
            _pointerDownPosition = event.position;
            _isScrollingOrDragging = false;
            _hadSelectionAtPointerDown = _isSelectionOrToolbarActive();
          },
          onPointerMove: (PointerMoveEvent event) {
            if (_hadSelectionAtPointerDown) {
              return;
            }
            final Offset? start = _pointerDownPosition;
            if (start == null) return;
            final double dx = (event.position.dx - start.dx).abs();
            final double dy = (event.position.dy - start.dy).abs();
            if (dy > LayoutConstants.selectionCancelVerticalDragPx && dy > dx) {
              _isScrollingOrDragging = true;
              _clearSelectionOnScroll();
            }
          },
          onPointerUp: (_) {
            _pointerDownPosition = null;
            _isScrollingOrDragging = false;
            _hadSelectionAtPointerDown = false;
          },
          onPointerCancel: (_) {
            _pointerDownPosition = null;
            _isScrollingOrDragging = false;
            _hadSelectionAtPointerDown = false;
          },
          child: SeparatedSelectionScope(
            separator: '\n\n',
            isScrollableListRoot: true,
            child: ListView.builder(
              controller: widget.scrollController,
              cacheExtent: LayoutConstants.messageListCacheExtent,
              addAutomaticKeepAlives: false,
              addRepaintBoundaries: false,
              padding: const EdgeInsets.only(
                top: LayoutConstants.spacingSmall,
                bottom: LayoutConstants.spacingXLarge,
              ),
              itemCount: widget.messages.length + headerOffset,
              itemBuilder: (context, rawIndex) => _buildMessageListItem(
                context,
                rawIndex,
                showOlderHeader: showOlderHeader,
                isLoadingOlderMessages: isLoadingOlderMessages,
                headerOffset: headerOffset,
                baseMessageIndex: baseMessageIndex,
                lastAssistantIndex: lastAssistantIndex,
                promptNumbersById: promptNumbersById,
                precedingPromptByMsgId: precedingPromptByMsgId,
              ),
            ),
          ),
        ),
      ),
    );
  }

  bool _handleScrollNotification(ScrollNotification notification) {
    if (notification.depth != 0 || notification.metrics.axis != Axis.vertical) {
      return false;
    }
    if (notification is UserScrollNotification) {
      if (notification.direction == ScrollDirection.forward) {
        _isScrollingOrDragging = true;
        ref.read(scrollAnchorProvider.notifier).disableAutoScroll();
      } else if (notification.direction == ScrollDirection.idle) {
        _isScrollingOrDragging = false;
      }
    } else if (notification is ScrollStartNotification ||
        notification is ScrollUpdateNotification) {
      final bool isUserDrag = (notification is ScrollStartNotification &&
              notification.dragDetails != null) ||
          (notification is ScrollUpdateNotification &&
              notification.dragDetails != null);
      if (isUserDrag) {
        if (notification is ScrollUpdateNotification &&
            (notification.scrollDelta ?? 0.0) < 0.0) {
          ref.read(scrollAnchorProvider.notifier).disableAutoScroll();
        }
        if (!_hadSelectionAtPointerDown) {
          _isScrollingOrDragging = true;
          _clearSelectionOnScroll();
        }
      }
    } else if (notification is ScrollEndNotification) {
      _isScrollingOrDragging = false;
    }
    return false;
  }

  Widget _buildMessageListItem(
    BuildContext context,
    int rawIndex, {
    required bool showOlderHeader,
    required bool isLoadingOlderMessages,
    required int headerOffset,
    required int baseMessageIndex,
    required int lastAssistantIndex,
    required Map<String, int> promptNumbersById,
    required Map<String, String> precedingPromptByMsgId,
  }) {
    if (showOlderHeader && rawIndex == 0) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.symmetric(
            vertical: LayoutConstants.spacingSmall,
          ),
          child: OutlinedButton.icon(
            key: const Key('load_older_messages_banner'),
            onPressed: isLoadingOlderMessages
                ? null
                : () => ref.read(chatProvider.notifier).loadOlderMessagesPage(),
            icon: isLoadingOlderMessages
                ? const SizedBox(
                    width: LayoutConstants.iconSizeSmall,
                    height: LayoutConstants.iconSizeSmall,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  )
                : const Icon(
                    Icons.history,
                    size: LayoutConstants.iconSizeSmall,
                  ),
            label: Text(
              isLoadingOlderMessages
                  ? 'Loading older messages...'
                  : 'Load $baseMessageIndex earlier messages',
            ),
          ),
        ),
      );
    }
    final int index = rawIndex - headerOffset;
    final ChatMessage msg = widget.messages[index];
    final String msgId = msg.id;
    final GlobalKey key = _keyForMessage(msgId);
    final int turnNumber = baseMessageIndex + index + 1;
    final int? promptNumber = promptNumbersById[msgId];
    final bool isLatestAssistant = index == lastAssistantIndex;
    final bool isLastMessage = index == widget.messages.length - 1;
    final bool showActions = _expandedActionMessageIds.contains(msgId);
    final String? precedingPrompt = precedingPromptByMsgId[msgId];
    final ValueChanged<String>? onQuoteReply = widget.onQuoteReply;

    final _CachedMessageTileEntry? existing = _cachedMessageTiles.remove(msgId);
    if (existing != null &&
        existing.matches(
          nextMessage: msg,
          nextTurnNumber: turnNumber,
          nextPromptNumber: promptNumber,
          nextIsLatestAssistant: isLatestAssistant,
          nextIsLastMessage: isLastMessage,
          nextShowActions: showActions,
          nextAssociatedUserPrompt: precedingPrompt,
          nextOnQuoteReply: onQuoteReply,
        )) {
      _cachedMessageTiles[msgId] = existing;
      return existing.subtree;
    }

    final Widget subtree = RepaintBoundary(
      child: KeyedSubtree(
        key: key,
        child: MessageBubble(
          key: ValueKey<String>(msgId),
          message: msg,
          turnNumber: turnNumber,
          promptNumber: promptNumber,
          isLatestAssistant: isLatestAssistant,
          isLastMessage: isLastMessage,
          showActions: showActions,
          onActionsChanged: (bool expanded) {
            setState(() {
              if (expanded) {
                _expandedActionMessageIds.add(msgId);
              } else {
                _expandedActionMessageIds.remove(msgId);
              }
            });
          },
          onExpandedContent: isLastMessage ? _revealLastMessageExpansion : null,
          associatedUserPrompt: precedingPrompt,
          isSelectionActive: _isSelectionOrToolbarActive,
          onRegenerate: () => ref.read(chatProvider.notifier).regenerate(msgId),
          onResendPrompt: () =>
              ref.read(chatProvider.notifier).resendTurn(msgId),
          onMovePromptToComposer: () =>
              ref.read(chatProvider.notifier).moveTurnPromptToComposer(msgId),
          onEditPrompt: (String newText) =>
              ref.read(chatProvider.notifier).editTurnPrompt(msgId, newText),
          onSwitchBranch: (int branchIdx) =>
              ref.read(chatProvider.notifier).switchBranch(msgId, branchIdx),
          onEditAndBranch: (String newText) =>
              ref.read(chatProvider.notifier).editAndBranch(msgId, newText),
          onQuoteReply: onQuoteReply,
          onDeleteBranch: () =>
              ref.read(chatProvider.notifier).deleteBranch(msgId),
        ),
      ),
    );
    while (_cachedMessageTiles.length >= kMaxRetainedMessageGlobalKeys) {
      _cachedMessageTiles.remove(_cachedMessageTiles.keys.first);
    }
    _cachedMessageTiles[msgId] = _CachedMessageTileEntry(
      message: msg,
      turnNumber: turnNumber,
      promptNumber: promptNumber,
      isLatestAssistant: isLatestAssistant,
      isLastMessage: isLastMessage,
      showActions: showActions,
      associatedUserPrompt: precedingPrompt,
      onQuoteReply: onQuoteReply,
      subtree: subtree,
    );
    return subtree;
  }
}
