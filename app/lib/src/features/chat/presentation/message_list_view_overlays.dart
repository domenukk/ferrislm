part of 'message_list_view.dart';

/// Message a selection toolbar action is attributed to, with its 1-based turn number.
class _QuoteTarget {
  final ChatMessage message;
  final int turnNumber;

  const _QuoteTarget(this.message, this.turnNumber);
}

/// Extension on [_MessageListViewState] managing floating jump navigation pills
/// and trajectory selection toolbar interactions (`L165.B.3`).
extension _MessageListViewOverlaysExt on _MessageListViewState {
  static const String _kQuoteSelectionNeedsMessage =
      'Select text inside a message to quote it.';

  bool _isSelectionOrToolbarActive() {
    if (_selectedText.isNotEmpty) {
      return true;
    }
    final SelectableRegionState? region = _selectableRegionState;
    if (region != null && region.isToolbarVisible) {
      return true;
    }
    if (_selectionToolbarKey.currentContext != null) {
      return true;
    }
    return false;
  }

  void _clearSelectionOnScroll() {
    final SelectableRegionState? region = _selectableRegionState;
    if (region != null && (_selectedText.isNotEmpty || region.mounted)) {
      if (_selectedText.isNotEmpty) {
        _selectedText = '';
        region.clearSelection();
      }
      region.hideToolbar();
    }
  }

  /// Resolves the message a selection toolbar belongs to.
  ///
  /// The bubble whose rendered bounds contain [anchor] wins; if the anchor lies outside every
  /// mounted bubble (keyboard-driven selection), the first message whose content contains the
  /// selected text is used. Returns `null` when no message can be attributed.
  _QuoteTarget? _resolveQuoteTarget(Offset anchor, int baseMessageIndex) {
    for (int index = 0; index < widget.messages.length; index++) {
      final ChatMessage message = widget.messages[index];
      final BuildContext? ctx = _messageKeys[message.id]?.currentContext;
      final RenderObject? renderObject = ctx?.findRenderObject();
      if (renderObject is! RenderBox || !renderObject.hasSize) continue;
      final Rect bounds =
          renderObject.localToGlobal(Offset.zero) & renderObject.size;
      if (bounds.contains(anchor)) {
        return _QuoteTarget(message, baseMessageIndex + index + 1);
      }
    }
    final String needle = _selectedText.trim();
    if (needle.isEmpty) return null;
    final String normalizedNeedle =
        needle.replaceAll(RegExp(r'\s+'), ' ').toLowerCase();
    for (int index = 0; index < widget.messages.length; index++) {
      final ChatMessage message = widget.messages[index];
      if (_messageContainsSelectedText(message, needle, normalizedNeedle)) {
        return _QuoteTarget(message, baseMessageIndex + index + 1);
      }
    }
    if (widget.messages.isNotEmpty) {
      int bestIndex = widget.messages.length - 1;
      double bestDistance = double.infinity;
      for (int index = 0; index < widget.messages.length; index++) {
        final BuildContext? ctx =
            _messageKeys[widget.messages[index].id]?.currentContext;
        final RenderObject? renderObject = ctx?.findRenderObject();
        if (renderObject is! RenderBox || !renderObject.hasSize) continue;
        final Rect bounds =
            renderObject.localToGlobal(Offset.zero) & renderObject.size;
        final double dy = anchor.dy < bounds.top
            ? bounds.top - anchor.dy
            : (anchor.dy > bounds.bottom ? anchor.dy - bounds.bottom : 0.0);
        if (dy < bestDistance) {
          bestDistance = dy;
          bestIndex = index;
        }
      }
      return _QuoteTarget(
        widget.messages[bestIndex],
        baseMessageIndex + bestIndex + 1,
      );
    }
    return null;
  }

  static bool _messageContainsSelectedText(
    ChatMessage message,
    String rawNeedle,
    String normalizedNeedle,
  ) {
    if (message.content.contains(rawNeedle) ||
        message.reasoning.text.contains(rawNeedle)) {
      return true;
    }
    for (final tool in message.tools) {
      if (tool.rawArgs.contains(rawNeedle) ||
          (tool.resultPreview?.contains(rawNeedle) ?? false)) {
        return true;
      }
    }
    final String strippedContent = message.content
        .replaceAll(RegExp(r'[*_`#>~]+'), '')
        .replaceAll(RegExp(r'\s+'), ' ')
        .toLowerCase();
    if (strippedContent.contains(normalizedNeedle)) {
      return true;
    }
    final String strippedReasoning = message.reasoning.text
        .replaceAll(RegExp(r'[*_`#>~]+'), '')
        .replaceAll(RegExp(r'\s+'), ' ')
        .toLowerCase();
    return strippedReasoning.contains(normalizedNeedle);
  }

  void _quoteSelection(
    BuildContext menuContext,
    _QuoteTarget? target,
    String selectedText,
  ) {
    if (target == null) {
      NotificationCoordinator.notifyFromSnackBar(
        menuContext,
        const SnackBar(content: Text(_kQuoteSelectionNeedsMessage)),
      );
      return;
    }
    ref.read(composerProvider.notifier).insertTrajectoryQuote(
          TrajectoryQuoteLink.fromSelection(
            messageId: target.message.id,
            selectedText: selectedText,
            turnNumber: target.turnNumber,
            roleName: target.message.role.displayName,
          ),
        );
  }

  void _commentSelection(
    BuildContext hostContext,
    _QuoteTarget? target,
    String selectedText,
  ) {
    if (!mounted) return;
    final String sourceLabel = target != null
        ? 'Turn #${target.turnNumber}'
        : SelectionCommentConstants.defaultMarkdownLabel;
    final String? fullSource = target?.message.content;
    unawaited(
      FlmCommentableSelectionArea.showSelectionCommentDialog(
        hostContext,
        sourceLabel: sourceLabel,
        selectedText: selectedText,
        fullSourceText: fullSource,
      ),
    );
  }

  Future<void> _scrollToLastHumanPrompt() async {
    final int lastUserIdx =
        widget.messages.lastIndexWhere((m) => m.role.isUser);
    if (lastUserIdx < 0) return;

    final String msgId = widget.messages[lastUserIdx].id;
    final GlobalKey? key = _messageKeys[msgId];
    if (key?.currentContext != null) {
      await Scrollable.ensureVisible(
        key!.currentContext!,
        duration: const Duration(milliseconds: 180),
        curve: Curves.easeOutCubic,
        alignment: 0.02,
      );
      return;
    }

    if (!widget.scrollController.hasClients) return;
    final double maxScroll = widget.scrollController.position.maxScrollExtent;
    final double fraction = widget.messages.length > 1
        ? lastUserIdx / (widget.messages.length - 1)
        : 0.0;
    final double targetOffset = (maxScroll * fraction).clamp(0.0, maxScroll);
    await widget.scrollController.animateTo(
      targetOffset,
      duration: const Duration(milliseconds: 160),
      curve: Curves.easeOutCubic,
    );
    if (key?.currentContext != null) {
      await Scrollable.ensureVisible(
        key!.currentContext!,
        duration: const Duration(milliseconds: 100),
        curve: Curves.easeOutCubic,
        alignment: 0.02,
      );
    }
  }

  Widget _buildFloatingJumpPills(
    BuildContext context, {
    required bool hasHumanPrompt,
  }) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    return Material(
      elevation: 2.0,
      color: colors.surfaceContainerHigh.withValues(alpha: 0.96),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        side: BorderSide(
          color: colors.outlineVariant,
        ),
      ),
      clipBehavior: Clip.antiAlias,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          if (hasHumanPrompt) ...<Widget>[
            InkWell(
              key: const Key('jump_to_last_prompt_button'),
              onTap: _scrollToLastHumanPrompt,
              child: Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingSmall + 2,
                  vertical: 6.0,
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    Icon(
                      Icons.arrow_upward_rounded,
                      size: 13.0,
                      color: colors.primary,
                    ),
                    const SizedBox(width: 4.0),
                    Text(
                      StringConstants.jumpToLastPrompt,
                      style: theme.textTheme.labelSmall
                          ?.copyWith(fontWeight: FontWeight.w600),
                    ),
                  ],
                ),
              ),
            ),
            Container(
              width: 1.0,
              height: 18.0,
              color: colors.outlineVariant,
            ),
          ],
          InkWell(
            key: const Key('jump_to_latest_button'),
            onTap: () => _scrollToBottom(forceUserJump: true),
            child: Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingSmall + 2,
                vertical: 6.0,
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Icon(
                    Icons.arrow_downward,
                    size: 13.0,
                    color: colors.primary,
                  ),
                  const SizedBox(width: 4.0),
                  Text(
                    StringConstants.jumpToLatest,
                    style: theme.textTheme.labelSmall
                        ?.copyWith(fontWeight: FontWeight.w600),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
