import 'package:ferrislm_app/src/core/constants/chat_screen_constants.dart';
import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:ferrislm_app/src/core/widgets/flm_commentable_selection_area.dart';
import 'package:ferrislm_app/src/features/composer/models/composer_drop_payload.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

/// Floating selection overview toolbar displayed when marking text in a trajectory turn.
///
/// Provides selection metrics (word/character count), a prominent **Quote Trajectory**
/// action that inserts a canonical `[“...”](trajectory://...)` link into the prompt
/// composer, **Comment**, and standard actions (**Copy**, **Search Web**, **Select All**).
class TrajectorySelectionToolbar extends StatelessWidget {
  final SelectableRegionState selectableRegionState;
  final String selectedText;
  final VoidCallback onQuoteSelection;
  final VoidCallback? onCommentSelection;
  final ValueChanged<String>? onSearchWeb;
  final String webSearchBaseUrl;
  final String? messageId;
  final int? turnNumber;
  final String? roleName;

  /// Default privacy-preserving search URL prefix when no custom endpoint is provided.
  static const String defaultWebSearchBaseUrl = 'https://duckduckgo.com/?q=';

  /// Optional placeholder token supported inside a custom [webSearchBaseUrl] template.
  static const String webSearchQueryPlaceholder = '{query}';

  static const double _toolbarElevation = 6.0;
  static const double _buttonHorizontalPadding = LayoutConstants.spacingCompact;
  static const double _buttonVerticalPadding = LayoutConstants.spacingFine;
  static const double _iconSize = LayoutConstants.iconSizeMini;

  const TrajectorySelectionToolbar({
    super.key,
    required this.selectableRegionState,
    required this.selectedText,
    required this.onQuoteSelection,
    this.onCommentSelection,
    this.onSearchWeb,
    this.webSearchBaseUrl = defaultWebSearchBaseUrl,
    this.messageId,
    this.turnNumber,
    this.roleName,
  });

  static int countWords(String input) {
    final trimmed = input.trim();
    if (trimmed.isEmpty) {
      return 0;
    }
    return trimmed.split(RegExp(r'\s+')).length;
  }

  static String buildWebSearchUrl(
    String query, {
    String baseUrl = defaultWebSearchBaseUrl,
  }) {
    final String effectiveBase =
        baseUrl.trim().isEmpty ? defaultWebSearchBaseUrl : baseUrl.trim();
    final String encoded = Uri.encodeQueryComponent(query.trim());
    if (effectiveBase.contains(webSearchQueryPlaceholder)) {
      return effectiveBase.replaceAll(webSearchQueryPlaceholder, encoded);
    }
    return '$effectiveBase$encoded';
  }

  void _handleWebSearch(BuildContext context, String query) {
    if (query.trim().isEmpty) {
      return;
    }
    final url = buildWebSearchUrl(query, baseUrl: webSearchBaseUrl);
    Clipboard.setData(ClipboardData(text: url));
    final ValueChanged<String>? searchHandler = onSearchWeb;
    searchHandler?.call(url);
    final String noticeText = searchHandler == null
        ? ChatScreenConstants.copiedSearchLinkNotice(query.trim())
        : '${ToolActionConstants.webSearchReadyPrefix}${query.trim()}';
    final messenger = ScaffoldMessenger.maybeOf(context);
    NotificationCoordinator.notifyMessenger(
      messenger,
      SnackBar(
        content: Text(noticeText),
        duration: ThemeConstants.snackBarDisplayDuration,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final trimmed = selectedText.trim();
    final wordCount = countWords(trimmed);
    final charCount = trimmed.length;
    final anchors = selectableRegionState.contextMenuAnchors;

    return TextSelectionToolbar(
      anchorAbove: anchors.primaryAnchor,
      anchorBelow: anchors.secondaryAnchor ?? anchors.primaryAnchor,
      toolbarBuilder: (toolbarContext, child) =>
          _buildToolbarShell(theme, wordCount, charCount, child),
      children: <Widget>[
        Draggable<SelectedTextDropPayload>(
          data: _dropPayload,
          feedback: _buildDragFeedbackPill(theme),
          child: _buildActionItem(
            context: context,
            buttonKey: const Key('quote_trajectory_selection_btn'),
            icon: Icons.format_quote_rounded,
            label: ToolActionConstants.quoteTrajectoryAction,
            isPrimary: true,
            onPressed: () {
              onQuoteSelection();
              selectableRegionState.hideToolbar();
            },
          ),
        ),
        if (onCommentSelection != null)
          _buildActionItem(
            context: context,
            buttonKey: const Key('comment_trajectory_selection_btn'),
            icon: Icons.add_comment_outlined,
            label: SelectionCommentConstants.commentActionLabel,
            onPressed: () {
              selectableRegionState.hideToolbar();
              onCommentSelection!();
            },
          ),
        _buildActionItem(
          context: context,
          buttonKey: const Key('copy_selection_btn'),
          icon: Icons.copy_rounded,
          label: ToolActionConstants.copySelectionAction,
          onPressed: () {
            selectableRegionState.copySelection(SelectionChangedCause.toolbar);
            if (trimmed.isNotEmpty) {
              Clipboard.setData(ClipboardData(text: selectedText));
            }
            selectableRegionState.hideToolbar();
          },
        ),
        _buildActionItem(
          context: context,
          buttonKey: const Key('search_web_selection_btn'),
          icon: onSearchWeb == null
              ? Icons.link_rounded
              : Icons.travel_explore_rounded,
          label: onSearchWeb == null
              ? ChatScreenConstants.copySearchLinkAction
              : ToolActionConstants.searchWebAction,
          onPressed: () {
            selectableRegionState.hideToolbar();
            _handleWebSearch(context, trimmed);
          },
        ),
        _buildActionItem(
          context: context,
          buttonKey: const Key('select_all_selection_btn'),
          icon: Icons.select_all_rounded,
          label: ToolActionConstants.selectAllAction,
          onPressed: () {
            selectableRegionState.selectAll(SelectionChangedCause.toolbar);
          },
        ),
      ],
    );
  }

  SelectedTextDropPayload get _dropPayload => SelectedTextDropPayload(
        selectedText: selectedText,
        messageId: messageId,
        turnNumber: turnNumber,
        roleName: roleName,
      );

  Widget _buildDragFeedbackPill(ThemeData theme) {
    final String normalized =
        selectedText.trim().replaceAll(RegExp(r'\s+'), ' ');
    final String preview = normalized.length <= 36
        ? normalized
        : '${normalized.substring(0, 36)}…';
    return Material(
      elevation: _toolbarElevation,
      color: Colors.transparent,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 6.0),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerHighest,
          borderRadius: BorderRadius.circular(999.0),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            const Icon(
              Icons.format_quote_rounded,
              size: 14.0,
              color: ThemeConstants.primarySeedColor,
            ),
            const SizedBox(width: 6.0),
            Text(
              '“$preview”',
              style: theme.textTheme.labelSmall?.copyWith(
                fontWeight: FontWeight.w700,
                color: theme.colorScheme.onSurface,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildToolbarShell(
    ThemeData theme,
    int wordCount,
    int charCount,
    Widget child,
  ) {
    final Widget headerBanner = Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingTiny,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest,
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            Icons.text_fields_rounded,
            size: LayoutConstants.spacingMedium,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: LayoutConstants.spacingTiny),
          Text(
            '${ToolActionConstants.selectionStatsPrefix}$wordCount ${wordCount == 1 ? ToolActionConstants.wordSingular : ToolActionConstants.wordPlural} · $charCount ${charCount == 1 ? ToolActionConstants.charSingular : ToolActionConstants.charPlural}',
            key: const Key('trajectory_selection_stats_badge'),
            style: theme.textTheme.labelSmall?.copyWith(
              fontSize: LayoutConstants.fontSizeBadgeAction,
              fontWeight: FontWeight.w600,
              color: theme.colorScheme.onSurfaceVariant,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ],
      ),
    );

    return Material(
      key: const Key('trajectory_selection_overview_toolbar'),
      elevation: _toolbarElevation,
      color: theme.colorScheme.surfaceContainerHigh,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Draggable<SelectedTextDropPayload>(
            data: _dropPayload,
            feedback: _buildDragFeedbackPill(theme),
            child: headerBanner,
          ),
          child,
        ],
      ),
    );
  }

  Widget _buildActionItem({
    required BuildContext context,
    required Key buttonKey,
    required IconData icon,
    required String label,
    required VoidCallback onPressed,
    bool isPrimary = false,
  }) {
    final theme = Theme.of(context);
    final fgColor = isPrimary
        ? ThemeConstants.primarySeedColor
        : theme.colorScheme.onSurface;

    return InkWell(
      key: buttonKey,
      onTap: onPressed,
      child: Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: _buttonHorizontalPadding,
          vertical: _buttonVerticalPadding,
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(icon, size: _iconSize, color: fgColor),
            const SizedBox(width: 5.0),
            Text(
              label,
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: LayoutConstants.fontSizeMonospaceSmall,
                fontWeight: isPrimary ? FontWeight.w700 : FontWeight.w500,
                color: fgColor,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
