import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../features/composer/models/line_review_comment.dart';
import '../../features/composer/models/trajectory_quote_link.dart';
import '../../features/composer/models/trajectory_ref.dart';
import '../../features/composer/providers/composer_provider.dart';
import '../constants/layout_constants.dart';
import '../constants/string_constants.dart';
import '../constants/theme_constants.dart';
import '../notifications/modal_gate.dart';
import '../notifications/notification_coordinator.dart';

/// Centralized keys, durations, and labels for [FlmCommentableSelectionArea],
/// copy actions, and inline line-comment dialogs.
@immutable
abstract final class SelectionCommentConstants {
  static const String copyActionLabel = 'Copy';
  static const String commentActionLabel = 'Comment';
  static const String quoteActionLabel = 'Quote';
  static const String commentDialogTitlePrefix = 'Comment on ';
  static const String commentInputHint =
      'Add a review comment or question for the agent...';
  static const String addToChatLabel = 'Add to Chat';
  static const String blankLinePlaceholder = '(blank line)';
  static const String defaultMarkdownLabel = 'Markdown';
  static const String defaultCsvLabel = 'data.csv';
  static const String defaultDiffLabel = 'diff';
  static const String defaultSourceLabel = 'source';
  static const String terminalLabelPrefix = 'terminal:';
  static const String copyJsonTooltip = 'Copy JSON';
  static const String copySourceTooltip = 'Copy source';
  static const String copyTableTooltip = 'Copy table';
  static const String copiedConsoleOutputNotice =
      'Copied console output to clipboard';
  static const String copiedTableDataNotice = 'Copied table data to clipboard';
  static const String copiedJsonNotice = 'Copied JSON to clipboard';
  static const String copiedSourceNotice = 'Copied source to clipboard';
  static const String copiedCodeBlockNotice = 'Copied code block to clipboard';

  static const Duration copyNoticeDuration = Duration(milliseconds: 1400);
  static const Duration quoteNoticeDuration = Duration(milliseconds: 1600);
  static const Duration commentNoticeDuration = Duration(milliseconds: 1800);

  static const Key commentDialogKey = Key('selection_comment_dialog');
  static const Key commentDialogInputKey = Key('selection_comment_input');
  static const Key commentDialogSubmitKey = Key('selection_comment_submit');

  static String quotedNotice(String label) => 'Quoted $label in composer';
  static String commentedNotice(String label, int lineNumber) =>
      'Added comment on $label:$lineNumber to chat';
}

/// Reusable [SelectionArea] wrapper that preserves native Copy / Select All while
/// adding **Quote** and **Comment** actions to the selection context menu so any
/// highlighted text across files, diffs, Studio artifacts, terminals, and modals
/// can be quoted or commented into [composerProvider].
class FlmCommentableSelectionArea extends StatefulWidget {
  final Widget child;
  final String sourceLabel;
  final String? fullSourceText;
  final int Function(String selectedText)? lineNumberResolver;
  final String? messageId;
  final int? turnNumber;
  final String? roleName;
  final bool isWorkspaceFile;
  final bool forceOwnSelectionArea;

  const FlmCommentableSelectionArea({
    super.key,
    required this.child,
    required this.sourceLabel,
    this.fullSourceText,
    this.lineNumberResolver,
    this.messageId,
    this.turnNumber,
    this.roleName,
    this.isWorkspaceFile = false,
    this.forceOwnSelectionArea = false,
  });

  /// Resolves the 1-based line number of [selectedText] inside [fullSourceText],
  /// returning `1` when [fullSourceText] is absent or no exact/first-line match exists.
  static int resolveLineNumber(String? fullSourceText, String selectedText) {
    if (fullSourceText == null || fullSourceText.isEmpty) {
      return 1;
    }
    final String normalizedSource =
        fullSourceText.replaceAll('\r\n', '\n').replaceAll('\r', '\n');
    final String trimmed =
        selectedText.trim().replaceAll('\r\n', '\n').replaceAll('\r', '\n');
    if (trimmed.isEmpty) {
      return 1;
    }
    int idx = normalizedSource.indexOf(trimmed);
    if (idx < 0) {
      final String firstLine = trimmed.split('\n').first.trim();
      if (firstLine.isNotEmpty) {
        idx = normalizedSource.indexOf(firstLine);
      }
    }
    if (idx < 0) {
      return 1;
    }
    int lineNumber = 1;
    for (int i = 0; i < idx; i++) {
      if (normalizedSource.codeUnitAt(i) == 0x0A) {
        lineNumber++;
      }
    }
    return lineNumber;
  }

  /// Safely resolves the active Riverpod [ProviderContainer] for [context], returning
  /// `null` when rendered inside a standalone widget test without a [ProviderScope].
  static ProviderContainer? maybeContainerOf(BuildContext context) {
    try {
      return ProviderScope.containerOf(context, listen: false);
    } on StateError catch (err) {
      debugPrint(
        '[FlmCommentableSelectionArea] Standalone render without ProviderScope: $err',
      );
      return null;
    }
  }

  /// Anchors a [LineReviewComment] directly into [composerProvider] when a
  /// [ProviderScope] is mounted in [context]. Returns true if attached.
  static bool tryAttachLineComment(
    BuildContext context, {
    required String filePath,
    required int lineNumber,
    required String lineContent,
    required String commentText,
    bool isDiffAddition = false,
    bool isDiffDeletion = false,
    String? fullFileSource,
    bool showSnackBar = true,
  }) {
    final String trimmed = commentText.trim();
    if (trimmed.isEmpty) {
      return false;
    }
    final ProviderContainer? container = maybeContainerOf(context);
    if (container == null) {
      return false;
    }
    final LineReviewComment comment = LineReviewComment(
      id: 'sel_comment_${filePath.hashCode}_${lineNumber}_${DateTime.now().microsecondsSinceEpoch}',
      filePath: filePath,
      lineNumber: lineNumber < 1 ? 1 : lineNumber,
      lineContent: lineContent,
      comment: trimmed,
      isDiffAddition: isDiffAddition,
      isDiffDeletion: isDiffDeletion,
      fullFileSource: fullFileSource,
    );
    container.read(composerProvider.notifier).addLineComment(comment);
    if (showSnackBar && context.mounted) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text(
            SelectionCommentConstants.commentedNotice(
              comment.basename,
              comment.lineNumber,
            ),
          ),
          duration: SelectionCommentConstants.commentNoticeDuration,
        ),
      );
    }
    return true;
  }

  /// Quotes [selectedText] into [composerProvider] as a [TrajectoryQuoteLink] (when
  /// [messageId] is provided or [isWorkspaceFile] is false) or a [TrajectoryRef.workspaceFile] chip.
  static bool tryQuoteSelection(
    BuildContext context, {
    required String sourceLabel,
    required String selectedText,
    String? fullSourceText,
    int Function(String selectedText)? lineNumberResolver,
    String? messageId,
    int? turnNumber,
    String? roleName,
    bool isWorkspaceFile = false,
    bool showSnackBar = true,
  }) {
    final String trimmed = selectedText.trim();
    if (trimmed.isEmpty) {
      return false;
    }
    final ProviderContainer? container = maybeContainerOf(context);
    if (container == null) {
      return false;
    }
    final ComposerNotifier notifier = container.read(composerProvider.notifier);
    if (messageId != null && messageId.trim().isNotEmpty) {
      notifier.insertTrajectoryQuote(
        TrajectoryQuoteLink.fromSelection(
          messageId: messageId,
          turnNumber: turnNumber,
          roleName: roleName ?? 'Message',
          selectedText: trimmed,
        ),
      );
    } else if (isWorkspaceFile) {
      final int startLine = lineNumberResolver != null
          ? lineNumberResolver(trimmed)
          : resolveLineNumber(fullSourceText, trimmed);
      final int lineCount = '\n'.allMatches(trimmed).length + 1;
      final int? endLine = lineCount > 1 ? startLine + lineCount - 1 : null;
      notifier.addReference(
        TrajectoryRef.workspaceFile(
          filePath: sourceLabel,
          startLine: startLine,
          endLine: endLine,
          snippet: trimmed,
        ),
      );
    } else {
      notifier.insertTrajectoryQuote(
        TrajectoryQuoteLink.fromSelection(
          messageId: sourceLabel,
          turnNumber: turnNumber,
          roleName: roleName ?? sourceLabel,
          selectedText: trimmed,
        ),
      );
    }
    if (showSnackBar && context.mounted) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text(SelectionCommentConstants.quotedNotice(sourceLabel)),
          duration: SelectionCommentConstants.quoteNoticeDuration,
        ),
      );
    }
    return true;
  }

  /// Opens the inline comment dialog for [selectedText] and attaches the result to [composerProvider].
  static Future<bool> showSelectionCommentDialog(
    BuildContext context, {
    required String sourceLabel,
    required String selectedText,
    int? lineNumber,
    int Function(String selectedText)? lineNumberResolver,
    String? fullSourceText,
    bool isDiffAddition = false,
    bool isDiffDeletion = false,
  }) async {
    final String trimmedSelection = selectedText.trim();
    if (trimmedSelection.isEmpty) {
      return false;
    }
    final int resolvedLine = lineNumber ??
        (lineNumberResolver != null
            ? lineNumberResolver(trimmedSelection)
            : resolveLineNumber(fullSourceText, trimmedSelection));
    final String? entered = await ModalGate.show<String>(
      context: context,
      builder: (BuildContext dialogContext) => _SelectionCommentDialog(
        sourceLabel: sourceLabel,
        lineNumber: resolvedLine,
        excerpt: trimmedSelection,
      ),
    );
    if (entered == null || entered.trim().isEmpty || !context.mounted) {
      return false;
    }
    return tryAttachLineComment(
      context,
      filePath: sourceLabel,
      lineNumber: resolvedLine,
      lineContent: trimmedSelection,
      commentText: entered,
      isDiffAddition: isDiffAddition,
      isDiffDeletion: isDiffDeletion,
      fullFileSource: fullSourceText,
    );
  }

  @override
  State<FlmCommentableSelectionArea> createState() =>
      _FlmCommentableSelectionAreaState();
}

class _FlmCommentableSelectionAreaState
    extends State<FlmCommentableSelectionArea> {
  String _selectedText = '';

  @override
  Widget build(BuildContext context) {
    if (!widget.forceOwnSelectionArea &&
        SelectionContainer.maybeOf(context) != null) {
      return widget.child;
    }
    return SelectionArea(
      onSelectionChanged: (selectedContent) {
        _selectedText = selectedContent?.plainText ?? '';
      },
      contextMenuBuilder: (
        BuildContext menuContext,
        SelectableRegionState selectableRegionState,
      ) {
        final List<ContextMenuButtonItem> items =
            List<ContextMenuButtonItem>.of(
          selectableRegionState.contextMenuButtonItems,
        );
        final String currentSelection = _selectedText.trim();
        final bool hasScope =
            FlmCommentableSelectionArea.maybeContainerOf(context) != null;
        if (currentSelection.isNotEmpty && hasScope) {
          final int insertIndex = items.isNotEmpty ? 1 : 0;
          items.insertAll(insertIndex, <ContextMenuButtonItem>[
            ContextMenuButtonItem(
              label: SelectionCommentConstants.quoteActionLabel,
              onPressed: () {
                selectableRegionState.hideToolbar();
                FlmCommentableSelectionArea.tryQuoteSelection(
                  context,
                  sourceLabel: widget.sourceLabel,
                  selectedText: currentSelection,
                  fullSourceText: widget.fullSourceText,
                  lineNumberResolver: widget.lineNumberResolver,
                  messageId: widget.messageId,
                  turnNumber: widget.turnNumber,
                  roleName: widget.roleName,
                  isWorkspaceFile: widget.isWorkspaceFile,
                );
              },
            ),
            ContextMenuButtonItem(
              label: SelectionCommentConstants.commentActionLabel,
              onPressed: () {
                selectableRegionState.hideToolbar();
                unawaited(
                  FlmCommentableSelectionArea.showSelectionCommentDialog(
                    context,
                    sourceLabel: widget.sourceLabel,
                    selectedText: currentSelection,
                    lineNumberResolver: widget.lineNumberResolver,
                    fullSourceText: widget.fullSourceText,
                  ),
                );
              },
            ),
          ]);
        }
        return AdaptiveTextSelectionToolbar.buttonItems(
          anchors: selectableRegionState.contextMenuAnchors,
          buttonItems: items,
        );
      },
      child: widget.child,
    );
  }
}

class _SelectionCommentDialog extends StatefulWidget {
  final String sourceLabel;
  final int lineNumber;
  final String excerpt;

  const _SelectionCommentDialog({
    required this.sourceLabel,
    required this.lineNumber,
    required this.excerpt,
  });

  @override
  State<_SelectionCommentDialog> createState() =>
      _SelectionCommentDialogState();
}

class _SelectionCommentDialogState extends State<_SelectionCommentDialog> {
  final TextEditingController _controller = TextEditingController();

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  void _submit() {
    final String note = _controller.text.trim();
    if (note.isEmpty) {
      return;
    }
    Navigator.of(context).pop(note);
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return AlertDialog(
      key: SelectionCommentConstants.commentDialogKey,
      scrollable: true,
      title: Row(
        children: <Widget>[
          Icon(
            Icons.add_comment_outlined,
            size: LayoutConstants.iconSizeMedium,
            color: theme.colorScheme.primary,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              '${SelectionCommentConstants.commentDialogTitlePrefix}${widget.sourceLabel}:${widget.lineNumber}',
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.titleSmall?.copyWith(
                fontWeight: FontWeight.w700,
              ),
            ),
          ),
        ],
      ),
      content: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 460.0),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            Container(
              padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
              decoration: BoxDecoration(
                color: theme.colorScheme.surfaceContainerHighest.withValues(
                  alpha: 0.45,
                ),
                borderRadius: BorderRadius.circular(
                  LayoutConstants.radiusSmall,
                ),
              ),
              child: Text(
                widget.excerpt,
                maxLines: 4,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.bodySmall?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: LayoutConstants.fontSizeMonospaceSmall,
                ),
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            TextField(
              key: SelectionCommentConstants.commentDialogInputKey,
              controller: _controller,
              autofocus: true,
              minLines: 1,
              maxLines: 4,
              decoration: const InputDecoration(
                hintText: SelectionCommentConstants.commentInputHint,
              ),
              onSubmitted: (_) => _submit(),
            ),
          ],
        ),
      ),
      actions: <Widget>[
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(StringConstants.cancel),
        ),
        FilledButton(
          key: SelectionCommentConstants.commentDialogSubmitKey,
          onPressed: _submit,
          child: const Text(SelectionCommentConstants.addToChatLabel),
        ),
      ],
    );
  }
}
