import 'dart:async';

import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/widgets/flm_commentable_selection_area.dart';
import '../../../core/widgets/separated_selection_scope.dart';
import '../../chat/providers/chat_provider.dart';
import '../../composer/models/line_review_comment.dart';
import '../../composer/providers/composer_provider.dart';
import '../models/tool_execution.dart';
import 'interactive_file_diff_modal/file_inspection_lines.dart';

export 'interactive_file_diff_modal/file_inspection_lines.dart'
    show FileInspection, FileToolInspectionMetadata, InspectedFileLine;

part 'interactive_file_diff_modal_parts.dart';

/// Filter mode inside [InteractiveFileDiffModal].
enum FileInspectorFilterMode {
  allLines(label: StringConstants.fileFilterAllLines, compactLabel: 'All'),
  diffOnly(
    label: StringConstants.fileFilterDiffOnly,
    compactLabel: 'Diff (+ / -)',
  ),
  cleanFile(
    label: StringConstants.fileFilterCleanFile,
    compactLabel: StringConstants.fileFilterCleanFile,
  );

  const FileInspectorFilterMode({
    required this.label,
    required this.compactLabel,
  });
  final String label;
  final String compactLabel;
}

/// Interactive modal dialog/sheet displaying syntax-highlighted file contents,
/// highlighted agent diffs (`+` / `-`), and tap-any-line inline commenting linked
/// into the user's next reply (`(filename, line)`).
///
/// Content comes exclusively from a typed [FileInspection]; when a tool call
/// carries no file view/diff visualization the modal renders the inspection's
/// explicit empty state instead of synthesized code.
class InteractiveFileDiffModal extends ConsumerStatefulWidget {
  final FileInspection inspection;
  final int? initialFocusLine;

  /// Callback to revert this file's changes on disk (`restore_paths`).
  final FutureOr<void> Function(String filePath)? onRevert;

  const InteractiveFileDiffModal({
    super.key,
    required this.inspection,
    this.initialFocusLine,
    this.onRevert,
  });

  /// Empty-state widget key (asserted by tests).
  static const Key emptyStateKey = Key('interactive_file_diff_modal_empty');

  /// Revert button key (asserted by tests).
  static const Key revertButtonKey = Key('interactive_file_diff_revert_button');

  /// Opens the interactive syntax-highlighted file & diff modal for a [ToolExecution].
  static Future<void> showForTool(
    BuildContext context, {
    required ToolExecution tool,
    FutureOr<void> Function(String filePath)? onRevert,
  }) {
    final FileInspection inspection = FileInspection.fromTool(tool);
    return ModalGate.show<void>(
      context: context,
      builder: (BuildContext ctx) =>
          InteractiveFileDiffModal(inspection: inspection, onRevert: onRevert),
    );
  }

  /// Opens the interactive modal focused on a specific [LineReviewComment].
  static Future<void> showForComment(
    BuildContext context, {
    required LineReviewComment comment,
    FutureOr<void> Function(String filePath)? onRevert,
  }) {
    final FileInspection inspection = FileInspection.fromComment(comment);
    return ModalGate.show<void>(
      context: context,
      builder: (BuildContext ctx) => InteractiveFileDiffModal(
        inspection: inspection,
        initialFocusLine: comment.lineNumber,
        onRevert: onRevert,
      ),
    );
  }

  @override
  ConsumerState<InteractiveFileDiffModal> createState() =>
      _InteractiveFileDiffModalState();
}

class _InteractiveFileDiffModalState
    extends ConsumerState<InteractiveFileDiffModal> {
  FileInspectorFilterMode _filterMode = FileInspectorFilterMode.allLines;
  String? _activeCommentRowId;
  final TextEditingController _commentController = TextEditingController();

  @override
  void initState() {
    super.initState();
    final int? focusLine = widget.initialFocusLine;
    if (focusLine != null) {
      for (final InspectedFileLine line in widget.inspection.lines) {
        if (line.lineNumber == focusLine) {
          _activeCommentRowId = line.rowId;
          break;
        }
      }
    }
  }

  @override
  void dispose() {
    _commentController.dispose();
    super.dispose();
  }

  String get _filePath => widget.inspection.title;

  String get _basename {
    final String normalized = _filePath.replaceAll('\\', '/');
    final int idx = normalized.lastIndexOf('/');
    return idx >= 0 ? normalized.substring(idx + 1) : normalized;
  }

  void _handleLineTap(InspectedFileLine line) {
    setState(() {
      if (_activeCommentRowId == line.rowId) {
        _activeCommentRowId = null;
      } else {
        _activeCommentRowId = line.rowId;
        _commentController.clear();
      }
    });
  }

  void _submitLineComment(InspectedFileLine line) {
    final String text = _commentController.text.trim();
    if (text.isEmpty) return;

    final LineReviewComment comment = LineReviewComment(
      id: 'lrc_${_filePath.hashCode}_${line.rowId}_${DateTime.now().microsecondsSinceEpoch}',
      filePath: _filePath,
      lineNumber: line.lineNumber,
      lineContent: line.prefixedText,
      comment: text,
      isDiffAddition: line.isAddition,
      isDiffDeletion: line.isDeletion,
      fullFileSource: FileInspection.encodeSnapshot(widget.inspection.lines),
    );
    ref.read(composerProvider.notifier).addLineComment(comment);
    setState(() {
      _activeCommentRowId = null;
      _commentController.clear();
    });
  }

  bool _isReverting = false;

  Future<void> _handleRevert() async {
    final onRevert = widget.onRevert;
    if (!widget.inspection.canRevert || onRevert == null) return;
    setState(() => _isReverting = true);
    final String? priorChatError = ref.read(chatProvider).errorMessage;
    try {
      await onRevert(_filePath);
      final String? nextChatError = ref.read(chatProvider).errorMessage;
      if (nextChatError != null && nextChatError != priorChatError) {
        throw StateError(nextChatError);
      }
      if (mounted) {
        NotificationCoordinator.notifyFromSnackBar(
          context,
          SnackBar(content: Text('Reverted $_basename')),
        );
      }
    } catch (err, stackTrace) {
      debugPrint(
        '[InteractiveFileDiffModal] Failed to revert $_basename: $err\n$stackTrace',
      );
      if (mounted) {
        NotificationCoordinator.notifyFromSnackBar(
          context,
          SnackBar(content: Text('Failed to revert $_basename: $err')),
        );
      }
    } finally {
      if (mounted) {
        setState(() => _isReverting = false);
      }
    }
  }

  /// Comments anchored to [line]: same number and same side of the diff, so a
  /// removed line 3 and an added line 3 never share comments.
  List<LineReviewComment> _commentsFor(
    List<LineReviewComment> comments,
    InspectedFileLine line,
  ) {
    return comments
        .where(
          (LineReviewComment c) =>
              c.lineNumber == line.lineNumber &&
              c.isDiffDeletion == line.isDeletion,
        )
        .toList();
  }

  Widget _buildEmptyState(ThemeData theme) {
    return Center(
      key: InteractiveFileDiffModal.emptyStateKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(Icons.info_outline, color: theme.colorScheme.onSurfaceVariant),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Text(
              widget.inspection.emptyStateMessage,
              textAlign: TextAlign.center,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Future<void> _handleCopyVisibleLines(
    List<InspectedFileLine> visibleLines,
  ) async {
    final String text = visibleLines
        .map((InspectedFileLine l) =>
            _filterMode == FileInspectorFilterMode.cleanFile
                ? l.text
                : l.prefixedText)
        .join('\n');
    await Clipboard.setData(ClipboardData(text: text));
    if (mounted) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text('Copied $_basename to clipboard'),
          duration: const Duration(milliseconds: 1400),
        ),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final composerComments = ref
        .watch(composerProvider)
        .lineComments
        .where((c) => LineReviewComment.matchesFilePath(
              c.filePath,
              _filePath,
              _basename,
            ))
        .toList(growable: false);

    final visibleLines = widget.inspection.lines.where((l) {
      switch (_filterMode) {
        case FileInspectorFilterMode.allLines:
          return true;
        case FileInspectorFilterMode.diffOnly:
          return l.isAddition || l.isDeletion;
        case FileInspectorFilterMode.cleanFile:
          return !l.isDeletion;
      }
    }).toList(growable: false);

    return Dialog(
      key: const Key('interactive_file_diff_modal'),
      insetPadding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 920, maxHeight: 720),
        child: Padding(
          padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              _InteractiveDiffHeader(
                filePath: _filePath,
                basename: _basename,
                addedCount: widget.inspection.addedCount,
                removedCount: widget.inspection.removedCount,
                isReverting: _isReverting,
                onCopy: visibleLines.isNotEmpty
                    ? () => _handleCopyVisibleLines(visibleLines)
                    : null,
                onRevert: widget.inspection.canRevert && widget.onRevert != null
                    ? _handleRevert
                    : null,
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              if (!widget.inspection.isEmpty) ...<Widget>[
                _InteractiveFilterChipsBar(
                  filterMode: _filterMode,
                  onSelected: (mode) => setState(() => _filterMode = mode),
                ),
                const SizedBox(height: LayoutConstants.spacingSmall),
              ],
              Flexible(
                fit: visibleLines.length <= 24 ? FlexFit.loose : FlexFit.tight,
                child: DecoratedBox(
                  decoration: BoxDecoration(
                    color: theme.colorScheme.surfaceContainerLowest,
                    borderRadius: BorderRadius.circular(
                      LayoutConstants.radiusMedium,
                    ),
                    border: Border.all(
                      color: theme.colorScheme.outlineVariant.withValues(
                        alpha: ThemeConstants.borderOpacitySubtle,
                      ),
                    ),
                  ),
                  child: widget.inspection.isEmpty
                      ? _buildEmptyState(theme)
                      : FlmCommentableSelectionArea(
                          sourceLabel: _filePath,
                          fullSourceText: widget.inspection.lines
                              .map((InspectedFileLine l) => l.text)
                              .join('\n'),
                          isWorkspaceFile: true,
                          lineNumberResolver: (String sel) {
                            final String first =
                                sel.trim().split('\n').first.trim();
                            if (first.isNotEmpty) {
                              for (final InspectedFileLine l in visibleLines) {
                                if (l.text.contains(first)) {
                                  return l.lineNumberAfter ??
                                      l.lineNumberBefore ??
                                      1;
                                }
                              }
                            }
                            return 1;
                          },
                          forceOwnSelectionArea: true,
                          child: SeparatedSelectionScope(
                            separator: '\n',
                            isScrollableListRoot: true,
                            child: ListView.builder(
                              shrinkWrap: visibleLines.length <= 24,
                              itemCount: visibleLines.length,
                              itemBuilder: (context, index) {
                                final line = visibleLines[index];
                                final existingComments = _commentsFor(
                                  composerComments,
                                  line,
                                );
                                final isCommenting =
                                    _activeCommentRowId == line.rowId;

                                return SeparatedSelectionScope(
                                  separator: '\n',
                                  child: _InteractiveLineRow(
                                    line: line,
                                    basename: _basename,
                                    isCommenting: isCommenting,
                                    existingComments: existingComments,
                                    commentController: _commentController,
                                    onLineTap: () => _handleLineTap(line),
                                    onSubmitComment: () =>
                                        _submitLineComment(line),
                                    onRemoveComment: (commentId) => ref
                                        .read(composerProvider.notifier)
                                        .removeLineComment(commentId),
                                  ),
                                );
                              },
                            ),
                          ),
                        ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
