import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/review_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/widgets/flm_commentable_selection_area.dart';
import 'package:ferrislm_app/src/core/widgets/separated_selection_scope.dart';
import 'package:ferrislm_app/src/core/widgets/ui_search_bar.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../composer/models/line_review_comment.dart';
import '../composer/providers/composer_provider.dart';
import 'diff_comment_dialog.dart';
import 'diff_hunk_card.dart';
import 'diff_view_components.dart';
import 'review_models.dart';

export 'diff_comment_dialog.dart';
export 'diff_hunk_card.dart';
export 'diff_view_components.dart';

/// Interactive unified or split-column code diff viewer with line filtering,
/// hunk reverting, and inline line-level commenting.
class DiffView extends StatefulWidget {
  final FileChangeSet changeSet;
  final ValueChanged<DiffHunk>? onRevertHunk;
  final void Function(DiffLine, String)? onAddComment;

  const DiffView({
    super.key,
    required this.changeSet,
    this.onRevertHunk,
    this.onAddComment,
  });

  @override
  State<DiffView> createState() => _DiffViewState();
}

class _DiffViewState extends State<DiffView> {
  String _searchQuery = '';

  List<DiffHunk> _filteredHunks() {
    final q = _searchQuery.trim().toLowerCase();
    if (q.isEmpty) return widget.changeSet.hunks;
    final out = <DiffHunk>[];
    for (final hunk in widget.changeSet.hunks) {
      if (hunk.header.toLowerCase().contains(q)) {
        out.add(hunk);
        continue;
      }
      final matchingLines = hunk.lines
          .where((l) => l.text.toLowerCase().contains(q))
          .toList(growable: false);
      if (matchingLines.isNotEmpty) {
        out.add(DiffHunk(header: hunk.header, lines: matchingLines));
      }
    }
    return out;
  }

  Future<void> _handleLineComment(DiffLine line) async {
    final result = await showDiffAddCommentDialog(
      context: context,
      line: line,
    );
    if (!mounted) return;
    if (result != null && result.isNotEmpty) {
      widget.onAddComment?.call(line, result);
    }
  }

  static int _resolveHunkLineNumber(
    List<DiffHunk> hunks,
    String selectedText,
  ) {
    final String firstLine = selectedText.trim().split('\n').first.trim();
    if (firstLine.isEmpty) return 1;
    for (final DiffHunk h in hunks) {
      for (final DiffLine l in h.lines) {
        if (l.text.contains(firstLine)) {
          return l.newLineNumber ?? l.oldLineNumber ?? 1;
        }
      }
    }
    return 1;
  }

  FileChangeSet _mergeComposerComments(
    FileChangeSet base,
    List<LineReviewComment> composerComments,
  ) {
    if (composerComments.isEmpty) {
      return base;
    }
    final String normalizedPath =
        LineReviewComment.normalizePathForMatch(base.filePath);
    final int slashIdx = normalizedPath.lastIndexOf('/');
    final String basename =
        slashIdx >= 0 ? normalizedPath.substring(slashIdx + 1) : normalizedPath;
    final List<ReviewCommentModel> merged =
        List<ReviewCommentModel>.from(base.comments);
    bool addedAny = false;
    for (final LineReviewComment c in composerComments) {
      if (!LineReviewComment.matchesFilePath(
        c.filePath,
        base.filePath,
        basename,
      )) {
        continue;
      }
      final bool duplicate = merged.any(
        (ReviewCommentModel m) =>
            m.id == c.id ||
            (m.lineNumber == c.lineNumber &&
                m.isDeletion == c.isDiffDeletion &&
                m.text == c.comment),
      );
      if (!duplicate) {
        merged.add(
          ReviewCommentModel(
            id: c.id,
            lineNumber: c.lineNumber,
            text: c.comment,
            isDeletion: c.isDiffDeletion,
          ),
        );
        addedAny = true;
      }
    }
    return addedAny ? base.copyWith(comments: merged) : base;
  }

  Widget _buildBodyWithChangeSet(
    BuildContext context,
    ThemeData theme,
    FileChangeSet effectiveChangeSet,
  ) {
    final filteredHunks = _filteredHunks();
    final String diffPlainSource = filteredHunks
        .expand((DiffHunk h) => h.lines.map((DiffLine l) => l.text))
        .join('\n');

    return Material(
      color: theme.colorScheme.surface,
      child: LayoutBuilder(
        builder: (context, constraints) {
          final isSplit =
              constraints.maxWidth >= ReviewConstants.splitViewBreakpoint;
          final isCompact =
              constraints.maxWidth < LayoutConstants.phoneBreakpoint ||
                  MediaQuery.sizeOf(context).width <
                      LayoutConstants.phoneBreakpoint;

          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              DiffFileHeaderBar(changeSet: effectiveChangeSet),
              Padding(
                padding: const EdgeInsets.fromLTRB(
                  LayoutConstants.spacingSmall,
                  LayoutConstants.spacingSmall,
                  LayoutConstants.spacingSmall,
                  LayoutConstants.spacingTiny,
                ),
                child: UiSearchBar(
                  searchFieldKey: ReviewConstants.diffSearchFieldKey,
                  clearButtonKey: ReviewConstants.diffSearchClearButtonKey,
                  hintText: isCompact
                      ? ReviewConstants.compactDiffSearchHint
                      : StringConstants.searchDiffLinesPlaceholder,
                  query: _searchQuery,
                  matchCount: filteredHunks.length,
                  totalCount: effectiveChangeSet.hunks.length,
                  onQueryChanged: (v) => setState(() => _searchQuery = v),
                ),
              ),
              Expanded(
                child: filteredHunks.isEmpty
                    ? const Center(
                        child: Text(StringConstants.searchNoMatchingItems),
                      )
                    : FlmCommentableSelectionArea(
                        sourceLabel: effectiveChangeSet.filePath,
                        fullSourceText: diffPlainSource,
                        isWorkspaceFile: true,
                        lineNumberResolver: (String sel) =>
                            _resolveHunkLineNumber(filteredHunks, sel),
                        child: SeparatedSelectionScope(
                          separator: '\n',
                          isScrollableListRoot: true,
                          child: ListView.builder(
                            itemCount: filteredHunks.length,
                            itemBuilder: (context, index) {
                              final hunk = filteredHunks[index];
                              return SeparatedSelectionScope(
                                separator: '\n',
                                child: DiffHunkCard(
                                  hunk: hunk,
                                  changeSet: effectiveChangeSet,
                                  isSplit: isSplit,
                                  isCompact: isCompact,
                                  onRevertHunk: widget.onRevertHunk,
                                  onAddComment: widget.onAddComment == null
                                      ? null
                                      : _handleLineComment,
                                ),
                              );
                            },
                          ),
                        ),
                      ),
              ),
            ],
          );
        },
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    if (FlmCommentableSelectionArea.maybeContainerOf(context) == null) {
      return _buildBodyWithChangeSet(context, theme, widget.changeSet);
    }
    return Consumer(
      builder: (BuildContext consumerCtx, WidgetRef ref, Widget? _) {
        final List<LineReviewComment> composerComments = ref.watch(
          composerProvider.select((ComposerState s) => s.lineComments),
        );
        final FileChangeSet effective = _mergeComposerComments(
          widget.changeSet,
          composerComments,
        );
        return _buildBodyWithChangeSet(consumerCtx, theme, effective);
      },
    );
  }
}
