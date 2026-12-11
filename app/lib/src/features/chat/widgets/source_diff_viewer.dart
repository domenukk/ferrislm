import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../../core/widgets/flm_commentable_selection_area.dart';
import '../../../core/widgets/separated_selection_scope.dart';
import 'resource_navigation_controller.dart';

/// Source viewer inside `StudioTab.source` that scrolls to `line` and highlights
/// `line..end_line` with a 1.5s accent pulse (`L94.C.1`), with selection/copy and
/// line commenting into the chat composer.
class SourceDiffViewer extends StatelessWidget {
  final ResourceNavigationController controller;
  final Map<String, List<String>> files;

  const SourceDiffViewer({
    super.key,
    required this.controller,
    required this.files,
  });

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: controller,
      builder: (BuildContext context, _) {
        final ThemeData theme = Theme.of(context);
        final String path = controller.activeSourcePath ?? '';
        final List<String> lines = files[path] ?? const <String>[];
        final int start = controller.highlightStartLine ?? -1;
        final int end = controller.highlightEndLine ?? start;
        final String fullSource = lines.join('\n');

        return Column(
          key: const Key('source_diff_viewer'),
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
              color: theme.colorScheme.surfaceContainerHighest,
              child: Row(
                children: <Widget>[
                  Expanded(
                    child: Text(
                      path.isEmpty ? 'No file selected' : path,
                      key: const Key('source_diff_viewer_active_path'),
                      style: theme.textTheme.labelMedium?.copyWith(
                        fontFamily: ThemeConstants.monospaceFontFamily,
                        fontFamilyFallback:
                            ThemeConstants.monospaceFontFallback,
                      ),
                    ),
                  ),
                  if (lines.isNotEmpty)
                    IconButton(
                      key: const Key('source_diff_viewer_copy_button'),
                      icon: Icon(
                        Icons.copy_outlined,
                        size: 14.0,
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                      tooltip: SelectionCommentConstants.copySourceTooltip,
                      visualDensity: VisualDensity.compact,
                      padding: EdgeInsets.zero,
                      constraints:
                          const BoxConstraints(minWidth: 26.0, minHeight: 26.0),
                      onPressed: () async {
                        await Clipboard.setData(
                          ClipboardData(text: fullSource),
                        );
                        if (context.mounted) {
                          NotificationCoordinator.notifyFromSnackBar(
                            context,
                            const SnackBar(
                              content: Text(
                                SelectionCommentConstants.copiedSourceNotice,
                              ),
                              duration:
                                  SelectionCommentConstants.copyNoticeDuration,
                            ),
                          );
                        }
                      },
                    ),
                ],
              ),
            ),
            Expanded(
              child: FlmCommentableSelectionArea(
                sourceLabel: path.isEmpty
                    ? SelectionCommentConstants.defaultSourceLabel
                    : path,
                fullSourceText: fullSource,
                isWorkspaceFile: path.isNotEmpty,
                child: SeparatedSelectionScope(
                  separator: '\n',
                  isScrollableListRoot: true,
                  child: ListView.builder(
                    itemCount: lines.length,
                    itemBuilder: (BuildContext context, int idx) {
                      final int lineNum = idx + 1;
                      final bool isHighlighted =
                          lineNum >= start && lineNum <= end && start > 0;
                      return SeparatedSelectionScope(
                        separator: '\n',
                        child: Container(
                          key: Key('source_line_$lineNum'),
                          padding: const EdgeInsets.symmetric(
                            horizontal: 10,
                            vertical: 2,
                          ),
                          color: isHighlighted
                              ? (controller.isPulseActive
                                  ? theme.colorScheme.primaryContainer
                                  : theme.colorScheme.secondaryContainer
                                      .withValues(alpha: 0.4))
                              : Colors.transparent,
                          child: Row(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: <Widget>[
                              SelectionContainer.disabled(
                                child: SizedBox(
                                  width: 36.0,
                                  child: Padding(
                                    padding: const EdgeInsets.only(right: 8.0),
                                    child: Text(
                                      '$lineNum:',
                                      textAlign: TextAlign.right,
                                      style:
                                          theme.textTheme.bodySmall?.copyWith(
                                        fontFamily:
                                            ThemeConstants.monospaceFontFamily,
                                        fontFamilyFallback: ThemeConstants
                                            .monospaceFontFallback,
                                        color:
                                            theme.colorScheme.onSurfaceVariant,
                                      ),
                                    ),
                                  ),
                                ),
                              ),
                              Expanded(
                                child: Text(
                                  lines[idx],
                                  style: theme.textTheme.bodySmall?.copyWith(
                                    fontFamily:
                                        ThemeConstants.monospaceFontFamily,
                                    fontFamilyFallback:
                                        ThemeConstants.monospaceFontFallback,
                                    fontWeight: isHighlighted
                                        ? FontWeight.bold
                                        : FontWeight.normal,
                                  ),
                                ),
                              ),
                              SelectionContainer.disabled(
                                child: InkWell(
                                  key: Key('source_line_comment_$lineNum'),
                                  borderRadius: BorderRadius.circular(4.0),
                                  onTap: () => unawaited(
                                    FlmCommentableSelectionArea
                                        .showSelectionCommentDialog(
                                      context,
                                      sourceLabel: path.isEmpty
                                          ? SelectionCommentConstants
                                              .defaultSourceLabel
                                          : path,
                                      selectedText: lines[idx].isEmpty
                                          ? SelectionCommentConstants
                                              .blankLinePlaceholder
                                          : lines[idx],
                                      lineNumber: lineNum,
                                      fullSourceText: fullSource,
                                    ),
                                  ),
                                  child: Padding(
                                    padding: const EdgeInsets.all(2.0),
                                    child: Icon(
                                      Icons.add_comment_outlined,
                                      size: 13.0,
                                      color: theme.colorScheme.onSurfaceVariant
                                          .withValues(alpha: 0.65),
                                    ),
                                  ),
                                ),
                              ),
                            ],
                          ),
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
    );
  }
}
