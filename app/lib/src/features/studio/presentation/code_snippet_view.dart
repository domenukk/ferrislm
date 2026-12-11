import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/studio_constants.dart';
import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:ferrislm_app/src/core/widgets/flm_commentable_selection_area.dart';
import 'package:ferrislm_app/src/core/widgets/separated_selection_scope.dart';
import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/markdown/flm_markdown_view.dart';
import '../../composer/models/line_review_comment.dart';
import '../../composer/providers/composer_provider.dart';
import '../models/artifact.dart';

/// Syntax-highlighted code editor and version diff viewer.
class CodeSnippetView extends StatefulWidget {
  final ArtifactRecord artifact;
  final bool isDiffMode;
  final int baselineVersion;

  const CodeSnippetView({
    super.key,
    required this.artifact,
    this.isDiffMode = false,
    this.baselineVersion = 1,
  });

  @override
  State<CodeSnippetView> createState() => _CodeSnippetViewState();
}

class _CodeSnippetViewState extends State<CodeSnippetView> {
  static const int _copyToastSeconds = 2;
  static const double _badgeBgAlpha = 0.55;
  static const double _badgeVerticalPad = 2.0;
  static const double _copyBtnMinExtent = 36.0;
  static const double _gutterSeparatorAlpha = 0.25;
  static const String _codeLinesPrefix = 'Code · ';
  static const String _codeLinesSuffix = ' lines';
  static const String _noDiffPrefix = 'No differences detected between v';
  static const String _noDiffMid = ' and v';
  static const String _noDiffSuffix = '.';
  static const String _spaceGlyph = ' ';
  static const String _plusGlyph = '+';
  static const String _minusGlyph = '-';

  late int _cachedLineCount;
  ArtifactDiff? _cachedDiff;
  List<DiffLine> _cachedDiffLines = const <DiffLine>[];

  @override
  void initState() {
    super.initState();
    _recomputeDerivedState();
  }

  @override
  void didUpdateWidget(covariant CodeSnippetView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.artifact.id != widget.artifact.id ||
        oldWidget.artifact.currentVersion != widget.artifact.currentVersion ||
        oldWidget.artifact.currentContent != widget.artifact.currentContent ||
        oldWidget.isDiffMode != widget.isDiffMode ||
        oldWidget.baselineVersion != widget.baselineVersion) {
      _recomputeDerivedState();
    }
  }

  void _recomputeDerivedState() {
    _cachedLineCount = widget.artifact.currentContent.split('\n').length;
    if (widget.isDiffMode) {
      final ArtifactDiff diff = widget.artifact.computeDiff(
        oldVersionNumber: widget.baselineVersion,
      );
      _cachedDiff = diff;
      final List<DiffLine> allLines = <DiffLine>[];
      for (final DiffHunk hunk in diff.hunks) {
        allLines.addAll(hunk.lines);
      }
      _cachedDiffLines = allLines;
    } else {
      _cachedDiff = null;
      _cachedDiffLines = const <DiffLine>[];
    }
  }

  void _copyCode(BuildContext context) {
    unawaited(
      Clipboard.setData(ClipboardData(text: widget.artifact.currentContent)),
    );
    NotificationCoordinator.notifyFromSnackBar(
      context,
      const SnackBar(
        content: Text(StudioAndAttachmentStrings.codeCopied),
        duration: Duration(seconds: _copyToastSeconds),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;

    return Material(
      color: theme.colorScheme.surface,
      child: Column(
        children: <Widget>[
          _buildToolbar(context, theme),
          const Divider(height: StudioConstants.hairlineThickness),
          Expanded(
            child: widget.isDiffMode
                ? _buildDiffViewer(theme, isDark)
                : _buildCodeWithLineNumbers(theme, isDark),
          ),
        ],
      ),
    );
  }

  Widget _buildToolbar(BuildContext context, ThemeData theme) {
    final int lines = _cachedLineCount;

    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      color: theme.colorScheme.surfaceContainerLowest,
      child: Row(
        children: <Widget>[
          Container(
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingSmall,
              vertical: _badgeVerticalPad,
            ),
            decoration: BoxDecoration(
              color: theme.colorScheme.surfaceContainerHighest.withValues(
                alpha: _badgeBgAlpha,
              ),
              borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
            ),
            child: Text(
              '$_codeLinesPrefix$lines$_codeLinesSuffix',
              style: theme.textTheme.labelSmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
                fontWeight: FontWeight.w600,
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
              ),
            ),
          ),
          const Spacer(),
          IconButton(
            icon: Icon(
              Icons.copy,
              size: LayoutConstants.iconSizeMedium,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            tooltip: StudioAndAttachmentStrings.copyCode,
            constraints: const BoxConstraints(
              minWidth: _copyBtnMinExtent,
              minHeight: _copyBtnMinExtent,
            ),
            onPressed: () => _copyCode(context),
          ),
        ],
      ),
    );
  }

  Widget _buildCodeWithLineNumbers(ThemeData theme, bool isDark) {
    final bool hasScope =
        FlmCommentableSelectionArea.maybeContainerOf(context) != null;
    final Widget codeWidget = hasScope
        ? Consumer(
            builder: (BuildContext consumerCtx, WidgetRef ref, Widget? _) {
              final List<LineReviewComment> comments = ref.watch(
                composerProvider.select((s) => s.lineComments),
              );
              final Map<int, List<String>> byLine = <int, List<String>>{};
              for (final LineReviewComment c in comments) {
                if (LineReviewComment.matchesFilePath(
                  c.filePath,
                  widget.artifact.title,
                  widget.artifact.title,
                )) {
                  byLine
                      .putIfAbsent(c.lineNumber, () => <String>[])
                      .add(c.comment);
                }
              }
              return FlmHighlightedCodeView(
                filenameOrLang: widget.artifact.title,
                code: widget.artifact.currentContent,
                showHeader: false,
                lineCommentsByLine: byLine.isEmpty ? null : byLine,
                onLineCommentSubmit: (int lineNumber, String commentText) {
                  final List<String> rawLines =
                      widget.artifact.currentContent.split('\n');
                  final String snippet =
                      (lineNumber >= 1 && lineNumber <= rawLines.length)
                          ? rawLines[lineNumber - 1]
                          : '';
                  FlmCommentableSelectionArea.tryAttachLineComment(
                    consumerCtx,
                    filePath: widget.artifact.title,
                    lineNumber: lineNumber,
                    lineContent: snippet,
                    commentText: commentText,
                    fullFileSource: widget.artifact.currentContent,
                  );
                },
              );
            },
          )
        : FlmHighlightedCodeView(
            filenameOrLang: widget.artifact.title,
            code: widget.artifact.currentContent,
            showHeader: false,
          );
    return Container(
      color:
          isDark ? ThemeConstants.githubLineDark : ThemeConstants.githubBgLight,
      child: FlmCommentableSelectionArea(
        sourceLabel: widget.artifact.title,
        fullSourceText: widget.artifact.currentContent,
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
          child: codeWidget,
        ),
      ),
    );
  }

  Widget _buildDiffViewer(ThemeData theme, bool isDark) {
    final ArtifactDiff diff = _cachedDiff ??
        widget.artifact.computeDiff(oldVersionNumber: widget.baselineVersion);
    if (diff.hunks.isEmpty) {
      return Center(
        child: Text(
          '$_noDiffPrefix${widget.baselineVersion}$_noDiffMid${widget.artifact.currentVersion}$_noDiffSuffix',
          style: theme.textTheme.bodyMedium,
        ),
      );
    }

    final List<DiffLine> allLines = _cachedDiffLines;

    return Container(
      color:
          isDark ? ThemeConstants.githubLineDark : ThemeConstants.githubBgLight,
      child: FlmCommentableSelectionArea(
        sourceLabel: widget.artifact.title,
        fullSourceText: allLines.map((DiffLine l) => l.content).join('\n'),
        isWorkspaceFile: widget.artifact.title.contains('/') ||
            widget.artifact.title.contains('.'),
        lineNumberResolver: (String sel) {
          final String first = sel.trim().split('\n').first.trim();
          if (first.isNotEmpty) {
            for (final DiffLine l in allLines) {
              if (l.content.contains(first)) {
                return l.newLineno ?? l.oldLineno ?? 1;
              }
            }
          }
          return 1;
        },
        child: SeparatedSelectionScope(
          separator: '\n',
          isScrollableListRoot: true,
          child: ListView.builder(
            padding: const EdgeInsets.symmetric(
              vertical: LayoutConstants.spacingMedium,
            ),
            itemCount: allLines.length,
            itemBuilder: (BuildContext context, int index) {
              return SeparatedSelectionScope(
                separator: '\n',
                child: _buildDiffLineRow(theme, allLines[index], isDark, index),
              );
            },
          ),
        ),
      ),
    );
  }

  Widget _buildDiffLineRow(
    ThemeData theme,
    DiffLine line,
    bool isDark,
    int rowIndex,
  ) {
    Color? rowBg;
    Color textColor =
        isDark ? ThemeConstants.githubTextDark : ThemeConstants.githubTextLight;
    String prefixGlyph = _spaceGlyph;

    if (line.kind == DiffKind.insertion) {
      rowBg = isDark
          ? ThemeConstants.githubAlertGreenDark
          : ThemeConstants.githubAlertGreenLight;
      textColor = isDark
          ? ThemeConstants.githubTextGreenDark
          : ThemeConstants.githubTextGreenLight;
      prefixGlyph = _plusGlyph;
    } else if (line.kind == DiffKind.deletion) {
      rowBg = isDark
          ? ThemeConstants.githubAlertRedDark
          : ThemeConstants.githubAlertRedLight;
      textColor = isDark
          ? ThemeConstants.githubTextRedDark
          : ThemeConstants.githubTextRedLight;
      prefixGlyph = _minusGlyph;
    }

    final Color lineNoColor = isDark
        ? ThemeConstants.githubGrayMutedDark
        : ThemeConstants.githubGrayMutedLight;

    final TextStyle lineNoStyle = TextStyle(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
      fontSize: StudioConstants.diffLineNumberFontSize,
      height: StudioConstants.diffCodeLineHeight,
      color: lineNoColor,
    );
    final int targetLineNum =
        line.newLineno ?? line.oldLineno ?? (rowIndex + 1);

    return Container(
      color: rowBg,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: StudioConstants.diffLineVerticalPad,
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          SelectionContainer.disabled(
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                SizedBox(
                  width: StudioConstants.diffLineNumberColumnWidth,
                  child: Text(
                    line.oldLineno != null ? '${line.oldLineno}' : '',
                    textAlign: TextAlign.right,
                    style: lineNoStyle,
                  ),
                ),
                const SizedBox(width: LayoutConstants.spacingTiny),
                SizedBox(
                  width: StudioConstants.diffLineNumberColumnWidth,
                  child: Text(
                    line.newLineno != null ? '${line.newLineno}' : '',
                    textAlign: TextAlign.right,
                    style: lineNoStyle,
                  ),
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Container(
                  width: StudioConstants.hairlineThickness,
                  height: StudioConstants.diffCodeFontSize *
                      StudioConstants.diffCodeLineHeight,
                  color: theme.colorScheme.outlineVariant.withValues(
                    alpha: _gutterSeparatorAlpha,
                  ),
                ),
                const SizedBox(width: LayoutConstants.spacingTiny),
                SizedBox(
                  width: StudioConstants.diffPrefixColumnWidth,
                  child: Text(
                    prefixGlyph,
                    textAlign: TextAlign.center,
                    style: TextStyle(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                      fontSize: StudioConstants.diffCodeFontSize,
                      height: StudioConstants.diffCodeLineHeight,
                      fontWeight: FontWeight.bold,
                      color: textColor,
                    ),
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingTiny),
          Expanded(
            child: Text(
              line.content.isEmpty ? _spaceGlyph : line.content,
              style: TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
                fontSize: StudioConstants.diffCodeFontSize,
                color: textColor,
                height: StudioConstants.diffCodeLineHeight,
              ),
            ),
          ),
          SelectionContainer.disabled(
            child: InkWell(
              key: Key('studio_code_diff_comment_$rowIndex'),
              borderRadius: BorderRadius.circular(4.0),
              onTap: () => unawaited(
                FlmCommentableSelectionArea.showSelectionCommentDialog(
                  context,
                  sourceLabel: widget.artifact.title,
                  selectedText: line.content.isEmpty
                      ? SelectionCommentConstants.blankLinePlaceholder
                      : line.content,
                  lineNumber: targetLineNum,
                  fullSourceText: widget.artifact.currentContent,
                  isDiffAddition: line.kind == DiffKind.insertion,
                  isDiffDeletion: line.kind == DiffKind.deletion,
                ),
              ),
              child: Padding(
                padding: const EdgeInsets.all(2.0),
                child: Icon(
                  Icons.add_comment_outlined,
                  size: 13.0,
                  color: lineNoColor,
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}
