import 'dart:convert';

import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/markdown/flm_markdown_view.dart';
import '../../../core/widgets/flm_commentable_selection_area.dart';
import '../../../core/widgets/separated_selection_scope.dart';
import '../models/artifact.dart';

/// Distraction-free typography reader and inline version diff viewer for `ArtifactKind.document`.
class DocumentReaderView extends StatefulWidget {
  final ArtifactRecord artifact;
  final bool compareDiff;
  final int compareOldVersion;

  const DocumentReaderView({
    super.key,
    required this.artifact,
    bool compareDiff = false,
    int compareOldVersion = 1,
    bool? isDiffMode,
    int? baselineVersion,
  })  : compareDiff = isDiffMode ?? compareDiff,
        compareOldVersion = baselineVersion ?? compareOldVersion;

  @override
  State<DocumentReaderView> createState() => _DocumentReaderViewState();
}

class _DocumentReaderViewState extends State<DocumentReaderView> {
  static final RegExp _fencedBacktickRegex = RegExp(r'```[\s\S]*?```');
  static final RegExp _fencedTildeRegex = RegExp(r'~~~[\s\S]*?~~~');
  static final RegExp _headingRegex =
      RegExp(r'^(#{1,6})\s+(.+)$', multiLine: true);
  static final RegExp _whitespaceRegex = RegExp(r'\s+');

  bool _showToc = false;
  late int _cachedWords;
  late int _cachedReadingTime;
  late List<_HeadingItem> _cachedHeadings;
  ArtifactDiff? _cachedDiff;

  @override
  void initState() {
    super.initState();
    _recomputeDocumentMetrics();
  }

  @override
  void didUpdateWidget(covariant DocumentReaderView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.artifact.id != widget.artifact.id ||
        oldWidget.artifact.currentVersion != widget.artifact.currentVersion ||
        oldWidget.artifact.currentContent != widget.artifact.currentContent ||
        oldWidget.compareDiff != widget.compareDiff ||
        oldWidget.compareOldVersion != widget.compareOldVersion) {
      _recomputeDocumentMetrics();
    }
  }

  void _recomputeDocumentMetrics() {
    final String content = widget.artifact.currentContent;
    _cachedWords = _countWords(content);
    _cachedReadingTime = (_cachedWords / 200.0).ceil().clamp(1, 999);
    _cachedHeadings = _extractHeadings(content);
    if (widget.compareDiff) {
      _cachedDiff = widget.artifact.diffVersions(
        widget.compareOldVersion,
        widget.artifact.currentVersion,
      );
    } else {
      _cachedDiff = null;
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final content = widget.artifact.currentContent;
    final words = _cachedWords;
    final readingTime = _cachedReadingTime;
    final headings = _cachedHeadings;

    return Material(
      color: theme.colorScheme.surface,
      child: Column(
        children: <Widget>[
          _buildMetaBar(theme, words, readingTime, headings.isNotEmpty),
          if (_showToc && headings.isNotEmpty) _buildTocCard(theme, headings),
          Expanded(
            child: widget.compareDiff
                ? _buildDiffView(theme)
                : _buildReaderBody(theme, content),
          ),
        ],
      ),
    );
  }

  Widget _buildMetaBar(
    ThemeData theme,
    int words,
    int readingTime,
    bool hasHeadings,
  ) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        border: Border(
          bottom: BorderSide(
            color: theme.colorScheme.outlineVariant.withValues(
              alpha: ThemeConstants.borderOpacitySubtle,
            ),
          ),
        ),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            Icons.menu_book_outlined,
            size: LayoutConstants.iconSizeSmall,
            color: theme.colorScheme.primary,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              '$words words · $readingTime min read',
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
                fontWeight: FontWeight.w600,
                fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
              ),
            ),
          ),
          if (hasHeadings)
            TextButton.icon(
              style: TextButton.styleFrom(
                visualDensity: VisualDensity.compact,
                padding: const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingSmall,
                ),
              ),
              icon: Icon(
                _showToc ? Icons.toc : Icons.toc_outlined,
                size: LayoutConstants.iconSizeSmall,
              ),
              label: Text(_showToc ? 'Hide TOC' : 'TOC'),
              onPressed: () => setState(() => _showToc = !_showToc),
            ),
          _buildExportMenu(),
        ],
      ),
    );
  }

  Widget _buildExportMenu() {
    return PopupMenuButton<DocumentExportType>(
      tooltip: StudioAndAttachmentStrings.exportDocument,
      icon: Icon(
        Icons.adaptive.more,
        size: LayoutConstants.iconSizeSmall,
      ),
      onSelected: (DocumentExportType value) => _handleExport(value, context),
      itemBuilder: (BuildContext ctx) => DocumentExportType.values
          .map(
            (DocumentExportType type) => PopupMenuItem<DocumentExportType>(
              value: type,
              child: Row(
                children: <Widget>[
                  Icon(type.icon, size: 16.0),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  Text(type.label),
                ],
              ),
            ),
          )
          .toList(growable: false),
    );
  }

  Widget _buildTocCard(ThemeData theme, List<_HeadingItem> headings) {
    return Container(
      width: double.infinity,
      constraints: const BoxConstraints(maxHeight: 180.0),
      margin: const EdgeInsets.all(LayoutConstants.spacingSmall),
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        border: Border.all(
          color: theme.colorScheme.outlineVariant.withValues(
            alpha: ThemeConstants.borderOpacitySubtle,
          ),
        ),
      ),
      child: ListView.builder(
        shrinkWrap: true,
        itemCount: headings.length,
        itemBuilder: (ctx, idx) {
          final h = headings[idx];
          return Padding(
            padding: EdgeInsets.only(
              left: (h.level - 1) * LayoutConstants.spacingMedium,
              top: 2.0,
              bottom: 2.0,
            ),
            child: Text(
              h.title,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.primary,
                fontWeight: h.level == 1 ? FontWeight.bold : FontWeight.normal,
              ),
            ),
          );
        },
      ),
    );
  }

  Widget _buildReaderBody(ThemeData theme, String content) {
    return FlmCommentableSelectionArea(
      sourceLabel: widget.artifact.title,
      fullSourceText: content,
      child: SingleChildScrollView(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingLarge,
          vertical: LayoutConstants.spacingMedium,
        ),
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 720.0),
            child: FlmMarkdownDocumentView(
              markdown: content,
              sourceLabel: widget.artifact.title,
              padding: EdgeInsets.zero,
              scrollable: false,
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildDiffView(ThemeData theme) {
    final oldVersion = widget.compareOldVersion;
    final newVersion = widget.artifact.currentVersion;
    final diff =
        _cachedDiff ?? widget.artifact.diffVersions(oldVersion, newVersion);

    return FlmCommentableSelectionArea(
      sourceLabel: widget.artifact.title,
      fullSourceText: diff.lines.map((DiffLine l) => l.content).join('\n'),
      isWorkspaceFile: widget.artifact.title.contains('/') ||
          widget.artifact.title.contains('.'),
      lineNumberResolver: (String sel) {
        final String first = sel.trim().split('\n').first.trim();
        if (first.isNotEmpty) {
          for (final DiffLine l in diff.lines) {
            if (l.content.contains(first)) {
              return l.newLineNumber ?? l.oldLineNumber ?? 1;
            }
          }
        }
        return 1;
      },
      child: SeparatedSelectionScope(
        separator: '\n',
        isScrollableListRoot: true,
        child: ListView(
          padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
          children: <Widget>[
            SelectionContainer.disabled(
              child: Container(
                padding: const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingMedium,
                  vertical: LayoutConstants.spacingSmall,
                ),
                decoration: BoxDecoration(
                  color: theme.colorScheme.surfaceContainerLow,
                  borderRadius:
                      BorderRadius.circular(LayoutConstants.radiusSmall),
                ),
                child: Row(
                  children: <Widget>[
                    Icon(
                      Icons.compare_arrows,
                      size: LayoutConstants.iconSizeSmall,
                      color: theme.colorScheme.primary,
                    ),
                    const SizedBox(width: LayoutConstants.spacingSmall),
                    Expanded(
                      child: Text(
                        'Comparing v$oldVersion ↔ v$newVersion',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.labelMedium?.copyWith(
                          fontWeight: FontWeight.bold,
                          fontFeatures: const <FontFeature>[
                            FontFeature.tabularFigures(),
                          ],
                        ),
                      ),
                    ),
                    const SizedBox(width: LayoutConstants.spacingSmall),
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: LayoutConstants.spacingSmall,
                        vertical: 2.0,
                      ),
                      decoration: BoxDecoration(
                        color: Colors.green.withValues(alpha: 0.15),
                        borderRadius: BorderRadius.circular(
                          LayoutConstants.radiusPill,
                        ),
                      ),
                      child: Text(
                        '+${diff.additionsCount}',
                        style: const TextStyle(
                          color: Colors.green,
                          fontWeight: FontWeight.bold,
                          fontSize: 11.0,
                          fontFeatures: <FontFeature>[
                            FontFeature.tabularFigures(),
                          ],
                        ),
                      ),
                    ),
                    const SizedBox(width: LayoutConstants.spacingTiny),
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: LayoutConstants.spacingSmall,
                        vertical: 2.0,
                      ),
                      decoration: BoxDecoration(
                        color: Colors.red.withValues(alpha: 0.15),
                        borderRadius: BorderRadius.circular(
                          LayoutConstants.radiusPill,
                        ),
                      ),
                      child: Text(
                        '-${diff.deletionsCount}',
                        style: const TextStyle(
                          color: Colors.red,
                          fontWeight: FontWeight.bold,
                          fontSize: 11.0,
                          fontFeatures: <FontFeature>[
                            FontFeature.tabularFigures(),
                          ],
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            for (int i = 0; i < diff.lines.length; i++)
              SeparatedSelectionScope(
                separator: '\n',
                child: _buildDiffLineWidget(theme, diff.lines[i], i),
              ),
          ],
        ),
      ),
    );
  }

  Widget _buildDiffLineWidget(ThemeData theme, DiffLine line, int rowIndex) {
    final bool isDark = theme.brightness == Brightness.dark;
    Color? bgColor;
    Color fgColor = theme.colorScheme.onSurface;
    String sign = ' ';

    if (line.isAddition) {
      bgColor = isDark
          ? ThemeConstants.githubAlertGreenDark
          : ThemeConstants.githubAlertGreenLight;
      fgColor = isDark
          ? ThemeConstants.githubTextGreenDark
          : ThemeConstants.githubTextGreenLight;
      sign = '+';
    } else if (line.isDeletion) {
      bgColor = isDark
          ? ThemeConstants.githubAlertRedDark
          : ThemeConstants.githubAlertRedLight;
      fgColor = isDark
          ? ThemeConstants.githubTextRedDark
          : ThemeConstants.githubTextRedLight;
      sign = '-';
    }

    final int targetLineNum =
        line.newLineNumber ?? line.oldLineNumber ?? (rowIndex + 1);
    final lineNum =
        line.newLineNumber?.toString() ?? line.oldLineNumber?.toString() ?? '';

    return Container(
      color: bgColor,
      padding: const EdgeInsets.symmetric(vertical: 2.0, horizontal: 4.0),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          SelectionContainer.disabled(
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                SizedBox(
                  width: 32.0,
                  child: Text(
                    lineNum,
                    style: TextStyle(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontSize: 11.0,
                      color: theme.colorScheme.onSurfaceVariant
                          .withValues(alpha: 0.6),
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                    textAlign: TextAlign.right,
                  ),
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                SizedBox(
                  width: 14.0,
                  child: Text(
                    sign,
                    style: TextStyle(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontWeight: FontWeight.bold,
                      fontSize: 12.0,
                      color: fgColor,
                    ),
                  ),
                ),
              ],
            ),
          ),
          Expanded(
            child: Text(
              line.content,
              style: TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: 13.0,
                color: fgColor,
                decoration: line.isDeletion ? TextDecoration.lineThrough : null,
              ),
            ),
          ),
          SelectionContainer.disabled(
            child: InkWell(
              key: Key('studio_doc_diff_comment_$rowIndex'),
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
                  isDiffAddition: line.isAddition,
                  isDiffDeletion: line.isDeletion,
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
    );
  }

  void _handleExport(DocumentExportType type, BuildContext context) {
    final content = widget.artifact.currentContent;
    switch (type) {
      case DocumentExportType.copy:
        Clipboard.setData(ClipboardData(text: content));
        NotificationCoordinator.notifyFromSnackBar(
          context,
          const SnackBar(
              content: Text(StudioAndAttachmentStrings.markdownCopied)),
        );
      case DocumentExportType.html:
        const htmlEscape = HtmlEscape();
        final escapedTitle = htmlEscape.convert(widget.artifact.title);
        final escapedContent = htmlEscape.convert(content);
        final html = '<!DOCTYPE html><html><head><meta charset="utf-8">'
            '<title>$escapedTitle</title>'
            '<style>body{font-family:system-ui,sans-serif;max-width:720px;margin:2rem auto;line-height:1.6;padding:1rem;}</style>'
            '</head><body><pre>$escapedContent</pre></body></html>';
        Clipboard.setData(ClipboardData(text: html));
        NotificationCoordinator.notifyFromSnackBar(
          context,
          const SnackBar(content: Text(StringConstants.htmlTemplateCopied)),
        );
      case DocumentExportType.pdf:
        NotificationCoordinator.notifyFromSnackBar(
          context,
          const SnackBar(
              content: Text(StudioAndAttachmentStrings.readyForPrint)),
        );
    }
  }

  int _countWords(String text) {
    final String trimmed = text.trim();
    if (trimmed.isEmpty) return 0;
    return trimmed.split(_whitespaceRegex).where((w) => w.isNotEmpty).length;
  }

  List<_HeadingItem> _extractHeadings(String text) {
    final stripped = text
        .replaceAll(_fencedBacktickRegex, '')
        .replaceAll(_fencedTildeRegex, '');
    final items = <_HeadingItem>[];
    for (final match in _headingRegex.allMatches(stripped)) {
      final hashes = match.group(1) ?? '#';
      final title = match.group(2) ?? '';
      items.add(_HeadingItem(level: hashes.length, title: title));
    }
    return items;
  }
}

class _HeadingItem {
  final int level;
  final String title;

  const _HeadingItem({required this.level, required this.title});
}

enum DocumentExportType {
  copy(
    label: StudioAndAttachmentStrings.copyMarkdown,
    icon: Icons.copy_outlined,
  ),
  html(
    label: StudioAndAttachmentStrings.exportAsHtml,
    icon: Icons.html_outlined,
  ),
  pdf(
    label: StudioAndAttachmentStrings.printPdfView,
    icon: Icons.print_outlined,
  );

  const DocumentExportType({
    required this.label,
    required this.icon,
  });

  final String label;
  final IconData icon;
}
