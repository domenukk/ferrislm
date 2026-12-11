import 'dart:convert' show jsonDecode;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/rich_media_and_data_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/markdown/flm_markdown_view.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../../../core/widgets/flm_commentable_selection_area.dart';
import '../../../../core/widgets/separated_selection_scope.dart';
import '../../../composer/models/line_review_comment.dart';
import '../../../composer/providers/composer_provider.dart';

/// Interactive JSON tree & raw code explorer for `.json` and `.jsonl` files.
class FlmInteractiveJsonTreeCard extends StatefulWidget {
  final String fileName;
  final String? filePath;
  final String jsonSource;

  const FlmInteractiveJsonTreeCard({
    super.key,
    required this.fileName,
    this.filePath,
    required this.jsonSource,
  });

  @override
  State<FlmInteractiveJsonTreeCard> createState() =>
      _FlmInteractiveJsonTreeCardState();
}

class _FlmInteractiveJsonTreeCardState
    extends State<FlmInteractiveJsonTreeCard> {
  bool _treeView = true;
  late (Object?, String?) _cachedParsedJson;

  @override
  void initState() {
    super.initState();
    _cachedParsedJson = _parseJsonOrJsonl(widget.jsonSource);
  }

  @override
  void didUpdateWidget(covariant FlmInteractiveJsonTreeCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.jsonSource != widget.jsonSource) {
      _cachedParsedJson = _parseJsonOrJsonl(widget.jsonSource);
    }
  }

  (Object?, String?) _parseJsonOrJsonl(String source) {
    try {
      return (jsonDecode(source), null);
    } on FormatException catch (err) {
      final List<String> nonEmptyLines = source
          .split('\n')
          .map((String line) => line.trim())
          .where((String line) => line.isNotEmpty)
          .toList(growable: false);
      if (nonEmptyLines.length > 1) {
        try {
          final List<dynamic> records = <dynamic>[
            for (final String line in nonEmptyLines) jsonDecode(line),
          ];
          return (records, null);
        } on FormatException catch (lineErr) {
          return (null, lineErr.message);
        }
      }
      return (null, err.message);
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final (Object? parsed, String? parseError) = _cachedParsedJson;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool hasBoundedHeight = constraints.hasBoundedHeight;
        final Widget body = (!_treeView || parseError != null)
            ? _buildRawView(theme, parseError)
            : _buildTreeView(theme, parsed);

        return Column(
          key: RichMediaAndDataConstants.jsonTreeCardKey,
          mainAxisSize: hasBoundedHeight ? MainAxisSize.max : MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            _buildHeaderRow(theme),
            const SizedBox(height: 6.0),
            if (hasBoundedHeight)
              Expanded(child: body)
            else
              Flexible(fit: FlexFit.loose, child: body),
          ],
        );
      },
    );
  }

  String get _effectivePath => widget.filePath ?? widget.fileName;

  Future<void> _copyJson(BuildContext context) async {
    await Clipboard.setData(ClipboardData(text: widget.jsonSource));
    if (context.mounted) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        const SnackBar(
          content: Text(SelectionCommentConstants.copiedJsonNotice),
          duration: SelectionCommentConstants.copyNoticeDuration,
        ),
      );
    }
  }

  Widget _buildHeaderRow(ThemeData theme) {
    return Row(
      children: <Widget>[
        const Icon(
          Icons.account_tree_outlined,
          size: RichMediaAndDataConstants.jsonHeaderIconSize,
          color: RichMediaAndDataConstants.jsonKeyArrayColor,
        ),
        const SizedBox(width: 6.0),
        Expanded(
          child: Text(
            RichMediaAndDataConstants.jsonTitle(widget.fileName),
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelMedium?.copyWith(
              fontWeight: FontWeight.w700,
            ),
          ),
        ),
        IconButton(
          key: const Key('json_preview_copy_button'),
          icon: Icon(
            Icons.copy_outlined,
            size: 14.0,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          tooltip: SelectionCommentConstants.copyJsonTooltip,
          visualDensity: VisualDensity.compact,
          padding: EdgeInsets.zero,
          constraints: const BoxConstraints(minWidth: 28.0, minHeight: 28.0),
          onPressed: () => _copyJson(context),
        ),
        const SizedBox(width: 4.0),
        InkWell(
          key: RichMediaAndDataConstants.jsonPreviewModeToggleKey,
          borderRadius: BorderRadius.circular(5.0),
          onTap: () => setState(() => _treeView = !_treeView),
          child: Container(
            padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 3.0),
            decoration: BoxDecoration(
              color: theme.colorScheme.secondaryContainer,
              borderRadius: BorderRadius.circular(5.0),
            ),
            child: Text(
              _treeView
                  ? RichMediaAndDataConstants.treeViewLabel
                  : RichMediaAndDataConstants.rawJsonLabel,
              style: TextStyle(
                fontSize: RichMediaAndDataConstants.jsonToggleFontSize,
                fontWeight: FontWeight.w700,
                color: theme.colorScheme.onSecondaryContainer,
              ),
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildRawView(ThemeData theme, String? parseError) {
    final bool hasScope =
        FlmCommentableSelectionArea.maybeContainerOf(context) != null;
    final Widget codeView = hasScope
        ? Consumer(
            builder: (BuildContext consumerCtx, WidgetRef ref, Widget? _) {
              final List<LineReviewComment> comments = ref.watch(
                composerProvider.select((s) => s.lineComments),
              );
              final Map<int, List<String>> byLine = <int, List<String>>{};
              for (final LineReviewComment c in comments) {
                if (LineReviewComment.matchesFilePath(
                  c.filePath,
                  _effectivePath,
                  widget.fileName,
                )) {
                  byLine
                      .putIfAbsent(c.lineNumber, () => <String>[])
                      .add(c.comment);
                }
              }
              return FlmHighlightedCodeView(
                filenameOrLang: widget.fileName,
                sourceLabel: _effectivePath,
                code: widget.jsonSource,
                showHeader: true,
                lineCommentsByLine: byLine.isEmpty ? null : byLine,
                onLineCommentSubmit: (int lineNumber, String commentText) {
                  final List<String> rawLines = widget.jsonSource.split('\n');
                  final String snippet =
                      (lineNumber >= 1 && lineNumber <= rawLines.length)
                          ? rawLines[lineNumber - 1]
                          : '';
                  FlmCommentableSelectionArea.tryAttachLineComment(
                    consumerCtx,
                    filePath: _effectivePath,
                    lineNumber: lineNumber,
                    lineContent: snippet,
                    commentText: commentText,
                    fullFileSource: widget.jsonSource,
                  );
                },
              );
            },
          )
        : FlmHighlightedCodeView(
            filenameOrLang: widget.fileName,
            sourceLabel: _effectivePath,
            code: widget.jsonSource,
            showHeader: true,
          );
    return SingleChildScrollView(
      key: RichMediaAndDataConstants.jsonRawViewKey,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          if (parseError != null)
            Container(
              key: RichMediaAndDataConstants.jsonParseErrorNoticeKey,
              margin: const EdgeInsets.only(bottom: 8.0),
              padding: const EdgeInsets.all(8.0),
              decoration: BoxDecoration(
                color: theme.colorScheme.errorContainer,
                borderRadius: BorderRadius.circular(
                  LayoutConstants.radiusSmall,
                ),
              ),
              child: Text(
                RichMediaAndDataConstants.parseErrorMessage(parseError),
                style: TextStyle(
                  fontSize: 11.0,
                  fontWeight: FontWeight.w600,
                  color: theme.colorScheme.onErrorContainer,
                ),
              ),
            ),
          codeView,
        ],
      ),
    );
  }

  Widget _buildTreeView(ThemeData theme, Object? parsed) {
    return Container(
      key: RichMediaAndDataConstants.jsonTreeViewKey,
      padding: const EdgeInsets.all(10.0),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: RichMediaAndDataConstants.jsonContainerBgAlpha,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        border: Border.all(
          color: theme.colorScheme.outlineVariant.withValues(
            alpha: RichMediaAndDataConstants.jsonContainerBorderAlpha,
          ),
        ),
      ),
      child: FlmCommentableSelectionArea(
        sourceLabel: _effectivePath,
        fullSourceText: widget.jsonSource,
        isWorkspaceFile: true,
        child: SeparatedSelectionScope(
          separator: '\n',
          child: SingleChildScrollView(
            child: _buildJsonNode(
              theme,
              RichMediaAndDataConstants.rootNodeLabel,
              parsed,
              depth: 0,
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildJsonNode(
    ThemeData theme,
    String keyLabel,
    Object? value, {
    required int depth,
  }) {
    final EdgeInsets indent = EdgeInsets.only(
      left: depth * RichMediaAndDataConstants.jsonTreeIndentStep,
      bottom: 4.0,
    );
    if (value is Map<String, Object?>) {
      return _buildMapNode(theme, keyLabel, value,
          indent: indent, depth: depth);
    }
    if (value is List<Object?>) {
      return Padding(
        padding: indent,
        child: SeparatedSelectionScope(
          separator: '\n',
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Text(
                '$keyLabel: ${RichMediaAndDataConstants.listItemsSummary(value.length)}',
                style: const TextStyle(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: RichMediaAndDataConstants.jsonKeyFontSize,
                  fontWeight: FontWeight.w700,
                  color: RichMediaAndDataConstants.jsonKeyArrayColor,
                ),
              ),
              for (int i = 0; i < value.length; i++)
                _buildJsonNode(theme, '[$i]', value[i], depth: depth + 1),
            ],
          ),
        ),
      );
    }
    return _buildScalarNode(theme, keyLabel, value, indent: indent);
  }

  Widget _buildMapNode(
    ThemeData theme,
    String keyLabel,
    Map<String, Object?> value, {
    required EdgeInsets indent,
    required int depth,
  }) {
    return Padding(
      padding: indent,
      child: SeparatedSelectionScope(
        separator: '\n',
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            SeparatedSelectionScope(
              separator: ' ',
              child: Row(
                children: <Widget>[
                  Text(
                    keyLabel,
                    style: const TextStyle(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontSize: RichMediaAndDataConstants.jsonKeyFontSize,
                      fontWeight: FontWeight.w700,
                      color: RichMediaAndDataConstants.jsonKeyObjectColor,
                    ),
                  ),
                  const SizedBox(width: 6.0),
                  Text(
                    RichMediaAndDataConstants.mapKeysSummary(value.length),
                    style: TextStyle(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontSize: RichMediaAndDataConstants.jsonCountFontSize,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
                ],
              ),
            ),
            for (final MapEntry<String, Object?> entry in value.entries)
              _buildJsonNode(theme, entry.key, entry.value, depth: depth + 1),
          ],
        ),
      ),
    );
  }

  Widget _buildScalarNode(
    ThemeData theme,
    String keyLabel,
    Object? value, {
    required EdgeInsets indent,
  }) {
    final Color valColor = switch (value) {
      String() => RichMediaAndDataConstants.jsonValueStringColor,
      num() => RichMediaAndDataConstants.jsonValueNumberColor,
      bool() => RichMediaAndDataConstants.jsonValueBoolColor,
      _ => theme.colorScheme.onSurfaceVariant,
    };
    final String formattedVal = value is String ? '"$value"' : '$value';
    return Padding(
      padding: indent,
      child: SeparatedSelectionScope(
        separator: '',
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              '$keyLabel: ',
              style: const TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: RichMediaAndDataConstants.jsonNodeFontSize,
                fontWeight: FontWeight.w600,
                color: RichMediaAndDataConstants.jsonKeyFieldColor,
              ),
            ),
            Expanded(
              child: Text(
                formattedVal,
                style: TextStyle(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: RichMediaAndDataConstants.jsonNodeFontSize,
                  color: valColor,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
