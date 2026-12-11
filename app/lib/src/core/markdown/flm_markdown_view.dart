import 'dart:async';

import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/markdown/flm_inline_rich_tokens.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_ast.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_block_builders.dart';
import 'package:ferrislm_app/src/core/markdown/flm_streaming_markdown_controller.dart';
import 'package:ferrislm_app/src/core/markdown/flm_table_view.dart';
import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge.dart';
import 'package:ferrislm_app/src/core/math/flm_math_view.dart';
import 'package:ferrislm_app/src/core/widgets/flm_commentable_selection_area.dart';
import 'package:ferrislm_app/src/core/widgets/separated_selection_scope.dart';
import 'package:ferrislm_app/src/features/chat/presentation/code_block_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/grounded_smart_card.dart';
import 'package:ferrislm_app/src/features/chat/presentation/typing_caret.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/trajectory_link_chip.dart';
import 'package:ferrislm_app/src/features/composer/models/trajectory_quote_link.dart';
import 'package:ferrislm_app/src/features/composer/presentation/trajectory_ref_chip.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench/rich_element_and_editor_widgets.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

export 'package:ferrislm_app/src/core/markdown/flm_markdown_block_builders.dart';

/// Renders a Markdown document (`FlmMdDocument`) parsed by the shared Rust
/// `flm-markdown` engine, including GFM tables, fenced code blocks with token
/// syntax highlighting, task lists, blockquotes, and inline spans.
class FlmMarkdownDocumentView extends StatefulWidget {
  const FlmMarkdownDocumentView({
    super.key,
    required this.markdown,
    this.padding = const EdgeInsets.all(LayoutConstants.spacingMedium),
    this.scrollable = true,
    this.isOnPrimaryBubble = false,
    this.isStreaming = false,
    this.debounceDuration = const Duration(milliseconds: 16),
    this.sourceLabel,
    this.groundingSourceText,
  });

  final String markdown;
  final EdgeInsetsGeometry padding;
  final bool scrollable;
  final bool isOnPrimaryBubble;
  final bool isStreaming;
  final Duration debounceDuration;
  final String? sourceLabel;
  final String? groundingSourceText;

  @override
  State<FlmMarkdownDocumentView> createState() =>
      FlmMarkdownDocumentViewState();
}

typedef _CachedMarkdownBlockEntry = ({
  FlmMdBlock block,
  bool isLast,
  Widget widget,
});

typedef _MarkdownBlockEnvKey = (
  Brightness,
  Color,
  Color,
  Color,
  Color?,
  double?,
  int,
  bool,
  bool,
  String?,
  String?,
);

class FlmMarkdownDocumentViewState extends State<FlmMarkdownDocumentView> {
  static const int _inlineCollapseThresholdBlocks = 48;
  static const int _inlineInitialBlocks = 36;
  static const int _scrollableVirtualizeThreshold = 24;
  static const Set<String> _mathCodeLanguages = <String>{
    'latex',
    'math',
    'tex',
  };
  static const String _smartCardFallbackLanguage = 'json';
  static const String _plainCodeLanguage = 'plain';
  static const String _htmlCodeLanguage = 'html';
  static const String _pathSeparator = '/';
  static const String _extensionDelimiter = '.';
  static const String _fragmentDelimiter = '#';
  static const String _lineNumberDelimiter = ':';
  static const String _fallbackSubagentHandle = 'agent';

  bool _isExpanded = false;
  final FlmStreamingMarkdownController _streamController =
      FlmStreamingMarkdownController();
  int _parseCount = 0;
  Timer? _debounceTimer;
  _MarkdownBlockEnvKey? _cachedPrefixEnv;
  final List<_CachedMarkdownBlockEntry> _committedPrefixCache =
      <_CachedMarkdownBlockEntry>[];

  int get parseCount => _parseCount;

  bool get usedIncrementalDelta => _streamController.usedIncrementalDelta;

  int get committedBlockCount => _streamController.committedCount;

  int get deltaResetCount => _streamController.deltaResetCount;

  int? get activeStreamId => _streamController.activeStreamId;

  bool get isOnPrimaryBubble => widget.isOnPrimaryBubble;

  bool get _isWorkspaceSourceFile {
    final String? label = widget.sourceLabel;
    return label != null &&
        (label.contains(_pathSeparator) || label.contains(_extensionDelimiter));
  }

  @override
  void initState() {
    super.initState();
    _parseImmediately();
  }

  @override
  void didUpdateWidget(FlmMarkdownDocumentView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.sourceLabel != oldWidget.sourceLabel && widget.isStreaming) {
      _streamController.disposeStreamHandle();
      _committedPrefixCache.clear();
    }
    if (widget.markdown != oldWidget.markdown) {
      if (widget.isStreaming && widget.debounceDuration > Duration.zero) {
        _scheduleDebouncedParse();
      } else {
        _debounceTimer?.cancel();
        _debounceTimer = null;
        _parseImmediately();
      }
    } else if (oldWidget.isStreaming != widget.isStreaming) {
      _debounceTimer?.cancel();
      _debounceTimer = null;
      _parseImmediately();
    }
  }

  void _scheduleDebouncedParse() {
    if (_debounceTimer?.isActive ?? false) return;
    _debounceTimer = Timer(widget.debounceDuration, () {
      if (mounted) {
        _parseImmediately();
      }
    });
  }

  void _parseImmediately() {
    _syncMarkdown();
    _parseCount++;
    if (mounted) {
      setState(() {});
    }
  }

  /// Synchronizes AST state via Rust `flm-markdown` (incremental per-stream
  /// block deltas while streaming; full parse when finalized), degrading to
  /// plain selectable text when the native/WASM parser is unavailable.
  void _syncMarkdown() {
    final FlmMarkdownSyncOutcome outcome = _streamController.sync(
      markdown: widget.markdown,
      isStreaming: widget.isStreaming,
      onUnavailable: (StateError err) {
        if (!_parserUnavailableLogged) {
          _parserUnavailableLogged = true;
          debugPrint('$_logParserUnavailable: $err');
        }
        if (kIsWeb && !RustMarkdownBridge.hasTerminalRpcBridge) {
          unawaited(
            RustMarkdownBridge.ensureWebBridgeLoaded().then((_) {
              if (mounted && !_streamController.hasDocument) {
                _parseImmediately();
              }
            }),
          );
        }
      },
    );
    if (outcome == FlmMarkdownSyncOutcome.resetRequired ||
        outcome == FlmMarkdownSyncOutcome.unavailable) {
      _committedPrefixCache.clear();
    }
  }

  static const String _logParserUnavailable =
      '[FlmMarkdownDocumentView] Rust markdown parser unavailable; rendering plain text';
  static bool _parserUnavailableLogged = false;

  @override
  void dispose() {
    _debounceTimer?.cancel();
    _debounceTimer = null;
    _streamController.dispose();
    _committedPrefixCache.clear();
    super.dispose();
  }

  int _effectiveCommittedCacheCount({
    required int totalBlocks,
    required int visibleBlocks,
  }) {
    if (!widget.isStreaming) {
      return visibleBlocks;
    }
    final int maxCacheable = visibleBlocks == totalBlocks
        ? (visibleBlocks > 0 ? visibleBlocks - 1 : 0)
        : visibleBlocks;
    if (!_streamController.usedIncrementalDelta) {
      return maxCacheable;
    }
    final int deltaCommitted = _streamController.committedCount;
    return deltaCommitted < maxCacheable ? deltaCommitted : maxCacheable;
  }

  void _syncPrefixEnv(BuildContext context, ThemeData theme) {
    final TextStyle inherited = DefaultTextStyle.of(context).style;
    final ColorScheme colors = theme.colorScheme;
    final int widthKey = MediaQuery.sizeOf(context).width.round();
    final _MarkdownBlockEnvKey nextEnv = (
      theme.brightness,
      colors.primary,
      colors.onSurface,
      colors.onPrimaryContainer,
      inherited.color,
      inherited.fontSize,
      widthKey,
      widget.isOnPrimaryBubble,
      widget.scrollable,
      widget.sourceLabel,
      widget.groundingSourceText,
    );
    if (_cachedPrefixEnv != nextEnv) {
      _cachedPrefixEnv = nextEnv;
      _committedPrefixCache.clear();
    }
  }

  Widget _buildCachedCommittedBlock(
    BuildContext context,
    ThemeData theme,
    FlmMdBlock block,
    int index, {
    required bool isLast,
  }) {
    if (index < _committedPrefixCache.length) {
      final _CachedMarkdownBlockEntry existing = _committedPrefixCache[index];
      if (existing.isLast == isLast &&
          FlmMdBlock.structurallyEquals(existing.block, block)) {
        return existing.widget;
      }
    }
    final Widget wrapped = RepaintBoundary(
      child:
          _buildBlock(context, theme, block, blockIndex: index, isLast: isLast),
    );
    final _CachedMarkdownBlockEntry entry = (
      block: block,
      isLast: isLast,
      widget: wrapped,
    );
    if (index < _committedPrefixCache.length) {
      _committedPrefixCache[index] = entry;
    } else if (index == _committedPrefixCache.length) {
      _committedPrefixCache.add(entry);
    }
    return wrapped;
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;
    final Color baseTextColor = widget.isOnPrimaryBubble
        ? (isDark
            ? ThemeConstants.darkOnPrimaryBubble
            : theme.colorScheme.onPrimaryContainer)
        : theme.colorScheme.onSurface;
    if (widget.markdown.isEmpty) {
      if (widget.isStreaming) return const TypingCaret();
      return const SizedBox.shrink();
    }
    if (!_streamController.hasDocument) {
      _syncMarkdown();
    }
    if (!_streamController.hasDocument) {
      return Padding(
        padding: widget.padding,
        child: SelectableText(
          widget.markdown,
          style: theme.textTheme.bodyMedium?.copyWith(color: baseTextColor),
        ),
      );
    }

    if (_streamController.isEmpty) {
      if (widget.isStreaming) {
        return Padding(
          padding: widget.padding,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.baseline,
            textBaseline: TextBaseline.alphabetic,
            children: <Widget>[
              if (widget.markdown.isNotEmpty)
                Flexible(
                  child: Text(
                    widget.markdown,
                    style: theme.textTheme.bodyMedium?.copyWith(
                      color: baseTextColor,
                    ),
                  ),
                ),
              const SizedBox(width: LayoutConstants.spacingMicro),
              const TypingCaret(),
            ],
          ),
        );
      }
      return Padding(
        padding: widget.padding,
        child: Text(
          widget.markdown,
          style: theme.textTheme.bodyMedium?.copyWith(
            color: baseTextColor,
          ),
        ),
      );
    }

    _syncPrefixEnv(context, theme);
    final int totalBlocks = _streamController.totalBlockCount;

    if (widget.scrollable && totalBlocks > _scrollableVirtualizeThreshold) {
      final int committedCount = _effectiveCommittedCacheCount(
        totalBlocks: totalBlocks,
        visibleBlocks: totalBlocks,
      );
      if (_committedPrefixCache.length > committedCount) {
        _committedPrefixCache.length = committedCount;
      }
      final FlmMdBlock lastBlock = _streamController.lastBlock;
      final bool lastBlockHasInlineCaret =
          lastBlock is FlmMdParagraphBlock || lastBlock is FlmMdHeadingBlock;
      final bool trailingCaret = widget.isStreaming && !lastBlockHasInlineCaret;
      final int itemCount = totalBlocks + (trailingCaret ? 1 : 0);
      return FlmCommentableSelectionArea(
        sourceLabel: widget.sourceLabel ??
            SelectionCommentConstants.defaultMarkdownLabel,
        fullSourceText: widget.markdown,
        isWorkspaceFile: _isWorkspaceSourceFile,
        child: SeparatedSelectionScope(
          separator: '\n\n',
          isScrollableListRoot: true,
          child: ListView.builder(
            padding: widget.padding,
            itemCount: itemCount,
            itemBuilder: (BuildContext ctx, int i) {
              if (i == totalBlocks) {
                return const Padding(
                  padding:
                      EdgeInsets.only(top: LayoutConstants.spacingExtraSmall),
                  child: TypingCaret(),
                );
              }
              final bool isLast = i == totalBlocks - 1;
              final FlmMdBlock block = _streamController.blockAt(i);
              final Widget built = i < committedCount
                  ? _buildCachedCommittedBlock(
                      ctx,
                      theme,
                      block,
                      i,
                      isLast: isLast,
                    )
                  : _buildBlock(
                      ctx,
                      theme,
                      block,
                      blockIndex: i,
                      isLast: isLast,
                    );
              return SeparatedSelectionScope(
                separator: '\n',
                child: built,
              );
            },
          ),
        ),
      );
    }

    final bool canCollapseInline =
        !widget.scrollable && totalBlocks > _inlineCollapseThresholdBlocks;
    final int visibleBlocks = (canCollapseInline && !_isExpanded)
        ? _inlineInitialBlocks
        : totalBlocks;
    final int committedCount = _effectiveCommittedCacheCount(
      totalBlocks: totalBlocks,
      visibleBlocks: visibleBlocks,
    );
    if (_committedPrefixCache.length > committedCount) {
      _committedPrefixCache.length = committedCount;
    }

    final FlmMdBlock? lastVisibleBlock =
        visibleBlocks > 0 ? _streamController.blockAt(visibleBlocks - 1) : null;
    final bool lastBlockHasInlineCaret =
        lastVisibleBlock is FlmMdParagraphBlock ||
            lastVisibleBlock is FlmMdHeadingBlock;

    final Widget column = SeparatedSelectionScope(
      separator: '\n\n',
      child: Column(
        crossAxisAlignment: widget.scrollable
            ? CrossAxisAlignment.stretch
            : CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          for (int i = 0; i < visibleBlocks; i++)
            i < committedCount
                ? _buildCachedCommittedBlock(
                    context,
                    theme,
                    _streamController.blockAt(i),
                    i,
                    isLast: i == visibleBlocks - 1 && !canCollapseInline,
                  )
                : _buildBlock(
                    context,
                    theme,
                    _streamController.blockAt(i),
                    blockIndex: i,
                    isLast: i == visibleBlocks - 1 && !canCollapseInline,
                  ),
          if (widget.isStreaming && !lastBlockHasInlineCaret)
            const Padding(
              padding: EdgeInsets.only(top: LayoutConstants.spacingExtraSmall),
              child: TypingCaret(),
            ),
          if (canCollapseInline)
            SelectionContainer.disabled(
              child: _buildCollapseToggle(theme, totalBlocks, visibleBlocks),
            ),
        ],
      ),
    );

    if (!widget.scrollable) {
      return Padding(padding: widget.padding, child: column);
    }

    return FlmCommentableSelectionArea(
      sourceLabel:
          widget.sourceLabel ?? SelectionCommentConstants.defaultMarkdownLabel,
      fullSourceText: widget.markdown,
      isWorkspaceFile: _isWorkspaceSourceFile,
      child: SingleChildScrollView(padding: widget.padding, child: column),
    );
  }

  Widget _buildCollapseToggle(
    ThemeData theme,
    int totalBlocks,
    int visibleBlocks,
  ) {
    return Padding(
      padding: const EdgeInsets.only(top: 4),
      child: InkWell(
        borderRadius: BorderRadius.circular(6),
        onTap: () => setState(() => _isExpanded = !_isExpanded),
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Icon(
                _isExpanded
                    ? Icons.unfold_less_rounded
                    : Icons.unfold_more_rounded,
                size: 14,
                color: theme.colorScheme.primary,
              ),
              const SizedBox(width: 4),
              Text(
                _isExpanded
                    ? 'Collapse response sections'
                    : 'Show all $totalBlocks sections (${totalBlocks - visibleBlocks} more)',
                style: theme.textTheme.labelSmall?.copyWith(
                  fontSize: 11,
                  fontWeight: FontWeight.w600,
                  color: theme.colorScheme.primary,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildBlock(
    BuildContext context,
    ThemeData theme,
    FlmMdBlock block, {
    int blockIndex = 0,
    bool isLast = false,
  }) {
    final TextStyle inheritedStyle = DefaultTextStyle.of(context).style;
    final bool isDark = theme.brightness == Brightness.dark;
    final Color baseTextColor = widget.isOnPrimaryBubble
        ? (isDark
            ? ThemeConstants.darkOnPrimaryBubble
            : theme.colorScheme.onPrimaryContainer)
        : (inheritedStyle.color ?? theme.colorScheme.onSurface);
    return Padding(
      padding: EdgeInsets.only(
        bottom: isLast ? 0 : LayoutConstants.spacingSmall,
      ),
      child: switch (block) {
        FlmMdHeadingBlock(:final int level, :final List<FlmMdInline> inlines) =>
          _buildHeading(
            theme,
            level,
            inlines,
            isStreamingLast: widget.isStreaming && isLast,
          ),
        FlmMdParagraphBlock(:final List<FlmMdInline> inlines) =>
          _buildParagraphBlock(
            theme,
            inheritedStyle,
            baseTextColor,
            inlines,
            isStreamingLast: widget.isStreaming && isLast,
          ),
        FlmMdCodeBlock(
          :final String language,
          :final List<FlmHighlightedLine> lines,
        ) =>
          _buildCodeOrSpecialBlock(
            language: language,
            code: block.plainCode,
            lines: lines,
            blockIndex: blockIndex,
          ),
        FlmMdMathBlock(:final String latex, :final MathNode? ast) =>
          FlmDisplayMathView(latex: latex, ast: ast),
        FlmMdBlockQuoteBlock(:final List<FlmMdBlock> blocks) =>
          _buildBlockQuoteBlock(context, theme, blocks),
        FlmMdListBlock(
          :final bool ordered,
          :final int startNumber,
          :final List<FlmMdListItem> items,
        ) =>
          _buildList(context, theme, ordered, startNumber, items),
        FlmMdTableBlock(
          :final List<TextAlign> alignments,
          :final List<List<FlmMdInline>> header,
          :final List<List<List<FlmMdInline>>> rows,
        ) =>
          FlmMarkdownTableView(
            alignments: alignments,
            headers: header,
            rows: rows,
            inlineSpanBuilder: _buildInlineSpans,
          ),
        FlmMdThematicBreakBlock() => Divider(
            color: theme.colorScheme.outlineVariant,
            height: LayoutConstants.spacingLarge,
          ),
        FlmMdHtmlBlock(:final String raw) => FlmHighlightedCodeView(
            filenameOrLang: _htmlCodeLanguage,
            code: raw,
            showHeader: false,
          ),
      },
    );
  }

  Widget _buildCodeOrSpecialBlock({
    required String language,
    required String code,
    required List<FlmHighlightedLine> lines,
    required int blockIndex,
  }) {
    final String cleanLang = language.trim().toLowerCase();
    if (_mathCodeLanguages.contains(cleanLang)) {
      return FlmDisplayMathView(latex: code);
    }
    if (cleanLang == GroundedSmartCardValidator.fenceLanguage) {
      return GroundedSmartCardView(
        rawJson: code,
        groundingSourceText: widget.groundingSourceText,
        rawCodeFallback: CodeBlockView(
          language: _smartCardFallbackLanguage,
          code: code,
          precomputedLines: lines.isNotEmpty ? lines : null,
          sourceLabel: widget.sourceLabel ??
              '${GroundedSmartCardValidator.fenceLanguage}$_fragmentDelimiter${blockIndex + 1}',
        ),
      );
    }
    final String effectiveLang =
        language.isEmpty ? _plainCodeLanguage : language;
    return CodeBlockView(
      language: effectiveLang,
      code: code,
      precomputedLines: lines.isNotEmpty ? lines : null,
      sourceLabel: widget.sourceLabel ??
          '$effectiveLang$_fragmentDelimiter${blockIndex + 1}',
    );
  }

  Widget _buildParagraphBlock(
    ThemeData theme,
    TextStyle inheritedStyle,
    Color baseTextColor,
    List<FlmMdInline> inlines, {
    bool isStreamingLast = false,
  }) {
    final TextStyle style =
        (theme.textTheme.bodyMedium ?? inheritedStyle).copyWith(
      color: baseTextColor,
      height: 1.55,
    );
    final List<InlineSpan> inlineSpans = _buildInlineSpans(theme, inlines);
    if (!isStreamingLast) {
      if (inlineSpans.length == 1 &&
          inlineSpans.first is TextSpan &&
          (inlineSpans.first as TextSpan).children == null &&
          (inlineSpans.first as TextSpan).style == null) {
        return Text((inlineSpans.first as TextSpan).text ?? '', style: style);
      }
      return Text.rich(
        TextSpan(
          style: style,
          children: inlineSpans,
        ),
      );
    }

    return Text.rich(
      TextSpan(
        style: style,
        children: <InlineSpan>[
          ...inlineSpans,
          const WidgetSpan(
            alignment: PlaceholderAlignment.middle,
            child: Padding(
              padding: EdgeInsets.only(left: LayoutConstants.spacingMicro),
              child: TypingCaret(),
            ),
          ),
        ],
      ),
    );
  }

  static const double _primaryBlockquoteBorderWidth = 3.0;
  static const double _primaryBlockquoteVerticalPadding = 4.0;

  Widget _buildBlockQuoteBlock(
    BuildContext context,
    ThemeData theme,
    List<FlmMdBlock> blocks,
  ) {
    if (widget.isOnPrimaryBubble &&
        FlmMarkdownBlockBuilders.tryExtractAlert(blocks) == null) {
      final bool isDark = theme.brightness == Brightness.dark;
      final Color borderColor = isDark
          ? ThemeConstants.darkOnPrimaryBubbleVariant
          : theme.colorScheme.onPrimaryContainer.withValues(
              alpha: ThemeConstants.lightBubbleSecondaryOpacity,
            );
      return Container(
        padding: const EdgeInsets.only(
          left: LayoutConstants.spacingMedium,
          top: _primaryBlockquoteVerticalPadding,
          bottom: _primaryBlockquoteVerticalPadding,
        ),
        decoration: BoxDecoration(
          border: Border(
            left: BorderSide(
              color: borderColor,
              width: _primaryBlockquoteBorderWidth,
            ),
          ),
        ),
        child: SeparatedSelectionScope(
          separator: '\n\n',
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: blocks
                .map((FlmMdBlock inner) => _buildBlock(context, theme, inner))
                .toList(growable: false),
          ),
        ),
      );
    }
    return FlmMarkdownBlockBuilders.buildBlockquote(
      theme: theme,
      blocks: blocks,
      blockBuilder: (FlmMdBlock inner) => _buildBlock(context, theme, inner),
    );
  }

  Widget _buildHeading(
    ThemeData theme,
    int level,
    List<FlmMdInline> inlines, {
    bool isStreamingLast = false,
  }) {
    final bool isDark = theme.brightness == Brightness.dark;
    final Color headingColor = widget.isOnPrimaryBubble
        ? (isDark
            ? ThemeConstants.darkOnPrimaryBubble
            : theme.colorScheme.onPrimaryContainer)
        : theme.colorScheme.onSurface;
    final double fontSize = switch (level) {
      1 => 18.5,
      2 => 16.5,
      3 => 15.0,
      4 => 13.5,
      _ => 12.5,
    };
    final FontWeight weight = level <= 2 ? FontWeight.w700 : FontWeight.w600;
    final List<InlineSpan> inlineSpans = _buildInlineSpans(theme, inlines);

    return Text.rich(
      TextSpan(
        style: theme.textTheme.titleMedium?.copyWith(
          fontSize: fontSize,
          fontWeight: weight,
          color: headingColor,
          height: 1.3,
        ),
        children: <InlineSpan>[
          ...inlineSpans,
          if (isStreamingLast)
            const WidgetSpan(
              alignment: PlaceholderAlignment.middle,
              child: Padding(
                padding: EdgeInsets.only(left: LayoutConstants.spacingMicro),
                child: TypingCaret(),
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildList(
    BuildContext context,
    ThemeData theme,
    bool ordered,
    int startNumber,
    List<FlmMdListItem> items,
  ) {
    final bool isDark = theme.brightness == Brightness.dark;
    final Color baseTextColor = isOnPrimaryBubble
        ? (isDark
            ? ThemeConstants.darkOnPrimaryBubble
            : theme.colorScheme.onPrimaryContainer)
        : theme.colorScheme.onSurface;
    final Color bulletColor = isOnPrimaryBubble
        ? (isDark
            ? ThemeConstants.darkOnPrimaryBubbleVariant
            : theme.colorScheme.onPrimaryContainer.withValues(
                alpha: ThemeConstants.lightBubbleSecondaryOpacity,
              ))
        : theme.colorScheme.onSurfaceVariant;

    return SeparatedSelectionScope(
      separator: '\n',
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: List<Widget>.generate(items.length, (int index) {
          final FlmMdListItem item = items[index];
          final Widget leading = switch (item.taskChecked) {
            true => Padding(
                padding: const EdgeInsets.only(top: 2, right: 8),
                child: Icon(
                  Icons.check_box,
                  size: 15,
                  color: isOnPrimaryBubble
                      ? (isDark
                          ? Colors.white
                          : theme.colorScheme.onPrimaryContainer)
                      : ThemeConstants.primarySeedColor,
                ),
              ),
            false => Padding(
                padding: const EdgeInsets.only(top: 2, right: 8),
                child: Icon(
                  Icons.check_box_outline_blank,
                  size: 15,
                  color: bulletColor,
                ),
              ),
            null => Padding(
                padding: const EdgeInsets.only(right: 8),
                child: Text(
                  ordered ? '${startNumber + index}.' : '•',
                  style: theme.textTheme.bodySmall?.copyWith(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    color: bulletColor,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
          };

          return Padding(
            padding: const EdgeInsets.only(bottom: 6),
            child: SeparatedSelectionScope(
              separator: ' ',
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  leading,
                  Expanded(
                    child: SeparatedSelectionScope(
                      separator: '\n',
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: item.blocks.map((FlmMdBlock b) {
                          if (b is FlmMdParagraphBlock) {
                            return Text.rich(
                              TextSpan(
                                style: theme.textTheme.bodyMedium?.copyWith(
                                  color: baseTextColor,
                                  height: 1.45,
                                ),
                                children: _buildInlineSpans(theme, b.inlines),
                              ),
                            );
                          }
                          return _buildBlock(context, theme, b);
                        }).toList(growable: false),
                      ),
                    ),
                  ),
                ],
              ),
            ),
          );
        }),
      ),
    );
  }

  static const String _fileSchemePrefix = 'file://';
  static const String _subagentSchemePrefix = 'subagent://';
  static const String _conversationSchemePrefix = 'conversation://';
  static const String _atSubagentPrefix = '@subagent:';
  static const String _atAgentPrefix = '@agent:';
  static const String _httpSchemePrefix = 'http://';
  static const String _httpsSchemePrefix = 'https://';

  static bool _isSubagentOrConversationLink(
    String trimmedLabel,
    String trimmedUrl,
  ) {
    return trimmedUrl.startsWith(_subagentSchemePrefix) ||
        trimmedUrl.startsWith(_conversationSchemePrefix) ||
        trimmedLabel.startsWith(_atSubagentPrefix) ||
        trimmedLabel.startsWith(_atAgentPrefix);
  }

  static String _extractSubagentHandle(
    String trimmedLabel,
    String trimmedUrl,
  ) {
    String raw = '';
    if (trimmedUrl.startsWith(_subagentSchemePrefix)) {
      raw = trimmedUrl.substring(_subagentSchemePrefix.length).trim();
    } else if (trimmedUrl.startsWith(_conversationSchemePrefix)) {
      raw = trimmedUrl.substring(_conversationSchemePrefix.length).trim();
    } else if (trimmedLabel.startsWith(_atSubagentPrefix)) {
      raw = trimmedLabel.substring(_atSubagentPrefix.length).trim();
    } else if (trimmedLabel.startsWith(_atAgentPrefix)) {
      raw = trimmedLabel.substring(_atAgentPrefix.length).trim();
    }
    while (raw.startsWith(_pathSeparator)) {
      raw = raw.substring(_pathSeparator.length).trim();
    }
    if (raw.startsWith(_atSubagentPrefix)) {
      raw = raw.substring(_atSubagentPrefix.length).trim();
    } else if (raw.startsWith(_atAgentPrefix)) {
      raw = raw.substring(_atAgentPrefix.length).trim();
    }
    return raw.isEmpty
        ? (trimmedLabel.isNotEmpty ? trimmedLabel : _fallbackSubagentHandle)
        : raw;
  }

  static bool _isMarkdownFileLink(String trimmedLabel, String trimmedUrl) {
    if (trimmedUrl.startsWith(_fileSchemePrefix)) {
      return true;
    }
    if (trimmedUrl.startsWith(_httpSchemePrefix) ||
        trimmedUrl.startsWith(_httpsSchemePrefix) ||
        _isSubagentOrConversationLink(trimmedLabel, trimmedUrl)) {
      return false;
    }
    final String cleanUrlPath =
        FlmInlineCodeSpanChip.extractCleanFilePath(trimmedUrl);
    final String cleanLabelPath =
        FlmInlineCodeSpanChip.extractCleanFilePath(trimmedLabel);
    return FlmMarkdownBlockBuilders.looksLikeWorkspaceFile(trimmedUrl) ||
        FlmMarkdownBlockBuilders.looksLikeWorkspaceFile(cleanUrlPath) ||
        FlmMarkdownBlockBuilders.looksLikeWorkspaceFile(trimmedLabel) ||
        FlmMarkdownBlockBuilders.looksLikeWorkspaceFile(cleanLabelPath);
  }

  InlineSpan _buildLinkSpan(
    ThemeData theme,
    List<FlmMdInline> children,
    String url, {
    required Color codeBg,
    required Color codeBorder,
    required Color codeFg,
  }) {
    final String label = FlmMarkdownBlockBuilders.inlinesToPlainText(children);
    final String trimmedLabel = label.trim();
    final String trimmedUrl = url.trim();
    final TrajectoryQuoteLink? trajectoryLink =
        TrajectoryQuoteLink.tryParse(label, url);
    if (trajectoryLink != null) {
      final Widget quoteChip = TrajectoryLinkChip(
        link: trajectoryLink,
        isOnPrimaryBubble: isOnPrimaryBubble,
      );
      return WidgetSpan(
        alignment: PlaceholderAlignment.middle,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 2.0, vertical: 1.0),
          child: Draggable<TrajectoryQuoteLink>(
            data: trajectoryLink,
            feedback: Material(
              color: Colors.transparent,
              child: quoteChip,
            ),
            child: quoteChip,
          ),
        ),
      );
    }

    if (_isSubagentOrConversationLink(trimmedLabel, trimmedUrl)) {
      final String handle = _extractSubagentHandle(trimmedLabel, trimmedUrl);
      final String displayLabel =
          trimmedLabel.isNotEmpty ? trimmedLabel : handle;
      return WidgetSpan(
        alignment: PlaceholderAlignment.middle,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 2.0, vertical: 1.0),
          child: TrajectoryRefBadge(
            handle: '$_atSubagentPrefix$handle',
            previewSnippet: 'Subagent $displayLabel ($trimmedUrl)',
            isOnPrimaryBubble: isOnPrimaryBubble,
          ),
        ),
      );
    }

    if (_isMarkdownFileLink(trimmedLabel, trimmedUrl)) {
      String resolvedFileRef;
      if (trimmedUrl.startsWith(_fileSchemePrefix)) {
        final String strippedUri =
            trimmedUrl.substring(_fileSchemePrefix.length).trim();
        final String cleanLabelPath =
            FlmInlineCodeSpanChip.extractCleanFilePath(trimmedLabel);
        final String rootedLabel = '$_pathSeparator$trimmedLabel';
        final String rootedAnchorPrefix =
            '$_pathSeparator$cleanLabelPath$_fragmentDelimiter';
        final String rootedLinePrefix =
            '$_pathSeparator$cleanLabelPath$_lineNumberDelimiter';
        resolvedFileRef = (cleanLabelPath.isNotEmpty &&
                !trimmedLabel.startsWith(_pathSeparator) &&
                (strippedUri == rootedLabel ||
                    strippedUri.startsWith(rootedAnchorPrefix) ||
                    strippedUri.startsWith(rootedLinePrefix)))
            ? strippedUri.substring(_pathSeparator.length)
            : strippedUri;
      } else if (trimmedUrl.isNotEmpty &&
          (FlmMarkdownBlockBuilders.looksLikeWorkspaceFile(trimmedUrl) ||
              FlmMarkdownBlockBuilders.looksLikeWorkspaceFile(
                FlmInlineCodeSpanChip.extractCleanFilePath(trimmedUrl),
              ))) {
        resolvedFileRef = trimmedUrl;
      } else {
        resolvedFileRef = trimmedLabel;
      }
      return WidgetSpan(
        alignment: PlaceholderAlignment.middle,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 1.5, vertical: 0.5),
          child: FlmInlineCodeSpanChip(
            code: resolvedFileRef,
            isFileRef: true,
            codeBg: codeBg,
            codeBorder: codeBorder,
            codeFg: codeFg,
          ),
        ),
      );
    }

    final String effectiveLabel =
        trimmedLabel.isNotEmpty ? trimmedLabel : trimmedUrl;
    return WidgetSpan(
      alignment: PlaceholderAlignment.middle,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 1.5, vertical: 0.5),
        child: FlmMarkdownExternalLinkChip(
          label: effectiveLabel,
          url: trimmedUrl,
          isOnPrimaryBubble: isOnPrimaryBubble,
        ),
      ),
    );
  }

  List<InlineSpan> _buildInlineSpans(
    ThemeData theme,
    List<FlmMdInline> inlines,
  ) {
    final bool isDark = theme.brightness == Brightness.dark;
    final Color codeBg = isOnPrimaryBubble
        ? (isDark
            ? ThemeConstants.darkPrimaryBubbleCodeBg
            : theme.colorScheme.onPrimaryContainer.withValues(
                alpha: ThemeConstants.lightBubbleCodeBgOpacity,
              ))
        : (isDark
            ? ThemeConstants.darkInlineCodeBg
            : ThemeConstants.lightInlineCodeBg);
    final Color codeBorder = isOnPrimaryBubble
        ? (isDark
            ? ThemeConstants.darkPrimaryBubbleCodeBorder
            : theme.colorScheme.onPrimaryContainer.withValues(
                alpha: ThemeConstants.lightBubbleCodeBorderOpacity,
              ))
        : (isDark
            ? ThemeConstants.darkInlineCodeBorder
            : ThemeConstants.lightInlineCodeBorder);
    final Color codeFg = isOnPrimaryBubble
        ? (isDark ? Colors.white : theme.colorScheme.onPrimaryContainer)
        : (isDark
            ? ThemeConstants.darkInlineCodeFg
            : ThemeConstants.lightInlineCodeFg);
    final Color strongFg = isOnPrimaryBubble
        ? (isDark ? Colors.white : theme.colorScheme.onPrimaryContainer)
        : theme.colorScheme.onSurface;

    final (Color plainCodeBg, Color plainCodeFg) =
        FlmMarkdownBlockBuilders.resolveCachedInlineCodeColors(
      rawBg: codeBg,
      rawFg: codeFg,
      primary: theme.colorScheme.primary,
      onPrimaryContainer: theme.colorScheme.onPrimaryContainer,
      isDark: isDark,
      isOnPrimaryBubble: isOnPrimaryBubble,
    );
    final double bodyFontSize = theme.textTheme.bodyMedium?.fontSize ??
        FlmInlineCodeSpanChip.defaultBodyFontSize;
    final bool isCompactCode =
        bodyFontSize < FlmInlineCodeSpanChip.compactThresholdFontSize;
    final double plainCodeFontSize = isCompactCode
        ? (bodyFontSize * FlmInlineCodeSpanChip.compactFontScale)
        : FlmInlineCodeSpanChip.standardCodeFontSize;
    final EdgeInsets plainCodePadding = EdgeInsets.symmetric(
      horizontal: isCompactCode
          ? FlmInlineCodeSpanChip.compactPillHorizontalPad
          : FlmInlineCodeSpanChip.standardPillHorizontalPad,
      vertical: FlmInlineCodeSpanChip.standardPillVerticalPad,
    );
    final TextStyle plainCodeStyle = TextStyle(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      fontSize: plainCodeFontSize,
      fontWeight: FontWeight.w500,
      letterSpacing: ThemeConstants.inlineCodeLetterSpacing,
      color: plainCodeFg,
    );

    final List<InlineSpan> spans = <InlineSpan>[];
    for (final FlmMdInline inline in inlines) {
      if (inline is FlmMdTextInline) {
        spans.addAll(
          buildRichTextInlineSpans(
            theme: theme,
            text: inline.text,
            isOnPrimaryBubble: isOnPrimaryBubble,
            codeBg: codeBg,
            codeBorder: codeBorder,
            codeFg: codeFg,
          ),
        );
        continue;
      }
      spans.add(
        switch (inline) {
          FlmMdTextInline(:final String text) => TextSpan(text: text),
          FlmMdCodeInline(:final String code) =>
            FlmMarkdownBlockBuilders.buildInlineCodeSpan(
              code: code,
              codeBg: codeBg,
              codeBorder: codeBorder,
              codeFg: codeFg,
              plainCodeBg: plainCodeBg,
              plainCodePadding: plainCodePadding,
              plainCodeStyle: plainCodeStyle,
            ),
          FlmMdStrongInline(:final List<FlmMdInline> children) => TextSpan(
              style: TextStyle(
                fontWeight: FontWeight.w700,
                color: strongFg,
              ),
              children: _buildInlineSpans(theme, children),
            ),
          FlmMdEmphasisInline(:final List<FlmMdInline> children) => TextSpan(
              style: const TextStyle(fontStyle: FontStyle.italic),
              children: _buildInlineSpans(theme, children),
            ),
          FlmMdStrikethroughInline(:final List<FlmMdInline> children) =>
            TextSpan(
              style: const TextStyle(decoration: TextDecoration.lineThrough),
              children: _buildInlineSpans(theme, children),
            ),
          FlmMdLinkInline(
            :final List<FlmMdInline> children,
            :final String url,
          ) =>
            _buildLinkSpan(
              theme,
              children,
              url,
              codeBg: codeBg,
              codeBorder: codeBorder,
              codeFg: codeFg,
            ),
          FlmMdMathInline(:final String latex, :final MathNode? ast) =>
            WidgetSpan(
              alignment: PlaceholderAlignment.middle,
              child: FlmInlineMathView(
                latex: latex,
                ast: ast,
                style: (theme.textTheme.bodyMedium ?? const TextStyle())
                    .copyWith(color: strongFg),
              ),
            ),
          FlmMdImageInline(:final String url, :final String alt) => WidgetSpan(
              alignment: PlaceholderAlignment.middle,
              child: Padding(
                padding: const EdgeInsets.symmetric(vertical: 4.0),
                child: FlmInlineImagePreviewCard(
                  fileNameOrUrl: url,
                  altText: alt,
                  compactInline: true,
                ),
              ),
            ),
          FlmMdTaskMarkerInline(:final bool checked) => TextSpan(
              text: checked ? '☑ ' : '☐ ',
            ),
          FlmMdSoftBreakInline() => const TextSpan(text: ' '),
          FlmMdHardBreakInline() => const TextSpan(text: '\n'),
        },
      );
    }
    return spans;
  }
}
