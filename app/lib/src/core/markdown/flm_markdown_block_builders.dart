export 'flm_code_block_collapse_bar.dart';
export 'flm_code_block_header.dart';
export 'flm_inline_code_span_chip.dart';
export 'html_fence_preview_modal.dart';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../constants/layout_constants.dart';
import '../constants/theme_constants.dart';
import '../services/script_runner_service.dart';
import '../widgets/flm_commentable_selection_area.dart';
import '../widgets/separated_selection_scope.dart';
import 'code_block_runner.dart';
import 'code_word_wrap_helper.dart';
import 'flm_ascii_art_helper.dart';
import 'flm_code_block_collapse_bar.dart';
import 'flm_code_block_header.dart';
import 'flm_inline_code_span_chip.dart';
import 'flm_markdown_ast.dart';
import 'html_fence_preview_modal.dart';
import 'rust_markdown_bridge.dart';

/// Renders token-level syntax-highlighted source code with line numbers using
/// the shared Rust `flm-markdown` highlighter (`RustMarkdownBridge.highlightFile`).
class FlmHighlightedCodeView extends StatefulWidget {
  const FlmHighlightedCodeView({
    super.key,
    required this.filenameOrLang,
    required this.code,
    this.sourceLabel,
    this.precomputedLines,
    this.showHeader = false,
    this.embeddedInWorkbench = false,
    this.initialWordWrap = true,
    this.wordWrap,
    this.maxLinesBeforeCollapse,
    this.onWordWrapChanged,
    this.onLineCommentTap,
    this.onLineCommentSubmit,
    this.lineCommentsByLine,
  });

  final String filenameOrLang;
  final String code;
  final String? sourceLabel;
  final List<FlmHighlightedLine>? precomputedLines;
  final bool showHeader;
  final bool embeddedInWorkbench;
  final bool initialWordWrap;
  final bool? wordWrap;
  final int? maxLinesBeforeCollapse;
  final ValueChanged<bool>? onWordWrapChanged;
  final ValueChanged<int>? onLineCommentTap;
  final void Function(int lineNumber, String comment)? onLineCommentSubmit;
  final Map<int, List<String>>? lineCommentsByLine;

  @override
  State<FlmHighlightedCodeView> createState() => _FlmHighlightedCodeViewState();
}

class _FlmHighlightedCodeViewState extends State<FlmHighlightedCodeView> {
  static const int _collapseThresholdLines = 6;
  static const int _initialVisibleLines = 4;
  bool _isExpanded = false;
  CodeBlockExecutionResult? _runResult;
  late bool _wordWrap = widget.wordWrap ??
      (FlmAsciiArtHelper.isAsciiArtLanguage(widget.filenameOrLang) ||
              FlmAsciiArtHelper.containsAsciiArt(widget.code)
          ? false
          : widget.initialWordWrap);

  bool get _effectiveWordWrap => widget.wordWrap ?? _wordWrap;

  void _toggleWordWrap() {
    final bool next = !_effectiveWordWrap;
    setState(() {
      _wordWrap = next;
    });
    widget.onWordWrapChanged?.call(next);
  }

  void _applyRunResult(CodeBlockExecutionResult res) {
    setState(() {
      _runResult = res;
    });
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      final ScrollableState? scrollable = Scrollable.maybeOf(context);
      if (scrollable != null && scrollable.position.hasPixels) {
        final ScrollPosition pos = scrollable.position;
        if (pos.maxScrollExtent > pos.pixels &&
            pos.maxScrollExtent - pos.pixels <= 220.0) {
          pos.animateTo(
            pos.maxScrollExtent,
            duration: const Duration(milliseconds: 180),
            curve: Curves.easeOutCubic,
          );
          return;
        }
      }
      Scrollable.ensureVisible(
        context,
        duration: const Duration(milliseconds: 180),
        curve: Curves.easeOutCubic,
        alignmentPolicy: ScrollPositionAlignmentPolicy.keepVisibleAtEnd,
      );
    });
  }

  Future<void> _runCode() async {
    ScriptRunnerService? runner;
    if (!CodeBlockRunner.isShellLanguage(widget.filenameOrLang)) {
      try {
        runner = ProviderScope.containerOf(context, listen: false)
            .read(scriptRunnerServiceProvider);
      } on StateError {
        runner = null;
      }
    }
    final CodeBlockExecutionResult syncRes = CodeBlockRunner.executeSnippet(
      language: widget.filenameOrLang,
      code: widget.code,
      scriptRunner: runner,
      routeShellToTerminal: runner == null,
    );
    if (syncRes.exitCode != CodeBlockRunner.executionUnavailableExitCode ||
        runner == null ||
        runner is UnavailableScriptRunnerService) {
      _applyRunResult(syncRes);
      return;
    }
    final CodeBlockExecutionResult asyncRes =
        await CodeBlockRunner.executeSnippetAsync(
      language: widget.filenameOrLang,
      code: widget.code,
      scriptRunner: runner,
      routeShellToTerminal: false,
    );
    if (mounted) {
      _applyRunResult(asyncRes);
    }
  }

  String? _cachedHighlightLang;
  String? _cachedHighlightCode;
  List<FlmHighlightedLine>? _cachedHighlightedLines;
  String? _cachedPreviewHtmlLang;
  String? _cachedPreviewHtmlCode;
  bool? _cachedPreviewableHtml;

  List<FlmHighlightedLine>? _memoWrapLines;
  int _memoWrapVisibleCount = -1;
  int _memoWrapMaxChars = -1;
  List<WrappedVisualCodeRow>? _memoWrappedRows;

  bool _resolveCanPreviewHtml() {
    if (widget.embeddedInWorkbench) {
      return false;
    }
    final bool? cached = _cachedPreviewableHtml;
    if (cached != null &&
        _cachedPreviewHtmlLang == widget.filenameOrLang &&
        _cachedPreviewHtmlCode == widget.code) {
      return cached;
    }
    final bool previewable = HtmlFencePreviewHelper.isPreviewableHtml(
      language: widget.filenameOrLang,
      code: widget.code,
    );
    _cachedPreviewHtmlLang = widget.filenameOrLang;
    _cachedPreviewHtmlCode = widget.code;
    _cachedPreviewableHtml = previewable;
    return previewable;
  }

  List<FlmHighlightedLine> _trimTrailingNewlinePhantomLine(
    List<FlmHighlightedLine> sourceLines,
  ) {
    if (sourceLines.length > 1 &&
        widget.code.endsWith('\n') &&
        sourceLines.last.text.isEmpty) {
      return sourceLines.sublist(0, sourceLines.length - 1);
    }
    return sourceLines;
  }

  List<FlmHighlightedLine> _resolveLines() {
    final List<FlmHighlightedLine>? precomputed = widget.precomputedLines;
    if (precomputed != null) {
      return _trimTrailingNewlinePhantomLine(precomputed);
    }
    final List<FlmHighlightedLine>? cached = _cachedHighlightedLines;
    if (cached != null &&
        _cachedHighlightLang == widget.filenameOrLang &&
        _cachedHighlightCode == widget.code) {
      return cached;
    }
    final List<FlmHighlightedLine> computed = _trimTrailingNewlinePhantomLine(
      RustMarkdownBridge.highlightFile(
        widget.filenameOrLang,
        widget.code,
      ),
    );
    _cachedHighlightLang = widget.filenameOrLang;
    _cachedHighlightCode = widget.code;
    _cachedHighlightedLines = computed;
    return computed;
  }

  List<WrappedVisualCodeRow> _resolveWrappedRows({
    required List<FlmHighlightedLine> lines,
    required int visibleCount,
    required int maxCharsPerLine,
  }) {
    final List<WrappedVisualCodeRow>? cached = _memoWrappedRows;
    if (cached != null &&
        identical(_memoWrapLines, lines) &&
        _memoWrapVisibleCount == visibleCount &&
        _memoWrapMaxChars == maxCharsPerLine) {
      return cached;
    }
    final List<WrappedVisualCodeRow> computed = buildWrappedVisualCodeRows(
      lines: lines,
      visibleCount: visibleCount,
      maxCharsPerLine: maxCharsPerLine,
    );
    _memoWrapLines = lines;
    _memoWrapVisibleCount = visibleCount;
    _memoWrapMaxChars = maxCharsPerLine;
    _memoWrappedRows = computed;
    return computed;
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;
    final List<FlmHighlightedLine> lines = _resolveLines();
    final int headerLineCount = lines.length;
    final int lineCount = lines.isEmpty ? 1 : lines.length;
    final int gutterDigits = lineCount.toString().length.clamp(2, 6);
    final double gutterWidth = (gutterDigits * 9.0) + 12.0;
    final int collapseThreshold =
        widget.maxLinesBeforeCollapse ?? _collapseThresholdLines;
    final bool canCollapse = lines.length > collapseThreshold;
    final int visibleCount =
        (canCollapse && !_isExpanded) ? _initialVisibleLines : lines.length;
    final bool wrapEnabled = _effectiveWordWrap;
    final bool canRun = !widget.embeddedInWorkbench &&
        CodeBlockRunner.isRunnableLanguage(widget.filenameOrLang);
    final bool canPreviewHtml = _resolveCanPreviewHtml();

    return Container(
      decoration: BoxDecoration(
        color: isDark ? ThemeConstants.codeBgDark : ThemeConstants.codeBgLight,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          if (widget.showHeader)
            SelectionContainer.disabled(
              child: FlmCodeBlockHeader(
                lineCount: headerLineCount,
                filenameOrLang: widget.filenameOrLang,
                code: widget.code,
                embeddedInWorkbench: widget.embeddedInWorkbench,
                canRun: canRun,
                canSaveToWorkspace: !widget.embeddedInWorkbench,
                wrapEnabled: wrapEnabled,
                onRun: _runCode,
                onSaveToWorkspace: () => CodeBlockRunner.saveSnippetToWorkspace(
                  context,
                  language: widget.filenameOrLang,
                  code: widget.code,
                ),
                onPreviewHtml: canPreviewHtml
                    ? () => showHtmlFencePreviewModal(
                          context,
                          html: widget.code,
                          title: HtmlFencePreviewHelper.resolveModalTitle(
                            widget.filenameOrLang,
                          ),
                        )
                    : null,
                onExpand: () => CodeBlockExpandedModal.show(
                  context,
                  filenameOrLang: widget.filenameOrLang,
                  sourceLabel: widget.sourceLabel,
                  code: widget.code,
                  lines: lines,
                  initialWordWrap: wrapEnabled,
                ),
                onToggleWordWrap: _toggleWordWrap,
              ),
            ),
          Padding(
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingSmall,
              vertical: LayoutConstants.spacingSmall,
            ),
            child: _wrapSelectionIfNeeded(
              context,
              _buildCodeBody(
                isDark: isDark,
                lines: lines,
                visibleCount: visibleCount,
                gutterWidth: gutterWidth,
                wrapEnabled: wrapEnabled,
              ),
            ),
          ),
          if (canCollapse)
            SelectionContainer.disabled(
              child: FlmCodeBlockCollapseBar(
                isExpanded: _isExpanded,
                initialVisibleLines: _initialVisibleLines,
                totalLines: lines.length,
                visibleCount: visibleCount,
                onToggle: () => setState(() => _isExpanded = !_isExpanded),
              ),
            ),
          if (_runResult != null)
            CodeBlockRunOutputDrawer(
              result: _runResult!,
              onClose: () => setState(() => _runResult = null),
            ),
        ],
      ),
    );
  }

  Widget _buildCodeBody({
    required bool isDark,
    required List<FlmHighlightedLine> lines,
    required int visibleCount,
    required double gutterWidth,
    required bool wrapEnabled,
  }) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        if (!wrapEnabled) {
          return FlmUnwrappedCodeBody(
            isDark: isDark,
            lines: lines,
            visibleCount: visibleCount,
            gutterWidth: gutterWidth,
            onLineCommentTap: widget.onLineCommentTap,
            onLineCommentSubmit: widget.onLineCommentSubmit,
            lineCommentsByLine: widget.lineCommentsByLine,
          );
        }
        final double availableCodeWidth = (constraints.maxWidth -
                gutterWidth -
                LayoutConstants.spacingMedium -
                16.0)
            .clamp(120.0, 4000.0);
        final int maxCharsPerLine =
            (availableCodeWidth / 7.55).floor().clamp(18, 400);
        final List<WrappedVisualCodeRow> wrappedRows = _resolveWrappedRows(
          lines: lines,
          visibleCount: visibleCount,
          maxCharsPerLine: maxCharsPerLine,
        );
        return FlmWrappedCodeBody(
          isDark: isDark,
          wrappedRows: wrappedRows,
          gutterWidth: gutterWidth,
          onLineCommentTap: widget.onLineCommentTap,
          onLineCommentSubmit: widget.onLineCommentSubmit,
          lineCommentsByLine: widget.lineCommentsByLine,
        );
      },
    );
  }

  Widget _wrapSelectionIfNeeded(BuildContext context, Widget child) {
    if (SelectionContainer.maybeOf(context) != null) {
      return child;
    }
    final String effectiveSourceLabel =
        (widget.sourceLabel != null && widget.sourceLabel!.trim().isNotEmpty)
            ? widget.sourceLabel!.trim()
            : widget.filenameOrLang;
    final bool looksLikeFile = effectiveSourceLabel.contains('/') ||
        (effectiveSourceLabel.contains('.') &&
            !effectiveSourceLabel.contains('#'));
    return FlmCommentableSelectionArea(
      sourceLabel: effectiveSourceLabel,
      fullSourceText: widget.code,
      isWorkspaceFile: looksLikeFile,
      child: child,
    );
  }
}

/// GitHub-flavored Markdown alert categories (`[!NOTE]`, `[!TIP]`, `[!IMPORTANT]`, `[!WARNING]`, `[!CAUTION]`).
enum FlmMarkdownAlertKind {
  note(
    marker: '[!NOTE]',
    label: 'Note',
    icon: Icons.info_outline_rounded,
    accentColor: Color(0xFF2F81F7),
  ),
  tip(
    marker: '[!TIP]',
    label: 'Tip',
    icon: Icons.lightbulb_outline_rounded,
    accentColor: Color(0xFF3FB950),
  ),
  important(
    marker: '[!IMPORTANT]',
    label: 'Important',
    icon: Icons.priority_high_rounded,
    accentColor: Color(0xFFA371F7),
  ),
  warning(
    marker: '[!WARNING]',
    label: 'Warning',
    icon: Icons.warning_amber_rounded,
    accentColor: Color(0xFFD29922),
  ),
  caution(
    marker: '[!CAUTION]',
    label: 'Caution',
    icon: Icons.error_outline_rounded,
    accentColor: Color(0xFFF85149),
  );

  final String marker;
  final String label;
  final IconData icon;
  final Color accentColor;

  const FlmMarkdownAlertKind({
    required this.marker,
    required this.label,
    required this.icon,
    required this.accentColor,
  });
}

typedef _InlineCodeContrastCacheKey = (
  Color,
  Color,
  Color,
  Color,
  bool,
  bool,
);

/// Helper functions for markdown block and inline AST rendering.
abstract final class FlmMarkdownBlockBuilders {
  /// Trailing-newline-safe line counter matching POSIX / Rust `str::lines()` semantics.
  static int countTextLines(String text) {
    if (text.isEmpty) {
      return 0;
    }
    final String trimmed = text.endsWith('\r\n')
        ? text.substring(0, text.length - 2)
        : (text.endsWith('\n') ? text.substring(0, text.length - 1) : text);
    if (trimmed.isEmpty) {
      return 1;
    }
    return trimmed.split('\n').length;
  }

  static const int _maxContrastCacheEntries = 64;
  static const int _maxFileRefCodeLength = 80;
  static final Map<_InlineCodeContrastCacheKey, (Color, Color)>
      _inlineCodeContrastCache =
      <_InlineCodeContrastCacheKey, (Color, Color)>{};

  /// Resolves WCAG-safe `(codeBg, codeFg)` inline code pill colors in O(1) via
  /// a bounded cache keyed on `(bg, fg, primary, onPrimaryContainer, isDark, isOnPrimaryBubble)`
  /// so `Color.computeLuminance()` is not repeated on every inline backtick span.
  static (Color, Color) resolveCachedInlineCodeColors({
    required Color rawBg,
    required Color rawFg,
    required Color primary,
    required Color onPrimaryContainer,
    required bool isDark,
    required bool isOnPrimaryBubble,
  }) {
    final _InlineCodeContrastCacheKey key = (
      rawBg,
      rawFg,
      primary,
      onPrimaryContainer,
      isDark,
      isOnPrimaryBubble,
    );
    final (Color, Color)? cached = _inlineCodeContrastCache[key];
    if (cached != null) {
      return cached;
    }
    final (Color, Color) resolved;
    if (isOnPrimaryBubble) {
      resolved = isDark
          ? (
              Colors.black.withValues(
                alpha: FlmInlineCodeSpanChip.primaryBubbleDarkBgAlpha,
              ),
              ThemeConstants.darkOnPrimaryBubble,
            )
          : (
              onPrimaryContainer.withValues(
                alpha: FlmInlineCodeSpanChip.primaryBubbleLightBgAlpha,
              ),
              onPrimaryContainer,
            );
    } else {
      Color bg = rawBg.a < 1.0
          ? rawBg
          : rawBg.withValues(alpha: FlmInlineCodeSpanChip.nonFileBgAlpha);
      Color fg = rawFg;
      if (bg.a >= FlmInlineCodeSpanChip.translucentAlphaThreshold &&
          (bg.computeLuminance() - fg.computeLuminance()).abs() <
              FlmInlineCodeSpanChip.minReadableContrastLumDelta) {
        bg = isDark
            ? ThemeConstants.darkInlineCodeBg
            : ThemeConstants.lightInlineCodeBg;
        fg = isDark
            ? ThemeConstants.darkInlineCodeFg
            : ThemeConstants.lightInlineCodeFg;
      }
      resolved = (bg, fg);
    }
    if (_inlineCodeContrastCache.length >= _maxContrastCacheEntries) {
      _inlineCodeContrastCache.remove(_inlineCodeContrastCache.keys.first);
    }
    _inlineCodeContrastCache[key] = resolved;
    return resolved;
  }

  /// Builds a lightweight inline code [WidgetSpan], promoting workspace file
  /// references to interactive [FlmInlineCodeSpanChip]s and rendering plain code
  /// spans directly with O(1) cached contrast colors.
  static InlineSpan buildInlineCodeSpan({
    required String code,
    required Color codeBg,
    required Color codeBorder,
    required Color codeFg,
    required Color plainCodeBg,
    required EdgeInsets plainCodePadding,
    required TextStyle plainCodeStyle,
  }) {
    final String trimmedCode = code.trim();
    final bool maybeFileOrDirRef = trimmedCode.isNotEmpty &&
        !trimmedCode.contains(' ') &&
        trimmedCode.length <= _maxFileRefCodeLength &&
        (trimmedCode.contains('.') ||
            trimmedCode.startsWith('@') ||
            trimmedCode.endsWith('/'));
    final bool isFileRef = maybeFileOrDirRef &&
        (looksLikeWorkspaceFile(trimmedCode) ||
            looksLikeWorkspaceDirectory(trimmedCode) ||
            looksLikeWorkspaceFile(
              FlmInlineCodeSpanChip.extractCleanFilePath(trimmedCode),
            ));
    if (isFileRef) {
      return WidgetSpan(
        alignment: PlaceholderAlignment.middle,
        child: FlmInlineCodeSpanChip(
          code: code,
          isFileRef: true,
          codeBg: codeBg,
          codeBorder: codeBorder,
          codeFg: codeFg,
        ),
      );
    }
    return WidgetSpan(
      alignment: PlaceholderAlignment.middle,
      child: Container(
        padding: plainCodePadding,
        decoration: BoxDecoration(
          color: plainCodeBg,
          borderRadius: const BorderRadius.all(
            Radius.circular(FlmInlineCodeSpanChip.pillBorderRadius),
          ),
        ),
        child: Text(code, style: plainCodeStyle),
      ),
    );
  }

  static const List<String> workspaceFileExtensions = <String>[
    '.py',
    '.rs',
    '.sh',
    '.md',
    '.csv',
    '.json',
    '.jsonl',
    '.toml',
    '.yaml',
    '.yml',
    '.wgsl',
    '.dart',
    '.ts',
    '.tsx',
    '.js',
    '.jsx',
    '.mjs',
    '.cjs',
    '.html',
    '.htm',
    '.css',
    '.scss',
    '.sass',
    '.less',
    '.vue',
    '.svelte',
    '.c',
    '.cc',
    '.cpp',
    '.h',
    '.hpp',
    '.go',
    '.kt',
    '.kts',
    '.java',
    '.swift',
    '.sql',
    '.xml',
    '.lock',
    '.ini',
    '.cfg',
    '.conf',
    '.env',
    '.proto',
    '.graphql',
    '.wasm',
    '.pdf',
    '.txt',
    '.svg',
    '.png',
    '.jpg',
    '.jpeg',
    '.webp',
    '.gif',
  ];

  static final RegExp _relativeWorkspaceDirPattern = RegExp(
    r'^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*/$',
  );

  static (FlmMarkdownAlertKind, List<FlmMdBlock>)? tryExtractAlert(
    List<FlmMdBlock> blocks,
  ) {
    if (blocks.isEmpty || blocks.first is! FlmMdParagraphBlock) {
      return null;
    }
    final FlmMdParagraphBlock firstPara = blocks.first as FlmMdParagraphBlock;
    if (firstPara.inlines.isEmpty ||
        firstPara.inlines.first is! FlmMdTextInline) {
      return null;
    }
    final String rawFirstText =
        (firstPara.inlines.first as FlmMdTextInline).text.trimLeft();
    final String upperFirstText = rawFirstText.toUpperCase();
    FlmMarkdownAlertKind? matchedKind;
    for (final FlmMarkdownAlertKind candidate in FlmMarkdownAlertKind.values) {
      if (upperFirstText.startsWith(candidate.marker)) {
        matchedKind = candidate;
        break;
      }
    }
    if (matchedKind == null) {
      return null;
    }
    final String remainder =
        rawFirstText.substring(matchedKind.marker.length).trimLeft();
    final List<FlmMdInline> updatedInlines = <FlmMdInline>[];
    int startRestIdx = 1;
    if (remainder.isNotEmpty) {
      updatedInlines.add(FlmMdTextInline(remainder));
    } else {
      while (startRestIdx < firstPara.inlines.length &&
          (firstPara.inlines[startRestIdx] is FlmMdSoftBreakInline ||
              firstPara.inlines[startRestIdx] is FlmMdHardBreakInline)) {
        startRestIdx++;
      }
    }
    for (int i = startRestIdx; i < firstPara.inlines.length; i++) {
      updatedInlines.add(firstPara.inlines[i]);
    }
    final List<FlmMdBlock> remainingBlocks = <FlmMdBlock>[
      if (updatedInlines.isNotEmpty)
        FlmMdParagraphBlock(inlines: updatedInlines),
      ...blocks.sublist(1),
    ];
    return (matchedKind, remainingBlocks);
  }

  static Widget buildBlockquote({
    required ThemeData theme,
    required List<FlmMdBlock> blocks,
    required Widget Function(FlmMdBlock block) blockBuilder,
  }) {
    final (FlmMarkdownAlertKind, List<FlmMdBlock>)? alert =
        tryExtractAlert(blocks);
    if (alert != null) {
      final (FlmMarkdownAlertKind kind, List<FlmMdBlock> bodyBlocks) = alert;
      final bool isDark = theme.brightness == Brightness.dark;
      return Container(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: 8,
        ),
        decoration: BoxDecoration(
          color: kind.accentColor.withValues(alpha: isDark ? 0.10 : 0.07),
          borderRadius: const BorderRadius.only(
            topRight: Radius.circular(LayoutConstants.radiusSmall),
            bottomRight: Radius.circular(LayoutConstants.radiusSmall),
          ),
          border: Border(
            left: BorderSide(
              color: kind.accentColor,
              width: 3.5,
            ),
          ),
        ),
        child: SeparatedSelectionScope(
          separator: '\n\n',
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Icon(kind.icon, size: 15, color: kind.accentColor),
                  const SizedBox(width: 6),
                  Text(
                    kind.label,
                    style: theme.textTheme.labelMedium?.copyWith(
                      color: kind.accentColor,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ],
              ),
              if (bodyBlocks.isNotEmpty) ...<Widget>[
                const SizedBox(height: 4),
                ...bodyBlocks.map(blockBuilder),
              ],
            ],
          ),
        ),
      );
    }

    return Container(
      padding: const EdgeInsets.only(
        left: LayoutConstants.spacingMedium,
        top: 4,
        bottom: 4,
      ),
      decoration: const BoxDecoration(
        border: Border(
          left: BorderSide(
            color: ThemeConstants.primarySeedColor,
            width: 3,
          ),
        ),
      ),
      child: SeparatedSelectionScope(
        separator: '\n\n',
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: blocks.map(blockBuilder).toList(growable: false),
        ),
      ),
    );
  }

  static bool looksLikeWorkspaceFile(String code) {
    final trimmed = code.trim();
    if (trimmed.isEmpty || trimmed.contains(' ') || trimmed.length > 80) {
      return false;
    }
    final lower = trimmed.toLowerCase();
    return workspaceFileExtensions.any(lower.endsWith) ||
        lower.startsWith('@file:');
  }

  static bool looksLikeWorkspaceDirectory(String code) {
    final String trimmed = code.trim();
    if (trimmed.isEmpty ||
        trimmed.length > 80 ||
        trimmed.contains('://') ||
        trimmed == './' ||
        trimmed == '../') {
      return false;
    }
    return _relativeWorkspaceDirPattern.hasMatch(trimmed);
  }

  static String inlinesToPlainText(List<FlmMdInline> inlines) {
    final StringBuffer buf = StringBuffer();
    for (final FlmMdInline inline in inlines) {
      switch (inline) {
        case FlmMdTextInline(:final String text):
          buf.write(text);
        case FlmMdCodeInline(:final String code):
          buf.write(code);
        case FlmMdStrongInline(:final List<FlmMdInline> children):
        case FlmMdEmphasisInline(:final List<FlmMdInline> children):
        case FlmMdStrikethroughInline(:final List<FlmMdInline> children):
        case FlmMdLinkInline(:final List<FlmMdInline> children):
          buf.write(inlinesToPlainText(children));
        case FlmMdImageInline(:final String alt):
          buf.write(alt);
        case FlmMdMathInline(:final String latex):
          buf.write(latex);
        case FlmMdTaskMarkerInline(:final bool checked):
          buf.write(checked ? '[x]' : '[ ]');
        case FlmMdSoftBreakInline():
        case FlmMdHardBreakInline():
          buf.write(' ');
      }
    }
    return buf.toString();
  }
}
