import 'package:flutter/material.dart';

import '../../features/model/presentation/widgets/onboarding_svg_icons.dart';
import '../../features/project/presentation/workspace_browser.dart';
import '../constants/theme_constants.dart';

/// Value-equal inline code/file pill widget for [WidgetSpan] so [RenderParagraph]
/// preserves its [Element] and dispatches taps before outer [MessageBubble]
/// pointer listeners trigger rebuilds.
@immutable
class FlmInlineCodeSpanChip extends StatefulWidget {
  static const int tapDebounceMs = 120;
  static const double defaultBodyFontSize = 14.0;
  static const double compactThresholdFontSize = 12.0;
  static const double compactFontScale = 0.92;
  static const double standardCodeFontSize = 12.0;

  static const double filePillHorizontalPad = 6.0;
  static const double compactPillHorizontalPad = 2.5;
  static const double standardPillHorizontalPad = 3.5;
  static const double filePillVerticalPad = 1.5;
  static const double standardPillVerticalPad = 0.5;
  static const double nonFileBgAlpha = 0.90;
  static const double primaryBubbleLightBgAlpha = 0.11;
  static const double primaryBubbleDarkBgAlpha = 0.28;
  static const double primaryBubbleFileBorderAlpha = 0.22;
  static const double surfaceFileBorderAlpha = 0.45;
  static const double translucentAlphaThreshold = 0.50;
  static const double minReadableContrastLumDelta = 0.22;
  static const double pillBorderRadius = 5.0;
  static const double inkWellBorderRadius = 5.0;

  static const double fileIconSize = 11.5;
  static const double fileIconAlpha = 0.9;
  static const double fileIconSpacing = 4.0;
  static const double maxTapSlopDistance = 18.0;

  static const List<String> scriptFileExtensions = <String>[
    '.py',
    '.sh',
    '.rs',
  ];

  static const String _atFilePrefix = '@file:';
  static const String _fileUriPrefix = 'file://';
  static const String _tooltipSuffix =
      ' — Click to open in sidebar · Drag to prompt';
  static const String _dirTooltipSuffix = ' — Click to open folder in sidebar';

  final String code;
  final bool isFileRef;
  final Color codeBg;
  final Color codeBorder;
  final Color codeFg;

  const FlmInlineCodeSpanChip({
    super.key,
    required this.code,
    required this.isFileRef,
    required this.codeBg,
    required this.codeBorder,
    required this.codeFg,
  });

  /// Strips `@file:`, bare leading `@`, `file://`, `#L...`, and `:line` suffixes
  /// so the clean path can be opened in the File Preview Workbench.
  static String extractCleanFilePath(String rawCode) {
    String cleaned = rawCode.trim();
    if (cleaned.startsWith(_atFilePrefix)) {
      cleaned = cleaned.substring(_atFilePrefix.length).trim();
    } else if (cleaned.startsWith('@')) {
      cleaned = cleaned.substring(1).trim();
    }
    if (cleaned.startsWith(_fileUriPrefix)) {
      cleaned = cleaned.substring(_fileUriPrefix.length).trim();
    }
    final int hashIdx = cleaned.indexOf('#');
    if (hashIdx != -1) {
      cleaned = cleaned.substring(0, hashIdx).trim();
    }
    cleaned = cleaned.replaceFirst(RegExp(r':\d+(?:-\d+|:\d+)?$'), '').trim();
    return cleaned;
  }

  /// Returns `true` when [rawCode] points to a directory path (trailing `/`).
  static bool isDirectoryPath(String rawCode) {
    final String cleaned = extractCleanFilePath(rawCode);
    return cleaned.endsWith('/') && cleaned.length > 1;
  }

  /// Resolves the canonical `(bg, fg)` palette for unified workspace file/folder pills
  /// across markdown spans, [ResourcePill], and [ApprovalBar].
  static (Color, Color) resolveUnifiedFilePillColors(ThemeData theme) {
    final bool isDark = theme.brightness == Brightness.dark;
    return isDark
        ? (ThemeConstants.darkInlineCodeBg, ThemeConstants.darkInlineCodeFg)
        : (ThemeConstants.lightInlineCodeBg, ThemeConstants.lightInlineCodeFg);
  }

  /// Builds the single shared visual body used by all workspace file and folder links.
  static Widget buildUnifiedPathPillBody({
    required String label,
    required Color backgroundColor,
    required Color foregroundColor,
    required OnboardingSvgGlyph glyph,
    required IconData fallbackIcon,
    double fontSize = standardCodeFontSize,
    Widget? trailingBadge,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: filePillHorizontalPad,
        vertical: filePillVerticalPad,
      ),
      decoration: BoxDecoration(
        color: backgroundColor,
        borderRadius: BorderRadius.circular(pillBorderRadius),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: glyph,
            fallbackIcon: fallbackIcon,
            size: fileIconSize,
            color: foregroundColor.withValues(alpha: fileIconAlpha),
          ),
          const SizedBox(width: fileIconSpacing),
          Flexible(
            child: Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: fontSize,
                fontWeight: FontWeight.w500,
                letterSpacing: ThemeConstants.inlineCodeLetterSpacing,
                color: foregroundColor,
              ),
            ),
          ),
          if (trailingBadge != null) ...<Widget>[
            const SizedBox(width: fileIconSpacing),
            trailingBadge,
          ],
        ],
      ),
    );
  }

  /// Extracts only the filename (basename) plus any optional `:line` or `#Lstart-end` suffix.
  static String formatFilenameOnlyLabel(String rawCode) {
    String working = rawCode.trim();
    if (working.startsWith(_atFilePrefix)) {
      working = working.substring(_atFilePrefix.length).trim();
    } else if (working.startsWith('@')) {
      working = working.substring(1).trim();
    }
    if (working.startsWith(_fileUriPrefix)) {
      working = working.substring(_fileUriPrefix.length).trim();
    }
    final bool trailingSlash = working.endsWith('/') && working.length > 1;

    String lineSuffix = '';
    final int hashIdx = working.indexOf('#');
    if (hashIdx != -1) {
      final String fragment = working.substring(hashIdx + 1).trim();
      working = working.substring(0, hashIdx).trim();
      final Match? rangeMatch =
          RegExp(r'^[Ll]?(\d+)(?:-[Ll]?(\d+))?$').firstMatch(fragment);
      if (rangeMatch != null) {
        final String start = rangeMatch.group(1)!;
        final String? end = rangeMatch.group(2);
        lineSuffix = (end != null && end != start) ? ':$start–$end' : ':$start';
      }
    }

    final Match? colonLineMatch =
        RegExp(r':(\d+)(?:-(\d+)|:(\d+))?$').firstMatch(working);
    if (colonLineMatch != null) {
      final String start = colonLineMatch.group(1)!;
      final String? endRange = colonLineMatch.group(2);
      if (lineSuffix.isEmpty) {
        lineSuffix = (endRange != null && endRange != start)
            ? ':$start–$endRange'
            : ':$start';
      }
      working = working.substring(0, colonLineMatch.start).trim();
    }

    final List<String> segments = working
        .split(RegExp(r'[/\\]'))
        .where((String s) => s.isNotEmpty)
        .toList(growable: false);
    final String baseName = segments.isEmpty ? working : segments.last;
    return trailingSlash ? '$baseName/' : '$baseName$lineSuffix';
  }

  @override
  State<FlmInlineCodeSpanChip> createState() => _FlmInlineCodeSpanChipState();
}

class _FlmInlineCodeSpanChipState extends State<FlmInlineCodeSpanChip> {
  Offset? _pointerDownPosition;
  DateTime? _lastActivatedAt;

  void _activate() {
    final DateTime now = DateTime.now();
    if (_lastActivatedAt != null &&
        now.difference(_lastActivatedAt!) <
            const Duration(milliseconds: FlmInlineCodeSpanChip.tapDebounceMs)) {
      return;
    }
    _lastActivatedAt = now;
    final String cleanPath =
        FlmInlineCodeSpanChip.extractCleanFilePath(widget.code);
    if (FlmInlineCodeSpanChip.isDirectoryPath(widget.code)) {
      openWorkspaceDirectoryInWorkbench(context, cleanPath);
      return;
    }
    openWorkspaceFileInWorkbench(context, cleanPath);
  }

  static bool _isScriptPath(String path) {
    final String lower =
        FlmInlineCodeSpanChip.extractCleanFilePath(path).toLowerCase();
    for (final String ext in FlmInlineCodeSpanChip.scriptFileExtensions) {
      if (lower.endsWith(ext)) {
        return true;
      }
    }
    return false;
  }

  (Color, Color) _resolvePalette(
    BuildContext context, {
    required bool isFileRef,
  }) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    final bool isDark = theme.brightness == Brightness.dark;
    final Color? inheritedColor = DefaultTextStyle.of(context).style.color;

    final bool isPrimaryBubbleContext = inheritedColor ==
            colors.onPrimaryContainer ||
        inheritedColor == ThemeConstants.darkOnPrimaryBubble ||
        widget.codeBg == ThemeConstants.darkPrimaryBubbleCodeBg ||
        (widget.codeFg == colors.onPrimaryContainer &&
            widget.codeBg.a < FlmInlineCodeSpanChip.translucentAlphaThreshold);

    if (isPrimaryBubbleContext) {
      if (isDark) {
        final Color fg = ThemeConstants.darkOnPrimaryBubble;
        final Color bg = Colors.black.withValues(
          alpha: FlmInlineCodeSpanChip.primaryBubbleDarkBgAlpha,
        );
        return (bg, fg);
      }
      final Color fg = colors.onPrimaryContainer;
      final Color bg = fg.withValues(
        alpha: FlmInlineCodeSpanChip.primaryBubbleLightBgAlpha,
      );
      return (bg, fg);
    }

    Color resolvedBg = isFileRef
        ? widget.codeBg
        : (widget.codeBg.a < 1.0
            ? widget.codeBg
            : widget.codeBg.withValues(
                alpha: FlmInlineCodeSpanChip.nonFileBgAlpha,
              ));
    Color resolvedFg = widget.codeFg;
    if (resolvedBg.a >= FlmInlineCodeSpanChip.translucentAlphaThreshold &&
        (resolvedBg.computeLuminance() - resolvedFg.computeLuminance()).abs() <
            FlmInlineCodeSpanChip.minReadableContrastLumDelta) {
      resolvedBg = isDark
          ? ThemeConstants.darkInlineCodeBg
          : ThemeConstants.lightInlineCodeBg;
      resolvedFg = isDark
          ? ThemeConstants.darkInlineCodeFg
          : ThemeConstants.lightInlineCodeFg;
    }

    return (resolvedBg, resolvedFg);
  }

  @override
  Widget build(BuildContext context) {
    final String code = widget.code;
    final bool isFileRef = widget.isFileRef;
    final (Color codeBg, Color codeFg) =
        _resolvePalette(context, isFileRef: isFileRef);

    final double inheritedFontSize =
        DefaultTextStyle.of(context).style.fontSize ??
            FlmInlineCodeSpanChip.defaultBodyFontSize;
    final bool isCompactContext =
        inheritedFontSize < FlmInlineCodeSpanChip.compactThresholdFontSize;
    final double codeFontSize = isCompactContext
        ? (inheritedFontSize * FlmInlineCodeSpanChip.compactFontScale)
        : FlmInlineCodeSpanChip.standardCodeFontSize;
    final String displayLabel =
        isFileRef ? FlmInlineCodeSpanChip.formatFilenameOnlyLabel(code) : code;
    final bool isDirRef =
        isFileRef && FlmInlineCodeSpanChip.isDirectoryPath(code);

    final Widget pillContent = isFileRef
        ? FlmInlineCodeSpanChip.buildUnifiedPathPillBody(
            label: displayLabel,
            backgroundColor: codeBg,
            foregroundColor: codeFg,
            glyph: isDirRef
                ? OnboardingSvgGlyph.localFolder
                : (_isScriptPath(code)
                    ? OnboardingSvgGlyph.terminal
                    : OnboardingSvgGlyph.fileNote),
            fallbackIcon: isDirRef
                ? Icons.folder_outlined
                : (_isScriptPath(code)
                    ? Icons.terminal_rounded
                    : Icons.insert_drive_file_outlined),
            fontSize: codeFontSize,
          )
        : Container(
            padding: EdgeInsets.symmetric(
              horizontal: isCompactContext
                  ? FlmInlineCodeSpanChip.compactPillHorizontalPad
                  : FlmInlineCodeSpanChip.standardPillHorizontalPad,
              vertical: FlmInlineCodeSpanChip.standardPillVerticalPad,
            ),
            decoration: BoxDecoration(
              color: codeBg,
              borderRadius: BorderRadius.circular(
                FlmInlineCodeSpanChip.pillBorderRadius,
              ),
            ),
            child: Text(
              code,
              style: TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: codeFontSize,
                fontWeight: FontWeight.w500,
                letterSpacing: ThemeConstants.inlineCodeLetterSpacing,
                color: codeFg,
              ),
            ),
          );
    if (!isFileRef) {
      return pillContent;
    }
    final String cleanFilePath =
        FlmInlineCodeSpanChip.extractCleanFilePath(code);
    final String normalizedDragRef = code.startsWith('@') &&
            !code.startsWith(FlmInlineCodeSpanChip._atFilePrefix)
        ? code.substring(1)
        : code;
    final String dragPayload =
        normalizedDragRef.startsWith(FlmInlineCodeSpanChip._atFilePrefix)
            ? normalizedDragRef
            : '${FlmInlineCodeSpanChip._atFilePrefix}$normalizedDragRef';
    return Draggable<String>(
      data: dragPayload,
      feedback: Material(
        color: Colors.transparent,
        child: pillContent,
      ),
      child: Tooltip(
        message: isDirRef
            ? '$cleanFilePath${FlmInlineCodeSpanChip._dirTooltipSuffix}'
            : '$cleanFilePath${FlmInlineCodeSpanChip._tooltipSuffix}',
        child: Listener(
          behavior: HitTestBehavior.opaque,
          onPointerDown: (PointerDownEvent event) {
            _pointerDownPosition = event.position;
          },
          onPointerUp: (PointerUpEvent event) {
            final Offset? down = _pointerDownPosition;
            _pointerDownPosition = null;
            if (down != null &&
                (event.position - down).distance <=
                    FlmInlineCodeSpanChip.maxTapSlopDistance) {
              _activate();
            }
          },
          child: Material(
            color: Colors.transparent,
            child: InkWell(
              key: Key('inline_code_file_pill_$code'),
              borderRadius: BorderRadius.circular(
                FlmInlineCodeSpanChip.inkWellBorderRadius,
              ),
              onTap: _activate,
              child: pillContent,
            ),
          ),
        ),
      ),
    );
  }
}
