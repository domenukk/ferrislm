import 'dart:convert' show base64Decode;
import 'dart:typed_data';

import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/rich_media_and_data_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/markdown/flm_markdown_view.dart';

/// Interactive inline image & SVG vector viewer used both in `FilePreviewWorkbench`
/// and inside `FlmMarkdownDocumentView` (`![alt](url)`).
class FlmInlineImagePreviewCard extends StatefulWidget {
  final String fileNameOrUrl;
  final String? altText;
  final String? svgOrDataContent;
  final int? sizeBytes;
  final bool compactInline;

  const FlmInlineImagePreviewCard({
    super.key,
    required this.fileNameOrUrl,
    this.altText,
    this.svgOrDataContent,
    this.sizeBytes,
    this.compactInline = false,
  });

  @override
  State<FlmInlineImagePreviewCard> createState() =>
      _FlmInlineImagePreviewCardState();
}

class _FlmInlineImagePreviewCardState extends State<FlmInlineImagePreviewCard> {
  double _zoom = RichMediaAndDataConstants.defaultZoom;
  bool _checkerboardBg = true;
  bool _showSvgSource = false;
  Uint8List? _cachedMemoryBytes;

  @override
  void initState() {
    super.initState();
    _cachedMemoryBytes = _tryDecodeDataUriBytes();
  }

  @override
  void didUpdateWidget(covariant FlmInlineImagePreviewCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.fileNameOrUrl != widget.fileNameOrUrl ||
        oldWidget.svgOrDataContent != widget.svgOrDataContent) {
      _cachedMemoryBytes = _tryDecodeDataUriBytes();
    }
  }

  bool get _isSvg =>
      widget.fileNameOrUrl.toLowerCase().endsWith('.svg') ||
      (widget.svgOrDataContent?.trimLeft().startsWith('<svg') ?? false);

  Uint8List? _tryDecodeDataUriBytes() {
    final String src = widget.svgOrDataContent ?? widget.fileNameOrUrl;
    if (src.startsWith('data:image/') && src.contains(';base64,')) {
      final int commaIdx = src.indexOf(';base64,') + 8;
      try {
        return base64Decode(src.substring(commaIdx).trim());
      } on FormatException catch (err) {
        debugPrint('[FlmInlineImagePreviewCard] base64Decode error: $err');
        return null;
      }
    }
    return null;
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final Uint8List? memoryBytes = _cachedMemoryBytes;
    final String ext = widget.fileNameOrUrl.contains('.')
        ? widget.fileNameOrUrl.split('.').last.toUpperCase()
        : RichMediaAndDataConstants.defaultImageFallback;

    return Container(
      key: RichMediaAndDataConstants.inlineImageCardKey,
      margin: EdgeInsets.symmetric(vertical: widget.compactInline ? 6.0 : 0.0),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest
            .withValues(alpha: RichMediaAndDataConstants.containerBgAlpha),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        border: Border.all(
          color: theme.colorScheme.outlineVariant.withValues(
              alpha: RichMediaAndDataConstants.containerBorderAlpha),
        ),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _buildHeaderBar(theme),
          _buildCanvasOrSource(theme, memoryBytes),
          _buildStatusBar(theme, ext),
        ],
      ),
    );
  }

  Widget _buildHeaderBar(ThemeData theme) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 6.0),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest
            .withValues(alpha: RichMediaAndDataConstants.headerBgAlpha),
        border: Border(
          bottom: BorderSide(
            color: theme.colorScheme.outlineVariant
                .withValues(alpha: RichMediaAndDataConstants.headerBorderAlpha),
          ),
        ),
      ),
      child: Wrap(
        alignment: WrapAlignment.spaceBetween,
        crossAxisAlignment: WrapCrossAlignment.center,
        spacing: 6.0,
        runSpacing: 4.0,
        children: <Widget>[
          _buildHeaderTitle(theme),
          _buildHeaderControls(theme),
        ],
      ),
    );
  }

  Widget _buildHeaderTitle(ThemeData theme) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Icon(
          _isSvg ? Icons.polyline_rounded : Icons.image_outlined,
          size: RichMediaAndDataConstants.headerIconSize,
          color: ThemeConstants.rustAccentGlow,
        ),
        const SizedBox(width: 6.0),
        ConstrainedBox(
          constraints: const BoxConstraints(
            maxWidth: RichMediaAndDataConstants.maxTitleWidth,
          ),
          child: Text(
            widget.altText?.isNotEmpty == true
                ? widget.altText!
                : widget.fileNameOrUrl,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelSmall?.copyWith(
              fontWeight: FontWeight.w700,
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: RichMediaAndDataConstants.statusFontSize + 1.0,
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildHeaderControls(ThemeData theme) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (_isSvg &&
            (widget.svgOrDataContent?.isNotEmpty ?? false)) ...<Widget>[
          _buildSvgModeToggle(theme),
          const SizedBox(width: 4.0),
        ],
        InkWell(
          key: RichMediaAndDataConstants.imageZoomOutButtonKey,
          onTap: () => setState(
            () => _zoom = (_zoom - RichMediaAndDataConstants.zoomStep).clamp(
              RichMediaAndDataConstants.minZoom,
              RichMediaAndDataConstants.maxZoom,
            ),
          ),
          child: const Padding(
            padding: EdgeInsets.all(3.0),
            child: Icon(
              Icons.remove_rounded,
              size: RichMediaAndDataConstants.actionIconSize,
            ),
          ),
        ),
        InkWell(
          key: RichMediaAndDataConstants.imageZoomResetButtonKey,
          onTap: () => setState(
            () => _zoom = RichMediaAndDataConstants.defaultZoom,
          ),
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 4.0),
            child: Text(
              RichMediaAndDataConstants.zoomPercentage(_zoom),
              style: const TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: RichMediaAndDataConstants.zoomFontSize,
                fontWeight: FontWeight.w700,
              ),
            ),
          ),
        ),
        InkWell(
          key: RichMediaAndDataConstants.imageZoomInButtonKey,
          onTap: () => setState(
            () => _zoom = (_zoom + RichMediaAndDataConstants.zoomStep).clamp(
              RichMediaAndDataConstants.minZoom,
              RichMediaAndDataConstants.maxZoom,
            ),
          ),
          child: const Padding(
            padding: EdgeInsets.all(3.0),
            child: Icon(
              Icons.add_rounded,
              size: RichMediaAndDataConstants.actionIconSize,
            ),
          ),
        ),
        const SizedBox(width: 4.0),
        InkWell(
          key: RichMediaAndDataConstants.imageCanvasBgToggleKey,
          onTap: () => setState(() => _checkerboardBg = !_checkerboardBg),
          child: Padding(
            padding: const EdgeInsets.all(3.0),
            child: Icon(
              _checkerboardBg
                  ? Icons.grid_on_rounded
                  : Icons.dark_mode_outlined,
              size: RichMediaAndDataConstants.bgToggleIconSize,
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildSvgModeToggle(ThemeData theme) {
    return InkWell(
      key: RichMediaAndDataConstants.svgPreviewModeToggleKey,
      borderRadius: BorderRadius.circular(4.0),
      onTap: () => setState(() => _showSvgSource = !_showSvgSource),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 2.0),
        decoration: BoxDecoration(
          color: _showSvgSource
              ? theme.colorScheme.primaryContainer
              : theme.colorScheme.surface,
          borderRadius: BorderRadius.circular(4.0),
          border: Border.all(color: theme.colorScheme.outlineVariant),
        ),
        child: Text(
          _showSvgSource
              ? RichMediaAndDataConstants.svgVectorLabel
              : RichMediaAndDataConstants.svgXmlLabel,
          style: TextStyle(
            fontSize: RichMediaAndDataConstants.toggleButtonFontSize,
            fontWeight: FontWeight.w700,
            color: theme.colorScheme.primary,
          ),
        ),
      ),
    );
  }

  Widget _buildCanvasOrSource(ThemeData theme, Uint8List? memoryBytes) {
    if (_isSvg && _showSvgSource && widget.svgOrDataContent != null) {
      return FlmHighlightedCodeView(
        key: RichMediaAndDataConstants.svgXmlSourcePreviewKey,
        filenameOrLang: widget.fileNameOrUrl,
        code: widget.svgOrDataContent!,
        showHeader: false,
      );
    }
    return SizedBox(
      key: RichMediaAndDataConstants.imageCanvasKey,
      height: widget.compactInline
          ? RichMediaAndDataConstants.imageCompactHeight
          : RichMediaAndDataConstants.imageStandardHeight,
      child: CustomPaint(
        painter: _CheckerboardAndDiagramPainter(
          showCheckerboard: _checkerboardBg,
          isDark: theme.brightness == Brightness.dark,
          zoom: _zoom,
          title: widget.fileNameOrUrl,
          subtitle: widget.altText ??
              (_isSvg
                  ? RichMediaAndDataConstants.defaultSvgSubtitle
                  : RichMediaAndDataConstants.defaultRasterSubtitle),
          svgSource: widget.svgOrDataContent,
          hasRasterBytes: memoryBytes != null,
        ),
        child: memoryBytes != null
            ? Center(
                child: Transform.scale(
                  scale: _zoom,
                  child: Image.memory(
                    memoryBytes,
                    fit: BoxFit.contain,
                  ),
                ),
              )
            : const SizedBox.expand(),
      ),
    );
  }

  Widget _buildStatusBar(ThemeData theme, String ext) {
    return Container(
      key: RichMediaAndDataConstants.imageStatusBarKey,
      padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 5.0),
      decoration: BoxDecoration(
        color: theme.colorScheme.surface
            .withValues(alpha: RichMediaAndDataConstants.footerBgAlpha),
        border: Border(
          top: BorderSide(
            color: theme.colorScheme.outlineVariant
                .withValues(alpha: RichMediaAndDataConstants.footerBorderAlpha),
          ),
        ),
      ),
      child: Row(
        children: <Widget>[
          Text(
            _isSvg
                ? RichMediaAndDataConstants.svgVectorType
                : RichMediaAndDataConstants.rasterTypeLabel(ext),
            style: theme.textTheme.labelSmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: RichMediaAndDataConstants.statusFontSize,
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          const Spacer(),
          Text(
            widget.sizeBytes != null
                ? RichMediaAndDataConstants.imageSizeBytesSummary(
                    widget.sizeBytes!,
                    _zoom,
                  )
                : RichMediaAndDataConstants.interactiveCanvasSummary(_zoom),
            style: theme.textTheme.labelSmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: RichMediaAndDataConstants.statusFontSize,
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ],
      ),
    );
  }
}

class _CheckerboardAndDiagramPainter extends CustomPainter {
  final bool showCheckerboard;
  final bool isDark;
  final double zoom;
  final String title;
  final String subtitle;
  final String? svgSource;
  final bool hasRasterBytes;

  const _CheckerboardAndDiagramPainter({
    required this.showCheckerboard,
    required this.isDark,
    required this.zoom,
    required this.title,
    required this.subtitle,
    this.svgSource,
    required this.hasRasterBytes,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final Rect fullRect = Offset.zero & size;
    canvas.clipRect(fullRect);
    _paintBackdrop(canvas, size, fullRect);
    if (hasRasterBytes) return;
    _paintVectorDiagramCard(canvas, size);
  }

  void _paintBackdrop(Canvas canvas, Size size, Rect fullRect) {
    final Paint bgPaint = Paint()
      ..color = isDark
          ? RichMediaAndDataConstants.checkerboardDarkBg
          : RichMediaAndDataConstants.checkerboardLightBg;
    canvas.drawRect(fullRect, bgPaint);

    if (showCheckerboard) {
      final Paint cellPaint = Paint()
        ..color = isDark
            ? RichMediaAndDataConstants.checkerboardDarkCell
            : RichMediaAndDataConstants.checkerboardLightCell;
      const double cell = RichMediaAndDataConstants.checkerboardCell;
      for (double y = 0; y < size.height; y += cell) {
        for (double x = 0; x < size.width; x += cell) {
          if (((x ~/ cell) + (y ~/ cell)).isEven) {
            canvas.drawRect(Rect.fromLTWH(x, y, cell, cell), cellPaint);
          }
        }
      }
    }
  }

  void _paintVectorDiagramCard(Canvas canvas, Size size) {
    canvas.save();
    canvas.translate(size.width / 2, size.height / 2);
    canvas.scale(zoom);
    canvas.translate(-size.width / 2, -size.height / 2);

    final double cx = size.width / 2;
    final double cy = size.height / 2;
    final Rect cardRect = Rect.fromCenter(
      center: Offset(cx, cy),
      width: (size.width * RichMediaAndDataConstants.cardWidthFraction).clamp(
        RichMediaAndDataConstants.cardMinWidth,
        RichMediaAndDataConstants.cardMaxWidth,
      ),
      height:
          (size.height * RichMediaAndDataConstants.cardHeightFraction).clamp(
        RichMediaAndDataConstants.cardMinHeight,
        RichMediaAndDataConstants.cardMaxHeight,
      ),
    );

    final Paint cardFill = Paint()
      ..color = RichMediaAndDataConstants.diagramCardFill;
    final Paint cardBorder = Paint()
      ..color = RichMediaAndDataConstants.diagramCardBorder
          .withValues(alpha: RichMediaAndDataConstants.diagramBorderAlpha)
      ..style = PaintingStyle.stroke
      ..strokeWidth = RichMediaAndDataConstants.cardBorderWidth;
    final RRect cardRRect = RRect.fromRectAndRadius(
      cardRect,
      const Radius.circular(RichMediaAndDataConstants.cardBorderRadius),
    );
    canvas.drawRRect(cardRRect, cardFill);
    canvas.drawRRect(cardRRect, cardBorder);

    final double barAreaWidth = cardRect.width - 32.0;

    final TextPainter titleTp = TextPainter(
      text: TextSpan(
        text: title,
        style: const TextStyle(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontSize: RichMediaAndDataConstants.titleFontSize,
          fontWeight: FontWeight.w700,
          color: RichMediaAndDataConstants.diagramTitleColor,
        ),
      ),
      textDirection: TextDirection.ltr,
      maxLines: 1,
      ellipsis: '...',
    )..layout(maxWidth: barAreaWidth);
    titleTp.paint(
      canvas,
      Offset(
        cardRect.center.dx - titleTp.width / 2,
        cardRect.center.dy - 14.0,
      ),
    );

    final TextPainter subTp = TextPainter(
      text: TextSpan(
        text: subtitle,
        style: const TextStyle(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontSize: RichMediaAndDataConstants.subtitleFontSize,
          color: RichMediaAndDataConstants.diagramSubtitleColor,
        ),
      ),
      textDirection: TextDirection.ltr,
      maxLines: 1,
      ellipsis: '...',
    )..layout(maxWidth: barAreaWidth);
    subTp.paint(
      canvas,
      Offset(
        cardRect.center.dx - subTp.width / 2,
        cardRect.center.dy + 6.0,
      ),
    );

    canvas.restore();
  }

  @override
  bool shouldRepaint(covariant _CheckerboardAndDiagramPainter oldDelegate) {
    return oldDelegate.showCheckerboard != showCheckerboard ||
        oldDelegate.zoom != zoom ||
        oldDelegate.title != title ||
        oldDelegate.svgSource != svgSource;
  }
}
