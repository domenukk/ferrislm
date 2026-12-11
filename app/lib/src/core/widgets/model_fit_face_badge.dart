import 'package:flutter/material.dart';

import '../constants/layout_constants.dart';

/// Hardware-fit status tier (`fit`, `tight`, `oom`).
enum ModelFitFaceTier {
  fit(
    shortLabel: 'Fits in RAM',
    tooltipLabel: 'Fits comfortably in device memory',
    darkAccent: Color(0xFF34D399),
    lightAccent: Color(0xFF065F46),
  ),
  tight(
    shortLabel: 'Tight fit',
    tooltipLabel: 'Tight fit — uses streamed or reduced context budget',
    darkAccent: Color(0xFFFBBF24),
    lightAccent: Color(0xFF92400E),
  ),
  oom(
    shortLabel: 'Exceeds RAM',
    tooltipLabel: 'Exceeds available device RAM',
    darkAccent: Color(0xFFF87171),
    lightAccent: Color(0xFFB91C1C),
  );

  static const List<String> _oomKeywords = <String>[
    'exceeds',
    'insufficient',
    'too large',
    'unsupported',
  ];
  static const List<String> _tightKeywords = <String>[
    'tight',
    'stream',
    'class s',
    'spine',
    'reduced',
  ];

  final String shortLabel;
  final String tooltipLabel;
  final Color darkAccent;
  final Color lightAccent;

  const ModelFitFaceTier({
    required this.shortLabel,
    required this.tooltipLabel,
    required this.darkAccent,
    required this.lightAccent,
  });

  /// Resolves the accent color for [brightness].
  Color resolveColor(Brightness brightness) =>
      brightness == Brightness.dark ? darkAccent : lightAccent;

  /// Parses a Rust wire key or human fit badge label into a [ModelFitFaceTier].
  static ModelFitFaceTier fromWireOrLabel(String raw) {
    final String lower = raw.trim().toLowerCase();
    if (lower == 'oom' || _oomKeywords.any(lower.contains)) {
      return ModelFitFaceTier.oom;
    }
    if (lower == 'tight' ||
        lower == 'fits_reduced' ||
        _tightKeywords.any(lower.contains)) {
      return ModelFitFaceTier.tight;
    }
    return ModelFitFaceTier.fit;
  }
}

/// Strongly-typed concise device-fit summary for Hub cards and detail sheets.
enum ModelFitSummaryKind {
  fitsRam(
    compactLabel: 'Fits RAM',
    tier: ModelFitFaceTier.fit,
  ),
  streams(
    compactLabel: 'Streams',
    tier: ModelFitFaceTier.tight,
  ),
  tightFit(
    compactLabel: 'Tight fit',
    tier: ModelFitFaceTier.tight,
  ),
  exceedsRam(
    compactLabel: 'Exceeds RAM',
    tier: ModelFitFaceTier.oom,
  ),
  cloudApi(
    compactLabel: 'Cloud',
    tier: ModelFitFaceTier.fit,
  ),
  osSystem(
    compactLabel: 'Built-in',
    tier: ModelFitFaceTier.fit,
  );

  static const List<(String, String)> _legacyJargonReplacements =
      <(String, String)>[
    ('Class R Resident', 'Fits in RAM'),
    ('Class S Streamed MoE', 'Streamed MoE'),
    ('Class S MoE', 'Streamed MoE'),
    ('Class S', 'Streamed'),
    ('Class R', 'RAM'),
    ('SlotPool', 'Active RAM'),
  ];

  static const List<String> _oomKeywords = <String>[
    'exceeds',
    'insufficient',
    'too large',
    'unsupported',
  ];
  static const List<String> _streamKeywords = <String>[
    'stream',
    'class s',
    'spine',
  ];
  static const List<String> _tightKeywords = <String>[
    'tight',
    'reduced',
  ];
  static const List<String> _osSystemKeywords = <String>[
    'built-in',
    'os npu',
  ];
  static const List<String> _fitsRamKeywords = <String>[
    'fit',
    'ram',
    'class r',
    'slotpool',
  ];

  final String compactLabel;
  final ModelFitFaceTier tier;

  const ModelFitSummaryKind({
    required this.compactLabel,
    required this.tier,
  });

  /// Replaces legacy internal architecture jargon (`Class R`, `Class S`, `SlotPool`)
  /// with clean user-facing terms.
  static String sanitizeDeviceFitBadge(String raw) {
    String sanitized = raw.trim();
    if (sanitized.isEmpty) {
      return sanitized;
    }
    for (final (String legacy, String replacement)
        in _legacyJargonReplacements) {
      sanitized = sanitized.replaceAll(legacy, replacement);
    }
    return sanitized;
  }

  /// Classifies a non-empty device-fit badge string into a concise [ModelFitSummaryKind].
  ///
  /// Returns `null` for empty strings or pure disk-size strings (e.g. `"2.5 GB"`)
  /// so cards never duplicate disk size as a fit badge.
  static ModelFitSummaryKind? tryResolveFromBadge(
    String raw, {
    String? diskLabel,
  }) {
    final String trimmed = raw.trim();
    if (trimmed.isEmpty) {
      return null;
    }
    final String lower = trimmed.toLowerCase();
    final String normalizedDisk = (diskLabel ?? '').trim().toLowerCase();
    if (normalizedDisk.isNotEmpty && lower == normalizedDisk) {
      return null;
    }
    if (lower == 'oom' || _oomKeywords.any(lower.contains)) {
      return ModelFitSummaryKind.exceedsRam;
    }
    if (_streamKeywords.any(lower.contains)) {
      return ModelFitSummaryKind.streams;
    }
    if (lower == 'tight' ||
        lower == 'fits_reduced' ||
        _tightKeywords.any(lower.contains)) {
      return ModelFitSummaryKind.tightFit;
    }
    if (lower.contains('cloud')) {
      return ModelFitSummaryKind.cloudApi;
    }
    if (_osSystemKeywords.any(lower.contains)) {
      return ModelFitSummaryKind.osSystem;
    }
    if (_fitsRamKeywords.any(lower.contains)) {
      return ModelFitSummaryKind.fitsRam;
    }
    return null;
  }
}

/// Clean `16x16` default `CustomPainter` geometric vector status indicator for
/// [ModelFitFaceTier] (`fit`, `tight`, `oom`).
class ModelFitFaceBadge extends StatelessWidget {
  static const double defaultSize = 16.0;

  final ModelFitFaceTier tier;
  final double size;
  final Color? color;
  final String? semanticLabel;

  const ModelFitFaceBadge({
    super.key,
    required this.tier,
    this.size = defaultSize,
    this.color,
    this.semanticLabel,
  });

  @override
  Widget build(BuildContext context) {
    final Brightness brightness = Theme.of(context).brightness;
    final Color resolvedColor = color ?? tier.resolveColor(brightness);
    return Semantics(
      label: semanticLabel ?? tier.shortLabel,
      child: SizedBox(
        width: size,
        height: size,
        child: CustomPaint(
          size: Size.square(size),
          painter: ModelFitFacePainter(
            tier: tier,
            color: resolvedColor,
          ),
        ),
      ),
    );
  }
}

/// Borderless concise fit pill combining [ModelFitFaceBadge] + concise fit label.
class ModelFitPillBadge extends StatelessWidget {
  final ModelFitFaceTier tier;
  final String? labelOverride;
  final double iconSize;
  final bool monochromeText;

  const ModelFitPillBadge({
    super.key,
    required this.tier,
    this.labelOverride,
    this.iconSize = 14.0,
    this.monochromeText = false,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final Color accent = tier.resolveColor(theme.brightness);
    final String text =
        (labelOverride != null && labelOverride!.trim().isNotEmpty)
            ? labelOverride!.trim()
            : tier.shortLabel;
    return Tooltip(
      message: tier.tooltipLabel,
      waitDuration: const Duration(milliseconds: 450),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 2.0),
        decoration: BoxDecoration(
          color: accent.withValues(alpha: 0.12),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            ModelFitFaceBadge(
              tier: tier,
              size: iconSize,
              color: accent,
              semanticLabel: '',
            ),
            const SizedBox(width: 4.0),
            Text(
              text,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: 10.5,
                fontWeight: FontWeight.w600,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
                color: monochromeText
                    ? theme.colorScheme.onSurfaceVariant
                    : accent,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// Geometric vector painter rendering crisp hardware-fit glyphs:
/// checkmark (`fit`), twin streaming bars (`tight`), and cross (`oom`).
class ModelFitFacePainter extends CustomPainter {
  final ModelFitFaceTier tier;
  final Color color;

  const ModelFitFacePainter({
    required this.tier,
    required this.color,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final double w = size.width;
    final double h = size.height;
    final Offset center = Offset(w * 0.50, h * 0.50);
    final double radius = (w < h ? w : h) * 0.43;
    final double sw = (w * 0.105).clamp(1.25, 1.85);

    final Paint fillPaint = Paint()
      ..style = PaintingStyle.fill
      ..color = color.withValues(alpha: 0.14);
    final Paint strokePaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = sw
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round
      ..color = color;

    canvas.drawCircle(center, radius, fillPaint);
    canvas.drawCircle(center, radius, strokePaint);

    switch (tier) {
      case ModelFitFaceTier.fit:
        final Path check = Path()
          ..moveTo(w * 0.31, h * 0.52)
          ..lineTo(w * 0.45, h * 0.65)
          ..lineTo(w * 0.70, h * 0.37);
        canvas.drawPath(check, strokePaint);

      case ModelFitFaceTier.tight:
        canvas.drawLine(
          Offset(w * 0.30, h * 0.42),
          Offset(w * 0.64, h * 0.42),
          strokePaint,
        );
        canvas.drawLine(
          Offset(w * 0.36, h * 0.58),
          Offset(w * 0.70, h * 0.58),
          strokePaint,
        );

      case ModelFitFaceTier.oom:
        canvas.drawLine(
          Offset(w * 0.35, h * 0.35),
          Offset(w * 0.65, h * 0.65),
          strokePaint,
        );
        canvas.drawLine(
          Offset(w * 0.65, h * 0.35),
          Offset(w * 0.35, h * 0.65),
          strokePaint,
        );
    }
  }

  @override
  bool shouldRepaint(covariant ModelFitFacePainter oldDelegate) =>
      oldDelegate.tier != tier || oldDelegate.color != color;
}
