import 'package:flutter/material.dart';

import '../../features/model/presentation/widgets/onboarding_svg_icons.dart';
import '../constants/layout_constants.dart';

/// Alias used by empty-state modals and panes (`TurnNerdStatsModal`, `StudioScreen`).
typedef CalmEmptyStateArt = CalmEmptyStateDeck;

/// Calm, borderless monochrome vector illustration + 1-tap starter pills
/// used by empty Studio Workbench and Workspace Browser panes.
class CalmEmptyStateDeck extends StatelessWidget {
  static const double defaultIllustrationSize = 68.0;
  static const String defaultNotePillLabel = 'New note';
  static const String defaultScriptPillLabel = 'New script';
  static const String defaultImportPillLabel = 'Import file';
  static const double _dropHintAlpha = 0.78;

  final String title;
  final String? subtitle;
  final VoidCallback? onCreateNote;
  final VoidCallback? onCreatePythonScript;
  final VoidCallback? onImportFile;
  final Key? noteButtonKey;
  final Key? scriptButtonKey;
  final Key? importButtonKey;
  final String? dropHint;
  final double illustrationSize;

  const CalmEmptyStateDeck({
    super.key,
    required this.title,
    this.subtitle,
    this.onCreateNote,
    this.onCreatePythonScript,
    this.onImportFile,
    this.noteButtonKey,
    this.scriptButtonKey,
    this.importButtonKey,
    this.dropHint,
    this.illustrationSize = defaultIllustrationSize,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final Color inkColor = theme.colorScheme.onSurfaceVariant;
    final Color softFill =
        theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.45);

    return Center(
      child: SingleChildScrollView(
        padding: const EdgeInsets.all(LayoutConstants.spacingXLarge),
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 380.0),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              SizedBox(
                width: illustrationSize,
                height: illustrationSize,
                child: CustomPaint(
                  size: Size.square(illustrationSize),
                  painter: CalmEmptyStateVectorPainter(
                    strokeColor: inkColor.withValues(alpha: 0.72),
                    fillColor: softFill,
                  ),
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingMedium),
              Text(
                title,
                textAlign: TextAlign.center,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.w600,
                  color: theme.colorScheme.onSurface,
                ),
              ),
              if (subtitle != null && subtitle!.trim().isNotEmpty) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingSmall),
                Text(
                  subtitle!,
                  textAlign: TextAlign.center,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: inkColor,
                    height: 1.45,
                  ),
                ),
              ],
              if (onCreateNote != null ||
                  onCreatePythonScript != null ||
                  onImportFile != null) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingLarge),
                Wrap(
                  alignment: WrapAlignment.center,
                  spacing: LayoutConstants.spacingSmall,
                  runSpacing: LayoutConstants.spacingSmall,
                  children: <Widget>[
                    if (onCreateNote != null)
                      _CalmStarterPill(
                        buttonKey: noteButtonKey,
                        glyph: OnboardingSvgGlyph.fileNote,
                        icon: Icons.description_outlined,
                        label: defaultNotePillLabel,
                        onTap: onCreateNote!,
                      ),
                    if (onCreatePythonScript != null)
                      _CalmStarterPill(
                        buttonKey: scriptButtonKey,
                        glyph: OnboardingSvgGlyph.codeBrackets,
                        icon: Icons.code_rounded,
                        label: defaultScriptPillLabel,
                        onTap: onCreatePythonScript!,
                      ),
                    if (onImportFile != null)
                      _CalmStarterPill(
                        buttonKey: importButtonKey,
                        glyph: OnboardingSvgGlyph.download,
                        icon: Icons.upload_file_outlined,
                        label: defaultImportPillLabel,
                        onTap: onImportFile!,
                      ),
                  ],
                ),
              ],
              if (dropHint != null && dropHint!.trim().isNotEmpty) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingSmall),
                Text(
                  dropHint!,
                  textAlign: TextAlign.center,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: inkColor.withValues(alpha: _dropHintAlpha),
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

class _CalmStarterPill extends StatelessWidget {
  final Key? buttonKey;
  final OnboardingSvgGlyph glyph;
  final IconData icon;
  final String label;
  final VoidCallback onTap;

  const _CalmStarterPill({
    this.buttonKey,
    required this.glyph,
    required this.icon,
    required this.label,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Material(
      color: theme.colorScheme.surfaceContainerHigh.withValues(alpha: 0.70),
      borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      child: InkWell(
        key: buttonKey,
        onTap: onTap,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        child: Padding(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: 7.0,
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: glyph,
                fallbackIcon: icon,
                size: 14.0,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              const SizedBox(width: 6.0),
              Text(
                label,
                style: theme.textTheme.labelMedium?.copyWith(
                  fontWeight: FontWeight.w600,
                  color: theme.colorScheme.onSurface,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// Monochrome vector painter depicting a calm layered document + code card.
class CalmEmptyStateVectorPainter extends CustomPainter {
  final Color strokeColor;
  final Color fillColor;

  const CalmEmptyStateVectorPainter({
    required this.strokeColor,
    required this.fillColor,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final double w = size.width;
    final double h = size.height;
    final double sw = (w * 0.026).clamp(1.3, 1.9);

    final Paint fill = Paint()
      ..style = PaintingStyle.fill
      ..color = fillColor;
    final Paint stroke = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = sw
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round
      ..color = strokeColor;

    // Back tilted page
    canvas.save();
    canvas.translate(w * 0.43, h * 0.50);
    canvas.rotate(-0.10);
    final RRect backSheet = RRect.fromRectAndRadius(
      Rect.fromCenter(
        center: Offset.zero,
        width: w * 0.48,
        height: h * 0.58,
      ),
      Radius.circular(w * 0.07),
    );
    canvas.drawRRect(backSheet, fill);
    canvas.drawRRect(backSheet, stroke);
    canvas.restore();

    // Foreground calm note & code card
    final RRect frontSheet = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.27, h * 0.20, w * 0.52, h * 0.62),
      Radius.circular(w * 0.08),
    );
    canvas.drawRRect(frontSheet, fill);
    canvas.drawRRect(frontSheet, stroke);

    // Subtle code chevron `<>` and two calm prose lines
    final Path leftBracket = Path()
      ..moveTo(w * 0.43, h * 0.36)
      ..lineTo(w * 0.37, h * 0.42)
      ..lineTo(w * 0.43, h * 0.48);
    final Path rightBracket = Path()
      ..moveTo(w * 0.63, h * 0.36)
      ..lineTo(w * 0.69, h * 0.42)
      ..lineTo(w * 0.63, h * 0.48);
    canvas.drawPath(leftBracket, stroke);
    canvas.drawPath(rightBracket, stroke);
    canvas.drawLine(
      Offset(w * 0.55, h * 0.35),
      Offset(w * 0.51, h * 0.49),
      stroke,
    );

    canvas.drawLine(
      Offset(w * 0.37, h * 0.60),
      Offset(w * 0.69, h * 0.60),
      stroke,
    );
    canvas.drawLine(
      Offset(w * 0.37, h * 0.69),
      Offset(w * 0.57, h * 0.69),
      stroke,
    );
  }

  @override
  bool shouldRepaint(covariant CalmEmptyStateVectorPainter oldDelegate) =>
      oldDelegate.strokeColor != strokeColor ||
      oldDelegate.fillColor != fillColor;
}
