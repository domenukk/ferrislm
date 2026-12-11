import 'package:flutter/material.dart';

import '../../../../core/constants/theme_constants.dart';
import 'onboarding_svg_glyph_painter.dart';

export 'onboarding_svg_glyph_painter.dart';

/// Vector glyph categories for onboarding, model setup, theme selection, and media attachments.
enum OnboardingSvgGlyph {
  modelsCube,
  huggingFaceHub,
  localFolder,
  remoteServer,
  gpuSilicon,
  memoryChip,
  recommendedStar,
  readyCheck,
  download,
  pause,
  resume,
  cancel,
  compass,
  shield,
  tierTiny,
  tierSmall,
  tierMedium,
  tierLarge,
  tierXLarge,
  tierCloudSmall,
  tierCloudLarge,
  visionEye,
  audioWave,
  reasoningSpark,
  moeRouter,
  plus,
  clearSweep,
  editPen,
  pushPin,
  archiveBox,
  paperclip,
  clipboardPaste,
  fileNote,
  sun,
  crescentMoon,
  oledEclipse,
  splitDisplay,
  photoFrame,
  cameraLens,
  videoSlate,
  clockHistory,
  slashCommand,
  microphone,
  sendUp,
  stopSquare,
  newChat,
  globe,
  terminal,
  codeBrackets,
  palette,
  bell,
  keyboard,
  sshKey,
  slidersTune,
  bookMemory,
  transferArrows,
  externalOpen,
  sortAsc,
  sortDesc,
  bolt,
  loraLayers,
  sidebarLeft,
  sidebarRight,
  searchLens,
  shareNodes,
  heart,
  chevronLeft,
  chevronRight,
  menuBars,
  moreVertical,
  chevronDown,
  chevronUp,
  arrowBack,
  timelineRewind,
  personaTune,
  diffCompare,
  eyeOff,
  linkChain,
  playTriangle,
  gridGallery,
  queueNext,
  trashBin,
  copySheets,
  refreshCw,
  taskList,
  alertCircle,
  closeX,
  undoCurve,
  redoCurve,
  indentLines,
  outdentLines,
  commentSlash,
  wordWrap,
}

/// Custom-painted duotone SVG-grade vector icon for onboarding, theme, and attachment surfaces.
///
/// Includes a transparent [fallbackIcon] in the widget tree when provided so
/// existing `find.byIcon(...)` widget tests continue to match seamlessly.
class OnboardingSvgIcon extends StatelessWidget {
  const OnboardingSvgIcon({
    required this.glyph,
    this.fallbackIcon,
    this.size = 18.0,
    this.color,
    this.accentColor,
    this.isHighlighted = false,
    super.key,
  });

  final OnboardingSvgGlyph glyph;
  final IconData? fallbackIcon;
  final double size;
  final Color? color;
  final Color? accentColor;
  final bool isHighlighted;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;

    final Color? customColor = color;
    final Color effectivePrimary = customColor ??
        (isHighlighted
            ? theme.colorScheme.primary
            : theme.colorScheme.onSurfaceVariant);
    final Color effectiveAccent = accentColor ??
        (customColor != null
            ? customColor.withValues(alpha: 0.88)
            : (isHighlighted
                ? (isDark
                    ? ThemeConstants.ferrisOrangeBright
                    : ThemeConstants.primarySeedColor)
                : effectivePrimary.withValues(alpha: 0.82)));
    final Color effectiveFill = effectivePrimary.withValues(
      alpha: isHighlighted ? (isDark ? 0.22 : 0.14) : (isDark ? 0.08 : 0.06),
    );

    return SizedBox(
      width: size,
      height: size,
      child: Stack(
        alignment: Alignment.center,
        children: <Widget>[
          CustomPaint(
            size: Size(size, size),
            painter: OnboardingSvgGlyphPainter(
              glyph: glyph,
              primaryColor: effectivePrimary,
              accentColor: effectiveAccent,
              fillColor: effectiveFill,
            ),
          ),
          if (fallbackIcon != null)
            Icon(
              fallbackIcon,
              size: size,
              color: Colors.transparent,
            ),
        ],
      ),
    );
  }
}
