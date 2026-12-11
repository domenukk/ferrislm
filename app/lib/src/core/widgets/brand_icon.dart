import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:flutter/material.dart';

import '../constants/app_constants.dart';
import '../constants/layout_constants.dart';
import '../constants/theme_constants.dart';
import '../models/ferris_mood.dart';
import 'animated_ferris_mascot.dart';

/// Semantic, responsive brand icon displaying the official FerrisLM mascot mark.
///
/// Renders the interactive vector-animated [AnimatedFerrisMascot] by default
/// (which plays with the MoE AI chain when idle, does happy claw tippy-taps
/// when typing, and cheers when responses arrive), with an optional static
/// raster fallback.
class BrandIcon extends StatelessWidget {
  /// Default dimension for the icon mark.
  static const double defaultSize = 32.0;

  /// Default blur radius for ambient brand glow.
  static const double defaultGlowBlur = 14.0;

  /// Default shadow offset for brand elevation.
  static const Offset defaultGlowOffset = Offset(0.0, 3.0);

  /// Width and height of the icon mark in logical pixels.
  final double size;

  /// Optional custom border radius for clipping the icon container.
  final BorderRadius? borderRadius;

  /// Whether to render an ambient rust orange glow around the icon.
  final bool showGlow;

  /// Optional custom glow color override (defaults to [ThemeConstants.primarySeedColor]).
  final Color? glowColor;

  /// Whether to use the interactive animated vector mascot (defaults to true).
  final bool useAnimatedMascot;

  /// Optional explicit mood override for the animated mascot.
  final FerrisMood? moodOverride;

  /// Whether the animated mascot runs its continuous idle breathing ticker.
  ///
  /// Set to `false` on persistent navigation chrome so idle screens step down
  /// to 1Hz on LTPO panels while still animating on generation, reactions, or taps.
  final bool animateWhenIdle;

  const BrandIcon({
    super.key,
    this.size = defaultSize,
    this.borderRadius,
    this.showGlow = false,
    this.glowColor,
    this.useAnimatedMascot = true,
    this.moodOverride,
    this.animateWhenIdle = true,
  });

  @override
  Widget build(BuildContext context) {
    if (useAnimatedMascot) {
      return AnimatedFerrisMascot(
        size: size,
        showGlow: showGlow,
        glowColor: glowColor,
        moodOverride: moodOverride,
        animateWhenIdle: animateWhenIdle,
      );
    }

    final effectiveRadius =
        borderRadius ?? BorderRadius.circular(LayoutConstants.radiusMedium);
    final effectiveGlowColor =
        glowColor ?? ThemeConstants.primarySeedColor.withValues(alpha: 0.35);

    final imageWidget = ClipRRect(
      borderRadius: effectiveRadius,
      child: Image.asset(
        AppConstants.brandIconAsset,
        width: size,
        height: size,
        fit: BoxFit.contain,
        semanticLabel: StringConstants.ferrisMascotIcon,
        frameBuilder: (context, child, frame, wasSynchronouslyLoaded) {
          if (wasSynchronouslyLoaded || frame != null) {
            return child;
          }
          return CustomPaint(
            size: Size.square(size),
            painter: FerrisMascotPainter(
              phase: 0.32,
              mood: moodOverride ?? FerrisMood.idle,
              keystrokeCounter: 0,
              chainPlayCombo: 0,
            ),
          );
        },
        errorBuilder: (context, error, stackTrace) {
          return Container(
            width: size,
            height: size,
            decoration: BoxDecoration(
              color: ThemeConstants.primarySeedColor,
              borderRadius: effectiveRadius,
            ),
            alignment: Alignment.center,
            child: Icon(
              Icons.memory_rounded,
              size: size * 0.65,
              color: Colors.white,
            ),
          );
        },
      ),
    );

    if (showGlow) {
      return Container(
        width: size,
        height: size,
        decoration: BoxDecoration(
          shape: BoxShape.circle,
          boxShadow: <BoxShadow>[
            BoxShadow(
              color: effectiveGlowColor,
              blurRadius: defaultGlowBlur,
              spreadRadius: -size * 0.12,
              offset: defaultGlowOffset,
            ),
          ],
        ),
        child: imageWidget,
      );
    }

    return imageWidget;
  }
}

/// Horizontal brand lockup banner displaying the FerrisLM logo.
class BrandLogo extends StatelessWidget {
  /// Default banner width.
  static const double defaultWidth = 192.0;

  /// Default banner height.
  static const double defaultHeight = 50.0;

  /// Custom width for the logo banner.
  final double width;

  /// Custom height for the logo banner.
  final double height;

  /// BoxFit strategy.
  final BoxFit fit;

  const BrandLogo({
    super.key,
    this.width = defaultWidth,
    this.height = defaultHeight,
    this.fit = BoxFit.contain,
  });

  @override
  Widget build(BuildContext context) {
    return Image.asset(
      AppConstants.brandLogoAsset,
      width: width,
      height: height,
      fit: fit,
      semanticLabel: StringConstants.ferrisLogoBanner,
      errorBuilder: (context, error, stackTrace) {
        return SizedBox(
          width: width,
          height: height,
          child: const Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              BrandIcon(size: 28.0),
              SizedBox(width: LayoutConstants.spacingSmall),
              Text(
                'ferrisLM',
                style: TextStyle(
                  fontWeight: FontWeight.bold,
                  fontSize: 18.0,
                  color: ThemeConstants.rustAccentGlow,
                ),
              ),
            ],
          ),
        );
      },
    );
  }
}
