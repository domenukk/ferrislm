import 'package:flutter/material.dart';

import '../constants/ferris_game_constants.dart';
import 'ferris_svg_icons.dart';
export 'ferris_svg_icons.dart';

/// Shared sizing, spacing and typography tokens for every Ferris Sanctuary
/// surface, so the overlay shell and the Reef Foundry stay visually aligned
/// and free of scattered magic numbers.
abstract final class FerrisHudStyle {
  const FerrisHudStyle._();

  static const String fontFamily = 'Roboto';

  // Corner radii.
  static const double pillRadius = 999.0;
  static const double dockRadius = 22.0;
  static const double canvasRadius = 36.0;

  // Icon sizes.
  static const double iconMicro = 11.0;
  static const double iconTiny = 13.0;
  static const double iconSmall = 15.0;
  static const double iconMedium = 18.0;

  // Font sizes.
  static const double fontMicro = 9.5;
  static const double fontTiny = 10.5;
  static const double fontSmall = 11.5;
  static const double fontValue = 12.5;
  static const double fontTitle = 13.0;

  // Spacing.
  static const double gapTiny = 3.0;
  static const double gapSmall = 6.0;
  static const double gapMedium = 8.0;

  // Surface heights.
  static const double topBarHeight = 48.0;
  static const double tickerHeight = 24.0;
  static const double navBarHeight = 52.0;
  static const double bannerHeight = 36.0;
  static const double streamBarHeight = 30.0;
  static const double headerHeight = 34.0;

  // Surface opacity.
  static const double surfaceAlpha = 0.55;
  static const double borderAlpha = 0.45;
  static const double hairlineAlpha = 0.28;

  // Compact icon button geometry.
  static const double compactTapSide = 30.0;
  static const Size compactTapTarget = Size(compactTapSide, compactTapSide);
  static const BoxConstraints compactTapConstraints = BoxConstraints(
    minWidth: compactTapSide,
    minHeight: compactTapSide,
  );

  static TextStyle text({
    required double size,
    required FontWeight weight,
    required Color color,
  }) {
    return TextStyle(
      fontFamily: fontFamily,
      fontSize: size,
      fontWeight: weight,
      color: color,
    );
  }
}

/// Warm oxblood-reef accent colours shared across the sanctuary surfaces.
abstract final class FerrisHudAccents {
  const FerrisHudAccents._();

  static const Color tide = Color(0xFFE58E6B);
  static const Color amber = Color(0xFFD49B54);
  static const Color coral = Color(0xFFD97757);
  static const Color rose = Color(0xFFC25953);
  static const Color lagoon = Color(0xFF56CFE1);
  static const Color ember = Color(0xFFF2A679);
  static const Color parchment = Color(0xFFF5E6DE);
  static const Color deepShell = Color(0xFF2B1812);
  static const Color attentionShell = Color(0xFF4A2518);
  static const Color mutedShell = Color(0xFFD2B4A6);
}

/// Icon + number readout. The meaning lives in a tooltip, never in prose.
class FerrisHudStat extends StatelessWidget {
  final IconData icon;
  final FerrisSvgGlyph? svgGlyph;
  final Color color;
  final String value;
  final String tooltip;
  final Color textColor;

  const FerrisHudStat({
    super.key,
    this.icon = Icons.circle,
    this.svgGlyph,
    required this.color,
    required this.value,
    required this.tooltip,
    required this.textColor,
  });

  @override
  Widget build(BuildContext context) {
    return Tooltip(
      message: tooltip,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          if (svgGlyph != null)
            FerrisSvgIcon(
              glyph: svgGlyph!,
              size: FerrisHudStyle.iconSmall,
              color: color,
            )
          else
            Icon(icon, size: FerrisHudStyle.iconSmall, color: color),
          const SizedBox(width: FerrisHudStyle.gapTiny),
          Text(
            value,
            style: FerrisHudStyle.text(
              size: FerrisHudStyle.fontValue,
              weight: FontWeight.w700,
              color: textColor,
            ),
          ),
        ],
      ),
    );
  }
}

/// Compact, tooltip-documented icon action used across the sanctuary HUD.
class FerrisHudIconButton extends StatelessWidget {
  final IconData icon;
  final String tooltip;
  final Color color;
  final double size;
  final VoidCallback onPressed;

  const FerrisHudIconButton({
    super.key,
    required this.icon,
    required this.tooltip,
    required this.color,
    required this.onPressed,
    this.size = FerrisHudStyle.iconMedium,
  });

  @override
  Widget build(BuildContext context) {
    return IconButton(
      tooltip: tooltip,
      style: IconButton.styleFrom(
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        padding: EdgeInsets.zero,
        minimumSize: FerrisHudStyle.compactTapTarget,
      ),
      padding: EdgeInsets.zero,
      constraints: FerrisHudStyle.compactTapConstraints,
      icon: Icon(icon, color: color, size: size),
      onPressed: onPressed,
    );
  }
}

/// Single-line reef status ticker. Always one line, always ellipsised; the
/// full sentence stays reachable through the tooltip.
class FerrisStatusTicker extends StatelessWidget {
  static const IconData _markerIcon = Icons.waves_rounded;
  static const double _markerAlpha = 0.75;

  final String message;
  final FerrisGameThemePalette palette;

  const FerrisStatusTicker({
    super.key,
    required this.message,
    required this.palette,
  });

  @override
  Widget build(BuildContext context) {
    if (message.isEmpty) return const SizedBox.shrink();
    return Container(
      height: FerrisHudStyle.tickerHeight,
      padding: const EdgeInsets.symmetric(
        horizontal: FerrisHudStyle.gapMedium,
      ),
      color: palette.headerBg.withValues(alpha: FerrisHudStyle.surfaceAlpha),
      child: Row(
        children: <Widget>[
          Icon(
            _markerIcon,
            size: FerrisHudStyle.iconMicro,
            color: FerrisHudAccents.tide.withValues(alpha: _markerAlpha),
          ),
          const SizedBox(width: FerrisHudStyle.gapSmall),
          Expanded(
            child: Tooltip(
              message: message,
              child: Text(
                message,
                maxLines: 1,
                softWrap: false,
                overflow: TextOverflow.ellipsis,
                style: FerrisHudStyle.text(
                  size: FerrisHudStyle.fontTiny,
                  weight: FontWeight.w500,
                  color: palette.secondaryText,
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}
