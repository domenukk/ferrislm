import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../core/constants/ferris_game_portal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/widgets/ferris_svg_paths.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import 'ferris_svg_icons.dart';

/// Open, flat 5-item bottom navigation bar with custom vector SVG icons and clear labels:
/// Cozy (Heart SVG) · Reef (Waves SVG) · Arcade (Gamepad SVG) · Battle (8-Bit Shield SVG) · Style (Ferris Crab SVG).
class FerrisGameBottomNavBar extends StatelessWidget {
  final FerrisGameThemePalette palette;
  final FerrisSanctuaryTab activeTab;
  final ValueChanged<FerrisSanctuaryTab> onSelectTab;

  const FerrisGameBottomNavBar({
    super.key,
    required this.palette,
    required this.activeTab,
    required this.onSelectTab,
  });

  static const Map<FerrisSanctuaryTab, String> _shortLabels =
      <FerrisSanctuaryTab, String>{
    FerrisSanctuaryTab.sanctuary: FerrisGamePortalConstants.tabCozyLabel,
    FerrisSanctuaryTab.foundry: FerrisGamePortalConstants.tabReefLabel,
    FerrisSanctuaryTab.arcade: FerrisGamePortalConstants.tabArcadeLabel,
    FerrisSanctuaryTab.sessions: FerrisGamePortalConstants.tabBattleLabel,
    FerrisSanctuaryTab.wardrobe: FerrisGamePortalConstants.tabStyleLabel,
  };

  Widget _buildTabIcon(FerrisSanctuaryTab tab, Color iconColor) {
    return switch (tab) {
      FerrisSanctuaryTab.sanctuary => FerrisSvgIcon(
          glyph: FerrisSvgGlyph.moodHeart,
          size: 18.5,
          color: iconColor,
        ),
      FerrisSanctuaryTab.foundry => FerrisSvgIcon(
          glyph: FerrisSvgGlyph.waveTide,
          size: 19.0,
          color: iconColor,
        ),
      FerrisSanctuaryTab.arcade => FerrisSvgIcon(
          glyph: FerrisSvgGlyph.arcadePad,
          size: 19.0,
          color: iconColor,
        ),
      FerrisSanctuaryTab.sessions => RetroBattleShieldTabIcon(color: iconColor),
      FerrisSanctuaryTab.wardrobe => FerrisCrabTabIcon(color: iconColor),
    };
  }

  Widget _buildTabItem(FerrisSanctuaryTab tab) {
    final bool isActive = activeTab == tab;
    final Color iconColor =
        isActive ? ThemeConstants.rustAccentGlow : palette.secondaryText;
    return Expanded(
      child: InkWell(
        key: tab.tabKey,
        onTap: () => onSelectTab(tab),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: <Widget>[
            Container(
              width: FerrisGamePortalConstants.tabIndicatorWidth,
              height: FerrisGamePortalConstants.tabIndicatorHeight,
              margin: const EdgeInsets.only(bottom: 4.0),
              decoration: BoxDecoration(
                color: isActive
                    ? ThemeConstants.rustAccentGlow
                    : Colors.transparent,
                borderRadius: BorderRadius.circular(2.0),
              ),
            ),
            _buildTabIcon(tab, iconColor),
            const SizedBox(height: 2.0),
            Text(
              _shortLabels[tab] ?? tab.label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                fontFamily: 'Roboto',
                fontSize: 10.5,
                fontWeight: isActive ? FontWeight.w700 : FontWeight.w500,
                color: isActive ? palette.primaryText : palette.secondaryText,
              ),
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Container(
      height: FerrisGamePortalConstants.bottomNavBarHeight,
      decoration: BoxDecoration(
        color: palette.scaffoldBg,
        border: Border(
          top: BorderSide(
            color: palette.subtleBorder.withValues(alpha: 0.18),
            width: 1.0,
          ),
        ),
      ),
      child: Row(
        children: <Widget>[
          for (final tab in FerrisSanctuaryTab.values) _buildTabItem(tab),
        ],
      ),
    );
  }
}

/// Bespoke 8-bit heraldic shield + lightning emblem for Battle Mode.
class RetroBattleShieldTabIcon extends StatelessWidget {
  final Color color;
  final double size;

  const RetroBattleShieldTabIcon({
    super.key,
    required this.color,
    this.size = 19.0,
  });

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: size * (20.0 / 19.0),
      height: size,
      child: CustomPaint(
        painter: RetroBattleShieldPainter(color: color),
      ),
    );
  }
}

class RetroBattleShieldPainter extends CustomPainter {
  final Color color;

  const RetroBattleShieldPainter({required this.color});

  static final Paint _strokePaint = Paint()
    ..style = PaintingStyle.stroke
    ..strokeWidth = 1.6
    ..strokeJoin = StrokeJoin.round;
  static final Paint _fillPaint = Paint()..style = PaintingStyle.fill;
  static final Path _sharedPath = Path();

  @override
  void paint(Canvas canvas, Size size) {
    final Paint stroke = _strokePaint..color = color;
    final Paint fill = _fillPaint..color = color;

    final double cx = size.width * 0.5;
    final Path shield = _sharedPath
      ..reset()
      ..moveTo(cx, 1.5)
      ..lineTo(size.width - 2.5, 4.2)
      ..lineTo(size.width - 3.2, 11.2)
      ..quadraticBezierTo(cx, size.height - 1.0, cx, size.height - 1.2)
      ..quadraticBezierTo(cx, size.height - 1.0, 3.2, 11.2)
      ..lineTo(2.5, 4.2)
      ..close();
    canvas.drawPath(shield, stroke);

    final Path bolt = _sharedPath
      ..reset()
      ..moveTo(cx + 1.2, 4.5)
      ..lineTo(cx - 2.2, 9.8)
      ..lineTo(cx + 0.4, 9.8)
      ..lineTo(cx - 1.0, 14.5)
      ..lineTo(cx + 2.5, 8.8)
      ..lineTo(cx - 0.1, 8.8)
      ..close();
    canvas.drawPath(bolt, fill);
  }

  @override
  bool shouldRepaint(covariant RetroBattleShieldPainter oldDelegate) =>
      oldDelegate.color != color;
}

/// Authentic Ferris the Rustacean silhouette with jagged 5-point carapace,
/// raised open pincer claws, expressive eyes, and pupils.
class FerrisCrabTabIcon extends StatelessWidget {
  final Color color;

  const FerrisCrabTabIcon({super.key, required this.color});

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: 22.0,
      height: 19.0,
      child: CustomPaint(
        painter: FerrisCrabTabPainter(color: color),
      ),
    );
  }
}

class FerrisCrabTabPainter extends CustomPainter {
  final Color color;

  const FerrisCrabTabPainter({required this.color});

  static final Paint _fillPaint = Paint()..style = PaintingStyle.fill;

  static final Path _mergedFerrisSilhouette = _buildMergedFerrisSilhouette();
  static final Rect _silhouetteBounds = _mergedFerrisSilhouette.getBounds();

  static Path _buildMergedFerrisSilhouette() {
    final Path bodyAndLegs = Path.combine(
      PathOperation.union,
      FerrisSvgPaths.buildUnderbodyAndBackLegsPath(),
      FerrisSvgPaths.buildCarapaceAndFrontLegsPath(),
    );
    final Path shoulderBridge = Path()
      ..addOval(
        Rect.fromCenter(
          center: const Offset(600.0, 445.0),
          width: 720.0,
          height: 240.0,
        ),
      );
    final Path bridgedBody = Path.combine(
      PathOperation.union,
      bodyAndLegs,
      shoulderBridge,
    );
    final Path withLeftClaw = Path.combine(
      PathOperation.union,
      bridgedBody,
      FerrisSvgPaths.buildLeftClawArmPath().shift(
        FerrisSvgPaths.leftShoulderPivot,
      ),
    );
    final Path fullBody = Path.combine(
      PathOperation.union,
      withLeftClaw,
      FerrisSvgPaths.buildRightClawArmPath().shift(
        FerrisSvgPaths.rightShoulderPivot,
      ),
    );
    final Path eyeCutouts = Path()
      ..addOval(
        Rect.fromCenter(
          center: const Offset(485.0, 468.0),
          width: 120.0,
          height: 140.0,
        ),
      )
      ..addOval(
        Rect.fromCenter(
          center: const Offset(715.0, 468.0),
          width: 120.0,
          height: 140.0,
        ),
      );
    return Path.combine(PathOperation.difference, fullBody, eyeCutouts);
  }

  @override
  void paint(Canvas canvas, Size size) {
    final Paint fill = _fillPaint..color = color;
    final double scale = math.min(
      size.width / _silhouetteBounds.width,
      size.height / _silhouetteBounds.height,
    );
    final double dx = (size.width - _silhouetteBounds.width * scale) * 0.5 -
        _silhouetteBounds.left * scale;
    final double dy = (size.height - _silhouetteBounds.height * scale) * 0.5 -
        _silhouetteBounds.top * scale;

    canvas.save();
    canvas.translate(dx, dy);
    canvas.scale(scale, scale);
    canvas.drawPath(_mergedFerrisSilhouette, fill);
    canvas.restore();
  }

  @override
  bool shouldRepaint(covariant FerrisCrabTabPainter oldDelegate) =>
      oldDelegate.color != color;
}
