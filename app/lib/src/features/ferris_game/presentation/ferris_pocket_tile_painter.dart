import 'dart:math' as math;

import 'package:flutter/material.dart';

/// Seamless 8-Bit Game Boy overworld tile painter for [`PocketWildExploreGrid`].
///
/// Renders terrain on a 24x20 edge-connected pixel grid (connecting both sandy
/// cobblestone paths AND adjacent sea-kelp tidepool lagoons across tile borders)
/// while keeping landmark buildings aspect-corrected with 1:1 square pixels.
class RetroOverworldTilePainter extends CustomPainter {
  final int gx;
  final int gy;
  final bool isPlayer;
  final bool isCenter;
  final bool isDexLab;
  final bool isMart;
  final bool isRocket;
  final bool isGym;
  final bool isKelp;
  final bool hasTreasureChest;
  final bool hasRival;
  final bool isBridgeGate;

  const RetroOverworldTilePainter({
    required this.gx,
    required this.gy,
    required this.isPlayer,
    required this.isCenter,
    this.isDexLab = false,
    required this.isMart,
    required this.isRocket,
    required this.isGym,
    required this.isKelp,
    this.hasTreasureChest = false,
    this.hasRival = false,
    this.isBridgeGate = false,
  });

  static const Set<(int, int)> _kelpCoords = <(int, int)>{
    (0, 2),
    (1, 2),
    (0, 3),
    (1, 3),
    (3, 0),
    (4, 0),
    (3, 2),
    (3, 3),
    (5, 0),
    (6, 0),
    (5, 2),
  };

  static bool _isKelpAt(int x, int y) {
    if (x < 0 || x > 6 || y < 0 || y > 3) return false;
    return _kelpCoords.contains((x, y));
  }

  static bool _isRoadOrPlazaAt(int x, int y) {
    if (x < 0 || x > 6 || y < 0 || y > 3) return false;
    return !_isKelpAt(x, y);
  }

  static final Paint _sharedTilePaint = Paint()..isAntiAlias = false;
  static const Color _ink = Color(0xFF101810);
  static const Color _creamHighlight = Color(0xFFF8FCEF);

  static const _BiomeTilePalette _tidepoolPalette = _BiomeTilePalette(
    meadowBase: Color(0xFFD6EAB8),
    meadowShade: Color(0xFFC3DCA0),
    meadowHighlight: Color(0xFFE5F4CE),
    sandFill: Color(0xFFEAD9B0),
    sandEdge: Color(0xFFC8B282),
    sandPebble: Color(0xFFA68E5E),
    lagoonOuter: Color(0xFF99E6B8),
    lagoonDeep: Color(0xFF7AD6A4),
    lagoonGlint: Color(0xFFE0F7E9),
    kelpDark: Color(0xFF064E3B),
    kelpMid: Color(0xFF065F46),
    kelpLeaf: Color(0xFF16A34A),
    kelpTip: Color(0xFF4ADE80),
    kelpBud: Color(0xFFBEF264),
  );

  static const _BiomeTilePalette _deepAbyssPalette = _BiomeTilePalette(
    meadowBase: Color(0xFFC7CEEA),
    meadowShade: Color(0xFFB4BCE0),
    meadowHighlight: Color(0xFFDCE2F7),
    sandFill: Color(0xFFCBD5E1),
    sandEdge: Color(0xFF94A3B8),
    sandPebble: Color(0xFF64748B),
    lagoonOuter: Color(0xFF7DD3FC),
    lagoonDeep: Color(0xFF38BDF8),
    lagoonGlint: Color(0xFFE0F2FE),
    kelpDark: Color(0xFF312E81),
    kelpMid: Color(0xFF4338CA),
    kelpLeaf: Color(0xFF6366F1),
    kelpTip: Color(0xFFA855F7),
    kelpBud: Color(0xFFE9D5FF),
  );

  static const _BiomeTilePalette _volcanicVentPalette = _BiomeTilePalette(
    meadowBase: Color(0xFFE8C8A8),
    meadowShade: Color(0xFFD4AC86),
    meadowHighlight: Color(0xFFF5DEC4),
    sandFill: Color(0xFFD6B49A),
    sandEdge: Color(0xFFB88B6A),
    sandPebble: Color(0xFF8C5E3C),
    lagoonOuter: Color(0xFFFDBA74),
    lagoonDeep: Color(0xFFFB923C),
    lagoonGlint: Color(0xFFFEF3C7),
    kelpDark: Color(0xFF7C2D12),
    kelpMid: Color(0xFF9A3412),
    kelpLeaf: Color(0xFFEA580C),
    kelpTip: Color(0xFFF97316),
    kelpBud: Color(0xFFFDE047),
  );

  _BiomeTilePalette get _biomePalette {
    if (gx <= 2) return _tidepoolPalette;
    if (gx <= 4) return _deepAbyssPalette;
    return _volcanicVentPalette;
  }

  void _px(
    Canvas canvas,
    Paint p,
    double pw,
    double ph,
    int x,
    int y,
    int cw,
    int ch,
    Color color,
  ) {
    p.color = color;
    canvas.drawRect(
      Rect.fromLTWH(x * pw, y * ph, cw * pw + 0.35, ch * ph + 0.35),
      p,
    );
  }

  void _bpx(
    Canvas canvas,
    Paint p,
    double bxOrigin,
    double byOrigin,
    double bScale,
    int x,
    int y,
    int cw,
    int ch,
    Color color,
  ) {
    p.color = color;
    canvas.drawRect(
      Rect.fromLTWH(
        bxOrigin + x * bScale,
        byOrigin + y * bScale,
        cw * bScale + 0.35,
        ch * bScale + 0.35,
      ),
      p,
    );
  }

  @override
  void paint(Canvas canvas, Size size) {
    final Paint p = _sharedTilePaint;
    final double w = size.width;
    final double h = size.height;
    final double pw = w / 24.0;
    final double ph = h / 20.0;
    final double bScale = math.min(w / 24.0, h / 20.0);
    final double bxOrigin = ((w - 24.0 * bScale) * 0.5).floorToDouble();
    final double byOrigin = ((h - 20.0 * bScale) * 0.42).floorToDouble();

    final _BiomeTilePalette palette = _biomePalette;

    // 1. Continuous 8-bit biome ground base with subtle pixel dither tufts
    p.color = palette.meadowBase;
    canvas.drawRect(Rect.fromLTWH(0, 0, w + 0.5, h + 0.5), p);
    final int seed = gx * 7 + gy * 13;
    _px(canvas, p, pw, ph, (seed * 3) % 18 + 2, (seed * 5) % 14 + 2, 2, 1,
        palette.meadowHighlight);
    _px(canvas, p, pw, ph, (seed * 7 + 5) % 18 + 2, (seed * 3 + 7) % 14 + 3, 2,
        1, palette.meadowShade);

    final bool isLandmark = isCenter || isDexLab || isMart || isRocket || isGym;
    if (!isKelp || isLandmark) {
      _paintRoadAndPlaza(canvas, p, pw, ph, isLandmark, palette);
    }
    if (isBridgeGate) {
      _paintWoodenBridge(canvas, p, pw, ph);
    }
    if (isKelp) {
      _paintKelpLagoon(canvas, p, pw, ph, bxOrigin, byOrigin, bScale, palette);
    }
    _paintPerimeterWaterAndFences(canvas, p, pw, ph);
    if (isCenter || isDexLab || isMart) {
      _paintPrimaryLandmarks(canvas, p, bxOrigin, byOrigin, bScale);
    } else if (isRocket || isGym) {
      _paintLeagueLandmarks(canvas, p, bxOrigin, byOrigin, bScale);
    }
    if (hasRival && !isPlayer) {
      _paintRouteRivalNpc(canvas, p, bxOrigin, byOrigin, bScale);
    }
    _paintChestAndPlayer(canvas, p, bxOrigin, byOrigin, bScale, isLandmark);
  }

  void _paintWoodenBridge(Canvas canvas, Paint p, double pw, double ph) {
    // Coastal channel water under the bridge + timber planks & handrails
    _px(canvas, p, pw, ph, 0, 0, 24, 5, const Color(0xFF0284C7));
    _px(canvas, p, pw, ph, 0, 15, 24, 5, const Color(0xFF0284C7));
    _px(canvas, p, pw, ph, 2, 2, 5, 1, const Color(0xFF7DD3FC));
    _px(canvas, p, pw, ph, 15, 17, 5, 1, const Color(0xFF7DD3FC));
    _px(canvas, p, pw, ph, 0, 5, 24, 1, _ink);
    _px(canvas, p, pw, ph, 0, 14, 24, 1, _ink);
    _px(canvas, p, pw, ph, 0, 6, 24, 8, const Color(0xFFB45309));
    for (int pxX = 2; pxX < 24; pxX += 4) {
      _px(canvas, p, pw, ph, pxX, 6, 1, 8, const Color(0xFF78350F));
      _px(canvas, p, pw, ph, pxX + 1, 7, 2, 6, const Color(0xFFD97706));
    }
  }

  void _paintPerimeterWaterAndFences(
    Canvas canvas,
    Paint p,
    double pw,
    double ph,
  ) {
    const Color waterDeep = Color(0xFF0369A1);
    const Color waterLight = Color(0xFF38BDF8);
    const Color fenceWood = Color(0xFF92400E);
    const Color fencePost = Color(0xFFD97706);

    if (gy == 0 && !isCenter && !isMart && !isDexLab) {
      _px(canvas, p, pw, ph, 0, 0, 24, 2, waterDeep);
      _px(canvas, p, pw, ph, 3, 1, 6, 1, waterLight);
    }
    if (gy == 3 && !isGym && !isRocket) {
      _px(canvas, p, pw, ph, 0, 18, 24, 2, waterDeep);
      _px(canvas, p, pw, ph, 12, 18, 6, 1, waterLight);
    }
    if (gx == 0) {
      _px(canvas, p, pw, ph, 0, 0, 2, 20, fenceWood);
      _px(canvas, p, pw, ph, 0, 4, 2, 2, fencePost);
      _px(canvas, p, pw, ph, 0, 13, 2, 2, fencePost);
    }
    if (gx == 6) {
      _px(canvas, p, pw, ph, 22, 0, 2, 20, fenceWood);
      _px(canvas, p, pw, ph, 22, 4, 2, 2, fencePost);
      _px(canvas, p, pw, ph, 22, 13, 2, 2, fencePost);
    }
  }

  void _paintRouteRivalNpc(
    Canvas canvas,
    Paint p,
    double bxOrigin,
    double byOrigin,
    double bScale,
  ) {
    // Classic 8-bit red-cap trainer sprite standing beside the path
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 8, 3, 8, 2, _ink);
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 9, 4, 6, 2,
        const Color(0xFFDC2626));
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 9, 6, 6, 3,
        const Color(0xFFFED7AA));
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 10, 7, 1, 1, _ink);
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 13, 7, 1, 1, _ink);
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 8, 9, 8, 5,
        const Color(0xFF1D4ED8));
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 10, 9, 4, 4,
        const Color(0xFFFACC15));
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 9, 14, 2, 2, _ink);
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 13, 14, 2, 2, _ink);
  }

  void _paintRoadAndPlaza(
    Canvas canvas,
    Paint p,
    double pw,
    double ph,
    bool isLandmark,
    _BiomeTilePalette palette,
  ) {
    final bool connectUp = _isRoadOrPlazaAt(gx, gy - 1);
    final bool connectDown = _isRoadOrPlazaAt(gx, gy + 1);
    final bool connectLeft = _isRoadOrPlazaAt(gx - 1, gy);
    final bool connectRight = _isRoadOrPlazaAt(gx + 1, gy);
    final bool connectUpLeft = _isRoadOrPlazaAt(gx - 1, gy - 1);
    final bool connectUpRight = _isRoadOrPlazaAt(gx + 1, gy - 1);
    final bool connectDownLeft = _isRoadOrPlazaAt(gx - 1, gy + 1);
    final bool connectDownRight = _isRoadOrPlazaAt(gx + 1, gy + 1);

    _px(canvas, p, pw, ph, 5, 4, 14, 12, palette.sandEdge);
    _px(canvas, p, pw, ph, 4, 5, 16, 10, palette.sandEdge);
    _px(canvas, p, pw, ph, 6, 5, 12, 10, palette.sandFill);
    _px(canvas, p, pw, ph, 5, 6, 14, 8, palette.sandFill);

    if (connectUp) {
      _px(canvas, p, pw, ph, 7, 0, 10, 5, palette.sandEdge);
      _px(canvas, p, pw, ph, 8, 0, 8, 6, palette.sandFill);
    }
    if (connectDown || isLandmark) {
      _px(canvas, p, pw, ph, 7, 15, 10, 5, palette.sandEdge);
      _px(canvas, p, pw, ph, 8, 14, 8, 6, palette.sandFill);
    }
    if (connectLeft) {
      _px(canvas, p, pw, ph, 0, 6, 6, 8, palette.sandEdge);
      _px(canvas, p, pw, ph, 0, 7, 7, 6, palette.sandFill);
    }
    if (connectRight) {
      _px(canvas, p, pw, ph, 18, 6, 6, 8, palette.sandEdge);
      _px(canvas, p, pw, ph, 17, 7, 7, 6, palette.sandFill);
    }
    if (connectUpLeft) {
      _px(canvas, p, pw, ph, 0, 0, 7, 6, palette.sandEdge);
      _px(canvas, p, pw, ph, 1, 0, 6, 5, palette.sandFill);
    }
    if (connectUpRight) {
      _px(canvas, p, pw, ph, 17, 0, 7, 6, palette.sandEdge);
      _px(canvas, p, pw, ph, 17, 0, 6, 5, palette.sandFill);
    }
    if (connectDownLeft) {
      _px(canvas, p, pw, ph, 0, 14, 7, 6, palette.sandEdge);
      _px(canvas, p, pw, ph, 1, 15, 6, 5, palette.sandFill);
    }
    if (connectDownRight) {
      _px(canvas, p, pw, ph, 17, 14, 7, 6, palette.sandEdge);
      _px(canvas, p, pw, ph, 17, 15, 6, 5, palette.sandFill);
    }

    if (!isLandmark) {
      _px(canvas, p, pw, ph, 9, 8, 3, 2, palette.sandPebble);
      _px(canvas, p, pw, ph, 14, 11, 3, 2, palette.sandPebble);
      _px(canvas, p, pw, ph, 10, 9, 1, 1, _creamHighlight);
      final int fx = (gx.isEven) ? 2 : 19;
      final int fy = (gy.isEven) ? 2 : 15;
      const List<Color> petals = <Color>[
        Color(0xFFEF4444),
        Color(0xFFF59E0B),
        Color(0xFF3B82F6),
        Color(0xFFA855F7),
      ];
      final Color petalColor = petals[(gx + gy) % petals.length];
      _px(canvas, p, pw, ph, fx + 1, fy, 1, 1, petalColor);
      _px(canvas, p, pw, ph, fx, fy + 1, 1, 1, petalColor);
      _px(canvas, p, pw, ph, fx + 2, fy + 1, 1, 1, petalColor);
      _px(canvas, p, pw, ph, fx + 1, fy + 2, 1, 1, petalColor);
      _px(canvas, p, pw, ph, fx + 1, fy + 1, 1, 1, const Color(0xFFFEF08A));
    }
  }

  void _paintKelpLagoon(
    Canvas canvas,
    Paint p,
    double pw,
    double ph,
    double bxOrigin,
    double byOrigin,
    double bScale,
    _BiomeTilePalette palette,
  ) {
    final Color lagoonOuter = palette.lagoonOuter;
    final Color lagoonDeep = palette.lagoonDeep;
    final bool kelpUp = _isKelpAt(gx, gy - 1);
    final bool kelpDown = _isKelpAt(gx, gy + 1);
    final bool kelpLeft = _isKelpAt(gx - 1, gy);
    final bool kelpRight = _isKelpAt(gx + 1, gy);

    _px(canvas, p, pw, ph, 3, 3, 18, 14, lagoonOuter);
    _px(canvas, p, pw, ph, 2, 5, 20, 10, lagoonOuter);
    _px(canvas, p, pw, ph, 5, 5, 14, 10, lagoonDeep);
    if (kelpUp) {
      _px(canvas, p, pw, ph, 4, 0, 16, 5, lagoonOuter);
      _px(canvas, p, pw, ph, 6, 0, 12, 6, lagoonDeep);
    }
    if (kelpDown) {
      _px(canvas, p, pw, ph, 4, 15, 16, 5, lagoonOuter);
      _px(canvas, p, pw, ph, 6, 14, 12, 6, lagoonDeep);
    }
    if (kelpLeft) {
      _px(canvas, p, pw, ph, 0, 4, 5, 12, lagoonOuter);
      _px(canvas, p, pw, ph, 0, 6, 6, 8, lagoonDeep);
    }
    if (kelpRight) {
      _px(canvas, p, pw, ph, 19, 4, 5, 12, lagoonOuter);
      _px(canvas, p, pw, ph, 18, 6, 6, 8, lagoonDeep);
    }

    _px(canvas, p, pw, ph, 6, 15, 4, 1, palette.lagoonGlint);
    _px(canvas, p, pw, ph, 14, 5, 4, 1, palette.lagoonGlint);

    const List<(int, int)> stalks = <(int, int)>[(4, 4), (11, 3), (17, 4)];
    for (int i = 0; i < stalks.length; i++) {
      final (int sx, int sy) = stalks[i];
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, sx + 1, sy + 9, 2, 4,
          palette.kelpDark);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, sx, sy + 6, 2, 3,
          palette.kelpDark);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, sx + 1, sy + 3, 2, 3,
          palette.kelpMid);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, sx, sy + 1, 2, 2,
          palette.kelpMid);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, sx - 1, sy + 7, 2, 2,
          palette.kelpLeaf);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, sx + 2, sy + 5, 2, 2,
          palette.kelpLeaf);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, sx - 1, sy + 3, 2, 2,
          palette.kelpTip);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, sx + 2, sy + 2, 2, 1,
          palette.kelpTip);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, sx + 1, sy, 1, 1,
          palette.kelpBud);
    }
  }

  void _paintPrimaryLandmarks(
    Canvas canvas,
    Paint p,
    double bxOrigin,
    double byOrigin,
    double bScale,
  ) {
    if (isCenter) {
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 3, 6, 18, 11, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 4, 7, 16, 9, _creamHighlight);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 4, 11, 16, 1,
          const Color(0xFFCBD5E1));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 2, 6, 20, 2, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 3, 4, 18, 2, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 5, 2, 14, 2, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 8, 1, 8, 1, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 3, 5, 18, 2,
          const Color(0xFFDC2626));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 4, 3, 16, 2,
          const Color(0xFFEF4444));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 6, 2, 12, 1,
          const Color(0xFFF87171));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 11, 3, 2, 3, Colors.white);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 10, 4, 4, 1, Colors.white);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 5, 9, 3, 3,
          const Color(0xFF38BDF8));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 16, 9, 3, 3,
          const Color(0xFF38BDF8));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 10, 11, 4, 5, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 11, 10, 2, 1, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 11, 12, 2, 4,
          const Color(0xFF38BDF8));
      return;
    }
    if (isDexLab) {
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 11, 0, 2, 2, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 10, 1, 4, 1,
          const Color(0xFFFACC15));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 7, 2, 10, 2, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 5, 4, 14, 2, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 3, 6, 18, 11, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 8, 3, 8, 1,
          const Color(0xFF2DD4BF));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 6, 4, 12, 2,
          const Color(0xFF0D9488));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 4, 6, 16, 1,
          const Color(0xFF115E59));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 4, 7, 16, 9, _creamHighlight);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 5, 9, 3, 4,
          const Color(0xFF0284C7));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 16, 9, 3, 4,
          const Color(0xFF0284C7));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 10, 11, 4, 5, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 11, 10, 2, 1, _ink);
      return;
    }
    // SHELL MART
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 3, 6, 18, 11, _ink);
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 4, 7, 16, 9, _creamHighlight);
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 4, 3, 16, 2, _ink);
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 6, 2, 12, 1, _ink);
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 5, 3, 14, 2,
        const Color(0xFF1D4ED8));
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 7, 2, 10, 1,
        const Color(0xFF3B82F6));
    for (int ax = 3; ax <= 19; ax += 2) {
      final bool stripe = ((ax - 3) ~/ 2).isEven;
      final Color c = stripe ? const Color(0xFF2563EB) : Colors.white;
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, ax, 5, 2, 2, c);
      if (stripe) {
        _bpx(canvas, p, bxOrigin, byOrigin, bScale, ax, 7, 2, 1, c);
      }
    }
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 5, 10, 5, 4,
        const Color(0xFFFACC15));
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 6, 11, 3, 2,
        const Color(0xFFFEF08A));
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 13, 10, 4, 6, _ink);
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 14, 11, 2, 5,
        const Color(0xFF92400E));
  }

  void _paintLeagueLandmarks(
    Canvas canvas,
    Paint p,
    double bxOrigin,
    double byOrigin,
    double bScale,
  ) {
    if (isRocket) {
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 9, 1, 6, 1, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 6, 2, 12, 2, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 3, 4, 18, 2, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 10, 1, 4, 1,
          const Color(0xFFFACC15));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 7, 2, 10, 2,
          const Color(0xFFF59E0B));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 4, 4, 16, 2,
          const Color(0xFFD97706));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 3, 6, 18, 10, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 4, 6, 2, 9,
          const Color(0xFFF8FAFC));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 8, 6, 2, 9,
          const Color(0xFFF8FAFC));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 14, 6, 2, 9,
          const Color(0xFFF8FAFC));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 18, 6, 2, 9,
          const Color(0xFFF8FAFC));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 11, 8, 2, 7,
          const Color(0xFFA855F7));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 2, 15, 20, 2,
          const Color(0xFFCBD5E1));
      return;
    }
    // REGIONAL GYM
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 6, 1, 12, 1, _ink);
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 4, 2, 2, 1, _ink);
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 18, 2, 2, 1, _ink);
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 5, 2, 14, 2,
        const Color(0xFF7E22CE));
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 10, 1, 4, 2,
        const Color(0xFFFACC15));
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 1, 4, 2, 1,
        const Color(0xFF9333EA));
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 21, 4, 2, 1,
        const Color(0xFF9333EA));
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 2, 5, 20, 2, _ink);
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 3, 5, 18, 2,
        const Color(0xFF6B21A8));
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 4, 7, 16, 10, _ink);
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 5, 7, 14, 9,
        const Color(0xFFFEF3C7));
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 6, 8, 2, 8,
        const Color(0xFFB45309));
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 16, 8, 2, 8,
        const Color(0xFFB45309));
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 10, 10, 4, 6, _ink);
    _bpx(canvas, p, bxOrigin, byOrigin, bScale, 11, 11, 2, 5,
        const Color(0xFFDC2626));
  }

  void _paintChestAndPlayer(
    Canvas canvas,
    Paint p,
    double bxOrigin,
    double byOrigin,
    double bScale,
    bool isLandmark,
  ) {
    if (hasTreasureChest && !isLandmark) {
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 6, 5, 12, 9, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 7, 6, 10, 3,
          const Color(0xFFD97706));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 7, 9, 10, 1, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 7, 10, 10, 3,
          const Color(0xFFB45309));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 7, 6, 10, 1,
          const Color(0xFFFACC15));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 10, 8, 4, 3,
          const Color(0xFFFACC15));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 11, 9, 2, 1, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 4, 3, 2, 1,
          const Color(0xFFFEF08A));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 5, 2, 1, 3,
          const Color(0xFFFEF08A));
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 18, 4, 2, 1,
          const Color(0xFFFEF08A));
    }

    if (isPlayer) {
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 7, 15, 10, 2, _ink);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 6, 16, 12, 1, _ink);
      const Color reticule = Color(0xFFB91C1C);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 2, 2, 3, 1, reticule);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 2, 2, 1, 3, reticule);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 19, 2, 3, 1, reticule);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 21, 2, 1, 3, reticule);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 2, 17, 3, 1, reticule);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 2, 15, 1, 3, reticule);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 19, 17, 3, 1, reticule);
      _bpx(canvas, p, bxOrigin, byOrigin, bScale, 21, 15, 1, 3, reticule);
    }
  }

  @override
  bool shouldRepaint(covariant RetroOverworldTilePainter oldDelegate) =>
      oldDelegate.gx != gx ||
      oldDelegate.gy != gy ||
      oldDelegate.isPlayer != isPlayer ||
      oldDelegate.isCenter != isCenter ||
      oldDelegate.isDexLab != isDexLab ||
      oldDelegate.isMart != isMart ||
      oldDelegate.isRocket != isRocket ||
      oldDelegate.isGym != isGym ||
      oldDelegate.isKelp != isKelp ||
      oldDelegate.hasTreasureChest != hasTreasureChest ||
      oldDelegate.hasRival != hasRival ||
      oldDelegate.isBridgeGate != isBridgeGate;
}

@immutable
class _BiomeTilePalette {
  final Color meadowBase;
  final Color meadowShade;
  final Color meadowHighlight;
  final Color sandFill;
  final Color sandEdge;
  final Color sandPebble;
  final Color lagoonOuter;
  final Color lagoonDeep;
  final Color lagoonGlint;
  final Color kelpDark;
  final Color kelpMid;
  final Color kelpLeaf;
  final Color kelpTip;
  final Color kelpBud;

  const _BiomeTilePalette({
    required this.meadowBase,
    required this.meadowShade,
    required this.meadowHighlight,
    required this.sandFill,
    required this.sandEdge,
    required this.sandPebble,
    required this.lagoonOuter,
    required this.lagoonDeep,
    required this.lagoonGlint,
    required this.kelpDark,
    required this.kelpMid,
    required this.kelpLeaf,
    required this.kelpTip,
    required this.kelpBud,
  });
}
