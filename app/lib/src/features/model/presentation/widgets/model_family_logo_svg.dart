import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../../core/constants/theme_constants.dart';

/// Strongly-typed vector brand/family emblem classification for model cards and info sheets.
enum ModelFamilyEmblem {
  qwen(
    familyLabel: 'Qwen',
    darkAccent: Color(0xFF9C8CFF),
    lightAccent: Color(0xFF635BFF),
  ),
  gemma(
    familyLabel: 'Gemma',
    darkAccent: Color(0xFF60A5FA),
    lightAccent: Color(0xFF2563EB),
  ),
  edge0(
    familyLabel: 'Edge0',
    darkAccent: Color(0xFFF26835),
    lightAccent: ThemeConstants.primarySeedColor,
  ),
  llama(
    familyLabel: 'Llama',
    darkAccent: Color(0xFF38BDF8),
    lightAccent: Color(0xFF0284C7),
  ),
  mistral(
    familyLabel: 'Mistral',
    darkAccent: Color(0xFFFBBF24),
    lightAccent: Color(0xFFD97706),
  ),
  deepseek(
    familyLabel: 'DeepSeek',
    darkAccent: Color(0xFF38BDF8),
    lightAccent: Color(0xFF0369A1),
  ),
  phi(
    familyLabel: 'Phi',
    darkAccent: Color(0xFF2DD4BF),
    lightAccent: Color(0xFF0D9488),
  ),
  whisper(
    familyLabel: 'Audio / OpenAI',
    darkAccent: Color(0xFF34D399),
    lightAccent: Color(0xFF059669),
  ),
  claude(
    familyLabel: 'Claude',
    darkAccent: Color(0xFFE8846B),
    lightAccent: Color(0xFFC2593F),
  ),
  minicpm(
    familyLabel: 'MiniCPM',
    darkAccent: Color(0xFFA78BFA),
    lightAccent: Color(0xFF7C3AED),
  ),
  inkling(
    familyLabel: 'Inkling',
    darkAccent: Color(0xFFF472B6),
    lightAccent: Color(0xFFDB2777),
  ),
  gigachat(
    familyLabel: 'GigaChat',
    darkAccent: Color(0xFF4ADE80),
    lightAccent: Color(0xFF16A34A),
  ),
  cloud(
    familyLabel: 'Cloud API',
    darkAccent: Color(0xFF94A3B8),
    lightAccent: Color(0xFF475569),
  ),
  osSystem(
    familyLabel: 'On-Device',
    darkAccent: Color(0xFFCBD5E1),
    lightAccent: Color(0xFF334155),
  ),
  generic(
    familyLabel: 'Open Weights',
    darkAccent: Color(0xFFE07A5F),
    lightAccent: Color(0xFFB85432),
  );

  const ModelFamilyEmblem({
    required this.familyLabel,
    required this.darkAccent,
    required this.lightAccent,
  });

  final String familyLabel;
  final Color darkAccent;
  final Color lightAccent;

  Color accentFor(Brightness brightness) =>
      brightness == Brightness.dark ? darkAccent : lightAccent;

  static ModelFamilyEmblem? _matchText(String text) {
    if (text.contains('edge0') ||
        text.contains('ferris') ||
        text.contains('bailing')) {
      return ModelFamilyEmblem.edge0;
    }
    if (text.contains('deepseek')) return ModelFamilyEmblem.deepseek;
    if (text.contains('qwen')) return ModelFamilyEmblem.qwen;
    if (text.contains('gemma') || text.contains('gemini')) {
      return ModelFamilyEmblem.gemma;
    }
    if (text.contains('llama') || text.contains('meta-llama')) {
      return ModelFamilyEmblem.llama;
    }
    if (text.contains('mistral') ||
        text.contains('mixtral') ||
        text.contains('ministral') ||
        text.contains('codestral')) {
      return ModelFamilyEmblem.mistral;
    }
    if (text.contains('phi-') ||
        text.contains('/phi') ||
        text.contains('microsoft/phi')) {
      return ModelFamilyEmblem.phi;
    }
    if (text.contains('whisper') ||
        text.contains('openai') ||
        text.contains('gpt-')) {
      return ModelFamilyEmblem.whisper;
    }
    if (text.contains('claude') || text.contains('anthropic')) {
      return ModelFamilyEmblem.claude;
    }
    if (text.contains('minicpm') || text.contains('openbmb')) {
      return ModelFamilyEmblem.minicpm;
    }
    if (text.contains('inkling')) return ModelFamilyEmblem.inkling;
    if (text.contains('gigachat') || text.contains('xylolabs')) {
      return ModelFamilyEmblem.gigachat;
    }
    return null;
  }

  /// Deterministically resolves the visual emblem from model identifiers and metadata.
  static ModelFamilyEmblem resolve({
    String? repoId,
    String? modelName,
    String? author,
    String? architecture,
    bool isCloud = false,
    bool isOsSystem = false,
  }) {
    if (isOsSystem) return ModelFamilyEmblem.osSystem;
    final String primary = <String>[
      repoId ?? '',
      modelName ?? '',
      author ?? '',
    ].join(' ').toLowerCase();
    final ModelFamilyEmblem? primaryMatch = _matchText(primary);
    if (primaryMatch != null) return primaryMatch;
    final String arch = (architecture ?? '').toLowerCase();
    final ModelFamilyEmblem? archMatch = _matchText(arch);
    if (archMatch != null) return archMatch;
    if (isCloud) return ModelFamilyEmblem.cloud;
    return ModelFamilyEmblem.generic;
  }
}

/// Crisp pure-vector model family logo badge with warm tonal squircle background.
class ModelFamilyLogoSvg extends StatelessWidget {
  static const double defaultSize = 40.0;
  static const double _radiusRatio = 0.28;
  static const double _glyphScale = 0.58;
  static const double _darkTopAlpha = 0.19;
  static const double _darkBottomAlpha = 0.09;
  static const double _lightTopAlpha = 0.14;
  static const double _lightBottomAlpha = 0.06;
  static const double _highlightBoostAlpha = 0.08;

  const ModelFamilyLogoSvg({
    this.repoId,
    this.modelName,
    this.author,
    this.architecture,
    this.isCloud = false,
    this.isOsSystem = false,
    this.size = defaultSize,
    this.highlighted = false,
    this.fallbackIcon,
    super.key,
  });

  final String? repoId;
  final String? modelName;
  final String? author;
  final String? architecture;
  final bool isCloud;
  final bool isOsSystem;
  final double size;
  final bool highlighted;
  final IconData? fallbackIcon;

  ModelFamilyEmblem get emblem => ModelFamilyEmblem.resolve(
        repoId: repoId,
        modelName: modelName,
        author: author,
        architecture: architecture,
        isCloud: isCloud,
        isOsSystem: isOsSystem,
      );

  @override
  Widget build(BuildContext context) {
    final Brightness brightness = Theme.of(context).brightness;
    final bool isDark = brightness == Brightness.dark;
    final ModelFamilyEmblem resolved = emblem;
    final Color accent = resolved.accentFor(brightness);
    final double topAlpha = (isDark ? _darkTopAlpha : _lightTopAlpha) +
        (highlighted ? _highlightBoostAlpha : 0.0);
    final double bottomAlpha = (isDark ? _darkBottomAlpha : _lightBottomAlpha) +
        (highlighted ? _highlightBoostAlpha * 0.5 : 0.0);
    final double glyphSize = size * _glyphScale;

    return Semantics(
      label: '${resolved.familyLabel} model logo',
      child: Container(
        key: Key('model_family_logo_${resolved.name}'),
        width: size,
        height: size,
        alignment: Alignment.center,
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(size * _radiusRatio),
          gradient: LinearGradient(
            begin: Alignment.topLeft,
            end: Alignment.bottomRight,
            colors: <Color>[
              accent.withValues(alpha: topAlpha),
              accent.withValues(alpha: bottomAlpha),
            ],
          ),
        ),
        child: Stack(
          alignment: Alignment.center,
          children: <Widget>[
            CustomPaint(
              size: Size.square(glyphSize),
              painter: _ModelFamilyLogoPainter(
                emblem: resolved,
                color: accent,
                secondaryColor: accent.withValues(alpha: isDark ? 0.55 : 0.45),
              ),
            ),
            if (fallbackIcon != null)
              Icon(
                fallbackIcon,
                size: glyphSize,
                color: Colors.transparent,
              ),
          ],
        ),
      ),
    );
  }
}

class _ModelFamilyLogoPainter extends CustomPainter {
  const _ModelFamilyLogoPainter({
    required this.emblem,
    required this.color,
    required this.secondaryColor,
  });

  final ModelFamilyEmblem emblem;
  final Color color;
  final Color secondaryColor;

  @override
  void paint(Canvas canvas, Size size) {
    final double w = size.width;
    final double h = size.height;
    final double s = math.min(w, h);
    final Offset c = Offset(w * 0.5, h * 0.5);
    final Paint stroke = Paint()
      ..color = color
      ..style = PaintingStyle.stroke
      ..strokeWidth = math.max(1.5, s * 0.088)
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;
    final Paint fill = Paint()
      ..color = color
      ..style = PaintingStyle.fill;
    final Paint softFill = Paint()
      ..color = secondaryColor
      ..style = PaintingStyle.fill;

    switch (emblem) {
      case ModelFamilyEmblem.qwen:
        _paintHexStar(canvas, c, s, fill, stroke, softFill);
      case ModelFamilyEmblem.gemma:
        _paintFacetedGem(canvas, c, s, fill, softFill);
      case ModelFamilyEmblem.edge0:
        _paintEdge0Crest(canvas, c, s, fill, stroke, softFill);
      case ModelFamilyEmblem.llama:
        _paintInfinityRibbon(canvas, c, s, stroke, softFill);
      case ModelFamilyEmblem.mistral:
        _paintMistralMosaic(canvas, size, fill, softFill);
      case ModelFamilyEmblem.deepseek:
        _paintWaveArc(canvas, c, s, fill, stroke, softFill);
      case ModelFamilyEmblem.phi:
        _paintPhiSymbol(canvas, c, s, stroke, softFill);
      case ModelFamilyEmblem.whisper:
        _paintAcousticWave(canvas, c, s, stroke, fill);
      case ModelFamilyEmblem.claude:
        _paintSunburst(canvas, c, s, stroke, fill);
      case ModelFamilyEmblem.minicpm:
        _paintPrismStack(canvas, c, s, fill, stroke, softFill);
      case ModelFamilyEmblem.inkling:
        _paintCalligraphicNib(canvas, c, s, fill, stroke, softFill);
      case ModelFamilyEmblem.gigachat:
        _paintOrbitalRings(canvas, c, s, stroke, fill);
      case ModelFamilyEmblem.cloud:
        _paintCloudMark(canvas, c, s, stroke, softFill);
      case ModelFamilyEmblem.osSystem:
        _paintSiliconChip(canvas, c, s, stroke, softFill);
      case ModelFamilyEmblem.generic:
        _paintNeuralHex(canvas, c, s, stroke, fill, softFill);
    }
  }

  void _paintHexStar(
    Canvas canvas,
    Offset c,
    double s,
    Paint fill,
    Paint stroke,
    Paint softFill,
  ) {
    final double rOuter = s * 0.46;
    final double rInner = s * 0.22;
    final Path hex = Path();
    for (int i = 0; i < 6; i++) {
      final double angle = (math.pi / 3.0) * i - math.pi / 2.0;
      final Offset pt = Offset(
        c.dx + math.cos(angle) * rOuter,
        c.dy + math.sin(angle) * rOuter,
      );
      if (i == 0) {
        hex.moveTo(pt.dx, pt.dy);
      } else {
        hex.lineTo(pt.dx, pt.dy);
      }
    }
    hex.close();
    canvas.drawPath(hex, softFill);
    canvas.drawPath(hex, stroke);

    final Path inner = Path();
    for (int i = 0; i < 6; i++) {
      final double angle = (math.pi / 3.0) * i - math.pi / 6.0;
      final Offset pt = Offset(
        c.dx + math.cos(angle) * rInner,
        c.dy + math.sin(angle) * rInner,
      );
      if (i == 0) {
        inner.moveTo(pt.dx, pt.dy);
      } else {
        inner.lineTo(pt.dx, pt.dy);
      }
    }
    inner.close();
    canvas.drawPath(inner, fill);
    for (int i = 0; i < 3; i++) {
      final double angle = (math.pi * 2.0 / 3.0) * i - math.pi / 2.0;
      canvas.drawLine(
        c,
        Offset(
          c.dx + math.cos(angle) * rOuter,
          c.dy + math.sin(angle) * rOuter,
        ),
        stroke,
      );
    }
  }

  void _paintFacetedGem(
    Canvas canvas,
    Offset c,
    double s,
    Paint fill,
    Paint softFill,
  ) {
    final double r = s * 0.48;
    final double k = s * 0.14;
    final Path star = Path()
      ..moveTo(c.dx, c.dy - r)
      ..quadraticBezierTo(c.dx + k * 0.4, c.dy - k * 0.4, c.dx + r, c.dy)
      ..quadraticBezierTo(c.dx + k * 0.4, c.dy + k * 0.4, c.dx, c.dy + r)
      ..quadraticBezierTo(c.dx - k * 0.4, c.dy + k * 0.4, c.dx - r, c.dy)
      ..quadraticBezierTo(c.dx - k * 0.4, c.dy - k * 0.4, c.dx, c.dy - r)
      ..close();
    canvas.drawPath(star, fill);

    final Path facet = Path()
      ..moveTo(c.dx, c.dy - r)
      ..lineTo(c.dx + r * 0.42, c.dy)
      ..lineTo(c.dx, c.dy + r * 0.42)
      ..close();
    canvas.drawPath(facet, softFill);
  }

  void _paintEdge0Crest(
    Canvas canvas,
    Offset c,
    double s,
    Paint fill,
    Paint stroke,
    Paint softFill,
  ) {
    final Rect body = Rect.fromCenter(
      center: Offset(c.dx, c.dy + s * 0.10),
      width: s * 0.72,
      height: s * 0.44,
    );
    canvas.drawOval(body, fill);

    // Stylized crab pincer arcs
    final Path leftClaw = Path()
      ..moveTo(c.dx - s * 0.28, c.dy + s * 0.02)
      ..quadraticBezierTo(
        c.dx - s * 0.46,
        c.dy - s * 0.18,
        c.dx - s * 0.28,
        c.dy - s * 0.34,
      );
    final Path rightClaw = Path()
      ..moveTo(c.dx + s * 0.28, c.dy + s * 0.02)
      ..quadraticBezierTo(
        c.dx + s * 0.46,
        c.dy - s * 0.18,
        c.dx + s * 0.28,
        c.dy - s * 0.34,
      );
    canvas.drawPath(leftClaw, stroke);
    canvas.drawPath(rightClaw, stroke);

    // Apex neural diamond
    final Path gem = Path()
      ..moveTo(c.dx, c.dy - s * 0.44)
      ..lineTo(c.dx + s * 0.12, c.dy - s * 0.30)
      ..lineTo(c.dx, c.dy - s * 0.16)
      ..lineTo(c.dx - s * 0.12, c.dy - s * 0.30)
      ..close();
    canvas.drawPath(gem, softFill);
    canvas.drawPath(gem, stroke);
  }

  void _paintInfinityRibbon(
    Canvas canvas,
    Offset c,
    double s,
    Paint stroke,
    Paint softFill,
  ) {
    final Path loop = Path()
      ..moveTo(c.dx, c.dy)
      ..cubicTo(
        c.dx - s * 0.18,
        c.dy - s * 0.34,
        c.dx - s * 0.48,
        c.dy - s * 0.24,
        c.dx - s * 0.44,
        c.dy + s * 0.06,
      )
      ..cubicTo(
        c.dx - s * 0.40,
        c.dy + s * 0.32,
        c.dx - s * 0.12,
        c.dy + s * 0.28,
        c.dx,
        c.dy,
      )
      ..cubicTo(
        c.dx + s * 0.12,
        c.dy - s * 0.28,
        c.dx + s * 0.40,
        c.dy - s * 0.32,
        c.dx + s * 0.44,
        c.dy - s * 0.06,
      )
      ..cubicTo(
        c.dx + s * 0.48,
        c.dy + s * 0.24,
        c.dx + s * 0.18,
        c.dy + s * 0.34,
        c.dx,
        c.dy,
      );
    canvas.drawPath(loop, softFill);
    canvas.drawPath(loop, stroke);
  }

  void _paintMistralMosaic(
    Canvas canvas,
    Size size,
    Paint fill,
    Paint softFill,
  ) {
    final double cell = math.min(size.width, size.height) / 5.0;
    final double ox = (size.width - cell * 5.0) * 0.5;
    final double oy = (size.height - cell * 4.0) * 0.5;
    const List<(int, int, bool)> blocks = <(int, int, bool)>[
      (0, 0, true),
      (4, 0, true),
      (0, 1, true),
      (1, 1, false),
      (3, 1, false),
      (4, 1, true),
      (0, 2, true),
      (2, 2, true),
      (4, 2, true),
      (0, 3, true),
      (4, 3, true),
    ];
    for (final (int col, int row, bool solid) in blocks) {
      final Rect rect = Rect.fromLTWH(
        ox + col * cell + 0.4,
        oy + row * cell + 0.4,
        cell - 0.8,
        cell - 0.8,
      );
      canvas.drawRRect(
        RRect.fromRectAndRadius(rect, Radius.circular(cell * 0.18)),
        solid ? fill : softFill,
      );
    }
  }

  void _paintWaveArc(
    Canvas canvas,
    Offset c,
    double s,
    Paint fill,
    Paint stroke,
    Paint softFill,
  ) {
    final Path wave = Path()
      ..moveTo(c.dx - s * 0.44, c.dy + s * 0.14)
      ..cubicTo(
        c.dx - s * 0.26,
        c.dy - s * 0.36,
        c.dx + s * 0.16,
        c.dy - s * 0.34,
        c.dx + s * 0.36,
        c.dy + s * 0.04,
      )
      ..quadraticBezierTo(
        c.dx + s * 0.44,
        c.dy + s * 0.24,
        c.dx + s * 0.16,
        c.dy + s * 0.30,
      )
      ..quadraticBezierTo(
        c.dx - s * 0.18,
        c.dy + s * 0.34,
        c.dx - s * 0.44,
        c.dy + s * 0.14,
      )
      ..close();
    canvas.drawPath(wave, softFill);
    canvas.drawPath(wave, stroke);
    canvas.drawCircle(Offset(c.dx + s * 0.10, c.dy - s * 0.02), s * 0.07, fill);
  }

  void _paintPhiSymbol(
    Canvas canvas,
    Offset c,
    double s,
    Paint stroke,
    Paint softFill,
  ) {
    canvas.drawCircle(c, s * 0.28, softFill);
    canvas.drawCircle(c, s * 0.28, stroke);
    canvas.drawLine(
      Offset(c.dx, c.dy - s * 0.45),
      Offset(c.dx, c.dy + s * 0.45),
      stroke,
    );
  }

  void _paintAcousticWave(
    Canvas canvas,
    Offset c,
    double s,
    Paint stroke,
    Paint fill,
  ) {
    const List<double> heights = <double>[0.24, 0.56, 0.84, 0.52, 0.26];
    final double step = s * 0.18;
    final double startX = c.dx - step * 2.0;
    for (int i = 0; i < heights.length; i++) {
      final double x = startX + i * step;
      final double halfH = s * heights[i] * 0.48;
      canvas.drawLine(
        Offset(x, c.dy - halfH),
        Offset(x, c.dy + halfH),
        stroke,
      );
    }
    canvas.drawCircle(Offset(c.dx, c.dy - s * 0.42), s * 0.045, fill);
  }

  void _paintSunburst(
    Canvas canvas,
    Offset c,
    double s,
    Paint stroke,
    Paint fill,
  ) {
    for (int i = 0; i < 8; i++) {
      final double angle = (math.pi / 4.0) * i;
      final double len = i.isEven ? s * 0.44 : s * 0.32;
      canvas.drawLine(
        Offset(c.dx + math.cos(angle) * s * 0.11,
            c.dy + math.sin(angle) * s * 0.11),
        Offset(c.dx + math.cos(angle) * len, c.dy + math.sin(angle) * len),
        stroke,
      );
    }
    canvas.drawCircle(c, s * 0.08, fill);
  }

  void _paintPrismStack(
    Canvas canvas,
    Offset c,
    double s,
    Paint fill,
    Paint stroke,
    Paint softFill,
  ) {
    final Path top = Path()
      ..moveTo(c.dx, c.dy - s * 0.42)
      ..lineTo(c.dx + s * 0.38, c.dy - s * 0.14)
      ..lineTo(c.dx, c.dy + s * 0.12)
      ..lineTo(c.dx - s * 0.38, c.dy - s * 0.14)
      ..close();
    canvas.drawPath(top, fill);
    final Path bottom = Path()
      ..moveTo(c.dx - s * 0.36, c.dy + s * 0.14)
      ..lineTo(c.dx, c.dy + s * 0.40)
      ..lineTo(c.dx + s * 0.36, c.dy + s * 0.14);
    canvas.drawPath(bottom, softFill);
    canvas.drawPath(bottom, stroke);
  }

  void _paintCalligraphicNib(
    Canvas canvas,
    Offset c,
    double s,
    Paint fill,
    Paint stroke,
    Paint softFill,
  ) {
    final Path nib = Path()
      ..moveTo(c.dx, c.dy - s * 0.44)
      ..lineTo(c.dx + s * 0.28, c.dy + s * 0.06)
      ..lineTo(c.dx, c.dy + s * 0.42)
      ..lineTo(c.dx - s * 0.28, c.dy + s * 0.06)
      ..close();
    canvas.drawPath(nib, softFill);
    canvas.drawPath(nib, stroke);
    canvas.drawLine(c, Offset(c.dx, c.dy - s * 0.42), stroke);
    canvas.drawCircle(c, s * 0.075, fill);
  }

  void _paintOrbitalRings(
    Canvas canvas,
    Offset c,
    double s,
    Paint stroke,
    Paint fill,
  ) {
    canvas.drawCircle(c, s * 0.36, stroke);
    canvas.drawCircle(c, s * 0.14, fill);
    canvas.drawCircle(
      Offset(c.dx + s * 0.26, c.dy - s * 0.25),
      s * 0.075,
      fill,
    );
  }

  void _paintCloudMark(
    Canvas canvas,
    Offset c,
    double s,
    Paint stroke,
    Paint softFill,
  ) {
    final Path cloud = Path()
      ..moveTo(c.dx - s * 0.28, c.dy + s * 0.24)
      ..lineTo(c.dx + s * 0.28, c.dy + s * 0.24)
      ..arcToPoint(
        Offset(c.dx + s * 0.26, c.dy - s * 0.08),
        radius: Radius.circular(s * 0.17),
        clockwise: false,
      )
      ..arcToPoint(
        Offset(c.dx - s * 0.18, c.dy - s * 0.12),
        radius: Radius.circular(s * 0.25),
        clockwise: false,
      )
      ..arcToPoint(
        Offset(c.dx - s * 0.28, c.dy + s * 0.24),
        radius: Radius.circular(s * 0.18),
        clockwise: false,
      )
      ..close();
    canvas.drawPath(cloud, softFill);
    canvas.drawPath(cloud, stroke);
  }

  void _paintSiliconChip(
    Canvas canvas,
    Offset c,
    double s,
    Paint stroke,
    Paint softFill,
  ) {
    final Rect die = Rect.fromCenter(
      center: c,
      width: s * 0.52,
      height: s * 0.52,
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(die, Radius.circular(s * 0.10)),
      softFill,
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(die, Radius.circular(s * 0.10)),
      stroke,
    );
    for (final double offset in <double>[-0.14, 0.14]) {
      canvas.drawLine(
        Offset(c.dx + s * offset, c.dy - s * 0.42),
        Offset(c.dx + s * offset, c.dy - s * 0.28),
        stroke,
      );
      canvas.drawLine(
        Offset(c.dx + s * offset, c.dy + s * 0.28),
        Offset(c.dx + s * offset, c.dy + s * 0.42),
        stroke,
      );
    }
  }

  void _paintNeuralHex(
    Canvas canvas,
    Offset c,
    double s,
    Paint stroke,
    Paint fill,
    Paint softFill,
  ) {
    final double r = s * 0.38;
    final List<Offset> pts = <Offset>[
      Offset(c.dx, c.dy - r),
      Offset(c.dx + r * 0.87, c.dy + r * 0.5),
      Offset(c.dx - r * 0.87, c.dy + r * 0.5),
    ];
    final Path tri = Path()
      ..moveTo(pts[0].dx, pts[0].dy)
      ..lineTo(pts[1].dx, pts[1].dy)
      ..lineTo(pts[2].dx, pts[2].dy)
      ..close();
    canvas.drawPath(tri, softFill);
    canvas.drawPath(tri, stroke);
    for (final Offset pt in pts) {
      canvas.drawCircle(pt, s * 0.085, fill);
    }
    canvas.drawCircle(c, s * 0.08, fill);
  }

  @override
  bool shouldRepaint(covariant _ModelFamilyLogoPainter oldDelegate) =>
      oldDelegate.emblem != emblem ||
      oldDelegate.color != color ||
      oldDelegate.secondaryColor != secondaryColor;
}
