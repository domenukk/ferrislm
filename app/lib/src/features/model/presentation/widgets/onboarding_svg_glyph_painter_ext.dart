import 'package:flutter/material.dart';

/// Extended vector glyph painting helpers for [OnboardingSvgGlyphPainter].
class ExtendedSvgGlyphPaints {
  const ExtendedSvgGlyphPaints._();

  static Paint _stroke(double width, Color color) => Paint()
    ..style = PaintingStyle.stroke
    ..strokeWidth = width
    ..strokeCap = StrokeCap.round
    ..strokeJoin = StrokeJoin.round
    ..color = color;

  static Paint _fill(Color color) => Paint()
    ..style = PaintingStyle.fill
    ..color = color;

  static void paintSlashCommand(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    // Balanced open-stroke command prompt (`>_` / `/`) matching paperclip & microphone weight.
    final Path chevron = Path()
      ..moveTo(w * 0.20, h * 0.34)
      ..lineTo(w * 0.38, h * 0.50)
      ..lineTo(w * 0.20, h * 0.66);
    canvas.drawPath(chevron, _stroke(sw * 0.92, accent));
    canvas.drawLine(
      Offset(w * 0.74, h * 0.23),
      Offset(w * 0.50, h * 0.77),
      _stroke(sw * 1.05, primary),
    );
  }

  static void paintMicrophone(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final RRect capsule = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.36, h * 0.13, w * 0.28, h * 0.44),
      Radius.circular(w * 0.14),
    );
    canvas.drawRRect(capsule, _fill(fill));
    canvas.drawRRect(capsule, _stroke(sw, primary));
    canvas.drawArc(
      Rect.fromLTWH(w * 0.23, h * 0.28, w * 0.54, h * 0.44),
      0.0,
      3.14159265,
      false,
      _stroke(sw * 0.95, accent),
    );
    canvas.drawLine(
      Offset(w * 0.50, h * 0.72),
      Offset(w * 0.50, h * 0.87),
      _stroke(sw * 0.95, primary),
    );
    canvas.drawLine(
      Offset(w * 0.36, h * 0.87),
      Offset(w * 0.64, h * 0.87),
      _stroke(sw * 0.95, primary),
    );
  }

  static void paintSendUp(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
  ) {
    final Paint s = _stroke(sw * 1.15, primary);
    canvas.drawLine(Offset(w * 0.50, h * 0.80), Offset(w * 0.50, h * 0.22), s);
    final Path head = Path()
      ..moveTo(w * 0.25, h * 0.46)
      ..lineTo(w * 0.50, h * 0.21)
      ..lineTo(w * 0.75, h * 0.46);
    canvas.drawPath(head, s);
  }

  static void paintStopSquare(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
  ) {
    final RRect sq = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.24, h * 0.24, w * 0.52, h * 0.52),
      Radius.circular(w * 0.11),
    );
    canvas.drawRRect(sq, _fill(primary));
    canvas.drawRRect(sq, _stroke(sw * 0.5, primary));
  }

  static void paintNewChat(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final Path box = Path()
      ..moveTo(w * 0.56, h * 0.18)
      ..lineTo(w * 0.24, h * 0.18)
      ..arcToPoint(
        Offset(w * 0.15, h * 0.27),
        radius: Radius.circular(w * 0.09),
        clockwise: false,
      )
      ..lineTo(w * 0.15, h * 0.76)
      ..arcToPoint(
        Offset(w * 0.24, h * 0.85),
        radius: Radius.circular(w * 0.09),
        clockwise: false,
      )
      ..lineTo(w * 0.73, h * 0.85)
      ..arcToPoint(
        Offset(w * 0.82, h * 0.76),
        radius: Radius.circular(w * 0.09),
        clockwise: false,
      )
      ..lineTo(w * 0.82, h * 0.44);
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.fromLTWH(w * 0.15, h * 0.18, w * 0.67, h * 0.67),
        Radius.circular(w * 0.10),
      ),
      _fill(fill),
    );
    canvas.drawPath(box, _stroke(sw, primary));
    final Path pen = Path()
      ..moveTo(w * 0.78, h * 0.14)
      ..lineTo(w * 0.87, h * 0.23)
      ..lineTo(w * 0.53, h * 0.57)
      ..lineTo(w * 0.41, h * 0.60)
      ..lineTo(w * 0.44, h * 0.48)
      ..close();
    canvas.drawPath(pen, _stroke(sw * 0.95, accent));
  }

  static void paintGlobe(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final Offset center = Offset(w * 0.50, h * 0.50);
    final double r = w * 0.36;
    canvas.drawCircle(center, r, _fill(fill));
    canvas.drawCircle(center, r, _stroke(sw, primary));
    canvas.drawOval(
      Rect.fromCenter(center: center, width: r * 1.02, height: r * 2.0),
      _stroke(sw * 0.85, accent),
    );
    canvas.drawLine(
      Offset(center.dx - r, center.dy),
      Offset(center.dx + r, center.dy),
      _stroke(sw * 0.85, accent),
    );
  }

  static void paintTerminal(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final RRect frame = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.12, h * 0.17, w * 0.76, h * 0.66),
      Radius.circular(w * 0.10),
    );
    canvas.drawRRect(frame, _fill(fill));
    canvas.drawRRect(frame, _stroke(sw, primary));
    final Path chevron = Path()
      ..moveTo(w * 0.27, h * 0.39)
      ..lineTo(w * 0.41, h * 0.50)
      ..lineTo(w * 0.27, h * 0.61);
    canvas.drawPath(chevron, _stroke(sw * 0.98, accent));
    canvas.drawLine(
      Offset(w * 0.49, h * 0.62),
      Offset(w * 0.70, h * 0.62),
      _stroke(sw * 0.98, accent),
    );
  }

  static void paintCodeBrackets(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
  ) {
    final Path left = Path()
      ..moveTo(w * 0.33, h * 0.30)
      ..lineTo(w * 0.15, h * 0.50)
      ..lineTo(w * 0.33, h * 0.70);
    final Path right = Path()
      ..moveTo(w * 0.67, h * 0.30)
      ..lineTo(w * 0.85, h * 0.50)
      ..lineTo(w * 0.67, h * 0.70);
    canvas.drawPath(left, _stroke(sw, primary));
    canvas.drawPath(right, _stroke(sw, primary));
    canvas.drawLine(
      Offset(w * 0.57, h * 0.24),
      Offset(w * 0.43, h * 0.76),
      _stroke(sw * 0.92, accent),
    );
  }

  static void paintPalette(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final double r = w * 0.37;
    final Path body = Path()
      ..moveTo(w * 0.50, h * 0.13)
      ..cubicTo(w * 0.74, h * 0.13, w * 0.89, h * 0.31, w * 0.87, h * 0.52)
      ..cubicTo(w * 0.85, h * 0.64, w * 0.75, h * 0.67, w * 0.66, h * 0.66)
      ..cubicTo(w * 0.58, h * 0.65, w * 0.55, h * 0.71, w * 0.58, h * 0.79)
      ..cubicTo(w * 0.60, h * 0.86, w * 0.54, h * 0.88, w * 0.46, h * 0.87)
      ..cubicTo(w * 0.24, h * 0.84, w * 0.12, h * 0.67, w * 0.13, h * 0.48)
      ..cubicTo(w * 0.14, h * 0.28, w * 0.30, h * 0.13, w * 0.50, h * 0.13)
      ..close();
    canvas.drawPath(body, _fill(fill));
    canvas.drawPath(body, _stroke(sw, primary));
    final Paint dot = _fill(accent);
    final double dotR = r * 0.15;
    canvas.drawCircle(Offset(w * 0.34, h * 0.44), dotR, dot);
    canvas.drawCircle(Offset(w * 0.48, h * 0.31), dotR, dot);
    canvas.drawCircle(Offset(w * 0.66, h * 0.41), dotR, dot);
  }

  static void paintBell(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final Path dome = Path()
      ..moveTo(w * 0.28, h * 0.44)
      ..arcToPoint(
        Offset(w * 0.72, h * 0.44),
        radius: Radius.circular(w * 0.22),
      )
      ..lineTo(w * 0.78, h * 0.67)
      ..lineTo(w * 0.84, h * 0.72)
      ..lineTo(w * 0.16, h * 0.72)
      ..lineTo(w * 0.22, h * 0.67)
      ..close();
    canvas.drawPath(dome, _fill(fill));
    canvas.drawPath(dome, _stroke(sw, primary));
    canvas.drawArc(
      Rect.fromCenter(
        center: Offset(w * 0.50, h * 0.75),
        width: w * 0.20,
        height: h * 0.18,
      ),
      0.0,
      3.14159265,
      false,
      _stroke(sw * 0.92, accent),
    );
  }

  static void paintKeyboard(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final RRect deck = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.10, h * 0.24, w * 0.80, h * 0.52),
      Radius.circular(w * 0.09),
    );
    canvas.drawRRect(deck, _fill(fill));
    canvas.drawRRect(deck, _stroke(sw, primary));
    final Paint dot = _fill(accent);
    for (final double x in <double>[0.26, 0.42, 0.58, 0.74]) {
      canvas.drawCircle(Offset(w * x, h * 0.40), w * 0.042, dot);
      canvas.drawCircle(Offset(w * x, h * 0.52), w * 0.042, dot);
    }
    canvas.drawLine(
      Offset(w * 0.34, h * 0.64),
      Offset(w * 0.66, h * 0.64),
      _stroke(sw * 0.92, accent),
    );
  }

  static void paintSshKey(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final Offset ring = Offset(w * 0.34, h * 0.50);
    canvas.drawCircle(ring, w * 0.19, _fill(fill));
    canvas.drawCircle(ring, w * 0.19, _stroke(sw, primary));
    canvas.drawLine(
      Offset(w * 0.53, h * 0.50),
      Offset(w * 0.87, h * 0.50),
      _stroke(sw, primary),
    );
    canvas.drawLine(
      Offset(w * 0.72, h * 0.50),
      Offset(w * 0.72, h * 0.64),
      _stroke(sw * 0.95, accent),
    );
    canvas.drawLine(
      Offset(w * 0.84, h * 0.50),
      Offset(w * 0.84, h * 0.67),
      _stroke(sw * 0.95, accent),
    );
  }

  static void paintSlidersTune(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    const List<(double, double)> rows = <(double, double)>[
      (0.28, 0.36),
      (0.50, 0.66),
      (0.72, 0.42),
    ];
    for (final (double y, double kx) in rows) {
      final double r = w * 0.085;
      canvas.drawLine(
        Offset(w * 0.14, h * y),
        Offset(w * kx - r, h * y),
        _stroke(sw * 0.92, primary),
      );
      canvas.drawLine(
        Offset(w * kx + r, h * y),
        Offset(w * 0.86, h * y),
        _stroke(sw * 0.92, primary),
      );
      canvas.drawCircle(Offset(w * kx, h * y), r, _fill(fill));
      canvas.drawCircle(Offset(w * kx, h * y), r, _stroke(sw * 0.92, accent));
    }
  }

  static void paintBookMemory(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final RRect book = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.18, h * 0.14, w * 0.64, h * 0.72),
      Radius.circular(w * 0.09),
    );
    canvas.drawRRect(book, _fill(fill));
    canvas.drawRRect(book, _stroke(sw, primary));
    final Path ribbon = Path()
      ..moveTo(w * 0.56, h * 0.14)
      ..lineTo(w * 0.56, h * 0.44)
      ..lineTo(w * 0.64, h * 0.37)
      ..lineTo(w * 0.72, h * 0.44)
      ..lineTo(w * 0.72, h * 0.14);
    canvas.drawPath(ribbon, _stroke(sw * 0.88, accent));
    canvas.drawLine(
      Offset(w * 0.30, h * 0.64),
      Offset(w * 0.70, h * 0.64),
      _stroke(sw * 0.85, primary),
    );
  }

  static void paintTransferArrows(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
  ) {
    final Paint up = _stroke(sw, primary);
    canvas.drawLine(Offset(w * 0.34, h * 0.78), Offset(w * 0.34, h * 0.22), up);
    canvas.drawPath(
      Path()
        ..moveTo(w * 0.20, h * 0.36)
        ..lineTo(w * 0.34, h * 0.21)
        ..lineTo(w * 0.48, h * 0.36),
      up,
    );
    final Paint down = _stroke(sw, accent);
    canvas.drawLine(
        Offset(w * 0.66, h * 0.22), Offset(w * 0.66, h * 0.78), down);
    canvas.drawPath(
      Path()
        ..moveTo(w * 0.52, h * 0.64)
        ..lineTo(w * 0.66, h * 0.79)
        ..lineTo(w * 0.80, h * 0.64),
      down,
    );
  }

  static void paintExternalOpen(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
  ) {
    final Path box = Path()
      ..moveTo(w * 0.50, h * 0.20)
      ..lineTo(w * 0.24, h * 0.20)
      ..arcToPoint(
        Offset(w * 0.16, h * 0.28),
        radius: Radius.circular(w * 0.08),
        clockwise: false,
      )
      ..lineTo(w * 0.16, h * 0.76)
      ..arcToPoint(
        Offset(w * 0.24, h * 0.84),
        radius: Radius.circular(w * 0.08),
        clockwise: false,
      )
      ..lineTo(w * 0.72, h * 0.84)
      ..arcToPoint(
        Offset(w * 0.80, h * 0.76),
        radius: Radius.circular(w * 0.08),
        clockwise: false,
      )
      ..lineTo(w * 0.80, h * 0.50);
    canvas.drawPath(box, _stroke(sw, primary));
    final Paint arrow = _stroke(sw, accent);
    canvas.drawLine(
        Offset(w * 0.48, h * 0.52), Offset(w * 0.84, h * 0.16), arrow);
    canvas.drawPath(
      Path()
        ..moveTo(w * 0.62, h * 0.16)
        ..lineTo(w * 0.84, h * 0.16)
        ..lineTo(w * 0.84, h * 0.38),
      arrow,
    );
  }

  static void paintSortBars(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent, {
    required bool ascending,
  }) {
    final List<double> lengths =
        ascending ? <double>[0.24, 0.38, 0.52] : <double>[0.52, 0.38, 0.24];
    const List<double> ys = <double>[0.28, 0.50, 0.72];
    for (int i = 0; i < 3; i++) {
      canvas.drawLine(
        Offset(w * 0.14, h * ys[i]),
        Offset(w * (0.14 + lengths[i]), h * ys[i]),
        _stroke(sw * 0.95, primary),
      );
    }
    final Paint arrow = _stroke(sw * 0.92, accent);
    canvas.drawLine(
        Offset(w * 0.78, h * 0.24), Offset(w * 0.78, h * 0.76), arrow);
    if (ascending) {
      canvas.drawPath(
        Path()
          ..moveTo(w * 0.67, h * 0.36)
          ..lineTo(w * 0.78, h * 0.23)
          ..lineTo(w * 0.89, h * 0.36),
        arrow,
      );
    } else {
      canvas.drawPath(
        Path()
          ..moveTo(w * 0.67, h * 0.64)
          ..lineTo(w * 0.78, h * 0.77)
          ..lineTo(w * 0.89, h * 0.64),
        arrow,
      );
    }
  }

  static void paintBolt(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color fill,
  ) {
    final Path bolt = Path()
      ..moveTo(w * 0.55, h * 0.12)
      ..lineTo(w * 0.24, h * 0.54)
      ..lineTo(w * 0.49, h * 0.54)
      ..lineTo(w * 0.43, h * 0.88)
      ..lineTo(w * 0.76, h * 0.46)
      ..lineTo(w * 0.51, h * 0.46)
      ..close();
    canvas.drawPath(bolt, _fill(fill));
    canvas.drawPath(bolt, _stroke(sw, primary));
  }

  static void paintLoraLayers(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final Path top = Path()
      ..moveTo(w * 0.50, h * 0.16)
      ..lineTo(w * 0.86, h * 0.35)
      ..lineTo(w * 0.50, h * 0.54)
      ..lineTo(w * 0.14, h * 0.35)
      ..close();
    canvas.drawPath(top, _fill(fill));
    canvas.drawPath(top, _stroke(sw, primary));
    canvas.drawPath(
      Path()
        ..moveTo(w * 0.14, h * 0.52)
        ..lineTo(w * 0.50, h * 0.70)
        ..lineTo(w * 0.86, h * 0.52),
      _stroke(sw * 0.92, accent),
    );
    canvas.drawPath(
      Path()
        ..moveTo(w * 0.14, h * 0.68)
        ..lineTo(w * 0.50, h * 0.86)
        ..lineTo(w * 0.86, h * 0.68),
      _stroke(sw * 0.92, primary),
    );
  }

  static void paintSidebarPane(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill, {
    required bool rightPane,
  }) {
    final RRect frame = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.12, h * 0.17, w * 0.76, h * 0.66),
      Radius.circular(w * 0.10),
    );
    final double splitX = rightPane ? w * 0.62 : w * 0.38;
    final Rect paneRect = rightPane
        ? Rect.fromLTWH(splitX, h * 0.18, w * 0.88 - splitX, h * 0.64)
        : Rect.fromLTWH(w * 0.12, h * 0.18, splitX - w * 0.12, h * 0.64);
    canvas.save();
    canvas.clipRRect(frame);
    canvas.drawRect(paneRect, _fill(fill));
    canvas.restore();
    canvas.drawRRect(frame, _stroke(sw, primary));
    canvas.drawLine(
      Offset(splitX, h * 0.18),
      Offset(splitX, h * 0.82),
      _stroke(sw * 0.95, accent),
    );
  }

  static void paintSearchLens(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final Offset c = Offset(w * 0.44, h * 0.44);
    canvas.drawCircle(c, w * 0.26, _fill(fill));
    canvas.drawCircle(c, w * 0.26, _stroke(sw, primary));
    canvas.drawLine(
      Offset(w * 0.63, h * 0.63),
      Offset(w * 0.84, h * 0.84),
      _stroke(sw * 1.05, accent),
    );
  }

  static void paintShareNodes(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final Offset left = Offset(w * 0.24, h * 0.50);
    final Offset top = Offset(w * 0.74, h * 0.24);
    final Offset bottom = Offset(w * 0.74, h * 0.76);
    final double r = w * 0.105;
    canvas.drawLine(
      Offset(left.dx + r * 0.85, left.dy - r * 0.45),
      Offset(top.dx - r * 0.85, top.dy + r * 0.45),
      _stroke(sw * 0.90, accent),
    );
    canvas.drawLine(
      Offset(left.dx + r * 0.85, left.dy + r * 0.45),
      Offset(bottom.dx - r * 0.85, bottom.dy - r * 0.45),
      _stroke(sw * 0.90, accent),
    );
    for (final Offset p in <Offset>[left, top, bottom]) {
      canvas.drawCircle(p, r, _fill(fill));
      canvas.drawCircle(p, r, _stroke(sw * 0.92, primary));
    }
  }

  static void paintHeart(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color fill,
  ) {
    final Path heart = Path()
      ..moveTo(w * 0.50, h * 0.82)
      ..cubicTo(w * 0.20, h * 0.62, w * 0.13, h * 0.39, w * 0.24, h * 0.25)
      ..cubicTo(w * 0.34, h * 0.15, w * 0.45, h * 0.21, w * 0.50, h * 0.31)
      ..cubicTo(w * 0.55, h * 0.21, w * 0.66, h * 0.15, w * 0.76, h * 0.25)
      ..cubicTo(w * 0.87, h * 0.39, w * 0.80, h * 0.62, w * 0.50, h * 0.82)
      ..close();
    canvas.drawPath(heart, _fill(fill));
    canvas.drawPath(heart, _stroke(sw, primary));
  }

  static void paintChevron(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary, {
    required bool pointsRight,
  }) {
    final double xTip = pointsRight ? w * 0.64 : w * 0.36;
    final double xBase = pointsRight ? w * 0.38 : w * 0.62;
    canvas.drawPath(
      Path()
        ..moveTo(xBase, h * 0.26)
        ..lineTo(xTip, h * 0.50)
        ..lineTo(xBase, h * 0.74),
      _stroke(sw * 1.02, primary),
    );
  }
}
