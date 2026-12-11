import 'dart:math' as math;

import 'package:flutter/material.dart';

import 'onboarding_svg_icons.dart';

/// Cohesive 1.65 px rounded-stroke chrome glyphs shared across AppBars,
/// toolbars, menus, composer controls, and cards.
abstract final class ChromeSvgGlyphPaints {
  static Paint _stroke(double width, Color color) => Paint()
    ..style = PaintingStyle.stroke
    ..strokeWidth = width
    ..strokeCap = StrokeCap.round
    ..strokeJoin = StrokeJoin.round
    ..color = color;

  static Paint _fill(Color color) => Paint()
    ..style = PaintingStyle.fill
    ..color = color;

  /// Paints any chrome-tier [OnboardingSvgGlyph] variant.
  static void paint(
    Canvas canvas,
    OnboardingSvgGlyph glyph,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    switch (glyph) {
      case OnboardingSvgGlyph.menuBars:
        _paintMenuBars(canvas, w, h, sw, primary, accent);
      case OnboardingSvgGlyph.moreVertical:
        _paintMoreVertical(canvas, w, h, primary);
      case OnboardingSvgGlyph.chevronDown:
        _paintChevronDown(canvas, w, h, sw, primary);
      case OnboardingSvgGlyph.chevronUp:
        _paintChevronUp(canvas, w, h, sw, primary);
      case OnboardingSvgGlyph.arrowBack:
        _paintArrowBack(canvas, w, h, sw, primary);
      case OnboardingSvgGlyph.timelineRewind:
        _paintTimelineRewind(canvas, w, h, sw, primary, accent);
      case OnboardingSvgGlyph.personaTune:
        _paintPersonaTune(canvas, w, h, sw, primary, accent, fill);
      case OnboardingSvgGlyph.diffCompare:
        _paintDiffCompare(canvas, w, h, sw, primary, accent, fill);
      case OnboardingSvgGlyph.eyeOff:
        _paintEyeOff(canvas, w, h, sw, primary, accent, fill);
      case OnboardingSvgGlyph.linkChain:
        _paintLinkChain(canvas, w, h, sw, primary, accent);
      case OnboardingSvgGlyph.playTriangle:
        _paintPlayTriangle(canvas, w, h, sw, primary, fill);
      case OnboardingSvgGlyph.gridGallery:
        _paintGridGallery(canvas, w, h, sw, primary, accent, fill);
      case OnboardingSvgGlyph.queueNext:
        _paintQueueNext(canvas, w, h, sw, primary, accent);
      case OnboardingSvgGlyph.trashBin:
        _paintTrashBin(canvas, w, h, sw, primary, accent, fill);
      case OnboardingSvgGlyph.copySheets:
        _paintCopySheets(canvas, w, h, sw, primary, accent, fill);
      case OnboardingSvgGlyph.refreshCw:
        _paintRefreshCw(canvas, w, h, sw, primary);
      case OnboardingSvgGlyph.taskList:
        _paintTaskList(canvas, w, h, sw, primary, accent);
      case OnboardingSvgGlyph.alertCircle:
        _paintAlertCircle(canvas, w, h, sw, primary, accent, fill);
      case OnboardingSvgGlyph.closeX:
        _paintCloseX(canvas, w, h, sw, primary);
      case OnboardingSvgGlyph.undoCurve:
        _paintUndoRedoCurve(canvas, w, h, sw, primary, isRedo: false);
      case OnboardingSvgGlyph.redoCurve:
        _paintUndoRedoCurve(canvas, w, h, sw, primary, isRedo: true);
      case OnboardingSvgGlyph.indentLines:
        _paintIndentLines(canvas, w, h, sw, primary, accent, outdent: false);
      case OnboardingSvgGlyph.outdentLines:
        _paintIndentLines(canvas, w, h, sw, primary, accent, outdent: true);
      case OnboardingSvgGlyph.commentSlash:
        _paintCommentSlash(canvas, w, h, sw, primary, accent);
      case OnboardingSvgGlyph.wordWrap:
        _paintWordWrap(canvas, w, h, sw, primary, accent);
      default:
        break;
    }
  }

  static void _paintMenuBars(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
  ) {
    final Paint main = _stroke(sw, primary);
    canvas.drawLine(
        Offset(w * 0.16, h * 0.27), Offset(w * 0.84, h * 0.27), main);
    canvas.drawLine(
        Offset(w * 0.16, h * 0.50), Offset(w * 0.84, h * 0.50), main);
    canvas.drawLine(
      Offset(w * 0.16, h * 0.73),
      Offset(w * 0.64, h * 0.73),
      _stroke(sw * 0.96, accent),
    );
  }

  static void _paintMoreVertical(
    Canvas canvas,
    double w,
    double h,
    Color primary,
  ) {
    final Paint dot = _fill(primary);
    final double r = (w * 0.068).clamp(1.15, 1.85);
    final double cx = w * 0.50;
    canvas.drawCircle(Offset(cx, h * 0.24), r, dot);
    canvas.drawCircle(Offset(cx, h * 0.50), r, dot);
    canvas.drawCircle(Offset(cx, h * 0.76), r, dot);
  }

  static void _paintChevronDown(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
  ) {
    final Path p = Path()
      ..moveTo(w * 0.26, h * 0.38)
      ..lineTo(w * 0.50, h * 0.63)
      ..lineTo(w * 0.74, h * 0.38);
    canvas.drawPath(p, _stroke(sw, primary));
  }

  static void _paintChevronUp(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
  ) {
    final Path p = Path()
      ..moveTo(w * 0.26, h * 0.62)
      ..lineTo(w * 0.50, h * 0.37)
      ..lineTo(w * 0.74, h * 0.62);
    canvas.drawPath(p, _stroke(sw, primary));
  }

  static void _paintArrowBack(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
  ) {
    final Paint s = _stroke(sw, primary);
    canvas.drawLine(Offset(w * 0.82, h * 0.50), Offset(w * 0.20, h * 0.50), s);
    final Path head = Path()
      ..moveTo(w * 0.46, h * 0.24)
      ..lineTo(w * 0.20, h * 0.50)
      ..lineTo(w * 0.46, h * 0.76);
    canvas.drawPath(head, s);
  }

  /// Counter-clockwise rewind arc with crisp arrowhead and center node.
  static void _paintTimelineRewind(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
  ) {
    final Rect arcRect = Rect.fromCircle(
      center: Offset(w * 0.52, h * 0.50),
      radius: w * 0.33,
    );
    canvas.drawArc(
      arcRect,
      -math.pi * 0.78,
      math.pi * 1.56,
      false,
      _stroke(sw, primary),
    );
    final Path arrow = Path()
      ..moveTo(w * 0.22, h * 0.19)
      ..lineTo(w * 0.22, h * 0.38)
      ..lineTo(w * 0.41, h * 0.36);
    canvas.drawPath(arrow, _stroke(sw, primary));
    final Path hand = Path()
      ..moveTo(w * 0.52, h * 0.33)
      ..lineTo(w * 0.52, h * 0.50)
      ..lineTo(w * 0.65, h * 0.58);
    canvas.drawPath(hand, _stroke(sw * 0.90, accent));
  }

  /// Two balanced vertical tuning faders with open circular knobs (gap-split
  /// tracks so it reads cleanly as assistant style/sampling control without
  /// echoing the 3-row horizontal Settings icon or `person_add`).
  static void _paintPersonaTune(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final Paint track = _stroke(sw * 0.94, accent);
    final Paint knobStroke = _stroke(sw, primary);
    final Paint knobFill = _fill(fill);
    final double r = w * 0.115;
    final double gap = r + sw * 0.15;

    // Left fader — knob in upper half.
    final double lx = w * 0.33;
    final double ly = h * 0.36;
    canvas.drawLine(Offset(lx, h * 0.16), Offset(lx, ly - gap), track);
    canvas.drawLine(Offset(lx, ly + gap), Offset(lx, h * 0.84), track);
    canvas.drawCircle(Offset(lx, ly), r, knobFill);
    canvas.drawCircle(Offset(lx, ly), r, knobStroke);

    // Right fader — knob in lower half.
    final double rx = w * 0.67;
    final double ry = h * 0.64;
    canvas.drawLine(Offset(rx, h * 0.16), Offset(rx, ry - gap), track);
    canvas.drawLine(Offset(rx, ry + gap), Offset(rx, h * 0.84), track);
    canvas.drawCircle(Offset(rx, ry), r, knobFill);
    canvas.drawCircle(Offset(rx, ry), r, knobStroke);
  }

  /// Split diff sheet with `−` and `+` columns.
  static void _paintDiffCompare(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final RRect frame = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.13, h * 0.16, w * 0.74, h * 0.68),
      Radius.circular(w * 0.13),
    );
    canvas.drawRRect(frame, _fill(fill));
    canvas.drawRRect(frame, _stroke(sw, primary));
    canvas.drawLine(
      Offset(w * 0.50, h * 0.18),
      Offset(w * 0.50, h * 0.82),
      _stroke(sw * 0.82, accent),
    );
    // Left minus
    canvas.drawLine(
      Offset(w * 0.24, h * 0.50),
      Offset(w * 0.39, h * 0.50),
      _stroke(sw * 0.88, accent),
    );
    // Right plus
    final Paint plusP = _stroke(sw * 0.88, primary);
    canvas.drawLine(
        Offset(w * 0.61, h * 0.50), Offset(w * 0.76, h * 0.50), plusP);
    canvas.drawLine(
        Offset(w * 0.685, h * 0.425), Offset(w * 0.685, h * 0.575), plusP);
  }

  /// Anonymous / privacy eye with clean diagonal strike.
  static void _paintEyeOff(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final Path eye = Path()
      ..moveTo(w * 0.12, h * 0.50)
      ..quadraticBezierTo(w * 0.50, h * 0.18, w * 0.88, h * 0.50)
      ..quadraticBezierTo(w * 0.50, h * 0.82, w * 0.12, h * 0.50)
      ..close();
    canvas.drawPath(eye, _fill(fill));
    canvas.drawPath(eye, _stroke(sw * 0.95, primary));
    canvas.drawCircle(
      Offset(w * 0.50, h * 0.50),
      w * 0.11,
      _stroke(sw * 0.85, accent),
    );
    canvas.drawLine(
      Offset(w * 0.18, h * 0.18),
      Offset(w * 0.82, h * 0.82),
      _stroke(sw, primary),
    );
  }

  /// Clean interlocking reference link.
  static void _paintLinkChain(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
  ) {
    canvas.save();
    canvas.translate(w * 0.50, h * 0.50);
    canvas.rotate(-math.pi / 4);
    canvas.drawArc(
      Rect.fromLTWH(-w * 0.38, -h * 0.16, w * 0.44, h * 0.32),
      math.pi * 0.5,
      math.pi,
      false,
      _stroke(sw, primary),
    );
    canvas.drawArc(
      Rect.fromLTWH(-w * 0.06, -h * 0.16, w * 0.44, h * 0.32),
      -math.pi * 0.5,
      math.pi,
      false,
      _stroke(sw, primary),
    );
    canvas.drawLine(
      Offset(-w * 0.14, 0),
      Offset(w * 0.14, 0),
      _stroke(sw * 0.92, accent),
    );
    canvas.restore();
  }

  static void _paintPlayTriangle(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color fill,
  ) {
    final Path tri = Path()
      ..moveTo(w * 0.29, h * 0.21)
      ..lineTo(w * 0.78, h * 0.50)
      ..lineTo(w * 0.29, h * 0.79)
      ..close();
    canvas.drawPath(tri, _fill(fill));
    canvas.drawPath(tri, _stroke(sw, primary));
  }

  static void _paintGridGallery(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final Radius r = Radius.circular(w * 0.07);
    final List<Rect> cells = <Rect>[
      Rect.fromLTWH(w * 0.15, h * 0.15, w * 0.30, h * 0.30),
      Rect.fromLTWH(w * 0.55, h * 0.15, w * 0.30, h * 0.30),
      Rect.fromLTWH(w * 0.15, h * 0.55, w * 0.30, h * 0.30),
      Rect.fromLTWH(w * 0.55, h * 0.55, w * 0.30, h * 0.30),
    ];
    for (int i = 0; i < cells.length; i++) {
      final RRect rr = RRect.fromRectAndRadius(cells[i], r);
      canvas.drawRRect(rr, _fill(fill));
      canvas.drawRRect(
        rr,
        _stroke(sw * 0.92, i == 3 ? accent : primary),
      );
    }
  }

  static void _paintQueueNext(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
  ) {
    final Paint lineP = _stroke(sw * 0.92, accent);
    canvas.drawLine(
        Offset(w * 0.16, h * 0.26), Offset(w * 0.80, h * 0.26), lineP);
    canvas.drawLine(
        Offset(w * 0.16, h * 0.46), Offset(w * 0.56, h * 0.46), lineP);
    final Paint mainP = _stroke(sw, primary);
    canvas.drawLine(
        Offset(w * 0.16, h * 0.68), Offset(w * 0.80, h * 0.68), mainP);
    final Path head = Path()
      ..moveTo(w * 0.64, h * 0.53)
      ..lineTo(w * 0.82, h * 0.68)
      ..lineTo(w * 0.64, h * 0.83);
    canvas.drawPath(head, mainP);
  }

  static void _paintTrashBin(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    canvas.drawLine(
      Offset(w * 0.18, h * 0.26),
      Offset(w * 0.82, h * 0.26),
      _stroke(sw, primary),
    );
    canvas.drawLine(
      Offset(w * 0.38, h * 0.16),
      Offset(w * 0.62, h * 0.16),
      _stroke(sw * 0.92, accent),
    );
    final RRect body = RRect.fromRectAndCorners(
      Rect.fromLTWH(w * 0.25, h * 0.26, w * 0.50, h * 0.58),
      bottomLeft: Radius.circular(w * 0.10),
      bottomRight: Radius.circular(w * 0.10),
    );
    canvas.drawRRect(body, _fill(fill));
    canvas.drawRRect(body, _stroke(sw * 0.95, primary));
    final Paint inner = _stroke(sw * 0.82, accent);
    canvas.drawLine(
        Offset(w * 0.42, h * 0.40), Offset(w * 0.42, h * 0.70), inner);
    canvas.drawLine(
        Offset(w * 0.58, h * 0.40), Offset(w * 0.58, h * 0.70), inner);
  }

  static void _paintCopySheets(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final Path back = Path()
      ..moveTo(w * 0.30, h * 0.28)
      ..lineTo(w * 0.30, h * 0.20)
      ..quadraticBezierTo(w * 0.30, h * 0.14, w * 0.36, h * 0.14)
      ..lineTo(w * 0.78, h * 0.14)
      ..quadraticBezierTo(w * 0.84, h * 0.14, w * 0.84, h * 0.20)
      ..lineTo(w * 0.84, h * 0.64)
      ..quadraticBezierTo(w * 0.84, h * 0.70, w * 0.78, h * 0.70)
      ..lineTo(w * 0.70, h * 0.70);
    canvas.drawPath(back, _stroke(sw * 0.90, accent));
    final RRect front = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.16, h * 0.30, w * 0.54, h * 0.56),
      Radius.circular(w * 0.10),
    );
    canvas.drawRRect(front, _fill(fill));
    canvas.drawRRect(front, _stroke(sw * 0.95, primary));
  }

  static void _paintRefreshCw(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
  ) {
    final Paint s = _stroke(sw, primary);
    canvas.drawArc(
      Rect.fromCircle(center: Offset(w * 0.50, h * 0.50), radius: w * 0.33),
      -math.pi * 0.22,
      -math.pi * 1.56,
      false,
      s,
    );
    final Path arrow = Path()
      ..moveTo(w * 0.78, h * 0.18)
      ..lineTo(w * 0.78, h * 0.38)
      ..lineTo(w * 0.58, h * 0.36);
    canvas.drawPath(arrow, s);
  }

  static void _paintTaskList(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
  ) {
    final Path check = Path()
      ..moveTo(w * 0.15, h * 0.32)
      ..lineTo(w * 0.24, h * 0.41)
      ..lineTo(w * 0.38, h * 0.24);
    canvas.drawPath(check, _stroke(sw, primary));
    canvas.drawLine(
      Offset(w * 0.48, h * 0.33),
      Offset(w * 0.85, h * 0.33),
      _stroke(sw, primary),
    );
    canvas.drawCircle(Offset(w * 0.25, h * 0.68), w * 0.055, _fill(accent));
    canvas.drawLine(
      Offset(w * 0.48, h * 0.68),
      Offset(w * 0.85, h * 0.68),
      _stroke(sw * 0.92, accent),
    );
  }

  static void _paintAlertCircle(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
    Color fill,
  ) {
    final Offset center = Offset(w * 0.50, h * 0.50);
    final double radius = w * 0.37;
    canvas.drawCircle(center, radius, _fill(fill));
    canvas.drawCircle(center, radius, _stroke(sw, primary));
    canvas.drawLine(
      Offset(w * 0.50, h * 0.30),
      Offset(w * 0.50, h * 0.54),
      _stroke(sw * 1.05, primary),
    );
    canvas.drawCircle(
      Offset(w * 0.50, h * 0.685),
      (sw * 0.62).clamp(0.95, 1.45),
      _fill(accent),
    );
  }

  static void _paintCloseX(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
  ) {
    final Paint stroke = _stroke(sw, primary);
    canvas.drawLine(
      Offset(w * 0.27, h * 0.27),
      Offset(w * 0.73, h * 0.73),
      stroke,
    );
    canvas.drawLine(
      Offset(w * 0.73, h * 0.27),
      Offset(w * 0.27, h * 0.73),
      stroke,
    );
  }

  /// Crisp curved undo / redo arrow without clock hands or reload circles.
  static void _paintUndoRedoCurve(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary, {
    required bool isRedo,
  }) {
    canvas.save();
    if (isRedo) {
      canvas.translate(w, 0.0);
      canvas.scale(-1.0, 1.0);
    }
    final Paint stroke = _stroke(sw, primary);
    final Path head = Path()
      ..moveTo(w * 0.36, h * 0.20)
      ..lineTo(w * 0.20, h * 0.36)
      ..lineTo(w * 0.36, h * 0.52);
    canvas.drawPath(head, stroke);

    final Path curve = Path()
      ..moveTo(w * 0.21, h * 0.36)
      ..lineTo(w * 0.58, h * 0.36)
      ..arcToPoint(
        Offset(w * 0.58, h * 0.78),
        radius: Radius.circular(h * 0.21),
        clockwise: true,
      )
      ..lineTo(w * 0.34, h * 0.78);
    canvas.drawPath(curve, stroke);
    canvas.restore();
  }

  /// Text lines with directional indent / outdent arrow on the left.
  static void _paintIndentLines(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent, {
    required bool outdent,
  }) {
    final Paint outer = _stroke(sw, primary);
    final Paint inner = _stroke(sw * 0.94, accent);
    canvas.drawLine(
      Offset(w * 0.16, h * 0.22),
      Offset(w * 0.84, h * 0.22),
      outer,
    );
    canvas.drawLine(
      Offset(w * 0.48, h * 0.41),
      Offset(w * 0.84, h * 0.41),
      inner,
    );
    canvas.drawLine(
      Offset(w * 0.48, h * 0.59),
      Offset(w * 0.84, h * 0.59),
      inner,
    );
    canvas.drawLine(
      Offset(w * 0.16, h * 0.78),
      Offset(w * 0.84, h * 0.78),
      outer,
    );
    final double tipX = outdent ? w * 0.16 : w * 0.34;
    final double baseX = outdent ? w * 0.34 : w * 0.16;
    final Path arrow = Path()
      ..moveTo(baseX, h * 0.38)
      ..lineTo(tipX, h * 0.50)
      ..lineTo(baseX, h * 0.62);
    canvas.drawPath(arrow, outer);
  }

  /// Double-slash `//` toggle line comment glyph.
  static void _paintCommentSlash(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
  ) {
    canvas.drawLine(
      Offset(w * 0.43, h * 0.20),
      Offset(w * 0.23, h * 0.80),
      _stroke(sw * 1.04, primary),
    );
    canvas.drawLine(
      Offset(w * 0.75, h * 0.20),
      Offset(w * 0.55, h * 0.80),
      _stroke(sw * 1.04, accent),
    );
  }

  /// Standard word-wrap return-loop glyph.
  static void _paintWordWrap(
    Canvas canvas,
    double w,
    double h,
    double sw,
    Color primary,
    Color accent,
  ) {
    final Paint lineP = _stroke(sw * 0.94, accent);
    final Paint wrapP = _stroke(sw, primary);
    canvas.drawLine(
      Offset(w * 0.16, h * 0.24),
      Offset(w * 0.84, h * 0.24),
      lineP,
    );
    canvas.drawLine(
      Offset(w * 0.16, h * 0.76),
      Offset(w * 0.32, h * 0.76),
      lineP,
    );
    final Path loop = Path()
      ..moveTo(w * 0.16, h * 0.48)
      ..lineTo(w * 0.68, h * 0.48)
      ..arcToPoint(
        Offset(w * 0.68, h * 0.76),
        radius: Radius.circular(h * 0.14),
        clockwise: true,
      )
      ..lineTo(w * 0.48, h * 0.76);
    canvas.drawPath(loop, wrapP);
    final Path head = Path()
      ..moveTo(w * 0.58, h * 0.66)
      ..lineTo(w * 0.48, h * 0.76)
      ..lineTo(w * 0.58, h * 0.86);
    canvas.drawPath(head, wrapP);
  }
}
