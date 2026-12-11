part of 'ferris_pocket_bottom_bar.dart';

/// Single-piece molded 8-bit cross D-Pad with recessed shell well,
/// 3D beveled edges, center thumb pivot dimple, and tactile grip grooves.
class RetroMoldedCrossDpad extends StatelessWidget {
  final double size;
  final void Function(int dx, int dy) onDirection;

  const RetroMoldedCrossDpad({
    super.key,
    required this.size,
    required this.onDirection,
  });

  @override
  Widget build(BuildContext context) {
    final double arm = size / 3.0;
    Widget hitZone({
      required String keyName,
      required int dx,
      required int dy,
      double? top,
      double? bottom,
      double? left,
      double? right,
    }) {
      return Positioned(
        top: top,
        bottom: bottom,
        left: left,
        right: right,
        child: GestureDetector(
          key: Key(keyName),
          behavior: HitTestBehavior.opaque,
          onTap: () => onDirection(dx, dy),
          child: SizedBox(width: arm, height: arm),
        ),
      );
    }

    return SizedBox(
      width: size,
      height: size,
      child: Stack(
        alignment: Alignment.center,
        children: <Widget>[
          CustomPaint(
            size: Size.square(size),
            painter: const _RetroMoldedDpadPainter(),
          ),
          hitZone(keyName: 'pocket_dpad_up', dx: 0, dy: -1, top: 0),
          hitZone(keyName: 'pocket_dpad_down', dx: 0, dy: 1, bottom: 0),
          hitZone(keyName: 'pocket_dpad_left', dx: -1, dy: 0, left: 0),
          hitZone(keyName: 'pocket_dpad_right', dx: 1, dy: 0, right: 0),
        ],
      ),
    );
  }
}

class _RetroMoldedDpadPainter extends CustomPainter {
  const _RetroMoldedDpadPainter();

  static final Paint _sharedPaint = Paint()..isAntiAlias = false;
  static final Path _sharedPath = Path();

  @override
  void paint(Canvas canvas, Size size) {
    final double w = size.width;
    final double h = size.height;
    final double c = w / 2.0;
    final double arm = w * 0.32;
    final double halfArm = arm / 2.0;
    final double pad = w * 0.04;

    final Paint paint = _sharedPaint..style = PaintingStyle.fill;

    // 1. Subtle recessed circular well in the handheld shell
    paint.color = const Color(0xFFADA99B);
    canvas.drawCircle(Offset(c, c), w * 0.48, paint);
    paint
      ..color = const Color(0xFF8C887A)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.0;
    canvas.drawCircle(Offset(c, c), w * 0.48, paint);
    paint.style = PaintingStyle.fill;

    _paintCrossBodyAndBevel(canvas, paint, w, h, c, halfArm, pad);
    _paintCenterPivotAndGrooves(canvas, paint, w, h, c, arm, halfArm, pad);
    _paintDirectionTriangles(canvas, paint, w, c, arm);
  }

  Path _buildCrossPath(
    double w,
    double h,
    double c,
    double halfArm,
    double pad,
    double dx,
    double dy,
  ) {
    final double l = pad + dx;
    final double r = w - pad + dx;
    final double t = pad + dy;
    final double b = h - pad + dy;
    final double cl = c - halfArm + dx;
    final double cr = c + halfArm + dx;
    final double ct = c - halfArm + dy;
    final double cb = c + halfArm + dy;

    return _sharedPath
      ..reset()
      ..moveTo(cl, t)
      ..lineTo(cr, t)
      ..lineTo(cr, ct)
      ..lineTo(r, ct)
      ..lineTo(r, cb)
      ..lineTo(cr, cb)
      ..lineTo(cr, b)
      ..lineTo(cl, b)
      ..lineTo(cl, cb)
      ..lineTo(l, cb)
      ..lineTo(l, ct)
      ..lineTo(cl, ct)
      ..close();
  }

  void _paintCrossBodyAndBevel(
    Canvas canvas,
    Paint paint,
    double w,
    double h,
    double c,
    double halfArm,
    double pad,
  ) {
    // 2. Hard pixel drop shadow
    paint.color = const Color(0xFF101810);
    canvas.drawPath(_buildCrossPath(w, h, c, halfArm, pad, 3.5, 4.0), paint);

    // 3. Main matte charcoal cross body
    final Path crossPath = _buildCrossPath(w, h, c, halfArm, pad, 0.0, 0.0);
    paint.color = const Color(0xFF232730);
    canvas.drawPath(crossPath, paint);

    // 4. 3D Top/Left bevel highlights along the cross edges
    paint
      ..color = const Color(0xFF474F5E)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.2;
    final double cl = c - halfArm;
    final double cr = c + halfArm;
    final double ct = c - halfArm;
    final double cb = c + halfArm;
    final Path highlightPath = _sharedPath
      ..reset()
      ..moveTo(cl + 1, cb - 1)
      ..lineTo(cl + 1, pad + 2)
      ..lineTo(cr - 1, pad + 2)
      ..moveTo(pad + 2, cb - 1)
      ..lineTo(pad + 2, ct + 1)
      ..lineTo(cl + 1, ct + 1)
      ..moveTo(cr + 1, ct + 1)
      ..lineTo(w - pad - 2, ct + 1);
    canvas.drawPath(highlightPath, paint);

    // 5. Crisp outer black outline around the single-piece cross
    paint
      ..color = const Color(0xFF0A0D12)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.6;
    canvas.drawPath(_buildCrossPath(w, h, c, halfArm, pad, 0.0, 0.0), paint);
    paint.style = PaintingStyle.fill;
  }

  void _paintCenterPivotAndGrooves(
    Canvas canvas,
    Paint paint,
    double w,
    double h,
    double c,
    double arm,
    double halfArm,
    double pad,
  ) {
    final double cl = c - halfArm;
    final double cr = c + halfArm;
    final double ct = c - halfArm;
    final double cb = c + halfArm;

    // 6. Iconic recessed circular center pivot dimple
    paint.color = const Color(0xFF161920);
    canvas.drawCircle(Offset(c, c), halfArm * 0.56, paint);
    paint
      ..color = const Color(0xFF353B47)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.6;
    canvas.drawArc(
      Rect.fromCircle(center: Offset(c, c), radius: halfArm * 0.54),
      0.4,
      2.2,
      false,
      paint,
    );
    paint.style = PaintingStyle.fill;

    // 7. Tactile grip ridges on each arm
    paint.color = const Color(0xFF14171D);
    for (int i = -1; i <= 1; i++) {
      final double off = i * 4.5;
      canvas.drawRect(
        Rect.fromCenter(
          center: Offset(c, pad + (ct - pad) * 0.62 + off),
          width: arm * 0.46,
          height: 1.8,
        ),
        paint,
      );
      canvas.drawRect(
        Rect.fromCenter(
          center: Offset(c, cb + (h - pad - cb) * 0.38 + off),
          width: arm * 0.46,
          height: 1.8,
        ),
        paint,
      );
      canvas.drawRect(
        Rect.fromCenter(
          center: Offset(pad + (cl - pad) * 0.62 + off, c),
          width: 1.8,
          height: arm * 0.46,
        ),
        paint,
      );
      canvas.drawRect(
        Rect.fromCenter(
          center: Offset(cr + (w - pad - cr) * 0.38 + off, c),
          width: 1.8,
          height: arm * 0.46,
        ),
        paint,
      );
    }
  }

  void _paintDirectionTriangles(
    Canvas canvas,
    Paint paint,
    double w,
    double c,
    double arm,
  ) {
    paint.color = const Color(0xFFD4D8E2);
    final double triDist = w * 0.355;
    final double triHalf = arm * 0.24;
    final double triLen = arm * 0.24;

    // UP triangle
    canvas.drawPath(
      _sharedPath
        ..reset()
        ..moveTo(c, c - triDist - triLen * 0.5)
        ..lineTo(c - triHalf, c - triDist + triLen * 0.5)
        ..lineTo(c + triHalf, c - triDist + triLen * 0.5)
        ..close(),
      paint,
    );
    // DOWN triangle
    canvas.drawPath(
      _sharedPath
        ..reset()
        ..moveTo(c, c + triDist + triLen * 0.5)
        ..lineTo(c - triHalf, c + triDist - triLen * 0.5)
        ..lineTo(c + triHalf, c + triDist - triLen * 0.5)
        ..close(),
      paint,
    );
    // LEFT triangle
    canvas.drawPath(
      _sharedPath
        ..reset()
        ..moveTo(c - triDist - triLen * 0.5, c)
        ..lineTo(c - triDist + triLen * 0.5, c - triHalf)
        ..lineTo(c - triDist + triLen * 0.5, c + triHalf)
        ..close(),
      paint,
    );
    // RIGHT triangle
    canvas.drawPath(
      _sharedPath
        ..reset()
        ..moveTo(c + triDist + triLen * 0.5, c)
        ..lineTo(c + triDist - triLen * 0.5, c - triHalf)
        ..lineTo(c + triDist - triLen * 0.5, c + triHalf)
        ..close(),
      paint,
    );
  }

  @override
  bool shouldRepaint(covariant _RetroMoldedDpadPainter oldDelegate) => false;
}
