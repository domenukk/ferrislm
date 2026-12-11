part of 'ferris_pocket_overworld_map.dart';

class _FacingDirectionIndicator extends StatelessWidget {
  final int facingX;
  final int facingY;

  const _FacingDirectionIndicator({
    required this.facingX,
    required this.facingY,
  });

  String get _arrowSymbol {
    if (facingY < 0) return '^';
    if (facingY > 0) return 'v';
    if (facingX < 0) return '<';
    return '>';
  }

  @override
  Widget build(BuildContext context) {
    return ExcludeSemantics(
      child: Container(
        padding: const EdgeInsets.all(1.5),
        color: _OverworldUiConstants.ink,
        child: Text(
          _arrowSymbol,
          style: const TextStyle(
            color: _OverworldUiConstants.facingGaze,
            fontSize: 7.5,
            fontWeight: FontWeight.w900,
            height: 1.0,
          ),
        ),
      ),
    );
  }
}

/// Renders subtle 8-bit overworld movement effects:
/// - Shimmering kelp wave ripples when wading through kelp tidepools
/// - Dynamic sandy dust particles kicked up opposite to the facing vector
class _OverworldPlayerEffectsPainter extends CustomPainter {
  final int facingX;
  final int facingY;
  final bool isKelp;
  final bool isStepping;

  const _OverworldPlayerEffectsPainter({
    required this.facingX,
    required this.facingY,
    required this.isKelp,
    required this.isStepping,
  });

  static final Paint _rustlePaint = Paint()
    ..style = PaintingStyle.stroke
    ..strokeCap = StrokeCap.round
    ..strokeWidth = 1.6;

  static final Paint _dustPaint = Paint()..style = PaintingStyle.fill;

  @override
  void paint(Canvas canvas, Size size) {
    final double cx = size.width * 0.5;
    final double cy = size.height * 0.5;

    // 1. Kelp rustle wave ripples when wading through deep kelp tidepools
    if (isKelp) {
      _rustlePaint.color = const Color(0xFF047857).withValues(alpha: 0.65);
      final Rect kelpArcRect = Rect.fromCenter(
        center: Offset(cx, cy + size.height * 0.28),
        width: size.width * 0.72,
        height: size.height * 0.32,
      );
      canvas.drawArc(
        kelpArcRect,
        math.pi * 0.15,
        math.pi * 0.70,
        false,
        _rustlePaint,
      );
      _rustlePaint.color = const Color(0xFF6EE7B7).withValues(alpha: 0.85);
      canvas.drawArc(
        kelpArcRect.inflate(-2.0),
        math.pi * 0.25,
        math.pi * 0.50,
        false,
        _rustlePaint,
      );
    }

    // 2. Sprint / walk dust trail particles kick up behind player's feet
    if (isStepping) {
      _dustPaint.color = const Color(0xFFC8B282).withValues(alpha: 0.85);
      final double backDx = -facingX.toDouble();
      final double backDy = -facingY.toDouble();
      final double baseX = cx + backDx * (size.width * 0.22);
      final double baseY =
          cy + size.height * 0.30 + backDy * (size.height * 0.12);

      canvas.drawCircle(Offset(baseX, baseY), 2.2, _dustPaint);
      canvas.drawCircle(
        Offset(baseX + backDx * 3.5, baseY - 2.0),
        1.5,
        _dustPaint,
      );
      canvas.drawCircle(
        Offset(baseX - backDy * 3.0, baseY + 1.5),
        1.2,
        _dustPaint,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _OverworldPlayerEffectsPainter oldDelegate) =>
      oldDelegate.facingX != facingX ||
      oldDelegate.facingY != facingY ||
      oldDelegate.isKelp != isKelp ||
      oldDelegate.isStepping != isStepping;
}
