part of 'reef_foundry_station_painters.dart';

void _paintTideQueuePips({
  required Canvas canvas,
  required Offset center,
  required double stationR,
  required StationQueueState tideQueue,
}) {
  if (tideQueue.queueCount <= 0) return;
  final int maxVisible =
      math.min(tideQueue.queueCount, tideQueue.maxCapacity + 4);
  final double pipOrbitR = stationR + 8.5;
  for (int i = 0; i < maxVisible; i++) {
    final double angle = -math.pi * 0.35 + i * 0.34;
    final Offset pipCenter = Offset(
      center.dx + math.cos(angle) * pipOrbitR,
      center.dy + math.sin(angle) * pipOrbitR,
    );
    final bool isExcess = i >= tideQueue.maxCapacity;
    final Color pipColor = isExcess
        ? ReefFoundryConstants.overflowCrimsonColor
        : ReefFoundryConstants.goldHighlightColor;
    canvas.drawCircle(
      pipCenter,
      3.4,
      ReefStationPainter.fill(
        ReefFoundryConstants.stationDarkCasing.withValues(alpha: 0.90),
      ),
    );
    canvas.drawCircle(
      pipCenter,
      2.4,
      ReefStationPainter.fill(pipColor),
    );
  }
}

void _paintDisconnectedBadge({
  required Canvas canvas,
  required Offset center,
  required double stationR,
  required bool isDark,
}) {
  final Offset badgeCenter = Offset(
    center.dx + stationR * 0.78,
    center.dy - stationR * 0.78,
  );
  canvas.drawCircle(
    badgeCenter,
    6.4,
    ReefStationPainter.fill(
      (isDark
              ? ReefFoundryConstants.stationDarkCasing
              : ReefFoundryConstants.stationCreamFill)
          .withValues(alpha: 0.92),
    ),
  );
  canvas.drawCircle(
    badgeCenter,
    6.4,
    ReefStationPainter.stroke(ReefFoundryConstants.amberLineColor, 1.5),
  );
  final TextPainter tp = ReefStationPainter._sharedTextPainter
    ..text = const TextSpan(
      text: '?',
      style: TextStyle(
        fontFamily: 'Roboto',
        fontSize: 8.5,
        fontWeight: FontWeight.w900,
        color: ReefFoundryConstants.amberLineColor,
      ),
    )
    ..layout();
  tp.paint(
    canvas,
    Offset(badgeCenter.dx - tp.width * 0.5, badgeCenter.dy - tp.height * 0.5),
  );
}

Color _resolveOverflowRingColor(double ratio) {
  if (ratio <= 0.5) {
    return Color.lerp(
      ReefFoundryConstants.amberLineColor,
      ReefFoundryConstants.overflowOrangeColor,
      ratio * 2.0,
    )!;
  }
  return Color.lerp(
    ReefFoundryConstants.overflowOrangeColor,
    ReefFoundryConstants.overflowCrimsonColor,
    ((ratio - 0.5) * 2.0).clamp(0.0, 1.0),
  )!;
}

/// Resolves the tactical caption (`CONNECT`, `UPGRADE`, `SPLIT FLOW`, or
/// focused role label) for a non-flooding station with strict priority for
/// disconnected/looping cues over `UPGRADE`.
({String text, Color accentColor, BoardHintIcon icon, bool aboveStation})?
    resolveStationCaptionSpec({
  required bool isDisconnectedOrLooping,
  required bool isDeadEndStation,
  required bool isCongested,
  required bool canUpgrade,
  required bool isFocused,
  required String shortRoleLabel,
}) {
  if (isDisconnectedOrLooping || isDeadEndStation) {
    return (
      text: ReefFoundryConstants.labelConnect,
      accentColor: ReefFoundryConstants.amberLineColor,
      icon: BoardHintIcon.connectLink,
      aboveStation: true,
    );
  }
  if (isCongested) {
    return (
      text: canUpgrade
          ? ReefFoundryConstants.labelUpgrade.toUpperCase()
          : ReefFoundryConstants.labelForkTrack,
      accentColor: ReefFoundryConstants.goldHighlightColor,
      icon: canUpgrade ? BoardHintIcon.upgradeChevron : BoardHintIcon.forkArrow,
      aboveStation: true,
    );
  }
  if (isFocused) {
    return (
      text: shortRoleLabel,
      accentColor: ReefFoundryConstants.goldHighlightColor,
      icon: BoardHintIcon.none,
      aboveStation: false,
    );
  }
  return null;
}

void _paintCongestionRingAndCaption({
  required Canvas canvas,
  required Offset center,
  required double stationR,
  required ReefTile tile,
  required double flowAngle,
  required double phase,
  required bool isDeadEndStation,
  required bool isDisconnectedOrLooping,
  required bool isFocused,
  required List<PacketEntity> packets,
  required StationQueueState? tideQueue,
  required bool isDark,
  required String shortRoleLabel,
}) {
  if (tideQueue != null) {
    _paintTideQueuePips(
      canvas: canvas,
      center: center,
      stationR: stationR,
      tideQueue: tideQueue,
    );
    final bool hasOverflowTimer =
        tideQueue.overflowSeconds > 0.0 || tideQueue.isOverflowing;
    if (hasOverflowTimer) {
      final double ratio = tideQueue.overflowRatio;
      final Color ringColor = _resolveOverflowRingColor(ratio);
      final double ringR = stationR + 5.2;
      final Rect ringRect = Rect.fromCircle(center: center, radius: ringR);
      canvas.drawCircle(
        center,
        ringR,
        ReefStationPainter.stroke(
          ReefFoundryConstants.stationDarkCasing.withValues(alpha: 0.72),
          5.0,
        ),
      );
      canvas.drawCircle(
        center,
        ringR,
        ReefStationPainter.stroke(ringColor.withValues(alpha: 0.25), 3.4),
      );
      final double visibleSweep =
          2 * math.pi * math.max(ratio, tideQueue.isOverflowing ? 0.06 : 0.0);
      canvas.drawArc(
        ringRect,
        -math.pi / 2,
        visibleSweep,
        false,
        ReefStationPainter.stroke(ringColor, 3.8),
      );
      if (ratio >= ReefFoundryConstants.overflowWarningPulseThreshold) {
        final double pulse = 0.5 + 0.5 * math.sin(phase * 3.0);
        canvas.drawCircle(
          center,
          ringR + 3.0 + pulse * 4.5,
          ReefStationPainter.stroke(
            ReefFoundryConstants.overflowCrimsonColor
                .withValues(alpha: 0.42 + 0.38 * pulse),
            2.4,
          ),
        );
      }
      final int secsLeft = math.max(
        1,
        (TideRunConstants.maxOverflowSeconds - tideQueue.overflowSeconds)
            .ceil(),
      );
      ReefStationPainter.paintBoardNodeCaption(
        canvas: canvas,
        center: Offset(center.dx, center.dy - stationR - 12.5),
        text: '${secsLeft}s FLOOD',
        accentColor: ringColor,
        isHighlighted: true,
        isDark: isDark,
      );
      return;
    }
  }

  if (isDisconnectedOrLooping) {
    _paintDisconnectedBadge(
      canvas: canvas,
      center: center,
      stationR: stationR,
      isDark: isDark,
    );
  }

  int localPackets = 0;
  for (int i = 0; i < packets.length; i++) {
    final PacketEntity p = packets[i];
    if (p.col == tile.col && p.row == tile.row) {
      localPackets++;
    }
  }
  final int stationCapacity =
      tile.level * FerrisGameConstants.baseStationCapacity;
  final bool isCongested = localPackets > stationCapacity || localPackets >= 3;
  final double overflowRatio =
      (localPackets / math.max(1, stationCapacity)).clamp(0.0, 1.0);

  if (isCongested) {
    final double sweepAngle = 2 * math.pi * overflowRatio;
    final Color ringColor = _resolveOverflowRingColor(overflowRatio);
    final Rect ringRect = Rect.fromCircle(
      center: center,
      radius: stationR + 4.5,
    );
    canvas.drawCircle(
      center,
      stationR + 4.5,
      ReefStationPainter.stroke(ringColor.withValues(alpha: 0.25), 2.2),
    );
    canvas.drawArc(
      ringRect,
      -math.pi / 2,
      sweepAngle,
      false,
      ReefStationPainter.stroke(ringColor, 3.0),
    );
    if (overflowRatio >= ReefFoundryConstants.overflowWarningPulseThreshold) {
      final double pulse = 0.5 + 0.5 * math.sin(phase * 2.5 + flowAngle);
      canvas.drawCircle(
        center,
        stationR + 5.5 + pulse * 3.5,
        ReefStationPainter.stroke(
          ringColor.withValues(alpha: 0.35 * pulse),
          2.0,
        ),
      );
    }
  }

  // Disconnected / looping tiles strictly prioritize the amber CONNECT cue over UPGRADE.
  final bool canUpgrade = tile.level < FerrisGameConstants.maxStationLevel &&
      tile.kind.isUpgradeableStation;
  final caption = resolveStationCaptionSpec(
    isDisconnectedOrLooping: isDisconnectedOrLooping,
    isDeadEndStation: isDeadEndStation,
    isCongested: isCongested,
    canUpgrade: canUpgrade,
    isFocused: isFocused,
    shortRoleLabel: shortRoleLabel,
  );
  if (caption != null) {
    ReefStationPainter.paintBoardNodeCaption(
      canvas: canvas,
      center: Offset(
        center.dx,
        caption.aboveStation
            ? center.dy - stationR - 11.5
            : center.dy + stationR + 10.5,
      ),
      text: caption.text,
      accentColor: caption.accentColor,
      isHighlighted: true,
      isDark: isDark,
      icon: caption.icon,
    );
  }
}
