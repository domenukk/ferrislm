import 'dart:math' as math;

import 'package:flutter/material.dart';

import 'onboarding_svg_chrome_glyphs.dart';
import 'onboarding_svg_glyph_painter_ext.dart';
import 'onboarding_svg_icons.dart';

/// Custom painter implementing all [OnboardingSvgGlyph] vector paths.
class OnboardingSvgGlyphPainter extends CustomPainter {
  const OnboardingSvgGlyphPainter({
    required this.glyph,
    required this.primaryColor,
    required this.accentColor,
    required this.fillColor,
  });

  final OnboardingSvgGlyph glyph;
  final Color primaryColor;
  final Color accentColor;
  final Color fillColor;

  Paint _stroke(double width, [Color? c]) => Paint()
    ..style = PaintingStyle.stroke
    ..strokeWidth = width
    ..strokeCap = StrokeCap.round
    ..strokeJoin = StrokeJoin.round
    ..color = c ?? primaryColor;

  Paint _fill([Color? c]) => Paint()
    ..style = PaintingStyle.fill
    ..color = c ?? fillColor;

  @override
  void paint(Canvas canvas, Size size) {
    final double w = size.width;
    final double h = size.height;
    final double sw = (w * 0.092).clamp(1.35, 2.0);

    switch (glyph) {
      case OnboardingSvgGlyph.modelsCube:
        _paintModelsCube(canvas, w, h, sw);
      case OnboardingSvgGlyph.huggingFaceHub:
        _paintHuggingFaceHub(canvas, w, h, sw);
      case OnboardingSvgGlyph.localFolder:
        _paintLocalFolder(canvas, w, h, sw);
      case OnboardingSvgGlyph.remoteServer:
        _paintRemoteServer(canvas, w, h, sw);
      case OnboardingSvgGlyph.gpuSilicon:
        _paintGpuSilicon(canvas, w, h, sw);
      case OnboardingSvgGlyph.memoryChip:
        _paintMemoryChip(canvas, w, h, sw);
      case OnboardingSvgGlyph.recommendedStar:
        _paintRecommendedStar(canvas, w, h, sw);
      case OnboardingSvgGlyph.readyCheck:
        _paintReadyCheck(canvas, w, h, sw);
      case OnboardingSvgGlyph.download:
        _paintDownload(canvas, w, h, sw);
      case OnboardingSvgGlyph.pause:
        _paintPause(canvas, w, h, sw);
      case OnboardingSvgGlyph.resume:
        _paintResume(canvas, w, h, sw);
      case OnboardingSvgGlyph.cancel:
        _paintCancel(canvas, w, h, sw);
      case OnboardingSvgGlyph.compass:
        _paintCompass(canvas, w, h, sw);
      case OnboardingSvgGlyph.shield:
        _paintShield(canvas, w, h, sw);
      case OnboardingSvgGlyph.tierTiny:
        _paintTierTiny(canvas, w, h, sw);
      case OnboardingSvgGlyph.tierSmall:
        _paintTierSmall(canvas, w, h, sw);
      case OnboardingSvgGlyph.tierMedium:
        _paintTierMedium(canvas, w, h, sw);
      case OnboardingSvgGlyph.tierLarge:
        _paintTierLarge(canvas, w, h, sw);
      case OnboardingSvgGlyph.tierXLarge:
        _paintTierXLarge(canvas, w, h, sw);
      case OnboardingSvgGlyph.tierCloudSmall:
        _paintTierCloudSmall(canvas, w, h, sw);
      case OnboardingSvgGlyph.tierCloudLarge:
        _paintTierCloudLarge(canvas, w, h, sw);
      case OnboardingSvgGlyph.visionEye:
        _paintVisionEye(canvas, w, h, sw);
      case OnboardingSvgGlyph.audioWave:
        _paintAudioWave(canvas, w, h, sw);
      case OnboardingSvgGlyph.reasoningSpark:
        _paintReasoningSpark(canvas, w, h, sw);
      case OnboardingSvgGlyph.moeRouter:
        _paintMoeRouter(canvas, w, h, sw);
      case OnboardingSvgGlyph.plus:
        _paintPlus(canvas, w, h, sw);
      case OnboardingSvgGlyph.clearSweep:
        _paintClearSweep(canvas, w, h, sw);
      case OnboardingSvgGlyph.editPen:
        _paintEditPen(canvas, w, h, sw);
      case OnboardingSvgGlyph.pushPin:
        _paintPushPin(canvas, w, h, sw);
      case OnboardingSvgGlyph.archiveBox:
        _paintArchiveBox(canvas, w, h, sw);
      case OnboardingSvgGlyph.paperclip:
        _paintPaperclip(canvas, w, h, sw);
      case OnboardingSvgGlyph.clipboardPaste:
        _paintClipboardPaste(canvas, w, h, sw);
      case OnboardingSvgGlyph.fileNote:
        _paintFileNote(canvas, w, h, sw);
      case OnboardingSvgGlyph.sun:
        _paintSun(canvas, w, h, sw);
      case OnboardingSvgGlyph.crescentMoon:
        _paintCrescentMoon(canvas, w, h, sw);
      case OnboardingSvgGlyph.oledEclipse:
        _paintOledEclipse(canvas, w, h, sw);
      case OnboardingSvgGlyph.splitDisplay:
        _paintSplitDisplay(canvas, w, h, sw);
      case OnboardingSvgGlyph.photoFrame:
        _paintPhotoFrame(canvas, w, h, sw);
      case OnboardingSvgGlyph.cameraLens:
        _paintCameraLens(canvas, w, h, sw);
      case OnboardingSvgGlyph.videoSlate:
        _paintVideoSlate(canvas, w, h, sw);
      case OnboardingSvgGlyph.clockHistory:
        _paintClockHistory(canvas, w, h, sw);
      case OnboardingSvgGlyph.slashCommand:
        ExtendedSvgGlyphPaints.paintSlashCommand(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
        );
      case OnboardingSvgGlyph.microphone:
        ExtendedSvgGlyphPaints.paintMicrophone(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
        );
      case OnboardingSvgGlyph.sendUp:
        ExtendedSvgGlyphPaints.paintSendUp(canvas, w, h, sw, primaryColor);
      case OnboardingSvgGlyph.stopSquare:
        ExtendedSvgGlyphPaints.paintStopSquare(canvas, w, h, sw, primaryColor);
      case OnboardingSvgGlyph.newChat:
        ExtendedSvgGlyphPaints.paintNewChat(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
        );
      case OnboardingSvgGlyph.globe:
        ExtendedSvgGlyphPaints.paintGlobe(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
        );
      case OnboardingSvgGlyph.terminal:
        ExtendedSvgGlyphPaints.paintTerminal(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
        );
      case OnboardingSvgGlyph.codeBrackets:
        ExtendedSvgGlyphPaints.paintCodeBrackets(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
        );
      case OnboardingSvgGlyph.palette:
        ExtendedSvgGlyphPaints.paintPalette(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
        );
      case OnboardingSvgGlyph.bell:
        ExtendedSvgGlyphPaints.paintBell(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
        );
      case OnboardingSvgGlyph.keyboard:
        ExtendedSvgGlyphPaints.paintKeyboard(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
        );
      case OnboardingSvgGlyph.sshKey:
        ExtendedSvgGlyphPaints.paintSshKey(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
        );
      case OnboardingSvgGlyph.slidersTune:
        ExtendedSvgGlyphPaints.paintSlidersTune(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
        );
      case OnboardingSvgGlyph.bookMemory:
        ExtendedSvgGlyphPaints.paintBookMemory(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
        );
      case OnboardingSvgGlyph.transferArrows:
        ExtendedSvgGlyphPaints.paintTransferArrows(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
        );
      case OnboardingSvgGlyph.externalOpen:
        ExtendedSvgGlyphPaints.paintExternalOpen(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
        );
      case OnboardingSvgGlyph.sortAsc:
        ExtendedSvgGlyphPaints.paintSortBars(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          ascending: true,
        );
      case OnboardingSvgGlyph.sortDesc:
        ExtendedSvgGlyphPaints.paintSortBars(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          ascending: false,
        );
      case OnboardingSvgGlyph.bolt:
        ExtendedSvgGlyphPaints.paintBolt(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          fillColor,
        );
      case OnboardingSvgGlyph.loraLayers:
        ExtendedSvgGlyphPaints.paintLoraLayers(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
        );
      case OnboardingSvgGlyph.sidebarLeft:
        ExtendedSvgGlyphPaints.paintSidebarPane(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
          rightPane: false,
        );
      case OnboardingSvgGlyph.sidebarRight:
        ExtendedSvgGlyphPaints.paintSidebarPane(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
          rightPane: true,
        );
      case OnboardingSvgGlyph.searchLens:
        ExtendedSvgGlyphPaints.paintSearchLens(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
        );
      case OnboardingSvgGlyph.shareNodes:
        ExtendedSvgGlyphPaints.paintShareNodes(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
        );
      case OnboardingSvgGlyph.heart:
        ExtendedSvgGlyphPaints.paintHeart(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          fillColor,
        );
      case OnboardingSvgGlyph.chevronLeft:
        ExtendedSvgGlyphPaints.paintChevron(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          pointsRight: false,
        );
      case OnboardingSvgGlyph.chevronRight:
        ExtendedSvgGlyphPaints.paintChevron(
          canvas,
          w,
          h,
          sw,
          primaryColor,
          pointsRight: true,
        );
      case OnboardingSvgGlyph.menuBars:
      case OnboardingSvgGlyph.moreVertical:
      case OnboardingSvgGlyph.chevronDown:
      case OnboardingSvgGlyph.chevronUp:
      case OnboardingSvgGlyph.arrowBack:
      case OnboardingSvgGlyph.timelineRewind:
      case OnboardingSvgGlyph.personaTune:
      case OnboardingSvgGlyph.diffCompare:
      case OnboardingSvgGlyph.eyeOff:
      case OnboardingSvgGlyph.linkChain:
      case OnboardingSvgGlyph.playTriangle:
      case OnboardingSvgGlyph.gridGallery:
      case OnboardingSvgGlyph.queueNext:
      case OnboardingSvgGlyph.trashBin:
      case OnboardingSvgGlyph.copySheets:
      case OnboardingSvgGlyph.refreshCw:
      case OnboardingSvgGlyph.taskList:
      case OnboardingSvgGlyph.alertCircle:
      case OnboardingSvgGlyph.closeX:
      case OnboardingSvgGlyph.undoCurve:
      case OnboardingSvgGlyph.redoCurve:
      case OnboardingSvgGlyph.indentLines:
      case OnboardingSvgGlyph.outdentLines:
      case OnboardingSvgGlyph.commentSlash:
      case OnboardingSvgGlyph.wordWrap:
        ChromeSvgGlyphPaints.paint(
          canvas,
          glyph,
          w,
          h,
          sw,
          primaryColor,
          accentColor,
          fillColor,
        );
    }
  }

  void _paintModelsCube(Canvas canvas, double w, double h, double sw) {
    final Offset top = Offset(w * 0.50, h * 0.12);
    final Offset right = Offset(w * 0.86, h * 0.31);
    final Offset bottomRight = Offset(w * 0.86, h * 0.70);
    final Offset bottom = Offset(w * 0.50, h * 0.89);
    final Offset bottomLeft = Offset(w * 0.14, h * 0.70);
    final Offset left = Offset(w * 0.14, h * 0.31);
    final Offset center = Offset(w * 0.50, h * 0.50);
    final Path hex = Path()
      ..moveTo(top.dx, top.dy)
      ..lineTo(right.dx, right.dy)
      ..lineTo(bottomRight.dx, bottomRight.dy)
      ..lineTo(bottom.dx, bottom.dy)
      ..lineTo(bottomLeft.dx, bottomLeft.dy)
      ..lineTo(left.dx, left.dy)
      ..close();
    canvas.drawPath(hex, _fill());
    canvas.drawPath(hex, _stroke(sw));
    final Path seams = Path()
      ..moveTo(left.dx, left.dy)
      ..lineTo(center.dx, center.dy)
      ..lineTo(right.dx, right.dy)
      ..moveTo(center.dx, center.dy)
      ..lineTo(bottom.dx, bottom.dy);
    canvas.drawPath(seams, _stroke(sw * 0.88, accentColor));
  }

  void _paintHuggingFaceHub(Canvas canvas, double w, double h, double sw) {
    final Path cloud = Path()
      ..moveTo(w * 0.26, h * 0.72)
      ..lineTo(w * 0.75, h * 0.72)
      ..arcToPoint(
        Offset(w * 0.77, h * 0.40),
        radius: Radius.circular(w * 0.17),
        clockwise: false,
      )
      ..arcToPoint(
        Offset(w * 0.34, h * 0.34),
        radius: Radius.circular(w * 0.23),
        clockwise: false,
      )
      ..arcToPoint(
        Offset(w * 0.26, h * 0.72),
        radius: Radius.circular(w * 0.19),
        clockwise: false,
      )
      ..close();
    canvas.drawPath(cloud, _fill());
    canvas.drawPath(cloud, _stroke(sw));
    canvas.drawCircle(
        Offset(w * 0.42, h * 0.53), w * 0.045, _fill(accentColor));
    canvas.drawCircle(
        Offset(w * 0.58, h * 0.53), w * 0.045, _fill(accentColor));
  }

  void _paintLocalFolder(Canvas canvas, double w, double h, double sw) {
    final Path folder = Path()
      ..moveTo(w * 0.12, h * 0.26)
      ..lineTo(w * 0.38, h * 0.26)
      ..lineTo(w * 0.46, h * 0.36)
      ..lineTo(w * 0.88, h * 0.36)
      ..lineTo(w * 0.88, h * 0.78)
      ..lineTo(w * 0.12, h * 0.78)
      ..close();
    canvas.drawPath(folder, _fill());
    canvas.drawPath(folder, _stroke(sw));
    canvas.drawLine(
      Offset(w * 0.26, h * 0.58),
      Offset(w * 0.74, h * 0.58),
      _stroke(sw * 0.85, accentColor),
    );
  }

  void _paintRemoteServer(Canvas canvas, double w, double h, double sw) {
    final RRect topBlade = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.14, h * 0.18, w * 0.72, h * 0.26),
      Radius.circular(w * 0.08),
    );
    final RRect bottomBlade = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.14, h * 0.56, w * 0.72, h * 0.26),
      Radius.circular(w * 0.08),
    );
    canvas.drawRRect(topBlade, _fill());
    canvas.drawRRect(bottomBlade, _fill());
    canvas.drawRRect(topBlade, _stroke(sw));
    canvas.drawRRect(bottomBlade, _stroke(sw));
    canvas.drawCircle(
        Offset(w * 0.28, h * 0.31), w * 0.045, _fill(accentColor));
    canvas.drawCircle(
        Offset(w * 0.28, h * 0.69), w * 0.045, _fill(accentColor));
    canvas.drawLine(
      Offset(w * 0.44, h * 0.31),
      Offset(w * 0.72, h * 0.31),
      _stroke(sw * 0.85, accentColor),
    );
    canvas.drawLine(
      Offset(w * 0.44, h * 0.69),
      Offset(w * 0.72, h * 0.69),
      _stroke(sw * 0.85, accentColor),
    );
  }

  void _paintGpuSilicon(Canvas canvas, double w, double h, double sw) {
    final RRect pkg = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.22, h * 0.22, w * 0.56, h * 0.56),
      Radius.circular(w * 0.10),
    );
    final RRect core = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.36, h * 0.36, w * 0.28, h * 0.28),
      Radius.circular(w * 0.05),
    );
    canvas.drawRRect(pkg, _fill());
    canvas.drawRRect(pkg, _stroke(sw));
    canvas.drawRRect(core, _fill(accentColor.withValues(alpha: 0.35)));
    canvas.drawRRect(core, _stroke(sw * 0.85, accentColor));
    for (final double t in <double>[0.35, 0.65]) {
      canvas.drawLine(
          Offset(w * t, h * 0.09), Offset(w * t, h * 0.22), _stroke(sw * 0.85));
      canvas.drawLine(
          Offset(w * t, h * 0.78), Offset(w * t, h * 0.91), _stroke(sw * 0.85));
      canvas.drawLine(
          Offset(w * 0.09, h * t), Offset(w * 0.22, h * t), _stroke(sw * 0.85));
      canvas.drawLine(
          Offset(w * 0.78, h * t), Offset(w * 0.91, h * t), _stroke(sw * 0.85));
    }
  }

  void _paintMemoryChip(Canvas canvas, double w, double h, double sw) {
    final RRect stick = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.10, h * 0.26, w * 0.80, h * 0.42),
      Radius.circular(w * 0.07),
    );
    canvas.drawRRect(stick, _fill());
    canvas.drawRRect(stick, _stroke(sw));
    for (final double x in <double>[0.26, 0.50, 0.74]) {
      canvas.drawRect(
        Rect.fromCenter(
            center: Offset(w * x, h * 0.47), width: w * 0.12, height: h * 0.18),
        _fill(accentColor),
      );
      canvas.drawLine(
        Offset(w * x, h * 0.68),
        Offset(w * x, h * 0.80),
        _stroke(sw * 0.85, accentColor),
      );
    }
  }

  void _paintRecommendedStar(Canvas canvas, double w, double h, double sw) {
    final Offset c = Offset(w * 0.50, h * 0.50);
    final double outer = w * 0.42;
    final double inner = w * 0.16;
    final Path star = Path();
    for (int i = 0; i < 8; i++) {
      final double angle = (i * math.pi / 4.0) - (math.pi / 2.0);
      final double r = i.isEven ? outer : inner;
      final Offset p =
          Offset(c.dx + math.cos(angle) * r, c.dy + math.sin(angle) * r);
      if (i == 0) {
        star.moveTo(p.dx, p.dy);
      } else {
        star.lineTo(p.dx, p.dy);
      }
    }
    star.close();
    canvas.drawPath(star, _fill(primaryColor.withValues(alpha: 0.28)));
    canvas.drawPath(star, _stroke(sw, primaryColor));
  }

  void _paintReadyCheck(Canvas canvas, double w, double h, double sw) {
    final Offset c = Offset(w * 0.50, h * 0.50);
    canvas.drawCircle(c, w * 0.40, _fill());
    canvas.drawCircle(c, w * 0.40, _stroke(sw));
    final Path check = Path()
      ..moveTo(w * 0.32, h * 0.51)
      ..lineTo(w * 0.45, h * 0.64)
      ..lineTo(w * 0.69, h * 0.37);
    canvas.drawPath(check, _stroke(sw * 1.15, primaryColor));
  }

  void _paintDownload(Canvas canvas, double w, double h, double sw) {
    final Path arrow = Path()
      ..moveTo(w * 0.50, h * 0.16)
      ..lineTo(w * 0.50, h * 0.62)
      ..moveTo(w * 0.31, h * 0.45)
      ..lineTo(w * 0.50, h * 0.64)
      ..lineTo(w * 0.69, h * 0.45);
    final Path tray = Path()
      ..moveTo(w * 0.18, h * 0.68)
      ..lineTo(w * 0.18, h * 0.82)
      ..lineTo(w * 0.82, h * 0.82)
      ..lineTo(w * 0.82, h * 0.68);
    canvas.drawPath(arrow, _stroke(sw * 1.05));
    canvas.drawPath(tray, _stroke(sw, accentColor));
  }

  void _paintPause(Canvas canvas, double w, double h, double sw) {
    final Offset c = Offset(w * 0.50, h * 0.50);
    canvas.drawCircle(c, w * 0.40, _fill());
    canvas.drawCircle(c, w * 0.40, _stroke(sw));
    canvas.drawLine(Offset(w * 0.41, h * 0.35), Offset(w * 0.41, h * 0.65),
        _stroke(sw * 1.1));
    canvas.drawLine(Offset(w * 0.59, h * 0.35), Offset(w * 0.59, h * 0.65),
        _stroke(sw * 1.1));
  }

  void _paintResume(Canvas canvas, double w, double h, double sw) {
    final Offset c = Offset(w * 0.50, h * 0.50);
    canvas.drawCircle(c, w * 0.40, _fill());
    canvas.drawCircle(c, w * 0.40, _stroke(sw));
    final Path tri = Path()
      ..moveTo(w * 0.42, h * 0.34)
      ..lineTo(w * 0.66, h * 0.50)
      ..lineTo(w * 0.42, h * 0.66)
      ..close();
    canvas.drawPath(tri, _fill(primaryColor));
  }

  void _paintCancel(Canvas canvas, double w, double h, double sw) {
    final Offset c = Offset(w * 0.50, h * 0.50);
    canvas.drawCircle(c, w * 0.40, _fill());
    canvas.drawCircle(c, w * 0.40, _stroke(sw));
    canvas.drawLine(Offset(w * 0.37, h * 0.37), Offset(w * 0.63, h * 0.63),
        _stroke(sw * 1.05));
    canvas.drawLine(Offset(w * 0.63, h * 0.37), Offset(w * 0.37, h * 0.63),
        _stroke(sw * 1.05));
  }

  void _paintCompass(Canvas canvas, double w, double h, double sw) {
    final Offset c = Offset(w * 0.50, h * 0.50);
    canvas.drawCircle(c, w * 0.40, _fill());
    canvas.drawCircle(c, w * 0.40, _stroke(sw));
    final Path needle = Path()
      ..moveTo(w * 0.64, h * 0.36)
      ..lineTo(w * 0.55, h * 0.55)
      ..lineTo(w * 0.36, h * 0.64)
      ..lineTo(w * 0.45, h * 0.45)
      ..close();
    canvas.drawPath(needle, _fill(accentColor));
    canvas.drawPath(needle, _stroke(sw * 0.85, primaryColor));
  }

  void _paintShield(Canvas canvas, double w, double h, double sw) {
    final Path shield = Path()
      ..moveTo(w * 0.50, h * 0.12)
      ..lineTo(w * 0.82, h * 0.25)
      ..lineTo(w * 0.82, h * 0.52)
      ..cubicTo(w * 0.82, h * 0.72, w * 0.66, h * 0.84, w * 0.50, h * 0.90)
      ..cubicTo(w * 0.34, h * 0.84, w * 0.18, h * 0.72, w * 0.18, h * 0.52)
      ..lineTo(w * 0.18, h * 0.25)
      ..close();
    canvas.drawPath(shield, _fill());
    canvas.drawPath(shield, _stroke(sw));
    final Path check = Path()
      ..moveTo(w * 0.37, h * 0.51)
      ..lineTo(w * 0.47, h * 0.61)
      ..lineTo(w * 0.65, h * 0.41);
    canvas.drawPath(check, _stroke(sw * 0.95, accentColor));
  }

  void _paintTierTiny(Canvas canvas, double w, double h, double sw) {
    final RRect frame = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.14, h * 0.14, w * 0.72, h * 0.72),
      Radius.circular(w * 0.18),
    );
    canvas.drawRRect(frame, _fill());
    canvas.drawRRect(frame, _stroke(sw * 0.85));
    final Path bolt = Path()
      ..moveTo(w * 0.55, h * 0.20)
      ..lineTo(w * 0.33, h * 0.52)
      ..lineTo(w * 0.50, h * 0.52)
      ..lineTo(w * 0.45, h * 0.80)
      ..lineTo(w * 0.67, h * 0.48)
      ..lineTo(w * 0.50, h * 0.48)
      ..close();
    canvas.drawPath(bolt, _fill(accentColor.withValues(alpha: 0.35)));
    canvas.drawPath(bolt, _stroke(sw * 0.95, primaryColor));
  }

  /// Concise prose / short-summary lines matching the Small (prose &
  /// translation) tier descriptor.
  void _paintTierSmall(Canvas canvas, double w, double h, double sw) {
    final Paint main = _stroke(sw, primaryColor);
    canvas.drawLine(
      Offset(w * 0.17, h * 0.29),
      Offset(w * 0.83, h * 0.29),
      main,
    );
    canvas.drawLine(
      Offset(w * 0.17, h * 0.50),
      Offset(w * 0.79, h * 0.50),
      main,
    );
    canvas.drawLine(
      Offset(w * 0.17, h * 0.71),
      Offset(w * 0.56, h * 0.71),
      _stroke(sw * 0.95, accentColor),
    );
  }

  /// Code brackets `</>` matching the Medium (single-file coding, scripts,
  /// webpages, unit tests) tier descriptor.
  void _paintTierMedium(Canvas canvas, double w, double h, double sw) {
    final Path leftBr = Path()
      ..moveTo(w * 0.34, h * 0.28)
      ..lineTo(w * 0.14, h * 0.50)
      ..lineTo(w * 0.34, h * 0.72);
    final Path rightBr = Path()
      ..moveTo(w * 0.66, h * 0.28)
      ..lineTo(w * 0.86, h * 0.50)
      ..lineTo(w * 0.66, h * 0.72);
    canvas.drawPath(leftBr, _stroke(sw * 1.05, primaryColor));
    canvas.drawPath(rightBr, _stroke(sw * 1.05, primaryColor));
    canvas.drawLine(
      Offset(w * 0.56, h * 0.24),
      Offset(w * 0.44, h * 0.76),
      _stroke(sw * 0.95, accentColor),
    );
  }

  void _paintTierLarge(Canvas canvas, double w, double h, double sw) {
    final Path topLayer = Path()
      ..moveTo(w * 0.50, h * 0.14)
      ..lineTo(w * 0.86, h * 0.32)
      ..lineTo(w * 0.50, h * 0.50)
      ..lineTo(w * 0.14, h * 0.32)
      ..close();
    canvas.drawPath(topLayer, _fill());
    canvas.drawPath(topLayer, _stroke(sw, primaryColor));
    final Path midLayer = Path()
      ..moveTo(w * 0.14, h * 0.50)
      ..lineTo(w * 0.50, h * 0.68)
      ..lineTo(w * 0.86, h * 0.50);
    final Path botLayer = Path()
      ..moveTo(w * 0.14, h * 0.68)
      ..lineTo(w * 0.50, h * 0.86)
      ..lineTo(w * 0.86, h * 0.68);
    canvas.drawPath(midLayer, _stroke(sw * 0.95, accentColor));
    canvas.drawPath(botLayer, _stroke(sw * 0.95, primaryColor));
  }

  void _paintTierXLarge(Canvas canvas, double w, double h, double sw) {
    final Offset c = Offset(w * 0.50, h * 0.50);
    final double r = w * 0.36;
    for (int i = 0; i < 6; i++) {
      final double a = (i * math.pi / 3.0) - (math.pi / 2.0);
      final Offset node =
          Offset(c.dx + math.cos(a) * r, c.dy + math.sin(a) * r);
      canvas.drawLine(c, node, _stroke(sw * 0.75, accentColor));
      canvas.drawCircle(node, w * 0.065, _fill(primaryColor));
    }
    canvas.drawCircle(c, w * 0.15, _fill(accentColor.withValues(alpha: 0.35)));
    canvas.drawCircle(c, w * 0.15, _stroke(sw, primaryColor));
  }

  void _paintTierCloudSmall(Canvas canvas, double w, double h, double sw) {
    _paintHuggingFaceHub(canvas, w, h, sw);
    final Path bolt = Path()
      ..moveTo(w * 0.53, h * 0.38)
      ..lineTo(w * 0.43, h * 0.54)
      ..lineTo(w * 0.52, h * 0.54)
      ..lineTo(w * 0.47, h * 0.69);
    canvas.drawPath(bolt, _stroke(sw * 0.95, accentColor));
  }

  void _paintTierCloudLarge(Canvas canvas, double w, double h, double sw) {
    _paintHuggingFaceHub(canvas, w, h, sw);
    final Offset c = Offset(w * 0.50, h * 0.53);
    canvas.drawLine(Offset(c.dx, c.dy - h * 0.13),
        Offset(c.dx, c.dy + h * 0.13), _stroke(sw * 0.95, accentColor));
    canvas.drawLine(Offset(c.dx - w * 0.13, c.dy),
        Offset(c.dx + w * 0.13, c.dy), _stroke(sw * 0.95, accentColor));
  }

  void _paintVisionEye(Canvas canvas, double w, double h, double sw) {
    final Path eye = Path()
      ..moveTo(w * 0.10, h * 0.50)
      ..quadraticBezierTo(w * 0.50, h * 0.16, w * 0.90, h * 0.50)
      ..quadraticBezierTo(w * 0.50, h * 0.84, w * 0.10, h * 0.50)
      ..close();
    canvas.drawPath(eye, _fill());
    canvas.drawPath(eye, _stroke(sw * 0.90, primaryColor));
    canvas.drawCircle(Offset(w * 0.50, h * 0.50), w * 0.13, _fill(accentColor));
  }

  void _paintAudioWave(Canvas canvas, double w, double h, double sw) {
    const List<double> xs = <double>[0.20, 0.35, 0.50, 0.65, 0.80];
    const List<double> hs = <double>[0.28, 0.54, 0.74, 0.48, 0.30];
    for (int i = 0; i < xs.length; i++) {
      final double x = w * xs[i];
      final double halfH = (h * hs[i]) / 2.0;
      canvas.drawLine(
        Offset(x, h * 0.50 - halfH),
        Offset(x, h * 0.50 + halfH),
        _stroke(sw * 0.95, i == 2 ? accentColor : primaryColor),
      );
    }
  }

  void _paintReasoningSpark(Canvas canvas, double w, double h, double sw) {
    _paintRecommendedStar(canvas, w, h, sw);
    canvas.drawCircle(Offset(w * 0.80, h * 0.22), w * 0.05, _fill(accentColor));
  }

  void _paintMoeRouter(Canvas canvas, double w, double h, double sw) {
    final Offset src = Offset(w * 0.20, h * 0.50);
    for (final double ty in <double>[0.24, 0.50, 0.76]) {
      final Offset dst = Offset(w * 0.78, h * ty);
      canvas.drawLine(src, dst, _stroke(sw * 0.85, accentColor));
      canvas.drawCircle(dst, w * 0.075, _fill(primaryColor));
    }
    canvas.drawCircle(src, w * 0.10, _fill(accentColor));
  }

  void _paintPlus(Canvas canvas, double w, double h, double sw) {
    final Offset c = Offset(w * 0.50, h * 0.50);
    canvas.drawCircle(c, w * 0.40, _fill());
    canvas.drawCircle(c, w * 0.40, _stroke(sw * 0.78, accentColor));
    canvas.drawLine(Offset(w * 0.50, h * 0.24), Offset(w * 0.50, h * 0.76),
        _stroke(sw * 1.15, primaryColor));
    canvas.drawLine(Offset(w * 0.24, h * 0.50), Offset(w * 0.76, h * 0.50),
        _stroke(sw * 1.15, primaryColor));
  }

  void _paintClearSweep(Canvas canvas, double w, double h, double sw) {
    final RRect bin = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.18, h * 0.30, w * 0.44, h * 0.54),
      Radius.circular(w * 0.07),
    );
    canvas.drawRRect(bin, _fill());
    canvas.drawRRect(bin, _stroke(sw * 0.92, primaryColor));
    canvas.drawLine(Offset(w * 0.13, h * 0.24), Offset(w * 0.67, h * 0.24),
        _stroke(sw * 0.95, primaryColor));
    for (int i = 0; i < 3; i++) {
      final double y = h * (0.40 + i * 0.16);
      canvas.drawLine(Offset(w * 0.70, y), Offset(w * (0.88 - i * 0.04), y),
          _stroke(sw * 0.88, accentColor));
    }
  }

  void _paintEditPen(Canvas canvas, double w, double h, double sw) {
    final Path pen = Path()
      ..moveTo(w * 0.20, h * 0.80)
      ..lineTo(w * 0.26, h * 0.58)
      ..lineTo(w * 0.66, h * 0.18)
      ..lineTo(w * 0.82, h * 0.34)
      ..lineTo(w * 0.42, h * 0.74)
      ..close();
    canvas.drawPath(pen, _fill());
    canvas.drawPath(pen, _stroke(sw * 0.92, primaryColor));
    canvas.drawLine(Offset(w * 0.20, h * 0.84), Offset(w * 0.82, h * 0.84),
        _stroke(sw * 0.85, accentColor));
  }

  void _paintPushPin(Canvas canvas, double w, double h, double sw) {
    final RRect head = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.26, h * 0.16, w * 0.48, h * 0.36),
      Radius.circular(w * 0.08),
    );
    canvas.drawRRect(head, _fill());
    canvas.drawRRect(head, _stroke(sw * 0.92, primaryColor));
    canvas.drawLine(Offset(w * 0.20, h * 0.52), Offset(w * 0.80, h * 0.52),
        _stroke(sw, primaryColor));
    canvas.drawLine(Offset(w * 0.50, h * 0.52), Offset(w * 0.50, h * 0.86),
        _stroke(sw, accentColor));
  }

  void _paintArchiveBox(Canvas canvas, double w, double h, double sw) {
    final RRect lid = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.14, h * 0.18, w * 0.72, h * 0.16),
      Radius.circular(w * 0.05),
    );
    final RRect body = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.18, h * 0.34, w * 0.64, h * 0.48),
      Radius.circular(w * 0.07),
    );
    canvas.drawRRect(body, _fill());
    canvas.drawRRect(body, _stroke(sw * 0.92, primaryColor));
    canvas.drawRRect(lid, _stroke(sw * 0.92, primaryColor));
    canvas.drawLine(Offset(w * 0.38, h * 0.52), Offset(w * 0.62, h * 0.52),
        _stroke(sw * 0.95, accentColor));
  }

  void _paintPaperclip(Canvas canvas, double w, double h, double sw) {
    final Path clip = Path()
      ..moveTo(w * 0.66, h * 0.30)
      ..lineTo(w * 0.36, h * 0.60)
      ..arcToPoint(
        Offset(w * 0.54, h * 0.78),
        radius: Radius.circular(w * 0.13),
        clockwise: false,
      )
      ..lineTo(w * 0.80, h * 0.52)
      ..arcToPoint(
        Offset(w * 0.52, h * 0.24),
        radius: Radius.circular(w * 0.20),
        clockwise: false,
      )
      ..lineTo(w * 0.24, h * 0.52);
    canvas.drawPath(clip, _stroke(sw * 0.98, primaryColor));
  }

  void _paintClipboardPaste(Canvas canvas, double w, double h, double sw) {
    final RRect board = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.18, h * 0.22, w * 0.64, h * 0.64),
      Radius.circular(w * 0.08),
    );
    canvas.drawRRect(board, _fill());
    canvas.drawRRect(board, _stroke(sw * 0.92, primaryColor));
    final RRect clipTop = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.34, h * 0.14, w * 0.32, h * 0.14),
      Radius.circular(w * 0.04),
    );
    canvas.drawRRect(clipTop, _fill(accentColor));
    canvas.drawLine(Offset(w * 0.34, h * 0.54), Offset(w * 0.66, h * 0.54),
        _stroke(sw * 0.90, accentColor));
    canvas.drawLine(Offset(w * 0.34, h * 0.68), Offset(w * 0.56, h * 0.68),
        _stroke(sw * 0.90, primaryColor));
  }

  void _paintFileNote(Canvas canvas, double w, double h, double sw) {
    final Path page = Path()
      ..moveTo(w * 0.22, h * 0.16)
      ..lineTo(w * 0.60, h * 0.16)
      ..lineTo(w * 0.78, h * 0.34)
      ..lineTo(w * 0.78, h * 0.84)
      ..lineTo(w * 0.22, h * 0.84)
      ..close();
    canvas.drawPath(page, _fill());
    canvas.drawPath(page, _stroke(sw * 0.92, primaryColor));
    canvas.drawLine(Offset(w * 0.34, h * 0.52), Offset(w * 0.66, h * 0.52),
        _stroke(sw * 0.88, accentColor));
    canvas.drawLine(Offset(w * 0.34, h * 0.66), Offset(w * 0.58, h * 0.66),
        _stroke(sw * 0.88, accentColor));
  }

  void _paintSun(Canvas canvas, double w, double h, double sw) {
    final Offset c = Offset(w * 0.50, h * 0.50);
    canvas.drawCircle(c, w * 0.21, _fill());
    canvas.drawCircle(c, w * 0.21, _stroke(sw, primaryColor));
    for (int i = 0; i < 8; i++) {
      final double a = i * (math.pi / 4.0);
      canvas.drawLine(
        Offset(c.dx + math.cos(a) * w * 0.30, c.dy + math.sin(a) * h * 0.30),
        Offset(c.dx + math.cos(a) * w * 0.42, c.dy + math.sin(a) * h * 0.42),
        _stroke(sw * 0.92, accentColor),
      );
    }
  }

  void _paintCrescentMoon(Canvas canvas, double w, double h, double sw) {
    final Path moon = Path()
      ..moveTo(w * 0.62, h * 0.16)
      ..arcToPoint(
        Offset(w * 0.82, h * 0.72),
        radius: Radius.circular(w * 0.38),
        clockwise: false,
      )
      ..arcToPoint(
        Offset(w * 0.62, h * 0.16),
        radius: Radius.circular(w * 0.30),
        clockwise: true,
      )
      ..close();
    canvas.drawPath(moon, _fill());
    canvas.drawPath(moon, _stroke(sw, primaryColor));
    canvas.drawCircle(
        Offset(w * 0.74, h * 0.28), w * 0.045, _fill(accentColor));
  }

  void _paintOledEclipse(Canvas canvas, double w, double h, double sw) {
    final Offset c = Offset(w * 0.50, h * 0.50);
    canvas.drawCircle(c, w * 0.36, _stroke(sw, primaryColor));
    canvas.drawCircle(
      Offset(w * 0.53, h * 0.49),
      w * 0.25,
      _fill(primaryColor.withValues(alpha: 0.24)),
    );
    final Path corona = Path()
      ..addArc(
        Rect.fromCircle(center: c, radius: w * 0.43),
        -math.pi * 0.78,
        math.pi * 0.58,
      );
    canvas.drawPath(corona, _stroke(sw * 0.85, accentColor));
  }

  void _paintSplitDisplay(Canvas canvas, double w, double h, double sw) {
    final Rect screenRect =
        Rect.fromLTWH(w * 0.14, h * 0.18, w * 0.72, h * 0.52);
    final RRect screen =
        RRect.fromRectAndRadius(screenRect, Radius.circular(w * 0.08));
    canvas.save();
    canvas.clipRRect(screen);
    final Path darkHalf = Path()
      ..moveTo(screenRect.left, screenRect.bottom)
      ..lineTo(screenRect.right, screenRect.top)
      ..lineTo(screenRect.right, screenRect.bottom)
      ..close();
    canvas.drawPath(darkHalf, _fill(accentColor.withValues(alpha: 0.30)));
    canvas.restore();
    canvas.drawRRect(screen, _stroke(sw, primaryColor));
    canvas.drawLine(
      Offset(w * 0.50, h * 0.70),
      Offset(w * 0.50, h * 0.83),
      _stroke(sw * 0.92, primaryColor),
    );
    canvas.drawLine(
      Offset(w * 0.34, h * 0.83),
      Offset(w * 0.66, h * 0.83),
      _stroke(sw * 0.92, primaryColor),
    );
  }

  void _paintPhotoFrame(Canvas canvas, double w, double h, double sw) {
    final RRect frame = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.14, h * 0.18, w * 0.72, h * 0.64),
      Radius.circular(w * 0.09),
    );
    canvas.drawRRect(frame, _fill());
    canvas.drawRRect(frame, _stroke(sw, primaryColor));
    canvas.drawCircle(Offset(w * 0.35, h * 0.37), w * 0.07, _fill(accentColor));
    final Path hills = Path()
      ..moveTo(w * 0.18, h * 0.75)
      ..lineTo(w * 0.42, h * 0.52)
      ..lineTo(w * 0.56, h * 0.65)
      ..lineTo(w * 0.68, h * 0.54)
      ..lineTo(w * 0.82, h * 0.75);
    canvas.drawPath(hills, _stroke(sw * 0.92, accentColor));
  }

  void _paintCameraLens(Canvas canvas, double w, double h, double sw) {
    final Path body = Path()
      ..moveTo(w * 0.24, h * 0.30)
      ..lineTo(w * 0.35, h * 0.30)
      ..lineTo(w * 0.41, h * 0.20)
      ..lineTo(w * 0.59, h * 0.20)
      ..lineTo(w * 0.65, h * 0.30)
      ..lineTo(w * 0.78, h * 0.30)
      ..arcToPoint(
        Offset(w * 0.86, h * 0.38),
        radius: Radius.circular(w * 0.08),
      )
      ..lineTo(w * 0.86, h * 0.72)
      ..arcToPoint(
        Offset(w * 0.78, h * 0.80),
        radius: Radius.circular(w * 0.08),
      )
      ..lineTo(w * 0.22, h * 0.80)
      ..arcToPoint(
        Offset(w * 0.14, h * 0.72),
        radius: Radius.circular(w * 0.08),
      )
      ..lineTo(w * 0.14, h * 0.38)
      ..arcToPoint(
        Offset(w * 0.24, h * 0.30),
        radius: Radius.circular(w * 0.08),
      )
      ..close();
    canvas.drawPath(body, _fill());
    canvas.drawPath(body, _stroke(sw, primaryColor));
    canvas.drawCircle(
        Offset(w * 0.50, h * 0.55), w * 0.15, _stroke(sw * 0.95, accentColor));
  }

  void _paintVideoSlate(Canvas canvas, double w, double h, double sw) {
    final RRect slate = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.14, h * 0.20, w * 0.72, h * 0.60),
      Radius.circular(w * 0.08),
    );
    canvas.drawRRect(slate, _fill());
    canvas.drawRRect(slate, _stroke(sw, primaryColor));
    canvas.drawLine(Offset(w * 0.14, h * 0.36), Offset(w * 0.86, h * 0.36),
        _stroke(sw * 0.88, primaryColor));
    for (final double x in <double>[0.32, 0.54]) {
      canvas.drawLine(
        Offset(w * x, h * 0.20),
        Offset(w * (x - 0.07), h * 0.36),
        _stroke(sw * 0.85, accentColor),
      );
    }
    final Path play = Path()
      ..moveTo(w * 0.44, h * 0.47)
      ..lineTo(w * 0.61, h * 0.57)
      ..lineTo(w * 0.44, h * 0.67)
      ..close();
    canvas.drawPath(play, _fill(accentColor));
  }

  void _paintClockHistory(Canvas canvas, double w, double h, double sw) {
    final Offset center = Offset(w * 0.50, h * 0.50);
    final double radius = w * 0.36;
    canvas.drawCircle(center, radius, _fill());
    canvas.drawCircle(center, radius, _stroke(sw, primaryColor));
    final Path hands = Path()
      ..moveTo(w * 0.50, h * 0.30)
      ..lineTo(w * 0.50, h * 0.50)
      ..lineTo(w * 0.65, h * 0.57);
    canvas.drawPath(hands, _stroke(sw * 0.92, accentColor));
  }

  @override
  bool shouldRepaint(covariant OnboardingSvgGlyphPainter oldDelegate) {
    return oldDelegate.glyph != glyph ||
        oldDelegate.primaryColor != primaryColor ||
        oldDelegate.accentColor != accentColor ||
        oldDelegate.fillColor != fillColor;
  }
}
