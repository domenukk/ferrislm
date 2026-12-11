import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kAuditDir = '/tmp/ferrislm_visual_audit';

class _ViewportSpec {
  final String slug;
  final Size size;

  const _ViewportSpec(this.slug, this.size);
}

const List<_ViewportSpec> _kViewports = <_ViewportSpec>[
  _ViewportSpec('desktop', Size(1280, 820)),
  _ViewportSpec('tablet', Size(800, 820)),
  _ViewportSpec('phone', Size(390, 844)),
  _ViewportSpec('ultra_narrow', Size(320, 844)),
];

Future<void> _captureTab({
  required WidgetTester tester,
  required String baseName,
  required FerrisSanctuaryTab tab,
}) async {
  for (final _ViewportSpec vp in _kViewports) {
    tester.view.physicalSize = vp.size;
    tester.view.devicePixelRatio = 1.0;

    final GlobalKey boundaryKey = GlobalKey();
    final ProviderContainer container = ProviderContainer();
    addTearDown(container.dispose);

    container.read(ferrisGameProvider.notifier)
      ..openFullScreenGame()
      ..selectTab(tab);

    await tester.pumpWidget(
      UncontrolledProviderScope(
        key: ValueKey<String>('${baseName}_${vp.slug}'),
        container: container,
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: AppTheme.dark(),
          home: RepaintBoundary(
            key: boundaryKey,
            child: SizedBox(
              width: vp.size.width,
              height: vp.size.height,
              child: const FerrisGamePortalOverlay(
                child: SizedBox.expand(),
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pump(const Duration(milliseconds: 400));

    final RenderRepaintBoundary boundary = boundaryKey.currentContext!
        .findRenderObject()! as RenderRepaintBoundary;
    await tester.runAsync(() async {
      final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
      final ByteData? byteData =
          await image.toByteData(format: ui.ImageByteFormat.png);
      final Directory dir = Directory(_kAuditDir);
      if (!dir.existsSync()) {
        dir.createSync(recursive: true);
      }
      final File outFile = File('${dir.path}/${baseName}_${vp.slug}.png');
      await outFile.writeAsBytes(byteData!.buffer.asUint8List(), flush: true);
      image.dispose();
    });
    await tester.pump(const Duration(seconds: 5));
  }
}

void main() {
  testWidgets(
    'Ferris Game Portal tabs (Sanctuary, Reef Foundry, Arcade, Wardrobe, Pocket Crab) multi-viewport audit',
    (WidgetTester tester) async {
      await _captureTab(
        tester: tester,
        baseName: 'ferris_game_sanctuary',
        tab: FerrisSanctuaryTab.sanctuary,
      );
      await _captureTab(
        tester: tester,
        baseName: 'ferris_game_foundry',
        tab: FerrisSanctuaryTab.foundry,
      );
      await _captureTab(
        tester: tester,
        baseName: 'ferris_game_arcade',
        tab: FerrisSanctuaryTab.arcade,
      );
      await _captureTab(
        tester: tester,
        baseName: 'ferris_game_wardrobe',
        tab: FerrisSanctuaryTab.wardrobe,
      );
      await _captureTab(
        tester: tester,
        baseName: 'ferris_game_pocket_battle',
        tab: FerrisSanctuaryTab.sessions,
      );
    },
  );
}
