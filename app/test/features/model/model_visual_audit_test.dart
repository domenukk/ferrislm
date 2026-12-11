import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/model/presentation/hub_explorer_panel.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/model/presentation/onboarding_wizard_modal.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _auditOutputDir = '/tmp/ferrislm_visual_audit';

enum _AuditViewport {
  desktop('desktop', Size(1280, 920)),
  tablet('tablet', Size(800, 920)),
  phone('phone', Size(390, 920)),
  ultraNarrow('ultra_narrow', Size(320, 920));

  const _AuditViewport(this.slug, this.size);
  final String slug;
  final Size size;
}

Future<void> _captureViewportPng(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filename,
) async {
  final RenderRepaintBoundary boundary =
      boundaryKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
  final ByteData? byteData =
      await image.toByteData(format: ui.ImageByteFormat.png);
  image.dispose();
  expect(byteData, isNotNull);
  final Directory dir = Directory(_auditOutputDir);
  if (!dir.existsSync()) {
    dir.createSync(recursive: true);
  }
  final File file = File('${dir.path}/$filename');
  await file.writeAsBytes(byteData!.buffer.asUint8List(), flush: true);
}

Future<void> _pumpAcrossViewports(
  WidgetTester tester, {
  required String surfaceSlug,
  required Widget Function() builder,
}) async {
  for (final _AuditViewport vp in _AuditViewport.values) {
    final GlobalKey boundaryKey =
        GlobalKey(debugLabel: '${surfaceSlug}_${vp.slug}');
    tester.view.physicalSize = vp.size;
    tester.view.devicePixelRatio = 1.0;
    addTearDown(() {
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    });

    await tester.pumpWidget(
      ProviderScope(
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: AppTheme.dark(),
          home: RepaintBoundary(
            key: boundaryKey,
            child: Scaffold(body: builder()),
          ),
        ),
      ),
    );
    await tester.pump(const Duration(milliseconds: 250));
    expect(tester.takeException(), isNull);

    await tester.runAsync(() async {
      await _captureViewportPng(
        tester,
        boundaryKey,
        '${surfaceSlug}_${vp.slug}.png',
      );
    });
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('ModelManagerScreen renders across 4 viewports', (tester) async {
    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'model_manager_screen',
      builder: () => const ModelManagerScreen(),
    );
  });

  testWidgets('HubExplorerPanel renders across 4 viewports', (tester) async {
    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'model_hub_explorer_panel',
      builder: () => const SingleChildScrollView(
        padding: EdgeInsets.all(16),
        child: HubExplorerPanel(),
      ),
    );
  });

  testWidgets('HfBrowserDownloadCard renders across 4 viewports',
      (tester) async {
    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'model_hf_browser_download_card',
      builder: () => const SingleChildScrollView(
        padding: EdgeInsets.all(12),
        child: HfBrowserDownloadCard(),
      ),
    );
  });

  testWidgets('AddCloudModelDialog renders across 4 viewports', (tester) async {
    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'model_add_cloud_dialog',
      builder: () => const Center(child: AddCloudModelDialog()),
    );
  });

  testWidgets('OnboardingWizardModal renders across 4 viewports',
      (tester) async {
    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'model_onboarding_wizard_modal',
      builder: () => Center(
        child: OnboardingWizardModal(
          onComplete: (_, __) {},
        ),
      ),
    );
  });

  testWidgets('ModelTrainingStudioSheet renders across 4 viewports',
      (tester) async {
    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'model_training_studio_sheet',
      builder: () => const ModelTrainingStudioSheet(
        initialTab: TrainingStudioWorkflowTab.teacherStudentDistil,
      ),
    );
  });
}
