import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/attachment_store_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/presentation/stats_popover.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/presentation/attachment_preview_dialog.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/model_picker_pill.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

import '../../support/test_fonts.dart';

/// Narrowest 320x640 dp mobile viewport required by L150.H.1.
const Size _narrowMobileViewport = Size(320.0, 640.0);

/// Standard 1.0x text scale.
const TextScaler _standardTextScaler = TextScaler.linear(1.0);

/// Large 1.35x accessibility text scale required by L150.H.1.
const TextScaler _largeTextScaler = TextScaler.linear(1.35);

/// Exact 120-character non-breaking identifier for stress-testing titles,
/// filenames, model names, and quantization format strings.
final String _unbroken120Identifier =
    'unbroken_identifier_segment_0123' * 3 + 'unbroken_tail_4567890123';

/// Minimum width (in dp) that a right-aligned metric value inside `StatsPopover`
/// must retain even beside the longest label (`MoE Experts Loaded from Disk`)
/// at 320 dp width and 1.35x font scaling.
const double _minStatValueWidth = 48.0;

void _configureNarrowViewport(WidgetTester tester) {
  tester.view.physicalSize = _narrowMobileViewport;
  tester.view.devicePixelRatio = 1.0;
  addTearDown(() {
    tester.view.resetPhysicalSize();
    tester.view.resetDevicePixelRatio();
  });
}

Widget _wrapWithViewportAndScaler({
  required Widget child,
  required TextScaler textScaler,
  ProviderContainer? container,
}) {
  final Widget app = MaterialApp(
    builder: (BuildContext context, Widget? navigatorChild) => MediaQuery(
      data: MediaQuery.of(context).copyWith(textScaler: textScaler),
      child: navigatorChild ?? const SizedBox.shrink(),
    ),
    home: Scaffold(body: Center(child: child)),
  );
  if (container != null) {
    return UncontrolledProviderScope(container: container, child: app);
  }
  return app;
}

void _expectZeroFlutterExceptions(WidgetTester tester) {
  final Object? exception = tester.takeException();
  expect(
    exception,
    isNull,
    reason: 'Expected zero FlutterError / RenderFlex overflow exceptions, '
        'but caught: $exception',
  );
}

void main() {
  setUpAll(() async {
    await loadRealTestFonts();
    assert(_unbroken120Identifier.length == 120);
  });

  for (final MapEntry<String, TextScaler> scaleEntry
      in <MapEntry<String, TextScaler>>[
    const MapEntry<String, TextScaler>('1.0x', _standardTextScaler),
    const MapEntry<String, TextScaler>('1.35x', _largeTextScaler),
  ]) {
    final String scaleLabel = scaleEntry.key;
    final TextScaler textScaler = scaleEntry.value;

    group('320x640 dp narrow viewport sweep at $scaleLabel text scale', () {
      testWidgets(
        'AttachmentPreviewDialog renders 120-char unbroken filename, long MIME type, '
        'snippet preview, and Download/Share/Close actions without overflow',
        (WidgetTester tester) async {
          _configureNarrowViewport(tester);

          final String attachmentId = 'att_narrow_$scaleLabel';
          final String contentHash =
              'sha256_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef';
          final Uint8List payloadBytes = Uint8List.fromList(
            utf8.encode(
              'fn main() {\n'
              '    println!("$_unbroken120Identifier");\n'
              '}\n',
            ),
          );
          AttachmentStoreService.instance.storeBytes(
            id: attachmentId,
            contentHash: contentHash,
            filename: _unbroken120Identifier,
            mimeType:
                'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            bytes: payloadBytes,
          );

          final AttachmentItem textAttachment = AttachmentItem(
            id: attachmentId,
            name: _unbroken120Identifier,
            mimeType: 'text/x-rust-source-$_unbroken120Identifier',
            sizeBytes: payloadBytes.length,
            contentHash: contentHash,
            textPreview: ' Preview line: $_unbroken120Identifier\n' * 6,
            measuredTokens: 512,
          );

          await tester.pumpWidget(
            _wrapWithViewportAndScaler(
              textScaler: textScaler,
              child: Builder(
                builder: (BuildContext context) => ElevatedButton(
                  onPressed: () =>
                      AttachmentPreviewDialog.show(context, textAttachment),
                  child: const Text('Open Attachment Preview'),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();
          _expectZeroFlutterExceptions(tester);

          await tester.tap(find.text('Open Attachment Preview'));
          await tester.pumpAndSettle();
          _expectZeroFlutterExceptions(tester);

          expect(find.byType(AttachmentPreviewDialog), findsOneWidget);
          expect(find.text(_unbroken120Identifier), findsOneWidget);
          expect(find.text('Download'), findsOneWidget);
          expect(find.text('Share'), findsOneWidget);
          expect(find.text(StringConstants.close), findsOneWidget);

          final Rect dialogRect =
              tester.getRect(find.byType(AttachmentPreviewDialog));
          expect(
            dialogRect.left,
            greaterThanOrEqualTo(0.0),
            reason: 'AttachmentPreviewDialog must stay inside 320 dp viewport',
          );
          expect(
            dialogRect.right,
            lessThanOrEqualTo(_narrowMobileViewport.width),
            reason: 'AttachmentPreviewDialog must stay inside 320 dp viewport',
          );

          await tester.tap(find.text(StringConstants.close));
          await tester.pumpAndSettle();
          _expectZeroFlutterExceptions(tester);

          // Also verify audio/video/image summary card branch with 120-char filename
          final AttachmentItem audioAttachment = AttachmentItem(
            id: 'att_audio_$scaleLabel',
            name: _unbroken120Identifier,
            mimeType: 'audio/wav',
            sizeBytes: 1048576,
            contentHash: contentHash,
            measuredTokens: 1024,
          );

          await tester.pumpWidget(
            _wrapWithViewportAndScaler(
              textScaler: textScaler,
              child: AttachmentPreviewDialog(attachment: audioAttachment),
            ),
          );
          await tester.pumpAndSettle();
          _expectZeroFlutterExceptions(tester);
        },
      );

      testWidgets(
        'StatsPopover renders 120-char unbroken modelId/weightsFormat, long labels, '
        '2D MoE heatmap, and per-layer timings without overflow or starving values',
        (WidgetTester tester) async {
          _configureNarrowViewport(tester);

          final MessageStats extremeStats = MessageStats(
            tokensPerSecond: 64.8,
            totalDuration: const Duration(milliseconds: 2430),
            ttftMs: 84.5,
            promptTokens: 4096,
            completionTokens: 1024,
            totalTokens: 5120,
            modelId: _unbroken120Identifier,
            weightsFormat: _unbroken120Identifier,
            peakRssBytes: 2147483648,
            peakVramBytes: 1073741824,
            expertsLoadedFromDiskCount: 128,
            bytesStreamedFromDisk: 67108864,
            expertActivationHeatmap: const <List<int>>[
              <int>[4, 0, 12, 1, 0, 8, 3, 2],
              <int>[0, 9, 2, 15, 4, 0, 1, 7],
            ],
            layerTimings: const <LayerTimingBreakdownModel>[
              LayerTimingBreakdownModel(
                layerIdx: 0,
                attentionUs: 420,
                moeRoutingUs: 85,
                moeDispatchUs: 910,
                repairIoUs: 190,
              ),
              LayerTimingBreakdownModel(
                layerIdx: 1,
                attentionUs: 395,
                moeRoutingUs: 70,
                moeDispatchUs: 880,
                repairIoUs: 0,
              ),
            ],
          );

          await tester.pumpWidget(
            _wrapWithViewportAndScaler(
              textScaler: textScaler,
              child: Builder(
                builder: (BuildContext context) => ElevatedButton(
                  onPressed: () => StatsPopover.show(context, extremeStats),
                  child: const Text('Open Stats Popover'),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();
          _expectZeroFlutterExceptions(tester);

          await tester.tap(find.text('Open Stats Popover'));
          await tester.pumpAndSettle();
          _expectZeroFlutterExceptions(tester);

          expect(find.byType(StatsPopover), findsOneWidget);
          expect(find.text(_unbroken120Identifier), findsNWidgets(2));
          expect(
            find.text(StringConstants.statExpertsLoadedFromDisk),
            findsOneWidget,
          );
          expect(find.text('128'), findsOneWidget);

          // Verify the metric value next to the longest label has healthy width
          // and does not collide with the label.
          final Rect labelRect = tester.getRect(
            find.text(StringConstants.statExpertsLoadedFromDisk),
          );
          final Rect valueRect = tester.getRect(find.text('128'));
          expect(
            valueRect.left,
            greaterThanOrEqualTo(labelRect.right),
            reason:
                'Metric value must not overlap MoE Experts Loaded from Disk label',
          );
          final Rect modelValueRect = tester.getRect(
            find.text(_unbroken120Identifier).first,
          );
          expect(
            modelValueRect.width,
            greaterThanOrEqualTo(_minStatValueWidth),
            reason: '120-char modelId metric value must retain readable width',
          );
          expect(
            modelValueRect.right,
            lessThanOrEqualTo(_narrowMobileViewport.width),
            reason: '120-char modelId must not overflow 320 dp viewport',
          );

          // Scroll to bottom of StatsPopover to lay out heatmap and layer timings
          await tester.drag(
            find.byType(ListView),
            const Offset(0.0, -320.0),
          );
          await tester.pumpAndSettle();
          _expectZeroFlutterExceptions(tester);
        },
      );

      testWidgets(
        'ModelPickerPill and its popup menu sheet render 120-char unbroken model '
        'names and tier options within 320x640 dp without overflow',
        (WidgetTester tester) async {
          _configureNarrowViewport(tester);

          final MockBackendService mockBackend = MockBackendService();
          final List<ModelItem> customModels = <ModelItem>[
            ModelItem(
              id: _unbroken120Identifier,
              name: _unbroken120Identifier,
              description: _unbroken120Identifier,
              sizeBytes: 4294967296,
              status: ModelStatus.ready,
              capabilities: const ModelModalityCapabilities(
                supportsVision: true,
                supportsAudio: true,
                supportsTools: true,
                supportsThinking: true,
              ),
            ),
            ModelItem(
              id: 'os/android-gemini-nano',
              name: _unbroken120Identifier,
              description: 'OS NPU Model',
              sizeBytes: 0,
              status: ModelStatus.ready,
              runtimeFamily: ModelRuntimeFamilyKind.osSystem,
              providerLabel: _unbroken120Identifier,
              sizeTag: _unbroken120Identifier,
              capabilities: const ModelModalityCapabilities(
                supportsVision: false,
                supportsAudio: false,
                supportsTools: true,
                supportsThinking: false,
              ),
            ),
          ];

          final ProviderContainer container = ProviderContainer(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(mockBackend),
            ],
          );
          addTearDown(container.dispose);

          await tester.pumpWidget(
            _wrapWithViewportAndScaler(
              textScaler: textScaler,
              container: container,
              child: const Padding(
                padding: EdgeInsets.symmetric(horizontal: 16.0),
                child: Row(
                  children: <Widget>[
                    Icon(Icons.add_circle_outline, size: 20.0),
                    SizedBox(width: 8.0),
                    Flexible(child: ModelPickerPill()),
                    SizedBox(width: 8.0),
                    Icon(Icons.mic_none_rounded, size: 20.0),
                    SizedBox(width: 8.0),
                    Icon(Icons.send_rounded, size: 20.0),
                  ],
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();
          _expectZeroFlutterExceptions(tester);

          // Populate 120-character unbroken model identifiers after initial
          // async catalogue load completes so they remain active in state.
          container.read(modelManagerProvider.notifier).state =
              ModelManagerState(
            models: customModels,
            activeModelId: _unbroken120Identifier,
            catalogueState: ModelCatalogueLoadState.loaded,
          );
          container
              .read(unifiedTierCatalogueProvider.notifier)
              .setModelSizeTierTag(
                _unbroken120Identifier,
                ModelTierSlotOption.small,
              );
          container
              .read(composerProvider.notifier)
              .setModelOverride(_unbroken120Identifier);
          await tester.pumpAndSettle();
          _expectZeroFlutterExceptions(tester);

          final Finder pillFinder = find.byKey(
            const ValueKey<String>('composer_model_picker_pill'),
          );
          expect(pillFinder, findsOneWidget);

          final Rect pillRect = tester.getRect(pillFinder);
          expect(
            pillRect.right,
            lessThanOrEqualTo(_narrowMobileViewport.width),
            reason: 'ModelPickerPill must fit inside 320 dp toolbar row',
          );

          // Open the popup menu and verify all tier & model items lay out cleanly
          await tester.tap(pillFinder);
          await tester.pumpAndSettle();
          _expectZeroFlutterExceptions(tester);

          expect(
            find.byKey(
              Key('composer_model_option_$_unbroken120Identifier'),
              skipOffstage: false,
            ),
            findsOneWidget,
          );
          expect(
            find.byKey(
              const Key('composer_model_option_os/android-gemini-nano'),
              skipOffstage: false,
            ),
            findsOneWidget,
          );
          expect(
            find.byKey(
              const Key('composer_model_manager_entry'),
              skipOffstage: false,
            ),
            findsOneWidget,
          );

          // Scroll popup menu to force layout of bottom items at 320x640 dp
          final Finder menuScrollable = find.byType(SingleChildScrollView);
          if (menuScrollable.evaluate().isNotEmpty) {
            await tester.drag(menuScrollable.last, const Offset(0.0, -240.0));
            await tester.pumpAndSettle();
            _expectZeroFlutterExceptions(tester);
          }
        },
      );
    });
  }
}
