import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/embedded_server_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/mobile_serving_policy_panel.dart';
import 'package:ferrislm_app/src/rust/api/embedded_server.dart';
import 'package:ferrislm_app/src/rust/frb_generated.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../support/test_fonts.dart';

const Color _kCanvasBgColor = Color(0xFF0F141C);
const String _kScreenshotDirEnv = 'FLM_SCREENSHOT_DIR';
const String _kDefaultScreenshotDir = 'build/visual_audit_screenshots';

String get _outputDir =>
    Platform.environment[_kScreenshotDirEnv] ?? _kDefaultScreenshotDir;

class _AuditViewport {
  final String name;
  final Size size;
  final double contentWidth;
  const _AuditViewport(this.name, this.size, this.contentWidth);
}

const List<_AuditViewport> _viewports = <_AuditViewport>[
  _AuditViewport('desktop', Size(1440.0, 960.0), 820.0),
  _AuditViewport('tablet', Size(834.0, 1194.0), 680.0),
  _AuditViewport('phone', Size(390.0, 920.0), 366.0),
  _AuditViewport('ultra_narrow', Size(320.0, 880.0), 296.0),
];

Future<void> _renderAndCapture(
  WidgetTester tester, {
  required Widget child,
  required _AuditViewport viewport,
  required String fileName,
  Future<void> Function(WidgetTester tester)? onPostPump,
}) async {
  tester.view.physicalSize = viewport.size;
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.resetPhysicalSize);
  addTearDown(tester.view.resetDevicePixelRatio);

  final GlobalKey boundaryKey = GlobalKey();

  await tester.pumpWidget(
    MaterialApp(
      debugShowCheckedModeBanner: false,
      theme: AppTheme.dark(),
      home: Scaffold(
        backgroundColor: _kCanvasBgColor,
        body: RepaintBoundary(
          key: boundaryKey,
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(12.0),
            child: Center(
              child: SizedBox(
                width: viewport.contentWidth,
                child: child,
              ),
            ),
          ),
        ),
      ),
    ),
  );

  await tester.pumpAndSettle();

  if (onPostPump != null) {
    await onPostPump(tester);
    await tester.pumpAndSettle();
  }

  await tester.runAsync(() async {
    final RenderRepaintBoundary boundary =
        tester.renderObject<RenderRepaintBoundary>(find.byKey(boundaryKey));
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    image.dispose();
    if (byteData == null) {
      fail('Failed to encode PNG for $fileName');
    }
    final Uint8List pngBytes = byteData.buffer.asUint8List();
    final Directory outDir = Directory(_outputDir);
    if (!outDir.existsSync()) {
      outDir.createSync(recursive: true);
    }
    final File outFile = File('${outDir.path}/$fileName');
    outFile.writeAsBytesSync(pngBytes);
    debugPrint('[AUDIT CAPTURED] $fileName (${pngBytes.length} bytes)');
  });
}

class _MockEmbeddedServerRustLibApi implements RustLibApi {
  bool _running = false;
  String? _tcpBaseUrl;
  final List<NamedApiKeySummaryDto> _keys = <NamedApiKeySummaryDto>[];

  @override
  Future<NamedApiKeyDto> crateApiEmbeddedServerGenerateNamedApiKey({
    required String clientName,
    required BigInt seed,
  }) async {
    const String secret = 'flm_sk_test_minted_0123456789abcdef';
    const String fp = 'flm_fp_0123456789ab';
    _keys.add(NamedApiKeySummaryDto(name: clientName, fingerprint: fp));
    return NamedApiKeyDto(
      name: clientName,
      secret: secret,
      fingerprint: fp,
      spec: '$clientName:$secret',
    );
  }

  @override
  Future<EmbeddedServerStatusDto>
      crateApiEmbeddedServerGetEmbeddedServerStatus() async {
    return EmbeddedServerStatusDto(
      running: _running,
      tcpBaseUrl: _tcpBaseUrl,
      unixSocketUri: _running ? 'unix:///tmp/flm-test.sock' : null,
      unixSocketPath: _running ? '/tmp/flm-test.sock' : null,
      modelId: _running ? 'qwen3-4b' : null,
      unixSocketTrustLocalUser: true,
      authorizedKeys: List<NamedApiKeySummaryDto>.unmodifiable(_keys),
    );
  }

  @override
  Future<EmbeddedServerStatusDto> crateApiEmbeddedServerStartEmbeddedServer({
    required EmbeddedServerConfigDto config,
  }) async {
    _running = true;
    _tcpBaseUrl = 'http://${config.host}:${config.port}';
    return crateApiEmbeddedServerGetEmbeddedServerStatus();
  }

  @override
  Future<EmbeddedServerStatusDto>
      crateApiEmbeddedServerStopEmbeddedServer() async {
    _running = false;
    _tcpBaseUrl = null;
    return crateApiEmbeddedServerGetEmbeddedServerStatus();
  }

  void reset() {
    _running = false;
    _tcpBaseUrl = null;
    _keys.clear();
  }

  @override
  dynamic noSuchMethod(Invocation invocation) => null;
}

final _MockEmbeddedServerRustLibApi _mockRustApi =
    _MockEmbeddedServerRustLibApi();

void _installMockEmbeddedServerBindings({
  required List<String> pairedNodes,
  required MobileAdmissionDecision decision,
}) {
  if (!RustLib.instance.initialized) {
    RustLib.initMock(api: _mockRustApi);
  }
  _mockRustApi.reset();
  EmbeddedServerFfiBindings.active = EmbeddedServerFfiBindings(
    isInitialized: () => true,
    generateMeshPairingUri: ({
      required String endpoint,
      required String token,
      required String nodeSlug,
      String? certFingerprintSha256,
    }) =>
        'flm-node://pair?endpoint=$endpoint&token=$token&name=$nodeSlug',
    pairMeshNodeUri: ({required String uri}) async =>
        'pixel-9-pro ($uri) [HostDeviceBridge safe-only]',
    listPairedMeshNodes: () async => pairedNodes,
    removePairedMeshNode: ({required String nodeSlugOrId}) async => true,
    setEmbeddedServerMobilePolicy: ({
      required EmbeddedServerMobilePolicyDto policy,
    }) async =>
        policy,
    updateEmbeddedServerMobileTelemetry: ({
      required MobileDeviceTelemetryDto telemetry,
    }) async =>
        decision,
    getEmbeddedServerMobileAdmissionDecision: () async => decision,
  );
}

void main() {
  setUpAll(() async {
    await loadRealTestFonts();
  });

  setUp(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(
      const MethodChannel(EmbeddedServerConstants.serviceChannelName),
      (MethodCall call) async => true,
    );
  });

  tearDown(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(
      const MethodChannel(EmbeddedServerConstants.serviceChannelName),
      null,
    );
    EmbeddedServerFfiBindings.active = null;
  });

  group('EmbeddedServerCard & MobileServingPolicyPanel visual audit', () {
    for (final _AuditViewport vp in _viewports) {
      testWidgets(
        'renders active server, minted token, and paired mesh nodes cleanly on ${vp.name}',
        (WidgetTester tester) async {
          _installMockEmbeddedServerBindings(
            pairedNodes: <String>[
              'pixel-9-pro (http://192.168.1.42:8080/mcp) [HostDeviceBridge safe-only]',
            ],
            decision: const MobileAdmissionDecision(admitted: true),
          );

          await _renderAndCapture(
            tester,
            viewport: vp,
            fileName: 'embedded_server_running_${vp.name}.png',
            child: const EmbeddedServerCard(),
            onPostPump: (WidgetTester t) async {
              final Finder mintBtn =
                  find.byKey(EmbeddedServerCard.mintTokenButtonKey);
              await t.ensureVisible(mintBtn);
              await t.tap(mintBtn);
              await t.pumpAndSettle();
              final Finder toggleSwitch =
                  find.byKey(EmbeddedServerCard.toggleSwitchKey);
              await t.ensureVisible(toggleSwitch);
              await t.tap(toggleSwitch);
              await t.pumpAndSettle();
            },
          );

          expect(
            find.byKey(EmbeddedServerCard.runningEndpointsContainerKey),
            findsOneWidget,
          );
          expect(
            find.byKey(EmbeddedServerCard.tokenSpecContainerKey),
            findsOneWidget,
          );
          for (final EmbeddedServerClientEnvKind kind
              in EmbeddedServerClientEnvKind.values) {
            expect(find.text(kind.label), findsOneWidget);
          }
          final ChoiceChip loopbackChip = tester.widget<ChoiceChip>(
            find.byKey(
              EmbeddedServerCard.scopeKey(EmbeddedServerBindScope.loopbackOnly),
            ),
          );
          expect(loopbackChip.onSelected, isNull);
          if (vp.name == 'phone') {
            final double loopbackY = tester
                .getCenter(
                  find.byKey(
                    EmbeddedServerCard.scopeKey(
                      EmbeddedServerBindScope.loopbackOnly,
                    ),
                  ),
                )
                .dy;
            final double lanY = tester
                .getCenter(
                  find.byKey(
                    EmbeddedServerCard.scopeKey(
                      EmbeddedServerBindScope.lanShared,
                    ),
                  ),
                )
                .dy;
            expect(loopbackY, equals(lanY));
          }
        },
      );

      testWidgets(
        'renders battery/thermal paused admission decision without overflow or title crush on ${vp.name}',
        (WidgetTester tester) async {
          const MobileAdmissionDecision pausedDecision =
              MobileAdmissionDecision(
            admitted: false,
            reason:
                'Paused: device is on battery power (only_while_charging=true)',
          );
          _installMockEmbeddedServerBindings(
            pairedNodes: <String>[
              'tablet-fold-node (http://10.0.0.88:8080/mcp) [HostDeviceBridge safe-only]',
            ],
            decision: pausedDecision,
          );

          await _renderAndCapture(
            tester,
            viewport: vp,
            fileName: 'embedded_server_paused_policy_${vp.name}.png',
            child: const EmbeddedServerCard(
              initialTelemetry: MobileDeviceTelemetryDto(
                batteryPercent: 12,
                isCharging: false,
                thermalStatusLevel: 2,
              ),
            ),
          );

          expect(
            find.byKey(MobileServingPolicyPanel.admissionBadgeKey),
            findsOneWidget,
          );

          final RenderParagraph badgePara =
              tester.renderObject<RenderParagraph>(
            find.byKey(MobileServingPolicyPanel.admissionBadgeKey),
          );
          expect(badgePara.didExceedMaxLines, isFalse);
        },
      );
    }
  });
}
