import 'package:ferrislm_app/src/core/services/web_screen_wake_lock.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/embedded_server_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/mobile_serving_policy_panel.dart';
import 'package:ferrislm_app/src/rust/api/embedded_server.dart';
import 'package:ferrislm_app/src/rust/frb_generated.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../support/test_fonts.dart';

class _FakeServerRustLibApi implements RustLibApi {
  bool running = false;
  String? tcpBaseUrl;
  final List<NamedApiKeySummaryDto> keys = <NamedApiKeySummaryDto>[];

  @override
  Future<NamedApiKeyDto> crateApiEmbeddedServerGenerateNamedApiKey({
    required String clientName,
    required BigInt seed,
  }) async {
    const String secret = 'flm_sk_worker_0123456789abcdef01';
    const String fp = 'flm_fp_0123456789ab';
    keys.add(NamedApiKeySummaryDto(name: clientName, fingerprint: fp));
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
      running: running,
      tcpBaseUrl: tcpBaseUrl,
      unixSocketUri: running ? 'unix:///tmp/flm-worker.sock' : null,
      unixSocketPath: running ? '/tmp/flm-worker.sock' : null,
      modelId: running ? 'qwen3.5-4b' : null,
      unixSocketTrustLocalUser: true,
      authorizedKeys: List<NamedApiKeySummaryDto>.unmodifiable(keys),
    );
  }

  @override
  Future<EmbeddedServerStatusDto> crateApiEmbeddedServerStartEmbeddedServer({
    required EmbeddedServerConfigDto config,
  }) async {
    running = true;
    tcpBaseUrl = 'http://${config.host}:${config.port}';
    return crateApiEmbeddedServerGetEmbeddedServerStatus();
  }

  @override
  Future<EmbeddedServerStatusDto>
      crateApiEmbeddedServerStopEmbeddedServer() async {
    running = false;
    tcpBaseUrl = null;
    return crateApiEmbeddedServerGetEmbeddedServerStatus();
  }

  void reset() {
    running = false;
    tcpBaseUrl = null;
    keys.clear();
  }

  @override
  dynamic noSuchMethod(Invocation invocation) => null;
}

final _FakeServerRustLibApi _fakeRustApi = _FakeServerRustLibApi();

void main() {
  setUpAll(() async {
    await loadRealTestFonts();
  });

  group('ClusterLinkTransport & Ethernet-first interface ranking', () {
    test('classifies wire transport names, wired status, and 2.4 GHz advisory',
        () {
      expect(
        ClusterLinkTransport.fromWire('ethernet'),
        ClusterLinkTransport.ethernet,
      );
      expect(ClusterLinkTransport.ethernet.isWired, isTrue);
      expect(ClusterLinkTransport.ethernet.isSuboptimalForSharding, isFalse);
      expect(ClusterLinkTransport.ethernet.label, 'Ethernet');

      expect(ClusterLinkTransport.fromWire('USB'), ClusterLinkTransport.usb);
      expect(ClusterLinkTransport.usb.isWired, isTrue);
      expect(ClusterLinkTransport.usb.isSuboptimalForSharding, isFalse);

      expect(
        ClusterLinkTransport.fromWire('wifi_6ghz'),
        ClusterLinkTransport.wifi6Ghz,
      );
      expect(ClusterLinkTransport.wifi6Ghz.label, 'Wi-Fi 6 GHz');
      expect(ClusterLinkTransport.wifi6Ghz.isSuboptimalForSharding, isFalse);

      expect(
        ClusterLinkTransport.fromWire('wifi_5ghz'),
        ClusterLinkTransport.wifi5Ghz,
      );
      expect(ClusterLinkTransport.wifi5Ghz.label, 'Wi-Fi 5 GHz');
      expect(ClusterLinkTransport.wifi5Ghz.isSuboptimalForSharding, isFalse);

      expect(
        ClusterLinkTransport.fromWire('wifi_24ghz'),
        ClusterLinkTransport.wifi24Ghz,
      );
      expect(ClusterLinkTransport.wifi24Ghz.isSuboptimalForSharding, isTrue);
      expect(
        ClusterLinkTransport.wifi24Ghz.advisoryCaption,
        '2.4 GHz Wi-Fi increases multi-device latency. Prefer 5/6 GHz Wi-Fi or USB-C Ethernet.',
      );

      expect(ClusterLinkTransport.cellular.isSuboptimalForSharding, isTrue);
      expect(ClusterLinkTransport.fromWire(null), ClusterLinkTransport.none);
      expect(
        ClusterLinkTransport.fromWire('unexpected'),
        ClusterLinkTransport.none,
      );
    });

    test(
        'ranks interfaces Ethernet (0) -> USB (1) -> Wi-Fi (2) -> other (3) -> cellular/VPN (4)',
        () {
      for (final String eth in <String>[
        'eth0',
        'enx00e04c680001',
        'eno1',
        'enp3s0',
        'ens4',
      ]) {
        expect(EmbeddedServerCard.rankInterfacePriority(eth), 0, reason: eth);
      }
      for (final String usb in <String>['usb0', 'rndis0', 'ncm0']) {
        expect(EmbeddedServerCard.rankInterfacePriority(usb), 1, reason: usb);
      }
      for (final String wifi in <String>['wlan0', 'wlp2s0', 'wl0', 'en0']) {
        expect(EmbeddedServerCard.rankInterfacePriority(wifi), 2, reason: wifi);
      }
      for (final String other in <String>['tailscale0', 'wg0', 'bridge100']) {
        expect(
          EmbeddedServerCard.rankInterfacePriority(other),
          3,
          reason: other,
        );
      }
      for (final String deprio in <String>[
        'rmnet_data0',
        'pdp_ip0',
        'tun0',
        'utun2',
        'docker0',
        'veth12',
        'lo',
      ]) {
        expect(
          EmbeddedServerCard.rankInterfacePriority(deprio),
          4,
          reason: deprio,
        );
      }
    });

    test(
        'rankAndFormatAdvertisedUrls places USB-C Ethernet first and excludes cellular/bridges',
        () {
      final List<String> urls = EmbeddedServerCard.rankAndFormatAdvertisedUrls(
        port: 8080,
        candidates: const <NetworkInterfaceAddressCandidate>[
          NetworkInterfaceAddressCandidate(
            interfaceName: 'rmnet_data0',
            address: '10.88.1.9',
          ),
          NetworkInterfaceAddressCandidate(
            interfaceName: 'docker0',
            address: '172.17.0.1',
          ),
          NetworkInterfaceAddressCandidate(
            interfaceName: 'tun0',
            address: '100.90.0.5',
          ),
          NetworkInterfaceAddressCandidate(
            interfaceName: 'wlan0',
            address: '192.168.1.42',
          ),
          NetworkInterfaceAddressCandidate(
            interfaceName: 'rndis0',
            address: '192.168.42.129',
          ),
          NetworkInterfaceAddressCandidate(
            interfaceName: 'enx00e04c680001',
            address: '192.168.50.10',
          ),
          NetworkInterfaceAddressCandidate(
            interfaceName: 'eth0',
            address: '169.254.1.9',
            isLinkLocal: true,
          ),
        ],
      );
      expect(
        urls,
        <String>[
          'http://127.0.0.1:8080',
          'http://192.168.50.10:8080',
          'http://192.168.42.129:8080',
          'http://192.168.1.42:8080',
          'http://100.90.0.5:8080',
        ],
      );
    });

    test('tryFromPlatformMap parses native payload and ignores non-map values',
        () {
      expect(ClusterWorkerTelemetrySnapshot.tryFromPlatformMap(true), isNull);
      expect(ClusterWorkerTelemetrySnapshot.tryFromPlatformMap(null), isNull);
      final ClusterWorkerTelemetrySnapshot? snap =
          ClusterWorkerTelemetrySnapshot.tryFromPlatformMap(<String, Object>{
        'battery_percent': 86,
        'is_charging': true,
        'thermal_status_level': 1,
        'thermal_throttling': false,
        'transport_kind': 'wifi_6ghz',
        'wifi_frequency_mhz': 6175,
        'link_downstream_mbps': 1200,
        'wake_lock_held': true,
        'low_latency_wifi_lock_held': true,
        'keep_screen_on': true,
        'dim_screen': true,
        'preferred_lan_ip': '192.168.1.77',
      });
      expect(snap, isNotNull);
      expect(snap!.transport, ClusterLinkTransport.wifi6Ghz);
      expect(snap.statusLine, contains('Wi-Fi 6 GHz'));
      expect(snap.statusLine, contains('6175 MHz'));
      expect(snap.statusLine, contains('192.168.1.77'));
    });
  });

  group('EmbeddedServerCard mobile keep-awake, mDNS updates & live telemetry',
      () {
    late List<MethodCall> recordedChannelCalls;
    late List<MobileDeviceTelemetryDto> pushedTelemetry;
    late Map<String, Object> currentNativeTelemetry;
    late EmbeddedServerMobilePolicyDto activePolicy;

    setUp(() {
      recordedChannelCalls = <MethodCall>[];
      pushedTelemetry = <MobileDeviceTelemetryDto>[];
      activePolicy = const EmbeddedServerMobilePolicyDto(
        onlyWhileCharging: false,
        pauseBelowBatteryPct: 15,
      );
      currentNativeTelemetry = <String, Object>{
        'battery_percent': 92,
        'is_charging': true,
        'thermal_status_level': 0,
        'thermal_throttling': false,
        'transport_kind': 'ethernet',
        'wifi_frequency_mhz': 0,
        'link_downstream_mbps': 1000,
        'wake_lock_held': true,
        'low_latency_wifi_lock_held': false,
        'keep_screen_on': false,
        'dim_screen': false,
        'preferred_lan_ip': '192.168.50.14',
      };

      if (!RustLib.instance.initialized) {
        RustLib.initMock(api: _fakeRustApi);
      }
      _fakeRustApi.reset();

      EmbeddedServerFfiBindings.active = EmbeddedServerFfiBindings(
        isInitialized: () => true,
        generateMeshPairingUri: ({
          required String endpoint,
          required String token,
          required String nodeSlug,
          String? certFingerprintSha256,
        }) =>
            'flm-node://pair?endpoint=$endpoint&token=$token&name=$nodeSlug',
        pairMeshNodeUri: ({required String uri}) async => 'peer ($uri)',
        listPairedMeshNodes: () async => const <String>[],
        removePairedMeshNode: ({required String nodeSlugOrId}) async => true,
        setEmbeddedServerMobilePolicy: ({
          required EmbeddedServerMobilePolicyDto policy,
        }) async {
          activePolicy = policy;
          return policy;
        },
        updateEmbeddedServerMobileTelemetry: ({
          required MobileDeviceTelemetryDto telemetry,
        }) async {
          pushedTelemetry.add(telemetry);
          return evaluateMobileAdmissionDecision(activePolicy, telemetry);
        },
        getEmbeddedServerMobileAdmissionDecision: () async =>
            const MobileAdmissionDecision(admitted: true),
      );

      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
        const MethodChannel(EmbeddedServerConstants.serviceChannelName),
        (MethodCall call) async {
          recordedChannelCalls.add(call);
          if (call.method ==
              EmbeddedServerConstants.getClusterWorkerTelemetryMethod) {
            return Map<String, Object>.from(currentNativeTelemetry);
          }
          return true;
        },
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

    testWidgets(
        'MobileServingPolicyPanel preserves backward-compatible required-only constructor',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        MaterialApp(
          theme: AppTheme.dark(),
          home: Scaffold(
            body: MobileServingPolicyPanel(
              foregroundServiceLocks: true,
              enableLanMdnsDiscovery: true,
              minBatteryPercent: 15.0,
              admissionDecision: const MobileAdmissionDecision(admitted: true),
              onForegroundServiceChanged: (bool _) {},
              onMdnsChanged: (bool _) {},
              onBatteryFloorChanged: (double _) {},
            ),
          ),
        ),
      );
      expect(find.byKey(MobileServingPolicyPanel.panelKey), findsOneWidget);
      expect(
          find.byKey(MobileServingPolicyPanel.mdnsSwitchKey), findsOneWidget);
    });

    testWidgets(
        'syncs keep-awake/dim policy, updates mDNS live, polls every 15s only while running, and cleans up on stop & dispose',
        (WidgetTester tester) async {
      await tester.binding.setSurfaceSize(const Size(960, 1100));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      await tester.pumpWidget(
        MaterialApp(
          theme: AppTheme.dark(),
          home: const Scaffold(
            body: SingleChildScrollView(child: EmbeddedServerCard()),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Initial telemetry poll populates Ethernet link readout without advisory.
      expect(
        find.byKey(EmbeddedServerCard.workerLinkStatusRowKey),
        findsOneWidget,
      );
      expect(find.textContaining('Ethernet'), findsOneWidget);
      expect(find.textContaining('192.168.50.14'), findsOneWidget);
      expect(
        find.byKey(EmbeddedServerCard.workerLinkAdvisoryKey),
        findsNothing,
      );
      expect(pushedTelemetry, hasLength(1));
      expect(pushedTelemetry.single.batteryPct, 92);

      // No periodic polling fires while stopped.
      final int pollsWhileStopped = recordedChannelCalls
          .where(
            (MethodCall c) =>
                c.method ==
                EmbeddedServerConstants.getClusterWorkerTelemetryMethod,
          )
          .length;
      await tester.pump(const Duration(seconds: 30));
      expect(
        recordedChannelCalls
            .where(
              (MethodCall c) =>
                  c.method ==
                  EmbeddedServerConstants.getClusterWorkerTelemetryMethod,
            )
            .length,
        pollsWhileStopped,
      );

      // Enable Keep Screen Awake -> defaults Dim display to true.
      expect(find.byKey(EmbeddedServerCard.dimScreenSwitchKey), findsNothing);
      final Finder keepAwakeFinder =
          find.byKey(EmbeddedServerCard.keepScreenAwakeSwitchKey);
      await tester.ensureVisible(keepAwakeFinder);
      await tester.tap(keepAwakeFinder);
      await tester.pumpAndSettle();

      expect(find.byKey(EmbeddedServerCard.dimScreenSwitchKey), findsOneWidget);
      final MethodCall enableScreenCall = recordedChannelCalls.lastWhere(
        (MethodCall c) =>
            c.method ==
            EmbeddedServerConstants.setClusterWorkerScreenPolicyMethod,
      );
      expect(
        enableScreenCall.arguments,
        <String, Object>{'keepScreenOn': true, 'dimScreen': true},
      );

      // Start server -> passes enableMdns=true, keepScreenOn=true, dimScreen=true.
      final Finder serverToggle =
          find.byKey(EmbeddedServerCard.toggleSwitchKey);
      await tester.ensureVisible(serverToggle);
      await tester.tap(serverToggle);
      await tester.pumpAndSettle();

      final MethodCall startCall = recordedChannelCalls.lastWhere(
        (MethodCall c) =>
            c.method == EmbeddedServerConstants.startServerServiceMethod,
      );
      final Map<Object?, Object?> startArgs =
          startCall.arguments as Map<Object?, Object?>;
      expect(startArgs['enableMdns'], isTrue);
      expect(startArgs['keepScreenOn'], isTrue);
      expect(startArgs['dimScreen'], isTrue);

      // Toggle mDNS OFF while running -> calls updateServerForeground with enableMdns: false.
      final Finder mdnsFinder = find.byKey(EmbeddedServerCard.mdnsSwitchKey);
      await tester.ensureVisible(mdnsFinder);
      await tester.tap(mdnsFinder);
      await tester.pumpAndSettle();

      final MethodCall updateCall = recordedChannelCalls.lastWhere(
        (MethodCall c) =>
            c.method == EmbeddedServerConstants.updateServerForegroundMethod,
      );
      final Map<Object?, Object?> updateArgs =
          updateCall.arguments as Map<Object?, Object?>;
      expect(updateArgs['enableMdns'], isFalse);
      expect(updateArgs['foregroundServiceLocks'], isTrue);

      // Switch host telemetry to 2.4 GHz Wi-Fi + thermal throttling and advance 15s timer.
      currentNativeTelemetry = <String, Object>{
        'battery_percent': 64,
        'is_charging': true,
        'thermal_status_level': 4,
        'thermal_throttling': true,
        'transport_kind': 'wifi_24ghz',
        'wifi_frequency_mhz': 2437,
        'link_downstream_mbps': 72,
        'wake_lock_held': true,
        'low_latency_wifi_lock_held': true,
        'keep_screen_on': true,
        'dim_screen': true,
        'preferred_lan_ip': '192.168.1.44',
      };
      await tester.pump(const Duration(seconds: 15));
      await tester.pumpAndSettle();

      expect(find.textContaining('Wi-Fi 2.4 GHz'), findsOneWidget);
      expect(
        find.byKey(EmbeddedServerCard.workerLinkAdvisoryKey),
        findsOneWidget,
      );
      expect(
        find.text(
          '2.4 GHz Wi-Fi increases multi-device latency. Prefer 5/6 GHz Wi-Fi or USB-C Ethernet.',
        ),
        findsOneWidget,
      );
      expect(pushedTelemetry.last.batteryPct, 64);
      expect(pushedTelemetry.last.thermalThrottling, isTrue);

      // Stop server -> resets Keep Screen Awake to false and stops periodic timer.
      await tester.ensureVisible(serverToggle);
      await tester.tap(serverToggle);
      await tester.pumpAndSettle();

      final MethodCall stopScreenCall = recordedChannelCalls.lastWhere(
        (MethodCall c) =>
            c.method ==
            EmbeddedServerConstants.setClusterWorkerScreenPolicyMethod,
      );
      expect(
        stopScreenCall.arguments,
        <String, Object>{'keepScreenOn': false, 'dimScreen': false},
      );
      expect(find.byKey(EmbeddedServerCard.dimScreenSwitchKey), findsNothing);

      final int pollsAfterStop = recordedChannelCalls
          .where(
            (MethodCall c) =>
                c.method ==
                EmbeddedServerConstants.getClusterWorkerTelemetryMethod,
          )
          .length;
      await tester.pump(const Duration(seconds: 45));
      expect(
        recordedChannelCalls
            .where(
              (MethodCall c) =>
                  c.method ==
                  EmbeddedServerConstants.getClusterWorkerTelemetryMethod,
            )
            .length,
        pollsAfterStop,
      );

      // Turn Keep Screen Awake on again, then unmount -> dispose resets screen policy to false.
      await tester.ensureVisible(keepAwakeFinder);
      await tester.tap(keepAwakeFinder);
      await tester.pumpAndSettle();
      recordedChannelCalls.clear();

      await tester.pumpWidget(const MaterialApp(home: SizedBox.shrink()));
      await tester.pumpAndSettle();

      final Iterable<MethodCall> disposeResets = recordedChannelCalls.where(
        (MethodCall c) =>
            c.method ==
            EmbeddedServerConstants.setClusterWorkerScreenPolicyMethod,
      );
      expect(disposeResets, isNotEmpty);
      expect(
        disposeResets.last.arguments,
        <String, Object>{'keepScreenOn': false, 'dimScreen': false},
      );
    });

    testWidgets(
        'GPU pre-wake stays hidden for solo users, defaults false with peers, blocks unplugged/warm phones, and resets on stop & unpair',
        (WidgetTester tester) async {
      final List<String> livePeers = <String>[];
      final List<Map<String, Object?>> sentPolicyRpcs =
          <Map<String, Object?>>[];
      EmbeddedServerFfiBindings.active = EmbeddedServerFfiBindings(
        isInitialized: () => true,
        generateMeshPairingUri: ({
          required String endpoint,
          required String token,
          required String nodeSlug,
          String? certFingerprintSha256,
        }) =>
            'flm-node://pair?endpoint=$endpoint&token=$token&name=$nodeSlug',
        pairMeshNodeUri: ({required String uri}) async {
          const String entry = 'phone-01 (http://192.168.50.15:8080)';
          livePeers.add(entry);
          return entry;
        },
        listPairedMeshNodes: () async => List<String>.unmodifiable(livePeers),
        removePairedMeshNode: ({required String nodeSlugOrId}) async {
          livePeers.clear();
          return true;
        },
        setEmbeddedServerMobilePolicy: ({
          required EmbeddedServerMobilePolicyDto policy,
        }) async {
          activePolicy = policy;
          return policy;
        },
        updateEmbeddedServerMobileTelemetry: ({
          required MobileDeviceTelemetryDto telemetry,
        }) async =>
            evaluateMobileAdmissionDecision(activePolicy, telemetry),
        getEmbeddedServerMobileAdmissionDecision: () async =>
            const MobileAdmissionDecision(admitted: true),
      );

      await tester.binding.setSurfaceSize(const Size(960, 1200));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      await tester.pumpWidget(
        MaterialApp(
          theme: AppTheme.dark(),
          home: Scaffold(
            body: SingleChildScrollView(
              child: EmbeddedServerCard(
                onMobilePolicyRpcSent: sentPolicyRpcs.add,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // 1. Normal solo user (0 paired cluster peers): switch MUST NOT even appear!
      expect(find.byKey(EmbeddedServerCard.gpuPrewakeSwitchKey), findsNothing);
      expect(find.text('Keep GPU Warm Between Hops'), findsNothing);

      // 2. Pair a cluster peer -> switch appears, defaulted strictly to FALSE, with battery-aware subtitle.
      await tester.enterText(
        find.byKey(EmbeddedServerCard.meshPairingUriInputKey),
        'flm-node://pair?endpoint=http://192.168.50.15:8080/mcp&token=abc&name=phone-01',
      );
      await tester.ensureVisible(
        find.byKey(EmbeddedServerCard.pairMeshNodeButtonKey),
      );
      await tester.tap(find.byKey(EmbeddedServerCard.pairMeshNodeButtonKey));
      await tester.pumpAndSettle();

      final Finder prewakeFinder =
          find.byKey(EmbeddedServerCard.gpuPrewakeSwitchKey);
      expect(prewakeFinder, findsOneWidget);
      expect(
        find.text(
          'Reduces multi-device hop delay while charging (uses more power)',
        ),
        findsOneWidget,
      );
      expect(tester.widget<SwitchListTile>(prewakeFinder).value, isFalse);

      // 3. Opt in while plugged in & cool -> sends `gpuPrewake: true`, then stop resets to `false`.
      await tester.ensureVisible(EmbeddedServerCard.toggleSwitchKey.finder);
      await tester.tap(find.byKey(EmbeddedServerCard.toggleSwitchKey));
      await tester.pumpAndSettle();
      recordedChannelCalls.clear();

      await tester.ensureVisible(prewakeFinder);
      await tester.tap(prewakeFinder);
      await tester.pumpAndSettle();
      expect(tester.widget<SwitchListTile>(prewakeFinder).value, isTrue);
      final MethodCall optedInUpdate = recordedChannelCalls.firstWhere(
        (MethodCall c) =>
            c.method == EmbeddedServerConstants.updateMobileServingPolicyMethod,
      );
      expect(
        (optedInUpdate.arguments as Map<Object?, Object?>)['gpuPrewake'],
        isTrue,
      );
      expect(
        (sentPolicyRpcs.last['policy']
            as Map<String, Object?>)['gpu_prewake_opt_in'],
        isTrue,
      );

      // Stop server -> automatically disables GPU pre-wake and syncs `gpu_prewake_opt_in: false` to Rust!
      await tester
          .ensureVisible(find.byKey(EmbeddedServerCard.toggleSwitchKey));
      await tester.tap(find.byKey(EmbeddedServerCard.toggleSwitchKey));
      await tester.pumpAndSettle();
      expect(tester.widget<SwitchListTile>(prewakeFinder).value, isFalse);
      expect(
        (sentPolicyRpcs.last['policy']
            as Map<String, Object?>)['gpu_prewake_opt_in'],
        isFalse,
      );

      // 4. Opt in again, then unpair last peer -> hides switch and resets opt-in to false in Rust & UI!
      await tester.ensureVisible(prewakeFinder);
      await tester.tap(prewakeFinder);
      await tester.pumpAndSettle();
      expect(tester.widget<SwitchListTile>(prewakeFinder).value, isTrue);
      expect(
        (sentPolicyRpcs.last['policy']
            as Map<String, Object?>)['gpu_prewake_opt_in'],
        isTrue,
      );

      final Finder unpairBtn = find.byTooltip(
        EmbeddedServerConstants.unpairNodeTooltip,
      );
      await tester.ensureVisible(unpairBtn);
      await tester.tap(unpairBtn);
      await tester.pumpAndSettle();
      expect(find.byKey(EmbeddedServerCard.gpuPrewakeSwitchKey), findsNothing);
      expect(
        (sentPolicyRpcs.last['policy']
            as Map<String, Object?>)['gpu_prewake_opt_in'],
        isFalse,
      );

      await tester.enterText(
        find.byKey(EmbeddedServerCard.meshPairingUriInputKey),
        'flm-node://pair?endpoint=http://192.168.50.15:8080/mcp&token=abc&name=phone-01',
      );
      await tester.tap(find.byKey(EmbeddedServerCard.pairMeshNodeButtonKey));
      await tester.pumpAndSettle();
      expect(tester.widget<SwitchListTile>(prewakeFinder).value, isFalse);

      // 5. Pure policy check: blocks unplugged, solo, moderate thermal, and paused admission.
      const MobileDeviceTelemetryDto coolPlugged = MobileDeviceTelemetryDto(
        isCharging: true,
        batteryPct: 85,
        thermalStatusLevel: 1,
        thermalThrottling: false,
      );
      const MobileAdmissionDecision ok =
          MobileAdmissionDecision(admitted: true);
      expect(
        ClusterGpuPrewakePolicy.isPermitted(
          optIn: false,
          pairedPeerCount: 2,
          telemetry: coolPlugged,
          admissionDecision: ok,
        ),
        isFalse,
      );
      expect(
        ClusterGpuPrewakePolicy.isPermitted(
          optIn: true,
          pairedPeerCount: 0,
          telemetry: coolPlugged,
          admissionDecision: ok,
        ),
        isFalse,
      );
      expect(
        ClusterGpuPrewakePolicy.isPermitted(
          optIn: true,
          pairedPeerCount: 2,
          telemetry: const MobileDeviceTelemetryDto(
            isCharging: false,
            batteryPct: 100,
            thermalStatusLevel: 0,
          ),
          admissionDecision: ok,
        ),
        isFalse,
      );
      expect(
        ClusterGpuPrewakePolicy.isPermitted(
          optIn: true,
          pairedPeerCount: 2,
          telemetry: const MobileDeviceTelemetryDto(
            isCharging: true,
            batteryPct: 95,
            thermalStatusLevel: 2,
          ),
          admissionDecision: ok,
        ),
        isFalse,
      );
      expect(
        ClusterGpuPrewakePolicy.isPermitted(
          optIn: true,
          pairedPeerCount: 2,
          telemetry: coolPlugged,
          admissionDecision: ok,
        ),
        isTrue,
      );
    });
  });

  group('WebScreenWakeLockController battery-safe lifecycle', () {
    test(
        're-acquires on visibilitychange only while activeHoldCount > 0 and releases immediately at 0',
        () async {
      final _FakeWakeLockBackend backend = _FakeWakeLockBackend();
      final WebScreenWakeLockController controller =
          WebScreenWakeLockController(backend: backend);

      // Idle by default: zero requests and zero subscriptions.
      expect(controller.activeHoldCount, 0);
      expect(controller.isSentinelHeld, isFalse);
      expect(backend.requestCount, 0);
      backend.simulateVisibility(visible: false);
      backend.simulateVisibility(visible: true);
      expect(backend.requestCount, 0);

      // Acquire 2 overlapping leases -> single sentinel acquired.
      final ScreenWakeLockLease leaseA = await controller.acquire();
      final ScreenWakeLockLease leaseB = await controller.acquire();
      expect(controller.activeHoldCount, 2);
      expect(controller.isSentinelHeld, isTrue);
      expect(backend.requestCount, 1);

      // Browser drops sentinel when tab hides; re-acquires automatically when visible again.
      backend.simulateSystemDropAndHide();
      expect(controller.isSentinelHeld, isFalse);
      expect(controller.state, ScreenWakeLockState.deferredUntilVisible);
      backend.simulateVisibility(visible: true);
      await Future<void>.delayed(Duration.zero);
      expect(controller.isSentinelHeld, isTrue);
      expect(backend.requestCount, 2);

      // Release first lease (idempotent) -> still held for leaseB.
      await leaseA.release();
      await leaseA.release();
      expect(controller.activeHoldCount, 1);
      expect(controller.isSentinelHeld, isTrue);

      // Release last lease -> sentinel released IMMEDIATELY, visibility flips never re-acquire!
      await leaseB.release();
      expect(controller.activeHoldCount, 0);
      expect(controller.isSentinelHeld, isFalse);
      expect(controller.state, ScreenWakeLockState.idle);
      expect(backend.releaseCount, 1);
      backend.simulateVisibility(visible: false);
      backend.simulateVisibility(visible: true);
      await Future<void>.delayed(Duration.zero);
      expect(backend.requestCount, 2);
      expect(controller.isSentinelHeld, isFalse);
    });
  });
}

extension on Key {
  Finder get finder => find.byKey(this);
}

final class _FakeSentinel implements ScreenWakeLockSentinelHandle {
  _FakeSentinel(this._owner, this._onSystemRelease);

  final _FakeWakeLockBackend _owner;
  final VoidCallback _onSystemRelease;
  bool _released = false;

  @override
  bool get isReleased => _released;

  void dropBySystem() {
    if (_released) return;
    _released = true;
    _onSystemRelease();
  }

  @override
  Future<void> release() async {
    if (_released) return;
    _released = true;
    _owner.releaseCount += 1;
  }
}

final class _FakeWakeLockBackend implements ScreenWakeLockBackend {
  bool visible = true;
  int requestCount = 0;
  int releaseCount = 0;
  _FakeSentinel? latestSentinel;
  VoidCallback? _visibilityListener;

  @override
  bool get isSupported => true;

  @override
  bool get isDocumentVisible => visible;

  @override
  Future<ScreenWakeLockSentinelHandle?> requestScreenSentinel({
    required VoidCallback onReleasedBySystem,
  }) async {
    requestCount += 1;
    final _FakeSentinel sentinel = _FakeSentinel(this, onReleasedBySystem);
    latestSentinel = sentinel;
    return sentinel;
  }

  @override
  VoidCallback subscribeVisibilityChanges(VoidCallback onVisibilityChanged) {
    _visibilityListener = onVisibilityChanged;
    return () {
      _visibilityListener = null;
    };
  }

  void simulateSystemDropAndHide() {
    visible = false;
    latestSentinel?.dropBySystem();
    _visibilityListener?.call();
  }

  void simulateVisibility({required bool visible}) {
    this.visible = visible;
    _visibilityListener?.call();
  }
}
