import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../../core/constants/embedded_server_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../../../core/services/frb_chat_event_ffi_io.dart';
import '../../../../core/services/web_screen_wake_lock.dart';
import '../../../../rust/api/embedded_server.dart';
import '../../../../rust/frb_generated.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/embedded_server_models.dart';
import 'embedded_server_endpoints_panel.dart';
import 'embedded_server_mesh_section.dart';
import 'embedded_server_token_section.dart';
import 'mobile_serving_policy_panel.dart';

export '../../../../core/constants/embedded_server_constants.dart';
export '../../models/embedded_server_models.dart';
export 'embedded_server_endpoints_panel.dart';
export 'embedded_server_mesh_section.dart';
export 'embedded_server_token_section.dart';

/// Settings card enabling the Flutter Studio app to serve its active model & MCP tools to external agents.
class EmbeddedServerCard extends StatefulWidget {
  const EmbeddedServerCard({
    super.key,
    this.initialTelemetry,
    this.onMobilePolicyRpcSent,
  });

  final MobileDeviceTelemetryDto? initialTelemetry;
  final void Function(Map<String, Object?> payload)? onMobilePolicyRpcSent;

  static const String _rpcOpSetMobilePolicy =
      'set_embedded_server_mobile_policy';
  static const int _rpcThermalSevereStatus = 4;
  static const int _rpcThermalCriticalStatus = 5;
  static const int _rpcRetryAfterSeconds = 30;

  /// Builds the canonical Rust `handle_embedded_server_rpc_json` payload carrying `gpu_prewake_opt_in`.
  static Map<String, Object?> buildMobilePolicyRpcPayload({
    required EmbeddedServerMobilePolicyDto policy,
    required bool gpuPrewakeOptIn,
  }) =>
      <String, Object?>{
        'op': _rpcOpSetMobilePolicy,
        'policy': <String, Object?>{
          'min_battery_percent': policy.pauseBelowBatteryPct,
          'severe_thermal_status': policy.pauseOnThermalThrottling
              ? _rpcThermalSevereStatus
              : _rpcThermalCriticalStatus,
          'critical_thermal_status': _rpcThermalCriticalStatus,
          'retry_after_seconds': _rpcRetryAfterSeconds,
          'enable_mdns': policy.enableLanMdnsDiscovery,
          'gpu_prewake_opt_in': gpuPrewakeOptIn,
        },
      };

  static const Key cardKey = Key(EmbeddedServerConstants.cardKey);
  static const Key toggleSwitchKey =
      Key(EmbeddedServerConstants.toggleSwitchKey);
  static const Key portFieldKey = Key(EmbeddedServerConstants.portFieldKey);
  static const Key clientNameFieldKey =
      Key(EmbeddedServerConstants.clientNameFieldKey);
  static const Key quotaSpecFieldKey =
      Key(EmbeddedServerConstants.quotaSpecFieldKey);
  static const Key mintTokenButtonKey =
      Key(EmbeddedServerConstants.mintTokenButtonKey);
  static const Key mobilePolicyPanelKey =
      Key(EmbeddedServerConstants.mobilePolicyPanelKey);
  static const Key admissionBadgeKey =
      Key(EmbeddedServerConstants.admissionBadgeKey);
  static const Key foregroundServiceSwitchKey =
      Key(EmbeddedServerConstants.foregroundServiceSwitchKey);
  static const Key mdnsSwitchKey = Key(EmbeddedServerConstants.mdnsSwitchKey);
  static const Key keepScreenAwakeSwitchKey =
      Key(EmbeddedServerConstants.keepScreenAwakeSwitchKey);
  static const Key dimScreenSwitchKey =
      Key(EmbeddedServerConstants.dimScreenSwitchKey);
  static const Key gpuPrewakeSwitchKey =
      Key(EmbeddedServerConstants.gpuPrewakeSwitchKey);
  static const Key workerLinkStatusRowKey =
      Key(EmbeddedServerConstants.workerLinkStatusRowKey);
  static const Key workerLinkAdvisoryKey =
      Key(EmbeddedServerConstants.workerLinkAdvisoryKey);
  static const Key minBatterySliderKey =
      Key(EmbeddedServerConstants.minBatterySliderKey);
  static const Key meshPairingUriInputKey =
      Key(EmbeddedServerConstants.meshPairingUriInputKey);
  static const Key pairMeshNodeButtonKey =
      Key(EmbeddedServerConstants.pairMeshNodeButtonKey);
  static const Key copyMeshPairingUriButtonKey =
      Key(EmbeddedServerConstants.copyMeshPairingUriButtonKey);
  static const Key copyTokenSpecButtonKey =
      Key(EmbeddedServerConstants.copyTokenSpecButtonKey);
  static const Key tokenSpecContainerKey =
      Key(EmbeddedServerConstants.tokenSpecContainerKey);
  static const Key runningEndpointsContainerKey =
      Key(EmbeddedServerConstants.runningEndpointsContainerKey);

  static Key scopeKey(EmbeddedServerBindScope scope) =>
      Key(EmbeddedServerConstants.scopeKey(scope.name));

  static Key copyEnvSnippetKey(EmbeddedServerClientEnvKind kind) =>
      Key(EmbeddedServerConstants.copyEnvSnippetKey(kind.name));

  /// Ranks network interface names Ethernet-first (`0` = Ethernet, `1` = USB LAN,
  /// `2` = Wi-Fi / Apple `en*`, `3` = other LAN/mesh, `4` = cellular/VPN/virtual).
  static int rankInterfacePriority(String name) =>
      ClusterInterfaceRanker.rankInterfacePriority(name);

  /// Orders advertised LAN URLs with wired Ethernet first, then USB LAN, Wi-Fi, and other LAN.
  static List<String> rankAndFormatAdvertisedUrls({
    required int port,
    required Iterable<NetworkInterfaceAddressCandidate> candidates,
    String? preferredLanIp,
  }) =>
      ClusterInterfaceRanker.rankAndFormatAdvertisedUrls(
        port: port,
        candidates: candidates,
        preferredLanIp: preferredLanIp,
      );

  @override
  State<EmbeddedServerCard> createState() => _EmbeddedServerCardState();
}

class _EmbeddedServerCardState extends State<EmbeddedServerCard> {
  static const MethodChannel _serviceChannel = MethodChannel(
    EmbeddedServerConstants.serviceChannelName,
  );

  EmbeddedServerUiState _uiState = const EmbeddedServerStopped();
  EmbeddedServerBindScope _bindScope = EmbeddedServerBindScope.loopbackOnly;
  late final TextEditingController _portController;
  late final TextEditingController _clientNameController;
  late final TextEditingController _quotaSpecController;
  late final TextEditingController _meshPairingUriController;
  final List<String> _configuredKeySpecs = <String>[];
  final List<String> _pairedMeshNodes = <String>[];
  String? _lastGeneratedTokenSpec;
  String? _meshPairingError;
  String? _lastMintedRawToken;
  String _currentPairingUri = EmbeddedServerConstants.defaultPairingUri;
  bool _androidForegroundServiceLocks = true;
  bool _enableLanMdnsDiscovery = true;
  bool _keepScreenAwake = false;
  bool _dimScreenWhileAwake = true;
  bool _gpuPrewakeOptIn = false;
  double _minBatteryPercent = EmbeddedServerConstants.defaultMinBatteryPercent;
  int _pairingUriGeneration = 0;
  Timer? _telemetryPollTimer;
  ScreenWakeLockLease? _webWakeLockLease;
  MobileDeviceTelemetryDto? _mobileTelemetry;
  ClusterWorkerTelemetrySnapshot? _workerLinkSnapshot;
  MobileAdmissionDecision _mobileAdmissionDecision =
      const MobileAdmissionDecision(admitted: true);

  @override
  void initState() {
    super.initState();
    _mobileTelemetry = widget.initialTelemetry;
    _portController =
        TextEditingController(text: '${EmbeddedServerConstants.defaultPort}');
    _clientNameController =
        TextEditingController(text: EmbeddedServerConstants.defaultClientName);
    _quotaSpecController =
        TextEditingController(text: EmbeddedServerConstants.defaultQuotaSpec);
    _meshPairingUriController = TextEditingController();
    _portController.addListener(_refreshMeshPairingUri);
    _clientNameController.addListener(_refreshMeshPairingUri);
    _serviceChannel.setMethodCallHandler(_handleServiceChannelCallback);
    _refreshMeshPairingUri();
    _syncMobilePolicyAndTelemetry();
    if (!kIsWeb && widget.initialTelemetry == null) {
      unawaited(_pollClusterWorkerTelemetry());
    }
    _refreshStatus();
  }

  @override
  void dispose() {
    _stopTelemetryPolling();
    final ScreenWakeLockLease? webLease = _webWakeLockLease;
    _webWakeLockLease = null;
    if (webLease != null) {
      unawaited(webLease.release());
    }
    final bool hadGpuPrewake = _gpuPrewakeOptIn;
    if (_keepScreenAwake || hadGpuPrewake) {
      _keepScreenAwake = false;
      _gpuPrewakeOptIn = false;
      _resetScreenPolicyFireAndForget();
      if (hadGpuPrewake) {
        try {
          _dispatchRustMobilePolicyRpc(
            _currentMobilePolicy(),
            gpuPrewakeOptIn: false,
          );
        } on Object catch (err, stackTrace) {
          debugPrint(
            '[EmbeddedServerCard] GPU prewake dispose reset skipped: $err\n$stackTrace',
          );
        }
      }
    }
    _serviceChannel.setMethodCallHandler(null);
    _portController.removeListener(_refreshMeshPairingUri);
    _clientNameController.removeListener(_refreshMeshPairingUri);
    _portController.dispose();
    _clientNameController.dispose();
    _quotaSpecController.dispose();
    _meshPairingUriController.dispose();
    super.dispose();
  }

  String _currentMeshPairingUri() => _currentPairingUri;

  static String _primaryAdvertisedUrl(List<String> advertisedUrls, int port) {
    if (advertisedUrls.length > 1) {
      return advertisedUrls[1];
    }
    if (advertisedUrls.isNotEmpty) {
      return advertisedUrls.first;
    }
    return 'http://127.0.0.1:$port';
  }

  static String _buildPairingUriForBase({
    required String baseUrl,
    required String nodeSlug,
    required String? mintedToken,
  }) {
    final String mcpEndpoint = '$baseUrl/mcp';
    if (mintedToken != null && mintedToken.trim().isNotEmpty) {
      return generateClusterPairingUri(
        endpoint: mcpEndpoint,
        token: mintedToken,
        nodeSlug: nodeSlug,
      );
    }
    return 'flm-node://pair?endpoint=$mcpEndpoint&name=$nodeSlug&roles=routing,pipeline,mcp';
  }

  void _refreshMeshPairingUri() {
    final int generation = ++_pairingUriGeneration;
    final int port = int.tryParse(_portController.text.trim()) ??
        EmbeddedServerConstants.defaultPort;
    final String rawSlug = _clientNameController.text.trim().isEmpty
        ? EmbeddedServerConstants.defaultNodeSlug
        : _clientNameController.text.trim().replaceAll(' ', '_');
    final String? mintedToken = _lastMintedRawToken;

    if (_bindScope != EmbeddedServerBindScope.lanShared) {
      final String uri = _buildPairingUriForBase(
        baseUrl: 'http://127.0.0.1:$port',
        nodeSlug: rawSlug,
        mintedToken: mintedToken,
      );
      if (mounted && uri != _currentPairingUri) {
        setState(() => _currentPairingUri = uri);
      }
      return;
    }

    final EmbeddedServerUiState current = _uiState;
    if (current is EmbeddedServerRunning && current.advertisedUrls.isNotEmpty) {
      final String immediateBase =
          _primaryAdvertisedUrl(current.advertisedUrls, port);
      final String immediateUri = _buildPairingUriForBase(
        baseUrl: immediateBase,
        nodeSlug: rawSlug,
        mintedToken: mintedToken,
      );
      if (mounted && immediateUri != _currentPairingUri) {
        setState(() => _currentPairingUri = immediateUri);
      }
    }

    unawaited(_refreshLanPairingUri(generation, port, rawSlug, mintedToken));
  }

  Future<void> _refreshLanPairingUri(
    int generation,
    int port,
    String nodeSlug,
    String? mintedToken,
  ) async {
    final List<String> advertisedUrls = await _resolveAdvertisedUrls(port);
    if (!mounted ||
        generation != _pairingUriGeneration ||
        _bindScope != EmbeddedServerBindScope.lanShared) {
      return;
    }
    final String baseUrl = _primaryAdvertisedUrl(advertisedUrls, port);
    final String uri = _buildPairingUriForBase(
      baseUrl: baseUrl,
      nodeSlug: nodeSlug,
      mintedToken: mintedToken,
    );
    if (uri != _currentPairingUri) {
      setState(() => _currentPairingUri = uri);
    }
  }

  Future<void> _pairMeshNodeFromInput() async {
    final String raw = _meshPairingUriController.text.trim();
    try {
      final String summary = await pairMeshNodeUri(uri: raw);
      final List<String> persisted = await listPairedMeshNodes();
      if (!mounted) return;
      setState(() {
        _meshPairingError = null;
        _pairedMeshNodes
          ..clear()
          ..addAll(persisted.isNotEmpty ? persisted : <String>[summary]);
        _meshPairingUriController.clear();
      });
    } catch (err) {
      if (!mounted) return;
      setState(() {
        _meshPairingError = '$err';
      });
    }
  }

  Future<void> _unpairMeshNode(String nodeSummary) async {
    final String serverId = nodeSummary.split(' ').first;
    try {
      await removePairedMeshNode(nodeSlugOrId: serverId);
      final List<String> persisted = await listPairedMeshNodes();
      if (!mounted) return;
      final bool lostAllPeers = persisted.isEmpty && _gpuPrewakeOptIn;
      setState(() {
        _pairedMeshNodes
          ..clear()
          ..addAll(persisted);
        if (persisted.isEmpty) {
          _gpuPrewakeOptIn = false;
        }
      });
      if (lostAllPeers) {
        await _persistMobileServingPolicy(syncRunningForeground: true);
      }
    } on Object catch (err) {
      if (!mounted) return;
      setState(() {
        _meshPairingError = '$err';
      });
    }
  }

  Future<dynamic> _handleServiceChannelCallback(MethodCall call) async {
    if (call.method == EmbeddedServerConstants.stoppedFromNotificationMethod) {
      await _toggleServer(false);
    }
    return null;
  }

  bool get _isRustInitialized {
    try {
      return RustLib.instance.initialized;
    } catch (err, stackTrace) {
      debugPrint(
        '[EmbeddedServerCard] RustLib initialization check failed: $err\n$stackTrace',
      );
      return false;
    }
  }

  Future<List<String>> _resolveAdvertisedUrls(int port) async {
    if (kIsWeb || _bindScope != EmbeddedServerBindScope.lanShared) {
      return <String>['http://127.0.0.1:$port'];
    }
    try {
      final List<NetworkInterface> interfaces = await NetworkInterface.list(
        includeLoopback: false,
        type: InternetAddressType.any,
      );
      final List<NetworkInterfaceAddressCandidate> candidates =
          <NetworkInterfaceAddressCandidate>[];
      for (final NetworkInterface iface in interfaces) {
        for (final InternetAddress addr in iface.addresses) {
          candidates.add(
            NetworkInterfaceAddressCandidate(
              interfaceName: iface.name,
              address: addr.address,
              isIpv6: addr.type == InternetAddressType.IPv6,
              isLoopback: addr.isLoopback,
              isLinkLocal: addr.isLinkLocal,
            ),
          );
        }
      }
      return EmbeddedServerCard.rankAndFormatAdvertisedUrls(
        port: port,
        candidates: candidates,
        preferredLanIp: _workerLinkSnapshot?.preferredLanIp,
      );
    } catch (err, stackTrace) {
      debugPrint(
        '[EmbeddedServerCard] NetworkInterface discovery failed: $err\n$stackTrace',
      );
      return <String>['http://127.0.0.1:$port'];
    }
  }

  List<String> _buildEnvSnippets(List<String> advertisedUrls) {
    final String? mintedToken = _lastMintedRawToken;
    if (mintedToken == null || mintedToken.trim().isEmpty) {
      return const <String>[
        EmbeddedServerConstants.mintTokenRequiredForSnippetsPrompt,
      ];
    }
    final String primaryUrl = advertisedUrls.length > 1
        ? advertisedUrls[1]
        : (advertisedUrls.isNotEmpty
            ? advertisedUrls.first
            : 'http://127.0.0.1:${EmbeddedServerConstants.defaultPort}');
    return EmbeddedServerClientEnvKind.values
        .map(
          (EmbeddedServerClientEnvKind kind) => kind.buildExportSnippet(
            baseUrl: primaryUrl,
            apiKey: mintedToken,
          ),
        )
        .toList();
  }

  void _startTelemetryPolling() {
    _stopTelemetryPolling();
    if (kIsWeb) return;
    _telemetryPollTimer = Timer.periodic(
      EmbeddedServerConstants.telemetryPollInterval,
      (Timer _) {
        if (!mounted || _uiState is! EmbeddedServerRunning) {
          _stopTelemetryPolling();
          return;
        }
        unawaited(_pollClusterWorkerTelemetry());
      },
    );
  }

  void _stopTelemetryPolling() {
    _telemetryPollTimer?.cancel();
    _telemetryPollTimer = null;
  }

  void _resetScreenPolicyFireAndForget() {
    if (kIsWeb) return;
    _serviceChannel.invokeMethod<bool>(
      EmbeddedServerConstants.setClusterWorkerScreenPolicyMethod,
      const <String, Object>{
        EmbeddedServerConstants.argKeepScreenOn: false,
        EmbeddedServerConstants.argDimScreen: false,
      },
    ).then(
      (bool? _) {},
      onError: (Object err, StackTrace stackTrace) {
        debugPrint(
          '[EmbeddedServerCard] Screen policy dispose reset skipped: $err\n$stackTrace',
        );
      },
    );
  }

  Future<void> _setClusterScreenPolicy({
    required bool keepScreenOn,
    required bool dimScreen,
  }) async {
    if (kIsWeb) return;
    try {
      await _serviceChannel.invokeMethod<bool>(
        EmbeddedServerConstants.setClusterWorkerScreenPolicyMethod,
        <String, Object>{
          EmbeddedServerConstants.argKeepScreenOn: keepScreenOn,
          EmbeddedServerConstants.argDimScreen: keepScreenOn && dimScreen,
        },
      );
    } catch (err, stackTrace) {
      debugPrint(
        '[EmbeddedServerCard] Screen policy update skipped: $err\n$stackTrace',
      );
    }
  }

  bool get _effectiveGpuPrewake => ClusterGpuPrewakePolicy.isPermitted(
        optIn: _gpuPrewakeOptIn,
        pairedPeerCount: _pairedMeshNodes.length,
        telemetry: _mobileTelemetry,
        admissionDecision: _mobileAdmissionDecision,
      );

  Future<void> _syncWebWakeLock({required bool active}) async {
    if (!kIsWeb) return;
    if (active) {
      _webWakeLockLease ??= await WebScreenWakeLockController.shared.acquire();
      return;
    }
    final ScreenWakeLockLease? lease = _webWakeLockLease;
    _webWakeLockLease = null;
    if (lease != null) {
      await lease.release();
    }
  }

  Map<String, Object> _foregroundServiceArgs({
    required String bindUrl,
    required int port,
    bool includeGpuPrewake = false,
  }) =>
      <String, Object>{
        EmbeddedServerConstants.argBindUrl: bindUrl,
        EmbeddedServerConstants.argBindScope: _bindScope.name,
        EmbeddedServerConstants.argActiveSlots: 0,
        EmbeddedServerConstants.argPort: port,
        EmbeddedServerConstants.argEnableMdns: _enableLanMdnsDiscovery,
        EmbeddedServerConstants.argForegroundServiceLocks:
            _androidForegroundServiceLocks,
        EmbeddedServerConstants.argKeepScreenOn: _keepScreenAwake,
        EmbeddedServerConstants.argDimScreen:
            _keepScreenAwake && _dimScreenWhileAwake,
        if (includeGpuPrewake)
          EmbeddedServerConstants.argGpuPrewake: _effectiveGpuPrewake,
      };

  EmbeddedServerConfigDto _buildServerConfig(int port) =>
      EmbeddedServerConfigDto(
        host: _bindScope.hostIp,
        port: port,
        enableUnixSocket: true,
        unixSocketTrustLocalUser: true,
        namedApiKeySpecs: List<String>.unmodifiable(_configuredKeySpecs),
        corsOrigins: const <String>[],
      );

  Future<void> _updateRunningForegroundService() async {
    final EmbeddedServerUiState current = _uiState;
    if (kIsWeb || current is! EmbeddedServerRunning) return;
    final int port = int.tryParse(_portController.text.trim()) ??
        EmbeddedServerConstants.defaultPort;
    final String bindUrl =
        current.status.tcpBaseUrl ?? 'http://${_bindScope.hostIp}:$port';
    try {
      await _serviceChannel.invokeMethod<bool>(
        EmbeddedServerConstants.updateServerForegroundMethod,
        _foregroundServiceArgs(
          bindUrl: bindUrl,
          port: port,
          includeGpuPrewake: true,
        ),
      );
    } catch (err, stackTrace) {
      debugPrint(
        '[EmbeddedServerCard] Foreground service live update skipped: $err\n$stackTrace',
      );
    }
  }

  Future<void> _pollClusterWorkerTelemetry() async {
    if (kIsWeb || !mounted) return;
    Object? rawPayload;
    try {
      rawPayload = await _serviceChannel.invokeMethod<Object?>(
        EmbeddedServerConstants.getClusterWorkerTelemetryMethod,
      );
    } catch (err, stackTrace) {
      debugPrint(
        '[EmbeddedServerCard] Worker telemetry poll skipped: $err\n$stackTrace',
      );
      return;
    }
    if (!mounted) return;
    final ClusterWorkerTelemetrySnapshot? snapshot =
        ClusterWorkerTelemetrySnapshot.tryFromPlatformMap(rawPayload);
    if (snapshot == null) return;

    final String? priorIp = _workerLinkSnapshot?.preferredLanIp;
    final MobileDeviceTelemetryDto telemetryDto =
        snapshot.toMobileDeviceTelemetryDto();
    _mobileTelemetry = telemetryDto;
    if (_workerLinkSnapshot != snapshot) {
      setState(() => _workerLinkSnapshot = snapshot);
    }
    await _pushLiveMobileTelemetry(telemetryDto);
    if (mounted &&
        _bindScope == EmbeddedServerBindScope.lanShared &&
        snapshot.preferredLanIp.isNotEmpty &&
        snapshot.preferredLanIp != priorIp) {
      _refreshMeshPairingUri();
    }
  }

  EmbeddedServerMobilePolicyDto _currentMobilePolicy() =>
      EmbeddedServerMobilePolicyDto(
        foregroundServiceLocks: _androidForegroundServiceLocks,
        enableLanMdnsDiscovery: _enableLanMdnsDiscovery,
        minBatteryPercent: _minBatteryPercent.round(),
        pauseOnThermalSerious: true,
      );

  Future<void> _pushLiveMobileTelemetry(
    MobileDeviceTelemetryDto telemetry,
  ) async {
    final EmbeddedServerMobilePolicyDto policy = _currentMobilePolicy();
    if (!EmbeddedServerFfiBindings.isActiveOrRustInitialized) {
      if (!mounted) return;
      final MobileAdmissionDecision localDecision =
          evaluateMobileAdmissionDecision(policy, telemetry);
      if (localDecision.admitted != _mobileAdmissionDecision.admitted ||
          localDecision.reason != _mobileAdmissionDecision.reason) {
        setState(() => _mobileAdmissionDecision = localDecision);
      }
      return;
    }
    try {
      final MobileAdmissionDecision decision =
          await updateEmbeddedServerMobileTelemetry(telemetry: telemetry);
      if (!mounted) return;
      if (decision.admitted != _mobileAdmissionDecision.admitted ||
          decision.reason != _mobileAdmissionDecision.reason) {
        setState(() => _mobileAdmissionDecision = decision);
      }
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[EmbeddedServerCard] Live mobile telemetry push failed: $err\n$stackTrace',
      );
    }
  }

  Future<void> _notifyAndroidForegroundService({
    required bool running,
    required String bindUrl,
    required int port,
  }) async {
    try {
      if (running) {
        await _serviceChannel.invokeMethod<bool>(
          EmbeddedServerConstants.startServerServiceMethod,
          _foregroundServiceArgs(bindUrl: bindUrl, port: port),
        );
      } else {
        await _serviceChannel.invokeMethod<bool>(
          EmbeddedServerConstants.stopServerServiceMethod,
        );
      }
    } catch (err, stackTrace) {
      debugPrint(
        '[EmbeddedServerCard] Foreground service notification skipped: $err\n$stackTrace',
      );
    }
  }

  void _dispatchRustMobilePolicyRpc(
    EmbeddedServerMobilePolicyDto policy, {
    required bool gpuPrewakeOptIn,
  }) {
    final Map<String, Object?> payload =
        EmbeddedServerCard.buildMobilePolicyRpcPayload(
      policy: policy,
      gpuPrewakeOptIn: gpuPrewakeOptIn,
    );
    widget.onMobilePolicyRpcSent?.call(payload);
    if (!kIsWeb &&
        EmbeddedServerFfiBindings.active == null &&
        _isRustInitialized) {
      DynamicLibraryChatRuntimeService.instance
          .dispatchEmbeddedServerRpc(jsonEncode(payload));
    }
  }

  Future<void> _syncMobilePolicyAndTelemetry() async {
    final EmbeddedServerMobilePolicyDto policy = _currentMobilePolicy();
    final bool effectiveOptIn = _gpuPrewakeOptIn && _pairedMeshNodes.isNotEmpty;
    final MobileDeviceTelemetryDto? telemetry = _mobileTelemetry;
    if (!EmbeddedServerFfiBindings.isActiveOrRustInitialized) {
      if (telemetry != null && mounted) {
        final MobileAdmissionDecision localDecision =
            evaluateMobileAdmissionDecision(policy, telemetry);
        setState(() => _mobileAdmissionDecision = localDecision);
      }
      return;
    }
    try {
      _dispatchRustMobilePolicyRpc(policy, gpuPrewakeOptIn: effectiveOptIn);
      if (EmbeddedServerFfiBindings.active != null) {
        await setEmbeddedServerMobilePolicy(policy: policy);
      }
      MobileAdmissionDecision? pushedDecision;
      if (telemetry != null) {
        pushedDecision = await updateEmbeddedServerMobileTelemetry(
          telemetry: telemetry,
        );
      }
      final MobileAdmissionDecision queriedDecision =
          await getEmbeddedServerMobileAdmissionDecision();
      if (!mounted) return;
      setState(() {
        _mobileAdmissionDecision =
            (pushedDecision != null && queriedDecision == pushedDecision)
                ? pushedDecision
                : queriedDecision;
      });
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[EmbeddedServerCard] Mobile policy sync failed: $err\n$stackTrace',
      );
    }
  }

  Future<void> _persistMobileServingPolicy({
    bool syncRunningForeground = false,
  }) async {
    await _syncMobilePolicyAndTelemetry();
    try {
      await _serviceChannel.invokeMethod<bool>(
        EmbeddedServerConstants.updateMobileServingPolicyMethod,
        <String, Object>{
          EmbeddedServerConstants.argForegroundServiceLocks:
              _androidForegroundServiceLocks,
          EmbeddedServerConstants.argEnableLanMdnsDiscovery:
              _enableLanMdnsDiscovery,
          EmbeddedServerConstants.argEnableMdns: _enableLanMdnsDiscovery,
          EmbeddedServerConstants.argMinBatteryPercent:
              _minBatteryPercent.round(),
          EmbeddedServerConstants.argGpuPrewake: _effectiveGpuPrewake,
        },
      );
    } catch (err, stackTrace) {
      debugPrint(
        '[EmbeddedServerCard] Mobile policy channel update skipped: $err\n$stackTrace',
      );
    }
    if (syncRunningForeground) {
      await _updateRunningForegroundService();
    }
  }

  Future<void> _handleKeepScreenAwakeChanged(bool enabled) async {
    setState(() {
      _keepScreenAwake = enabled;
      if (enabled) {
        _dimScreenWhileAwake = true;
      }
    });
    await _setClusterScreenPolicy(
      keepScreenOn: _keepScreenAwake,
      dimScreen: _dimScreenWhileAwake,
    );
    if (_uiState is EmbeddedServerRunning) {
      await _syncWebWakeLock(active: _keepScreenAwake);
    }
    await _updateRunningForegroundService();
  }

  Future<void> _handleDimScreenChanged(bool dim) async {
    setState(() => _dimScreenWhileAwake = dim);
    await _setClusterScreenPolicy(
      keepScreenOn: _keepScreenAwake,
      dimScreen: _dimScreenWhileAwake,
    );
    if (_uiState is EmbeddedServerRunning) {
      await _syncWebWakeLock(active: _keepScreenAwake);
    }
    await _updateRunningForegroundService();
  }

  Future<void> _handleGpuPrewakeChanged(bool enabled) async {
    final bool nextOptIn = enabled && _pairedMeshNodes.isNotEmpty;
    setState(() => _gpuPrewakeOptIn = nextOptIn);
    await _persistMobileServingPolicy(syncRunningForeground: true);
  }

  Future<void> _refreshStatus() async {
    if (!EmbeddedServerFfiBindings.isActiveOrRustInitialized) return;
    try {
      final List<String> pairedNodes = await listPairedMeshNodes();
      if (mounted) {
        final bool lostAllPeers = pairedNodes.isEmpty && _gpuPrewakeOptIn;
        setState(() {
          _pairedMeshNodes
            ..clear()
            ..addAll(pairedNodes);
          if (pairedNodes.isEmpty) {
            _gpuPrewakeOptIn = false;
          }
        });
        if (lostAllPeers) {
          await _persistMobileServingPolicy(syncRunningForeground: true);
        }
      }
      if (!_isRustInitialized) return;
      final EmbeddedServerStatusDto status = await getEmbeddedServerStatus();
      final int port = int.tryParse(_portController.text.trim()) ??
          EmbeddedServerConstants.defaultPort;
      final List<String> advertisedUrls = await _resolveAdvertisedUrls(port);
      final List<String> envSnippets = _buildEnvSnippets(advertisedUrls);
      if (!mounted) return;
      setState(() {
        _uiState = status.running
            ? EmbeddedServerRunning(
                status: status,
                advertisedUrls: advertisedUrls,
                envSnippets: envSnippets,
              )
            : const EmbeddedServerStopped();
      });
      if (status.running) {
        _startTelemetryPolling();
      } else {
        _stopTelemetryPolling();
      }
    } catch (err, stackTrace) {
      debugPrint(
        '[EmbeddedServerCard] Failed to refresh embedded server status: $err\n$stackTrace',
      );
    }
  }

  int get _configuredPort =>
      int.tryParse(_portController.text.trim()) ??
      EmbeddedServerConstants.defaultPort;

  void _setStoppedError(String message) {
    if (!mounted) return;
    setState(() => _uiState = EmbeddedServerStopped(errorMessage: message));
  }

  bool _requireRustInitialized() {
    if (_isRustInitialized) return true;
    _setStoppedError('Native Rust runtime is not initialized');
    return false;
  }

  Future<void> _toggleServer(bool enable) async {
    if (!mounted) return;
    _stopTelemetryPolling();
    setState(() {
      _uiState = const EmbeddedServerTransitioning();
    });
    final int port = _configuredPort;

    if (!enable) {
      final bool wasKeepingScreenAwake = _keepScreenAwake;
      final bool wasGpuPrewakeOptIn = _gpuPrewakeOptIn;
      _keepScreenAwake = false;
      _dimScreenWhileAwake = true;
      _gpuPrewakeOptIn = false;
      await _syncWebWakeLock(active: false);
      if (_isRustInitialized) {
        try {
          await stopEmbeddedServer();
        } catch (err, stackTrace) {
          debugPrint(
            '[EmbeddedServerCard] Failed to stop embedded server: $err\n$stackTrace',
          );
        }
      }
      if (wasKeepingScreenAwake) {
        await _setClusterScreenPolicy(keepScreenOn: false, dimScreen: false);
      }
      if (wasGpuPrewakeOptIn) {
        await _persistMobileServingPolicy();
      }
      await _notifyAndroidForegroundService(
        running: false,
        bindUrl: 'http://${_bindScope.hostIp}:$port',
        port: port,
      );
      if (!mounted) return;
      setState(() {
        _keepScreenAwake = false;
        _dimScreenWhileAwake = true;
        _gpuPrewakeOptIn = false;
        _uiState = const EmbeddedServerStopped();
      });
      return;
    }

    if (!_requireRustInitialized()) return;

    final List<String> advertisedUrls = await _resolveAdvertisedUrls(port);
    final List<String> envSnippets = _buildEnvSnippets(advertisedUrls);

    try {
      final EmbeddedServerStatusDto status = await startEmbeddedServer(
        config: _buildServerConfig(port),
      );
      if (status.running) {
        await _notifyAndroidForegroundService(
          running: true,
          bindUrl: status.tcpBaseUrl ?? 'http://${_bindScope.hostIp}:$port',
          port: port,
        );
      }
      if (!mounted) return;
      setState(() {
        _uiState = status.running
            ? EmbeddedServerRunning(
                status: status,
                advertisedUrls: advertisedUrls,
                envSnippets: envSnippets,
              )
            : const EmbeddedServerStopped();
      });
      if (status.running) {
        if (_gpuPrewakeOptIn) {
          await _syncMobilePolicyAndTelemetry();
        }
        if (_keepScreenAwake) {
          await _syncWebWakeLock(active: true);
        }
        if (widget.initialTelemetry == null) {
          unawaited(_pollClusterWorkerTelemetry());
        }
        _startTelemetryPolling();
      }
    } catch (err, stackTrace) {
      debugPrint(
        '[EmbeddedServerCard] startEmbeddedServer failed: $err\n$stackTrace',
      );
      _setStoppedError('$err');
    }
  }

  Future<void> _mintClientToken() async {
    if (!_requireRustInitialized()) return;
    final String rawName = _clientNameController.text.trim();
    final String clientName =
        rawName.isEmpty ? EmbeddedServerConstants.defaultClientName : rawName;
    final String quotaSpec = _quotaSpecController.text.trim();
    final BigInt seed = BigInt.from(DateTime.now().microsecondsSinceEpoch);

    try {
      final NamedApiKeyDto keyDto = await generateNamedApiKey(
        clientName: clientName,
        seed: seed,
      );
      final String rawSecret = keyDto.secret;
      final String fullSpec =
          quotaSpec.isEmpty ? keyDto.spec : '${keyDto.spec}:$quotaSpec';
      if (!mounted) return;
      final bool wasRunning = _uiState is EmbeddedServerRunning;
      setState(() {
        _configuredKeySpecs.add(fullSpec);
        _lastGeneratedTokenSpec = fullSpec;
        _lastMintedRawToken = rawSecret;
      });
      if (wasRunning) {
        final int port = _configuredPort;
        final EmbeddedServerStatusDto refreshedStatus =
            await startEmbeddedServer(config: _buildServerConfig(port));
        if (refreshedStatus.running && _gpuPrewakeOptIn) {
          await _syncMobilePolicyAndTelemetry();
        }
        final List<String> advertisedUrls = await _resolveAdvertisedUrls(port);
        if (!mounted) return;
        setState(() {
          _uiState = refreshedStatus.running
              ? EmbeddedServerRunning(
                  status: refreshedStatus,
                  advertisedUrls: advertisedUrls,
                  envSnippets: _buildEnvSnippets(advertisedUrls),
                )
              : const EmbeddedServerStopped();
        });
      }
      _refreshMeshPairingUri();
    } catch (err, stackTrace) {
      debugPrint(
        '[EmbeddedServerCard] Failed to generate named API key via FFI: $err\n$stackTrace',
      );
      _setStoppedError('$err');
    }
  }

  Widget _buildHeaderRow(ThemeData theme, bool isRunning) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth < 440;
        final String title = isCompact
            ? EmbeddedServerConstants.cardTitleCompact
            : EmbeddedServerConstants.cardTitle;
        return Row(
          children: <Widget>[
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.remoteServer,
              fallbackIcon: Icons.dns_rounded,
              size: LayoutConstants.iconSizeMedium,
              color: isRunning
                  ? theme.colorScheme.primary
                  : theme.colorScheme.onSurfaceVariant,
              isHighlighted: isRunning,
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Text(
                title,
                style: theme.textTheme.titleMedium?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
            ),
            Switch(
              key: EmbeddedServerCard.toggleSwitchKey,
              value: isRunning,
              onChanged: _uiState is EmbeddedServerTransitioning
                  ? null
                  : _toggleServer,
            ),
          ],
        );
      },
    );
  }

  Widget _buildBindScopeWrap(ThemeData theme) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.heartbeatBreakpoint;
        return Wrap(
          spacing: isCompact
              ? LayoutConstants.spacingTiny
              : LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingSmall,
          children: EmbeddedServerBindScope.values.map((
            EmbeddedServerBindScope scope,
          ) {
            final bool selected = scope == _bindScope;
            return ChoiceChip(
              key: EmbeddedServerCard.scopeKey(scope),
              visualDensity: isCompact ? VisualDensity.compact : null,
              materialTapTargetSize:
                  isCompact ? MaterialTapTargetSize.shrinkWrap : null,
              padding: isCompact
                  ? const EdgeInsets.symmetric(
                      horizontal: LayoutConstants.spacingTiny,
                    )
                  : null,
              labelPadding: isCompact
                  ? const EdgeInsets.symmetric(
                      horizontal: LayoutConstants.spacingMicro,
                    )
                  : null,
              showCheckmark: !isCompact,
              avatar: isCompact
                  ? null
                  : Icon(scope.icon, size: LayoutConstants.iconSizeSmall),
              label: Text(
                scope.label,
                style: isCompact
                    ? theme.textTheme.labelSmall?.copyWith(
                        fontSize: LayoutConstants.fontSizeCaption,
                      )
                    : null,
              ),
              tooltip: scope.description,
              selected: selected,
              onSelected: _uiState is EmbeddedServerRunning
                  ? null
                  : (bool val) {
                      if (val) {
                        setState(() => _bindScope = scope);
                        _refreshMeshPairingUri();
                      }
                    },
            );
          }).toList(),
        );
      },
    );
  }

  Widget _buildStateFooter(ThemeData theme) {
    return switch (_uiState) {
      EmbeddedServerStopped(:final String? errorMessage) => errorMessage == null
          ? const SizedBox.shrink()
          : Padding(
              padding: const EdgeInsets.only(top: LayoutConstants.spacingSmall),
              child: Text(
                errorMessage,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.error,
                ),
              ),
            ),
      EmbeddedServerTransitioning() => const Padding(
          padding: EdgeInsets.only(top: LayoutConstants.spacingSmall),
          child: LinearProgressIndicator(),
        ),
      EmbeddedServerRunning(
        :final EmbeddedServerStatusDto status,
        :final List<String> advertisedUrls,
        :final List<String> envSnippets,
      ) =>
        EmbeddedServerEndpointsPanel(
          status: status,
          advertisedUrls: advertisedUrls,
          envSnippets: envSnippets,
        ),
    };
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isRunning = switch (_uiState) {
      EmbeddedServerRunning() => true,
      EmbeddedServerStopped() || EmbeddedServerTransitioning() => false,
    };

    return Card(
      key: EmbeddedServerCard.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _buildHeaderRow(theme, isRunning),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Text(
              EmbeddedServerConstants.cardSubtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            _buildBindScopeWrap(theme),
            const SizedBox(height: LayoutConstants.spacingSmall),
            EmbeddedServerTokenSection(
              portController: _portController,
              clientNameController: _clientNameController,
              quotaSpecController: _quotaSpecController,
              onMintToken: _mintClientToken,
              lastGeneratedTokenSpec: _lastGeneratedTokenSpec,
              isPortEnabled: _uiState is! EmbeddedServerRunning,
            ),
            if (!kIsWeb) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingMedium),
              MobileServingPolicyPanel(
                foregroundServiceLocks: _androidForegroundServiceLocks,
                enableLanMdnsDiscovery: _enableLanMdnsDiscovery,
                minBatteryPercent: _minBatteryPercent,
                admissionDecision: _mobileAdmissionDecision,
                keepScreenAwake: _keepScreenAwake,
                dimScreenWhileAwake: _dimScreenWhileAwake,
                gpuPrewakeOptIn: _gpuPrewakeOptIn,
                hasPairedClusterPeers: _pairedMeshNodes.isNotEmpty,
                linkSnapshot: _workerLinkSnapshot,
                onForegroundServiceChanged: (bool val) {
                  setState(() => _androidForegroundServiceLocks = val);
                  unawaited(
                    _persistMobileServingPolicy(syncRunningForeground: true),
                  );
                },
                onMdnsChanged: (bool val) {
                  setState(() => _enableLanMdnsDiscovery = val);
                  unawaited(
                    _persistMobileServingPolicy(syncRunningForeground: true),
                  );
                },
                onKeepScreenAwakeChanged: (bool val) {
                  unawaited(_handleKeepScreenAwakeChanged(val));
                },
                onDimScreenChanged: (bool val) {
                  unawaited(_handleDimScreenChanged(val));
                },
                onGpuPrewakeChanged: (bool val) {
                  unawaited(_handleGpuPrewakeChanged(val));
                },
                onBatteryFloorChanged: (double val) {
                  setState(() => _minBatteryPercent = val);
                  unawaited(_persistMobileServingPolicy());
                },
              ),
            ],
            EmbeddedServerMeshSection(
              currentPairingUri: _currentMeshPairingUri(),
              meshPairingUriController: _meshPairingUriController,
              onPairNode: _pairMeshNodeFromInput,
              onUnpairNode: _unpairMeshNode,
              meshPairingError: _meshPairingError,
              pairedMeshNodes: _pairedMeshNodes,
            ),
            _buildStateFooter(theme),
          ],
        ),
      ),
    );
  }
}
