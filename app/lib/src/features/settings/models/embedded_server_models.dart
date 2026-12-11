import 'package:flutter/material.dart';

import '../../../core/constants/embedded_server_constants.dart';
import '../../../rust/api/embedded_server.dart';

/// Enhanced enum describing the bind scope of the embedded inference & MCP server.
enum EmbeddedServerBindScope {
  loopbackOnly(
    hostIp: '127.0.0.1',
    label: 'Loopback (127.0.0.1)',
    icon: Icons.lock_outline_rounded,
    description: 'Accessible only to local apps & agents on this device',
  ),
  lanShared(
    hostIp: '0.0.0.0',
    label: 'LAN / Peer Mesh (0.0.0.0)',
    icon: Icons.wifi_tethering_rounded,
    description:
        'Accessible to peer devices on your local network (requires token)',
  );

  const EmbeddedServerBindScope({
    required this.hostIp,
    required this.label,
    required this.icon,
    required this.description,
  });

  final String hostIp;
  final String label;
  final IconData icon;
  final String description;
}

/// Enhanced enum for 1-click environment variable snippets.
enum EmbeddedServerClientEnvKind {
  anthropic(
    label: 'Claude Code / Anthropic SDK',
    envKeyBaseUrl: 'ANTHROPIC_BASE_URL',
    envKeyToken: 'ANTHROPIC_API_KEY',
  ),
  openai(
    label: 'OpenAI SDK / Codex / Cursor',
    envKeyBaseUrl: 'OPENAI_BASE_URL',
    envKeyToken: 'OPENAI_API_KEY',
  ),
  ollama(
    label: 'Ollama CLI / Local Clients',
    envKeyBaseUrl: 'OLLAMA_HOST',
    envKeyToken: 'FLM_API_KEY',
  ),
  mcp(
    label: 'Claude Code / Cursor MCP Server (/mcp)',
    envKeyBaseUrl: 'FLM_MCP_URL',
    envKeyToken: 'FLM_API_KEY',
  );

  const EmbeddedServerClientEnvKind({
    required this.label,
    required this.envKeyBaseUrl,
    required this.envKeyToken,
  });

  final String label;
  final String envKeyBaseUrl;
  final String envKeyToken;

  String buildExportSnippet({
    required String baseUrl,
    required String apiKey,
  }) {
    switch (this) {
      case EmbeddedServerClientEnvKind.anthropic:
        return 'export $envKeyBaseUrl=$baseUrl $envKeyToken=$apiKey';
      case EmbeddedServerClientEnvKind.openai:
        return 'export $envKeyBaseUrl=$baseUrl/v1 $envKeyToken=$apiKey';
      case EmbeddedServerClientEnvKind.ollama:
        return 'export $envKeyBaseUrl=$baseUrl $envKeyToken=$apiKey';
      case EmbeddedServerClientEnvKind.mcp:
        return 'claude mcp add --transport http ferrislm "$baseUrl/mcp" --header "Authorization: Bearer $apiKey"';
    }
  }
}

/// Sealed class hierarchy representing the embedded server UI state.
@immutable
sealed class EmbeddedServerUiState {
  const EmbeddedServerUiState();
}

final class EmbeddedServerStopped extends EmbeddedServerUiState {
  const EmbeddedServerStopped({this.errorMessage});
  final String? errorMessage;
}

final class EmbeddedServerTransitioning extends EmbeddedServerUiState {
  const EmbeddedServerTransitioning();
}

final class EmbeddedServerRunning extends EmbeddedServerUiState {
  const EmbeddedServerRunning({
    required this.status,
    required this.advertisedUrls,
    required this.envSnippets,
  });
  final EmbeddedServerStatusDto status;
  final List<String> advertisedUrls;
  final List<String> envSnippets;
}

/// Active physical network transport classification for a mobile cluster worker.
enum ClusterLinkTransport {
  ethernet(
    wireValue: 'ethernet',
    label: 'Ethernet',
    icon: Icons.settings_ethernet_rounded,
    isWired: true,
    isSuboptimalForSharding: false,
  ),
  usb(
    wireValue: 'usb',
    label: 'USB Link',
    icon: Icons.usb_rounded,
    isWired: true,
    isSuboptimalForSharding: false,
  ),
  wifi6Ghz(
    wireValue: 'wifi_6ghz',
    label: 'Wi-Fi 6 GHz',
    icon: Icons.wifi_rounded,
    isWired: false,
    isSuboptimalForSharding: false,
  ),
  wifi5Ghz(
    wireValue: 'wifi_5ghz',
    label: 'Wi-Fi 5 GHz',
    icon: Icons.wifi_rounded,
    isWired: false,
    isSuboptimalForSharding: false,
  ),
  wifi24Ghz(
    wireValue: 'wifi_24ghz',
    label: 'Wi-Fi 2.4 GHz',
    icon: Icons.wifi_2_bar_rounded,
    isWired: false,
    isSuboptimalForSharding: true,
    advisoryCaption:
        '2.4 GHz Wi-Fi increases multi-device latency. Prefer 5/6 GHz Wi-Fi or USB-C Ethernet.',
  ),
  wifi(
    wireValue: 'wifi',
    label: 'Wi-Fi',
    icon: Icons.wifi_rounded,
    isWired: false,
    isSuboptimalForSharding: false,
  ),
  cellular(
    wireValue: 'cellular',
    label: 'Cellular',
    icon: Icons.signal_cellular_alt_rounded,
    isWired: false,
    isSuboptimalForSharding: true,
    advisoryCaption:
        'Cellular increases multi-device latency. Prefer 5/6 GHz Wi-Fi or USB-C Ethernet.',
  ),
  none(
    wireValue: 'none',
    label: 'Offline',
    icon: Icons.wifi_off_rounded,
    isWired: false,
    isSuboptimalForSharding: false,
  );

  const ClusterLinkTransport({
    required this.wireValue,
    required this.label,
    required this.icon,
    required this.isWired,
    required this.isSuboptimalForSharding,
    this.advisoryCaption,
  });

  final String wireValue;
  final String label;
  final IconData icon;
  final bool isWired;
  final bool isSuboptimalForSharding;
  final String? advisoryCaption;

  bool get isActive => this != ClusterLinkTransport.none;

  static ClusterLinkTransport fromWire(String? raw) {
    if (raw == null) return ClusterLinkTransport.none;
    final String normalized = raw.trim().toLowerCase();
    for (final ClusterLinkTransport candidate in ClusterLinkTransport.values) {
      if (candidate.wireValue == normalized) {
        return candidate;
      }
    }
    return ClusterLinkTransport.none;
  }
}

/// Candidate network interface address used for deterministic Ethernet-first URL ranking.
@immutable
class NetworkInterfaceAddressCandidate {
  const NetworkInterfaceAddressCandidate({
    required this.interfaceName,
    required this.address,
    this.isIpv6 = false,
    this.isLoopback = false,
    this.isLinkLocal = false,
  });

  final String interfaceName;
  final String address;
  final bool isIpv6;
  final bool isLoopback;
  final bool isLinkLocal;
}

/// Pure Ethernet-first interface ranker and advertised URL formatter for cluster workers.
@immutable
abstract final class ClusterInterfaceRanker {
  static const List<String> _ethernetPrefixes = <String>[
    'eth',
    'enx',
    'eno',
    'enp',
    'ens',
  ];
  static const List<String> _usbPrefixes = <String>['usb', 'rndis', 'ncm'];
  static const List<String> _wifiPrefixes = <String>['wlan', 'wlp', 'wl', 'en'];
  static const List<String> _tunnelPrefixes = <String>['tun', 'utun'];
  static const List<String> _excludedPrefixes = <String>[
    'rmnet',
    'ccmni',
    'pdp_ip',
    'docker',
    'veth',
    'virbr',
    'br-',
    'dummy',
  ];

  static bool _hasAnyPrefix(String lower, List<String> prefixes) {
    for (final String prefix in prefixes) {
      if (lower.startsWith(prefix)) return true;
    }
    return false;
  }

  /// Priority `0` = Ethernet (`eth*`, `enx*`, `eno*`, `enp*`, `ens*`),
  /// `1` = USB LAN (`usb*`, `rndis*`, `ncm*`),
  /// `2` = Wi-Fi / Apple `en*` (`wlan*`, `wlp*`, `wl*`, `en*`),
  /// `3` = other non-loopback non-virtual LAN/mesh (`tailscale*`, `wg*`, `bridge*`),
  /// `4` = cellular, VPN tunnel, loopback, and virtual bridge interfaces.
  static int rankInterfacePriority(String name) {
    final String lower = name.trim().toLowerCase();
    if (lower.isEmpty || lower == 'lo' || lower == 'lo0') {
      return EmbeddedServerConstants.interfacePriorityDeprioritized;
    }
    if (_hasAnyPrefix(lower, _ethernetPrefixes)) {
      return EmbeddedServerConstants.interfacePriorityEthernet;
    }
    if (_hasAnyPrefix(lower, _usbPrefixes)) {
      return EmbeddedServerConstants.interfacePriorityUsb;
    }
    if (_hasAnyPrefix(lower, _wifiPrefixes)) {
      return EmbeddedServerConstants.interfacePriorityWifi;
    }
    if (_hasAnyPrefix(lower, _tunnelPrefixes) ||
        _hasAnyPrefix(lower, _excludedPrefixes)) {
      return EmbeddedServerConstants.interfacePriorityDeprioritized;
    }
    return EmbeddedServerConstants.interfacePriorityOther;
  }

  /// Formats advertised URLs starting with loopback, followed strictly by
  /// wired Ethernet, USB LAN, Wi-Fi, other LAN/mesh links, and VPN tunnels,
  /// excluding cellular (`rmnet*`, `pdp_ip*`) and container bridge interfaces.
  static List<String> rankAndFormatAdvertisedUrls({
    required int port,
    required Iterable<NetworkInterfaceAddressCandidate> candidates,
    String? preferredLanIp,
  }) {
    final List<String> urls = <String>['http://127.0.0.1:$port'];
    final String preferred = (preferredLanIp ?? '').trim();
    final List<({int priority, int preferredRank, int familyRank, String url})>
        ranked =
        <({int priority, int preferredRank, int familyRank, String url})>[];

    for (final NetworkInterfaceAddressCandidate item in candidates) {
      if (item.isLoopback || item.isLinkLocal) continue;
      final String lower = item.interfaceName.trim().toLowerCase();
      if (lower.isEmpty ||
          lower == 'lo' ||
          lower == 'lo0' ||
          _hasAnyPrefix(lower, _excludedPrefixes)) {
        continue;
      }
      final String formatted = item.isIpv6
          ? 'http://[${item.address}]:$port'
          : 'http://${item.address}:$port';
      ranked.add((
        priority: rankInterfacePriority(lower),
        preferredRank:
            (preferred.isNotEmpty && item.address == preferred) ? 0 : 1,
        familyRank: item.isIpv6 ? 1 : 0,
        url: formatted,
      ));
    }

    ranked.sort((a, b) {
      final int byPriority = a.priority.compareTo(b.priority);
      if (byPriority != 0) return byPriority;
      final int byPreferred = a.preferredRank.compareTo(b.preferredRank);
      if (byPreferred != 0) return byPreferred;
      return a.familyRank.compareTo(b.familyRank);
    });

    for (final ({
      int priority,
      int preferredRank,
      int familyRank,
      String url,
    }) entry in ranked) {
      if (!urls.contains(entry.url)) {
        urls.add(entry.url);
      }
    }
    return urls;
  }
}

/// Live power, thermal, OS lock, and network transport telemetry reported by a mobile host.
@immutable
class ClusterWorkerTelemetrySnapshot {
  const ClusterWorkerTelemetrySnapshot({
    required this.batteryPercent,
    required this.isCharging,
    required this.thermalStatusLevel,
    required this.thermalThrottling,
    required this.transport,
    this.freeStorageBytes =
        EmbeddedServerConstants.defaultFreeStorageBytesFallback,
    this.wifiFrequencyMhz = 0,
    this.linkDownstreamMbps = 0,
    this.wakeLockHeld = false,
    this.lowLatencyWifiLockHeld = false,
    this.keepScreenOn = false,
    this.dimScreen = false,
    this.preferredLanIp = '',
  });

  final int batteryPercent;
  final bool isCharging;
  final int thermalStatusLevel;
  final bool thermalThrottling;
  final int freeStorageBytes;
  final ClusterLinkTransport transport;
  final int wifiFrequencyMhz;
  final int linkDownstreamMbps;
  final bool wakeLockHeld;
  final bool lowLatencyWifiLockHeld;
  final bool keepScreenOn;
  final bool dimScreen;
  final String preferredLanIp;

  /// Concise plain-English status line formatted for tabular-figure readout.
  String get statusLine {
    final List<String> segments = <String>[transport.label];
    if (wifiFrequencyMhz > 0 && !transport.isWired) {
      segments.add('$wifiFrequencyMhz MHz');
    }
    if (linkDownstreamMbps > 0) {
      segments.add('$linkDownstreamMbps Mbps');
    }
    if (preferredLanIp.isNotEmpty) {
      segments.add(preferredLanIp);
    }
    return segments.join(' · ');
  }

  /// Battery readout string with tabular-friendly percentage.
  String get batteryReadout =>
      isCharging ? '$batteryPercent% charging' : '$batteryPercent%';

  MobileDeviceTelemetryDto toMobileDeviceTelemetryDto() {
    return MobileDeviceTelemetryDto(
      isCharging: isCharging,
      batteryPct: batteryPercent,
      thermalThrottling: thermalThrottling,
      thermalStatusLevel: thermalStatusLevel,
      freeStorageBytes: freeStorageBytes,
    );
  }

  static ClusterWorkerTelemetrySnapshot? tryFromPlatformMap(Object? raw) {
    if (raw is! Map<Object?, Object?>) return null;
    final int batteryPercent =
        (_readInt(raw[EmbeddedServerConstants.telemetryBatteryPercentKey]) ??
                EmbeddedServerConstants.defaultBatteryPercentFallback)
            .clamp(0, 100);
    final bool isCharging =
        raw[EmbeddedServerConstants.telemetryIsChargingKey] as bool? ?? true;
    final int thermalLevel = (_readInt(
                raw[EmbeddedServerConstants.telemetryThermalStatusLevelKey]) ??
            0)
        .clamp(0, 10);
    final bool thermalThrottling =
        raw[EmbeddedServerConstants.telemetryThermalThrottlingKey] as bool? ??
            (thermalLevel >= EmbeddedServerConstants.androidThermalSevereLevel);
    final int freeStorage =
        _readInt(raw[EmbeddedServerConstants.telemetryFreeStorageBytesKey]) ??
            EmbeddedServerConstants.defaultFreeStorageBytesFallback;
    final ClusterLinkTransport transport = ClusterLinkTransport.fromWire(
      raw[EmbeddedServerConstants.telemetryTransportKindKey] as String?,
    );
    final int wifiFreq =
        _readInt(raw[EmbeddedServerConstants.telemetryWifiFrequencyMhzKey]) ??
            0;
    final int downstreamMbps =
        _readInt(raw[EmbeddedServerConstants.telemetryLinkDownstreamMbpsKey]) ??
            0;
    final bool wakeLockHeld =
        raw[EmbeddedServerConstants.telemetryWakeLockHeldKey] as bool? ?? false;
    final bool wifiLockHeld =
        raw[EmbeddedServerConstants.telemetryLowLatencyWifiLockHeldKey]
                as bool? ??
            false;
    final bool keepScreenOn =
        raw[EmbeddedServerConstants.telemetryKeepScreenOnKey] as bool? ?? false;
    final bool dimScreen =
        raw[EmbeddedServerConstants.telemetryDimScreenKey] as bool? ?? false;
    final String preferredLanIp =
        (raw[EmbeddedServerConstants.telemetryPreferredLanIpKey] as String? ??
                '')
            .trim();

    return ClusterWorkerTelemetrySnapshot(
      batteryPercent: batteryPercent,
      isCharging: isCharging,
      thermalStatusLevel: thermalLevel,
      thermalThrottling: thermalThrottling,
      freeStorageBytes: freeStorage > 0
          ? freeStorage
          : EmbeddedServerConstants.defaultFreeStorageBytesFallback,
      transport: transport,
      wifiFrequencyMhz: wifiFreq < 0 ? 0 : wifiFreq,
      linkDownstreamMbps: downstreamMbps < 0 ? 0 : downstreamMbps,
      wakeLockHeld: wakeLockHeld,
      lowLatencyWifiLockHeld: wifiLockHeld,
      keepScreenOn: keepScreenOn,
      dimScreen: dimScreen,
      preferredLanIp: preferredLanIp,
    );
  }

  static int? _readInt(Object? value) {
    if (value is int) return value;
    if (value is num) return value.toInt();
    return null;
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ClusterWorkerTelemetrySnapshot &&
          batteryPercent == other.batteryPercent &&
          isCharging == other.isCharging &&
          thermalStatusLevel == other.thermalStatusLevel &&
          thermalThrottling == other.thermalThrottling &&
          freeStorageBytes == other.freeStorageBytes &&
          transport == other.transport &&
          wifiFrequencyMhz == other.wifiFrequencyMhz &&
          linkDownstreamMbps == other.linkDownstreamMbps &&
          wakeLockHeld == other.wakeLockHeld &&
          lowLatencyWifiLockHeld == other.lowLatencyWifiLockHeld &&
          keepScreenOn == other.keepScreenOn &&
          dimScreen == other.dimScreen &&
          preferredLanIp == other.preferredLanIp;

  @override
  int get hashCode => Object.hash(
        batteryPercent,
        isCharging,
        thermalStatusLevel,
        thermalThrottling,
        freeStorageBytes,
        transport,
        wifiFrequencyMhz,
        linkDownstreamMbps,
        wakeLockHeld,
        lowLatencyWifiLockHeld,
        keepScreenOn,
        dimScreen,
        preferredLanIp,
      );
}

/// Strict battery-safe permission gate for cluster GPU DVFS pre-wake.
///
/// Returns `true` **only** when the user explicitly opted in, at least one cluster peer is paired,
/// live telemetry confirms external power (`isCharging == true`) with cool thermals
/// (`thermalStatusLevel < androidThermalModerateLevel` and `!thermalThrottling`), and serving
/// admission is allowed. Never activates for solo users or unplugged devices.
@immutable
abstract final class ClusterGpuPrewakePolicy {
  static bool isPermitted({
    required bool optIn,
    required int pairedPeerCount,
    required MobileDeviceTelemetryDto? telemetry,
    required MobileAdmissionDecision admissionDecision,
  }) {
    if (!optIn || pairedPeerCount <= 0 || !admissionDecision.admitted) {
      return false;
    }
    if (telemetry == null ||
        !telemetry.isCharging ||
        telemetry.thermalThrottling) {
      return false;
    }
    return telemetry.thermalStatusLevel <
        EmbeddedServerConstants.androidThermalModerateLevel;
  }
}
