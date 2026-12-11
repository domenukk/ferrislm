import 'package:flutter/material.dart';

/// Centralized constants for the Embedded Inference & MCP Server card.
@immutable
abstract final class EmbeddedServerConstants {
  static const int defaultPort = 8080;
  static const String cardTitle = 'Embedded Inference & MCP Server';
  static const String cardTitleCompact = 'Embedded Server';
  static const String cardSubtitle =
      'Serve your active model and MCP tools to other apps over OpenAI, Anthropic, Gemini, Ollama, and MCP endpoints with per-key quotas.';
  static const String defaultClientName = 'peer-client';
  static const String defaultQuotaSpec = 'rpm=60;tpm=100000;budget=500000';
  static const String defaultModelId = '<model-id>';
  static const String serviceChannelName = 'com.ferrislm.app/service';
  static const String startServerServiceMethod = 'startServerService';
  static const String updateServerForegroundMethod = 'updateServerForeground';
  static const String stopServerServiceMethod = 'stopServerService';
  static const String setClusterWorkerScreenPolicyMethod =
      'setClusterWorkerScreenPolicy';
  static const String getClusterWorkerTelemetryMethod =
      'getClusterWorkerTelemetry';
  static const String stoppedFromNotificationMethod =
      'onServerStoppedFromNotification';
  static const String updateMobileServingPolicyMethod =
      'updateMobileServingPolicy';
  static const Duration telemetryPollInterval = Duration(seconds: 15);
  static const double defaultMinBatteryPercent = 15.0;
  static const int defaultBatteryPercentFallback = 100;
  static const int defaultFreeStorageBytesFallback = 10 * 1024 * 1024 * 1024;
  static const int androidThermalModerateLevel = 2;
  static const int androidThermalSevereLevel = 4;

  // Channel argument & payload keys
  static const String argBindUrl = 'bindUrl';
  static const String argBindScope = 'bindScope';
  static const String argActiveSlots = 'activeSlots';
  static const String argPort = 'port';
  static const String argEnableMdns = 'enableMdns';
  static const String argForegroundServiceLocks = 'foregroundServiceLocks';
  static const String argEnableLanMdnsDiscovery = 'enableLanMdnsDiscovery';
  static const String argMinBatteryPercent = 'minBatteryPercent';
  static const String argKeepScreenOn = 'keepScreenOn';
  static const String argDimScreen = 'dimScreen';
  static const String argGpuPrewake = 'gpuPrewake';

  static const String telemetryBatteryPercentKey = 'battery_percent';
  static const String telemetryIsChargingKey = 'is_charging';
  static const String telemetryThermalStatusLevelKey = 'thermal_status_level';
  static const String telemetryThermalThrottlingKey = 'thermal_throttling';
  static const String telemetryFreeStorageBytesKey = 'free_storage_bytes';
  static const String telemetryTransportKindKey = 'transport_kind';
  static const String telemetryWifiFrequencyMhzKey = 'wifi_frequency_mhz';
  static const String telemetryLinkDownstreamMbpsKey = 'link_downstream_mbps';
  static const String telemetryWakeLockHeldKey = 'wake_lock_held';
  static const String telemetryLowLatencyWifiLockHeldKey =
      'low_latency_wifi_lock_held';
  static const String telemetryKeepScreenOnKey = 'keep_screen_on';
  static const String telemetryDimScreenKey = 'dim_screen';
  static const String telemetryPreferredLanIpKey = 'preferred_lan_ip';

  // Network interface ranking tiers (lower wins)
  static const int interfacePriorityEthernet = 0;
  static const int interfacePriorityUsb = 1;
  static const int interfacePriorityWifi = 2;
  static const int interfacePriorityOther = 3;
  static const int interfacePriorityDeprioritized = 4;
  static const String defaultNodeSlug = 'mobile';
  static const String defaultLoopbackEndpoint = 'http://127.0.0.1:8080';
  static const String defaultPairingUri =
      'flm-node://pair?endpoint=http://127.0.0.1:8080/mcp&name=peer-client&roles=routing,pipeline,mcp';
  static const String defaultUnixSocketUri = 'unix:///tmp/flm.sock';
  static const String mintTokenRequiredForSnippetsPrompt =
      'Create a client key above to generate ready-to-copy environment snippets.';

  // Labels and Headings
  static const String tcpPortLabel = 'TCP Port';
  static const String clientTokenNameLabel = 'Client Key Name';
  static const String clientTokenNameCompactLabel = 'Key Name';
  static const String quotaSpecLabel = 'Per-Key Quotas (rpm, tpm, budget)';
  static const String quotaSpecCompactLabel = 'Per-Key Quotas';
  static const String mintTokenLabel = 'Create Key';
  static const String meshSectionTitle = 'Paired Devices';
  static const String copyMeshPairingUriTooltip = 'Copy pairing link';
  static const String pairMeshNodeInputLabel = 'Pair Device Link';
  static const String pairMeshNodeInputHint =
      'flm-node://pair?endpoint=https://192.168.1.42:8080/mcp&token=...&name=device';
  static const String pairNodeButtonLabel = 'Pair Device';
  static const String unpairNodeTooltip = 'Unpair device';
  static const String copyTokenSpecTooltip = 'Copy key spec';
  static const String activeEndpointsHeadingPrefix = 'Active Endpoints';
  static const String envSnippetsHeading = 'Client Environment Snippets';
  static const String copyEnvSnippetTooltip = 'Copy snippet';

  // Keys
  static const String cardKey = 'settings_embedded_server_card';
  static const String toggleSwitchKey = 'embedded_server_toggle_switch';
  static const String portFieldKey = 'embedded_server_port_field';
  static const String clientNameFieldKey = 'embedded_server_client_name_field';
  static const String quotaSpecFieldKey = 'embedded_server_quota_spec_field';
  static const String mintTokenButtonKey = 'embedded_server_mint_token_button';
  static const String mobilePolicyPanelKey =
      'embedded_server_mobile_policy_panel';
  static const String admissionBadgeKey = 'mobile_policy_admission_badge';
  static const String foregroundServiceSwitchKey =
      'mobile_policy_foreground_service_switch';
  static const String mdnsSwitchKey = 'mobile_policy_mdns_switch';
  static const String keepScreenAwakeSwitchKey =
      'mobile_policy_keep_screen_awake_switch';
  static const String dimScreenSwitchKey = 'mobile_policy_dim_screen_switch';
  static const String gpuPrewakeSwitchKey = 'mobile_policy_gpu_prewake_switch';
  static const String gpuPrewakeTitle = 'Keep GPU Warm Between Hops';
  static const String gpuPrewakeSubtitle =
      'Reduces multi-device hop delay while charging (uses more power)';
  static const String workerLinkStatusRowKey =
      'mobile_policy_worker_link_status_row';
  static const String workerLinkAdvisoryKey =
      'mobile_policy_worker_link_advisory';
  static const String minBatterySliderKey = 'mobile_policy_min_battery_slider';
  static const String meshPairingUriInputKey = 'mesh_pairing_uri_input';
  static const String pairMeshNodeButtonKey = 'pair_mesh_node_button';
  static const String copyMeshPairingUriButtonKey =
      'copy_mesh_pairing_uri_button';
  static const String copyTokenSpecButtonKey = 'copy_token_spec_button';
  static const String tokenSpecContainerKey =
      'embedded_server_token_spec_container';
  static const String runningEndpointsContainerKey =
      'embedded_server_running_endpoints_container';

  static String scopeKey(String scopeName) =>
      'embedded_server_scope_$scopeName';

  static String copyEnvSnippetKey(String envKind) =>
      'embedded_server_copy_env_snippet_$envKind';
}
