import 'package:flutter/foundation.dart';

/// Centralized semantic constants, widget keys, and display strings for
/// [ModelsBackendSettingsPage].
@immutable
abstract final class ModelsBackendConstants {
  // Widget Keys
  static const String modelsQuickHubCardKey = 'settings_models_quick_hub_card';
  static const String manageModelsEntryKey = 'settings_manage_models_entry';
  static const String openLoraAdaptersEntryKey =
      'settings_open_lora_adapters_entry';
  static const String openTrainingStudioEntryKey =
      'settings_open_training_studio_entry';
  static const String openModelBenchmarkEntryKey =
      'settings_open_model_benchmark_entry';
  static const String unifiedModelTierListCardKey =
      'settings_unified_model_tier_list_card';
  static const String addRemoteModelButtonKey =
      'settings_add_remote_model_button';
  static const String toggleAllTierModelsButtonKey =
      'settings_toggle_all_tier_models_button';
  static const String removeRemoteModelPrefix = 'settings_remove_remote_model_';

  static String removeRemoteModelKey(String modelId) =>
      '$removeRemoteModelPrefix$modelId';

  // Section & Card Titles / Subtitles
  static const String loraAdaptersTitle = 'LoRA Adapters';
  static const String loraAdaptersSubtitle =
      'Fine-tuned style and task weights';
  static const String trainingStudioTitle = 'Training & Distillation Studio';
  static const String trainingStudioSubtitle =
      'Fine-tune or distill models from local chats';
  static const String modelBenchmarkTitle = 'Speed & Throughput Benchmark';
  static String modelBenchmarkSubtitle(String activeModelName) =>
      'Measure first-token latency and tok/s on $activeModelName';

  static const String modelsAndTiersCardTitle = 'Models & Routing Tiers';
  static const String modelsAndTiersCardSubtitle =
      'Assign installed local and remote models to routing slots.';
  static const String addRemoteModelButtonLabel = 'Add Remote Model';
  static const String noModelsConfiguredLabel =
      'No local models installed or remote endpoints configured yet.';
  static const String cacheClearedToast = 'Model cache cleared.';

  // Badges & Labels
  static const String remoteBadgeLabel = 'Remote';
  static const String osNpuBadgeLabel = 'Built-in';
  static const String localBadgeLabel = 'Local';
  static const String removeRemoteModelTooltip = 'Remove remote model';

  static String showFewerModelsLabel(int count, int total) =>
      count < total ? 'Show Fewer' : 'Show Fewer ($count)';
  static String showAllModelsLabel(int total) => 'Show All $total Models';
  static String remoteApiEndpointSubtitle(String key) =>
      'Remote API Endpoint ($key)';

  static const String defaultBenchmarkModelId = '<model-id>';

  // Defaults & Limits
  static const String defaultMemoryCoexistenceMode = 'balanced_auto';
  static const int defaultMaxRssGib = 8;
  static const int defaultVramHeadroomMib = 512;
  static const int defaultClassSChunkSize = 4096;
  static const int minRssGib = 4;
  static const int maxRssGib = 64;
  static const int bytesPerGib = 1024 * 1024 * 1024;
  static const int previewModelCount = 5;

  static const List<int> standardContextLengths = <int>[
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
  ];

  static const int minStructuredContextTokens = 256;
  static const int osContextTokens = 4096;
  static const int tinyModelContextTokens = 16384;
  static const int defaultLocalContextTokens = 32768;

  // [model_tiers].orchestrator_subagent_mode wire & schema keys (L194.B)
  static const String modelTiersTomlSection = 'model_tiers';
  static const String orchestratorSubagentModeTomlKey =
      'orchestrator_subagent_mode';
  static const String orchestratorSubagentModeDotKey =
      'model_tiers.orchestrator_subagent_mode';
  static const String orchestratorSubagentModePatchKind =
      'orchestrator_subagent_mode';
  static const String orchestratorSubagentModeJsonKey =
      'orchestratorSubagentMode';
  static const String orchestratorModeDisabledWire = 'disabled';
  static const String orchestratorModeAutoWire = 'auto';
  static const String orchestratorModePreferSmallSubagentsWire =
      'prefer_small_subagents';
  static const String orchestratorModePreferSmallAliasWire = 'prefer_small';
  static const String orchestratorModeForceSharedPrefillWire =
      'force_shared_prefill';
  static const String orchestratorModeSharedPrefillAliasWire = 'shared_prefill';

  // Subagent Model Routing UI keys & friendly copy
  static const String subagentRoutingCardKey =
      'settings_orchestrator_subagent_mode_card';
  static const String subagentRoutingTilePrefix =
      'settings_orchestrator_subagent_mode_';
  static const String subagentRoutingErrorBannerKey =
      'settings_orchestrator_subagent_mode_error_banner';
  static const String subagentRoutingTitle = 'Subagent Model Routing';
  static const String subagentRoutingSubtitle =
      'Choose how helper subagents pick between smaller models and your active model.';
  static const String orchestratorModeAutoLabel = 'Automatic (Recommended)';
  static const String orchestratorModeAutoDescription =
      'Uses a loaded smaller model when faster, or reuses your active model to share context.';
  static const String orchestratorModePreferSmallLabel =
      'Prefer Smaller Models';
  static const String orchestratorModePreferSmallDescription =
      'Routes helper tasks to a loaded smaller model whenever one fits in memory.';
  static const String orchestratorModeForceSharedLabel = 'Keep Active Model';
  static const String orchestratorModeForceSharedDescription =
      'Always runs helper tasks on your active model to maximize shared context reuse.';
  static const String orchestratorModeDisabledLabel = 'Match Role Exactly';
  static const String orchestratorModeDisabledDescription =
      'Follows each role tier assignment directly without automatic adjustments.';

  // [engine].wgpu_shader_bounds wire & schema keys (L192.B)
  static const String engineTomlSection = 'engine';
  static const String wgpuShaderBoundsTomlKey = 'wgpu_shader_bounds';
  static const String wgpuShaderBoundsDotKey = 'engine.wgpu_shader_bounds';
  static const String wgpuShaderBoundsPatchKind = 'wgpu_shader_bounds';
  static const String wgpuShaderBoundsJsonKey = 'wgpuShaderBounds';
  static const String wgpuShaderBoundsCheckedWire = 'checked';
  static const String wgpuShaderBoundsTrustedWire = 'trusted';

  // GPU Shader Safety Checks UI keys & friendly copy
  static const String gpuShaderSafetySectionKey =
      'settings_wgpu_shader_bounds_section';
  static const String gpuShaderSafetySelectorKey =
      'settings_wgpu_shader_bounds_selector';
  static const String gpuShaderSafetyOptionPrefix =
      'settings_wgpu_shader_bounds_';
  static const String gpuShaderSafetyTitle = 'Shader Bounds Checking';
  static const String gpuShaderSafetySubtitle =
      'Runtime memory checks for built-in Metal GPU compute kernels.';
  static const String wgpuShaderBoundsCheckedLabel = 'Checked (Safe Default)';
  static const String wgpuShaderBoundsCheckedCompactLabel = 'Checked';
  static const String wgpuShaderBoundsCheckedDescription =
      'Keeps full runtime memory bounds checks enabled for maximum safety.';
  static const String wgpuShaderBoundsTrustedLabel = 'Trusted (Faster)';
  static const String wgpuShaderBoundsTrustedCompactLabel = 'Trusted';
  static const String wgpuShaderBoundsTrustedDescription =
      'Skips extra runtime bounds checks on built-in kernels for higher native GPU throughput.';
}
