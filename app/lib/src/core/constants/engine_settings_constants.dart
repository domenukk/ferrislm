/// Strongly-typed string and layout constants for engine execution,
/// speculative drafting, MoE routing, multi-device adapters, and sampling settings.
abstract final class EngineSettingsConstants {
  // CPU Threading & Weight Execution Card
  static const String cpuExecutionCardKey =
      'settings_cpu_execution_config_card';
  static const String cpuExecutionDecodeThreadsDropdownKey =
      'cpu_execution_decode_threads_dropdown';
  static const String cpuExecutionBatchThreadsDropdownKey =
      'cpu_execution_batch_threads_dropdown';
  static const String cpuExecutionPrioritySegmentedButtonKey =
      'cpu_execution_priority_segmented_button';
  static const String cpuExecutionRepackSwitchKey =
      'cpu_execution_repack_switch';
  static const String cpuExecutionDecodeThreadsValueKey =
      'cpu_execution_decode_threads_value';
  static const String cpuExecutionBatchThreadsValueKey =
      'cpu_execution_batch_threads_value';

  static const String cpuExecutionCardTitle = 'CPU Threading & Execution';
  static const String cpuExecutionCardSubtitle =
      'Thread pool concurrency, scheduling priority, and weight repacking.';
  static const String cpuExecutionDecodeThreadsLabel =
      'Generation / Decode Threads';
  static const String cpuExecutionDecodeThreadsSubtitle =
      'Threads used for token generation.';
  static const String cpuExecutionBatchThreadsLabel =
      'Prompt Prefill / Batch Threads';
  static const String cpuExecutionBatchThreadsSubtitle =
      'Parallel threads used for prompt processing.';
  static const String cpuExecutionPriorityLabel = 'Scheduling Priority';
  static const String cpuExecutionPrioritySubtitle =
      'OS scheduler priority for inference workers.';
  static const String cpuExecutionPriorityNormal = 'Normal';
  static const String cpuExecutionPriorityHigh = 'High (Realtime)';
  static const String cpuExecutionRepackTitle = 'Weight Repacking (4x8 / Q4_K)';
  static const String cpuExecutionRepackSubtitle =
      'Interleave matrix weights at load time for faster SIMD CPU execution.';
  static const String cpuExecutionThreadsAuto = 'Auto';
  static const String cpuExecutionThreadsAutoRecommended = 'Auto (recommended)';
  static const String cpuExecutionThreadsSuffix = ' threads';
  static const String cpuExecutionErrorBannerKey = 'cpu_execution_error_banner';

  // Engine MoE Config Card
  static const String engineMoeCardKey = 'settings_engine_moe_config_card';
  static const String engineMoePresetSelectorKey = 'engine_moe_preset_selector';
  static const String engineMoeErrorBannerKey = 'engine_moe_error_banner';
  static const String engineMoeCardTitle = 'MoE Routing & Expert Cache';
  static const String engineMoeCardSubtitle =
      'Configure Mixture-of-Experts active expert bounds, dynamic Top-p cutoff, and disk streaming budgets.';
  static const String engineMoeRoutingProfileLabel = 'Routing & Cache Profile';
  static const String engineMoePresetClassRLabel = 'In-Memory (RAM)';
  static const String engineMoePresetClassRCompactLabel = 'In-Memory';
  static const String engineMoePresetClassSLabel = 'Disk-Streamed';
  static const String engineMoePresetClassSCompactLabel = 'Streamed';
  static const String engineMoePresetCustomLabel = 'Custom';
  static const String engineMoeTopPOffLabel = 'Off (Full top-k)';
  static const String engineMoeExpertsSuffix = ' experts';
  static const String engineMoeResidentSuffix = ' (In-Memory)';
  static const String engineMoePerLayerSuffix = ' / layer';
  static const String engineMoeDecreaseTooltipPrefix = 'Decrease ';
  static const String engineMoeIncreaseTooltipPrefix = 'Increase ';
  static const String engineMoeMinKLabel = 'Minimum Active Experts';
  static const String engineMoeMinKCaption =
      'Minimum routed experts kept per token (1–16).';
  static const String engineMoeMaxKLabel = 'Maximum Active Experts';
  static const String engineMoeMaxKCaption =
      'Maximum experts selected per token during prefill and decode (1–16).';
  static const String engineMoeTopPLabel = 'Dynamic Top-p Expert Routing';
  static const String engineMoeTopPCaption =
      'Skip low-weight tail experts once cumulative router probability reaches cutoff.';
  static const String engineMoeMaxColdExpertsLabel = 'Max Cold Experts / Layer';
  static const String engineMoeMaxColdExpertsCaption =
      'Maximum disk-streamed experts loaded per layer during prefill.';
  static const String engineMoeMinKDecrementKey =
      'engine_moe_min_k_decrement_button';
  static const String engineMoeMinKIncrementKey =
      'engine_moe_min_k_increment_button';
  static const String engineMoeMinKSliderKey = 'engine_moe_min_k_slider';
  static const String engineMoeMinKValueKey = 'engine_moe_min_k_value';
  static const String engineMoeMaxKDecrementKey =
      'engine_moe_max_k_decrement_button';
  static const String engineMoeMaxKIncrementKey =
      'engine_moe_max_k_increment_button';
  static const String engineMoeMaxKSliderKey = 'engine_moe_max_k_slider';
  static const String engineMoeMaxKValueKey = 'engine_moe_max_k_value';
  static const String engineMoeTopPExpertsToggleKey =
      'engine_moe_top_p_experts_toggle';
  static const String engineMoeTopPExpertsSliderKey =
      'engine_moe_top_p_experts_slider';
  static const String engineMoeTopPExpertsValueKey =
      'engine_moe_top_p_experts_value';
  static const String engineMoeMaxColdExpertsDecrementKey =
      'engine_moe_max_cold_experts_decrement_button';
  static const String engineMoeMaxColdExpertsIncrementKey =
      'engine_moe_max_cold_experts_increment_button';
  static const String engineMoeMaxColdExpertsSliderKey =
      'engine_moe_max_cold_experts_slider';
  static const String engineMoeMaxColdExpertsValueKey =
      'engine_moe_max_cold_experts_value';

  // Speculative Decoding Card
  static const String speculativeCardKey = 'settings_speculative_decoding_card';
  static const String speculativeModeSelectorKey =
      'speculative_mode_segmented_button';
  static const String speculativeErrorBannerKey = 'speculative_error_banner';
  static const String speculativeCardTitle = 'Speculative Decoding & Drafting';
  static const String speculativeCardSubtitle =
      'Speed up generation with a draft model or n-gram cache.';
  static const String speculativeStrategyLabel = 'Drafting Strategy';
  static const String speculativeModeDisabledLabel = 'Disabled';
  static const String speculativeModeOffCompactLabel = 'Off';
  static const String speculativeModeNgramLabel = 'N-Gram Cache';
  static const String speculativeModeNgramCompactLabel = 'N-Gram';
  static const String speculativeModeDraftLabel = 'Draft Model';
  static const String speculativeModeDraftCompactLabel = 'Draft';
  static const String speculativeTokensSuffix = ' tokens';
  static const String speculativeNgramPathLabel = 'N-Gram Cache Path';
  static const String speculativeNgramPathCaption =
      'Path to a pre-indexed n-gram cache file.';
  static const String speculativeNgramPathHint = '/path/to/cache.ngram';
  static const String speculativeDraftModelLabel = 'Companion Draft Model';
  static const String speculativeDraftModelCaption =
      'Smaller companion model used to propose draft tokens.';
  static const String speculativeDraftModelHint = 'Model ID or repository path';
  static const String speculativeDraftMaxLabel = 'Maximum Draft Tokens';
  static const String speculativeDraftMinLabel = 'Minimum Draft Tokens';
  static const String speculativeDraftPMinLabel = 'Draft Confidence Threshold';
  static const String speculativeNgramPathFieldKey =
      'speculative_ngram_path_field';
  static const String speculativeDraftModelFieldKey =
      'speculative_draft_model_field';
  static const String speculativeDraftMaxSliderKey =
      'speculative_draft_max_slider';
  static const String speculativeDraftMaxValueKey =
      'speculative_draft_max_value';
  static const String speculativeDraftMinSliderKey =
      'speculative_draft_min_slider';
  static const String speculativeDraftMinValueKey =
      'speculative_draft_min_value';
  static const String speculativeDraftPMinSliderKey =
      'speculative_draft_p_min_slider';
  static const String speculativeDraftPMinValueKey =
      'speculative_draft_p_min_value';

  // Adapters & Placement Card
  static const String adaptersPlacementCardKey =
      'settings_adapters_and_placement_card';
  static const String adaptersPlacementErrorBannerKey =
      'adapters_placement_error_banner';
  static const String adaptersSplitModeSegmentedButtonKey =
      'placement_split_mode_segmented_button';
  static const String adaptersWorkerLayerRangeFieldKey =
      'placement_worker_layer_range_field';
  static const String adaptersControlVectorsListKey =
      'adapters_control_vectors_list';
  static const String adaptersAddControlVectorButtonKey =
      'adapters_add_control_vector_button';
  static const String adaptersControlVectorPathFieldKey =
      'adapters_cv_path_field';
  static const String adaptersControlVectorScaleSliderKey =
      'adapters_cv_scale_slider';
  static const String adaptersControlVectorScaleValueKey =
      'adapters_cv_scale_value';
  static const String adaptersConfirmAddControlVectorButtonKey =
      'adapters_confirm_add_cv_button';
  static const String adaptersControlVectorLayersFieldKey =
      'adapters_cv_layers_field';
  static const String adaptersRemotePeersListKey =
      'placement_remote_peers_list';
  static const String adaptersAddRemotePeerButtonKey =
      'placement_add_remote_peer_button';
  static const String adaptersRemotePeerUrlFieldKey =
      'placement_peer_url_field';
  static const String adaptersRemotePeerLayersFieldKey =
      'placement_peer_layers_field';
  static const String adaptersConfirmAddRemotePeerButtonKey =
      'placement_confirm_add_peer_button';
  static const String adaptersCardTitle = 'Adapters & Hardware Placement';
  static const String adaptersCardSubtitle =
      'Multi-GPU layer splitting, steering vectors, and remote pipeline peers.';
  static const String adaptersSplitModeLabel = 'Multi-Device Split Mode';
  static const String adaptersWorkerLayerRangeLabel = 'Local Layer Range';
  static const String adaptersWorkerLayerRangeHint =
      'e.g. 0..16 (all local if empty)';
  static const String adaptersControlVectorsLabel =
      'Control Vectors (Steering)';
  static const String adaptersControlVectorsCompactLabel = 'Control Vectors';
  static const String adaptersCvLayerRangeLabel =
      'Control Vector Applied Layer Range';
  static const String adaptersCvLayerRangeCompactLabel = 'Applied Layer Range';
  static const String adaptersCvLayerRangeHint = 'e.g. [10, 24] or 10..24';
  static const String adaptersCvPathLabel = 'Path to .gguf or .safetensors';
  static const String adaptersNoControlVectorsText =
      'No control vectors active.';
  static const String adaptersRemotePeersLabel = 'Remote Pipeline Peers';
  static const String adaptersRemotePeersCompactLabel = 'Remote Peers';
  static const String adaptersPeerUrlLabel =
      'Peer URL (http://... or https://...)';
  static const String adaptersPeerLayersLabel = 'Layer Range (e.g. 16..32)';
  static const String adaptersNoRemotePeersText = 'No remote peers configured.';
  static const String adaptersClusterRoutingModeSelectorKey =
      'placement_cluster_routing_mode_selector';
  static const String adaptersActivationDtypeSelectorKey =
      'placement_activation_dtype_selector';
  static const String adaptersPipelineTopologySelectorKey =
      'placement_pipeline_topology_selector';
  static const String adaptersClusterPairUriFieldKey =
      'placement_cluster_pair_uri_field';
  static const String adaptersClusterPairNodeButtonKey =
      'placement_cluster_pair_node_button';
  static const String adaptersClusterPeersSummaryKey =
      'placement_cluster_peers_summary';
  static const String adaptersClusterPeersToggleButtonKey =
      'placement_cluster_peers_toggle_button';
  static const String adaptersClusterPeersListKey =
      'placement_cluster_peers_list';
  static const int adaptersClusterInitialVisiblePeers = 4;
  static const double adaptersClusterExpandedMaxHeight = 320.0;
  static const String adaptersClusterSectionTitle = 'Cluster Peers & Routing';
  static const String adaptersClusterSectionCompactTitle =
      'Cluster Peers & Routing';
  static const String adaptersClusterRoutingModeLabel = 'Cluster Routing Mode';
  static const String adaptersActivationDtypeLabel = 'Transfer Precision';
  static const String adaptersPipelineTopologyLabel = 'Pipeline Topology';
  static const String adaptersClusterPairedDeviceSingular = '1 paired device';
  static const String adaptersClusterPairedDevicesSuffix = ' paired devices';
  static const String adaptersClusterShowAllPrefix = 'Show all ';
  static const String adaptersClusterShowFewerLabel = 'Show fewer';
  static const String adaptersClusterPairUriLabel = 'Pair Node URI';
  static const String adaptersClusterPairUriHint =
      'flm-node://pair?endpoint=https://peer.local:8080/mcp&token=...';
  static const String adaptersClusterPairButtonLabel = 'Pair Node';
  static const String adaptersClusterPairCompactButtonLabel = 'Pair';
  static const String adaptersNoClusterPeersText = 'No cluster peers paired.';
  static const String adaptersClusterRoleRoutingLabel = 'Routing';
  static const String adaptersClusterRolePipelineLabel = 'Pipeline';
  static const String adaptersClusterRoleMcpLabel = 'MCP';
  static const String adaptersClusterStatusHealthyLabel = 'Healthy';
  static const String adaptersClusterStatusUnreachableLabel = 'Unreachable';
  static const String adaptersClusterModelsPrefix = 'Models: ';

  // Generation Sampling Card
  static const String samplingCardKey = 'settings_generation_sampling_card';
  static const String samplingErrorBannerKey = 'sampling_error_banner';
  static const String samplingPresetCodingKey = 'sampling_preset_coding';
  static const String samplingPresetBalancedKey = 'sampling_preset_balanced';
  static const String samplingPresetCreativeKey = 'sampling_preset_creative';
  static const String samplingTemperatureSliderKey =
      'sampling_temperature_slider';
  static const String samplingTemperatureValueKey =
      'sampling_temperature_value';
  static const String samplingTopPSliderKey = 'sampling_top_p_slider';
  static const String samplingTopPValueKey = 'sampling_top_p_value';
  static const String samplingTopKSliderKey = 'sampling_top_k_slider';
  static const String samplingTopKValueKey = 'sampling_top_k_value';
  static const String samplingMaxTokensSelectorKey =
      'sampling_max_tokens_selector';
  static const String samplingResetDefaultsButtonKey =
      'sampling_reset_defaults_button';
  static const String samplingCardTitle = 'Default Generation Parameters';
  static const String samplingCardSubtitle =
      'Default sampling settings for new conversations.';
  static const String samplingPresetSectionLabel = 'Quick Generation Presets';
  static const String samplingCodingPresetLabel = 'Deterministic Coding (0.0)';
  static const String samplingBalancedPresetLabel = 'Balanced Default (0.7)';
  static const String samplingCreativePresetLabel = 'Creative Writing (1.1)';
  static const String samplingTemperatureLabel = 'Temperature';
  static const String samplingTemperatureCaption =
      'Controls output randomness (0.00 = deterministic, 0.70 = balanced, 2.00 = high variation).';
  static const String samplingTopPLabel = 'Nucleus Sampling (Top-P)';
  static const String samplingTopPCaption =
      'Cumulative probability cutoff for token sampling (0.10–1.00).';
  static const String samplingTopKLabel = 'Top-K Candidate Cutoff';
  static const String samplingTopKCaption =
      'Maximum candidate tokens considered at each step (1–100).';
  static const String samplingMaxTokensLabel = 'Max Output Tokens';
  static const String samplingMaxTokensCaption =
      'Default upper bound on generated tokens per assistant turn.';
  static const String samplingResetDefaultsLabel = 'Reset to defaults';
  static const String samplingResetCompactLabel = 'Reset';
}
