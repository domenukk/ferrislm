import '../constants/scenario_constants.dart';
import 'feature_id.dart';

/// Single mapping entry from an L18 feature specification to a scenario checkpoint.
class ScenarioCoverageEntry {
  final L18FeatureId featureId;
  final String scenarioId;
  final String checkpointName;
  final String description;

  const ScenarioCoverageEntry({
    required this.featureId,
    required this.scenarioId,
    required this.checkpointName,
    required this.description,
  });
}

/// Scenario coverage manifest mapping every L18 feature id to test scenarios.
abstract final class ScenarioManifest {
  /// Complete mapping of all L18 feature IDs to their verifying scenarios.
  static const List<ScenarioCoverageEntry> manifest = <ScenarioCoverageEntry>[
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_7,
      scenarioId: ScenarioConstants.emptyStateId,
      checkpointName: 'empty_state_rendered',
      description: 'App skeleton and Material 3 theme baseline',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_8,
      scenarioId: ScenarioConstants.basicChatId,
      checkpointName: 'stream_completed',
      description: 'Streaming token generation and message list',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_9,
      scenarioId: ScenarioConstants.branchingTreeId,
      checkpointName: 'sibling_created',
      description: 'Regenerate sibling tree indicator ‹ 2/2 ›',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_10,
      scenarioId: ScenarioConstants.toolCallWeatherId,
      checkpointName: 'tool_card_rendered',
      description: 'Tool card execution and lifecycle states',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_10,
      scenarioId: ScenarioConstants.toolApprovalPromptId,
      checkpointName: 'approval_bar_visible',
      description: 'Interactive tool authorization bar',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_11,
      scenarioId: ScenarioConstants.reasoningThinkId,
      checkpointName: 'reasoning_card_collapsed',
      description: 'Collapsed reasoning card with live token timer',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_12,
      scenarioId: ScenarioConstants.basicChatId,
      checkpointName: 'initial_view',
      description: 'Composer context budget bar and send actions',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_13,
      scenarioId: ScenarioConstants.basicChatId,
      checkpointName: 'initial_view',
      description: 'Conversation rail and summary management',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_14,
      scenarioId: ScenarioConstants.errorRateLimitId,
      checkpointName: 'rate_limit_handled',
      description: 'Settings and Remote backend configuration',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_15,
      scenarioId: ScenarioConstants.offlineModelManagerId,
      checkpointName: 'model_catalogue_view',
      description: 'Model manager catalogue and capability check',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_16,
      scenarioId: ScenarioConstants.rtlLongWordsId,
      checkpointName: 'rtl_text_aligned',
      description: 'Adaptive layout and accessibility target checks',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_17,
      scenarioId: ScenarioConstants.offlineModelManagerId,
      checkpointName: 'model_catalogue_view',
      description: 'Execution-path banner for non-GPU execution',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_18,
      scenarioId: ScenarioConstants.basicChatId,
      checkpointName: 'initial_view',
      description: 'Nerd stats panel off by default verification',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_19,
      scenarioId: ScenarioConstants.basicChatId,
      checkpointName: 'stream_completed',
      description: 'Live telemetry stats frame emission',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_20,
      scenarioId: ScenarioConstants.basicChatId,
      checkpointName: 'stream_completed',
      description: 'Blocked nerd stats render unavailable badge',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_21,
      scenarioId: ScenarioConstants.basicChatId,
      checkpointName: 'stream_completed',
      description: 'Trace export JSON bundle honesty verification',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_22,
      scenarioId: ScenarioConstants.basicChatId,
      checkpointName: 'stream_completed',
      description: 'Desktop platform execution path parity',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_23,
      scenarioId: ScenarioConstants.errorConnectionDropId,
      checkpointName: 'partial_content_preserved',
      description: 'Web platform RemoteBackend integration',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_24,
      scenarioId: ScenarioConstants.offlineModelManagerId,
      checkpointName: 'model_catalogue_view',
      description: 'Android platform Vulkan 1.2 gate check',
    ),
    ScenarioCoverageEntry(
      featureId: L18FeatureId.l18_25,
      scenarioId: ScenarioConstants.cancellationStormId,
      checkpointName: 'stopped_immediately',
      description: 'iOS platform background cancellation lifecycle',
    ),
  ];
}
