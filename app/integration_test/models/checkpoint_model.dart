/// Checkpoint definition specifying actions to execute and state to assert.
class ScenarioCheckpoint {
  final String name;
  final String description;
  final String targetAction;
  final String? actionParameter;
  final String? expectedText;
  final String? expectedToolState;
  final int? expectedSiblingCount;
  final int? expectedActiveSiblingIndex;
  final bool? expectReasoningExpanded;
  final bool? expectExecutionBanner;
  final bool? expectBlockedNerdStatsBadge;
  final bool? expectApprovalPrompt;
  final String? expectErrorMessage;
  final String? featureId;

  const ScenarioCheckpoint({
    required this.name,
    required this.description,
    this.targetAction = 'none',
    this.actionParameter,
    this.expectedText,
    this.expectedToolState,
    this.expectedSiblingCount,
    this.expectedActiveSiblingIndex,
    this.expectReasoningExpanded,
    this.expectExecutionBanner,
    this.expectBlockedNerdStatsBadge,
    this.expectApprovalPrompt,
    this.expectErrorMessage,
    this.featureId,
  });

  factory ScenarioCheckpoint.fromJson(Map<String, dynamic> json) {
    return ScenarioCheckpoint(
      name: json['name'] as String? ?? 'checkpoint',
      description: json['description'] as String? ?? '',
      targetAction: json['target_action'] as String? ?? 'none',
      actionParameter: json['action_parameter'] as String?,
      expectedText: json['expected_text'] as String?,
      expectedToolState: json['expected_tool_state'] as String?,
      expectedSiblingCount: json['expected_sibling_count'] as int?,
      expectedActiveSiblingIndex: json['expected_active_sibling_index'] as int?,
      expectReasoningExpanded: json['expect_reasoning_expanded'] as bool?,
      expectExecutionBanner: json['expect_execution_banner'] as bool?,
      expectBlockedNerdStatsBadge:
          json['expect_blocked_nerd_stats_badge'] as bool?,
      expectApprovalPrompt: json['expect_approval_prompt'] as bool?,
      expectErrorMessage: json['expect_error_message'] as String?,
      featureId: json['feature_id'] as String?,
    );
  }

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'name': name,
      'description': description,
      'target_action': targetAction,
      if (actionParameter != null) 'action_parameter': actionParameter,
      if (expectedText != null) 'expected_text': expectedText,
      if (expectedToolState != null) 'expected_tool_state': expectedToolState,
      if (expectedSiblingCount != null)
        'expected_sibling_count': expectedSiblingCount,
      if (expectedActiveSiblingIndex != null)
        'expected_active_sibling_index': expectedActiveSiblingIndex,
      if (expectReasoningExpanded != null)
        'expect_reasoning_expanded': expectReasoningExpanded,
      if (expectExecutionBanner != null)
        'expect_execution_banner': expectExecutionBanner,
      if (expectBlockedNerdStatsBadge != null)
        'expect_blocked_nerd_stats_badge': expectBlockedNerdStatsBadge,
      if (expectApprovalPrompt != null)
        'expect_approval_prompt': expectApprovalPrompt,
      if (expectErrorMessage != null)
        'expect_error_message': expectErrorMessage,
      if (featureId != null) 'feature_id': featureId,
    };
  }
}
