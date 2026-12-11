import 'package:flutter/foundation.dart';

import 'tool_visualization_json.dart';

/// Child entry of a [SubagentTreeVisualization]
/// (`SubagentTreeNode`, visualization.rs).
@immutable
class SubagentTreeNode {
  /// Creates a typed subagent node.
  const SubagentTreeNode({
    required this.subagentId,
    required this.role,
    required this.modelTier,
    required this.status,
    required this.tokensPerSec,
    required this.stepLogs,
    required this.canStop,
  });

  /// Decodes a `SubagentTreeNode` object.
  factory SubagentTreeNode.fromJson(Map<String, Object?> json) {
    final JsonObjectReader reader = JsonObjectReader(
      json,
      'SubagentTreeNode',
    );
    return SubagentTreeNode(
      subagentId: reader.requireString(ToolVisualizationJson.subagentId),
      role: reader.requireString(ToolVisualizationJson.role),
      modelTier: reader.requireString(ToolVisualizationJson.modelTier),
      status: reader.requireString(ToolVisualizationJson.status),
      tokensPerSec: reader.requireDouble(ToolVisualizationJson.tokensPerSec),
      stepLogs: reader.requireStringList(ToolVisualizationJson.stepLogs),
      canStop: reader.requireBool(ToolVisualizationJson.canStop),
    );
  }

  /// Unique subagent run identifier.
  final String subagentId;

  /// Assigned role title.
  final String role;

  /// Model tier (`fast`, `reasoning`, `inherit`).
  final String modelTier;

  /// Live status string (`running`, `completed`, `failed`, ...).
  final String status;

  /// Live decode speed in tokens/sec.
  final double tokensPerSec;

  /// Expandable step log lines.
  final List<String> stepLogs;

  /// Whether the per-subagent stop control is active.
  final bool canStop;
}
