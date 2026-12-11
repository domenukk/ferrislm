import '../../../rust/api/mirror/models.dart';
import 'config_change_preview.dart';

/// Represents an active interactive tool execution authorization request.
class ToolApprovalRequest {
  final String id;
  final String toolName;
  final String formattedArgs;
  final String provenanceTurnId;
  final ApprovalDecision? resolvedDecision;
  final ConfigChangePreview? configPreview;

  const ToolApprovalRequest({
    required this.id,
    required this.toolName,
    required this.formattedArgs,
    required this.provenanceTurnId,
    this.resolvedDecision,
    this.configPreview,
  });

  bool get isPending => resolvedDecision == null;

  ToolApprovalRequest copyWith({
    String? id,
    String? toolName,
    String? formattedArgs,
    String? provenanceTurnId,
    ApprovalDecision? resolvedDecision,
    ConfigChangePreview? configPreview,
  }) {
    return ToolApprovalRequest(
      id: id ?? this.id,
      toolName: toolName ?? this.toolName,
      formattedArgs: formattedArgs ?? this.formattedArgs,
      provenanceTurnId: provenanceTurnId ?? this.provenanceTurnId,
      resolvedDecision: resolvedDecision ?? this.resolvedDecision,
      configPreview: configPreview ?? this.configPreview,
    );
  }
}
