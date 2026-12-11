import 'package:flutter/foundation.dart';

import 'tool_visualization_json.dart';

/// Strongly typed classification of the actor that read or modified a file.
enum ActorProvenanceKind {
  /// Main orchestrator agent (`agent_id == 'main'`, no Python script).
  mainAgent(label: 'Main Agent'),

  /// Spawned child subagent (`subagent:<id>`).
  subagent(label: 'Subagent'),

  /// Embedded `monty` Python script (`script_entrypoint != null`).
  pythonScript(label: 'Python Script');

  const ActorProvenanceKind({required this.label});

  /// Display label for the actor class.
  final String label;
}

/// Strongly typed provenance and ledger attribution attached to a file view or diff
/// (`crates/flm-agent/src/tools/fs/ledger.rs`).
@immutable
class FileAccessProvenance {
  /// Creates a typed provenance record.
  const FileAccessProvenance({
    required this.actorBadge,
    required this.agentId,
    required this.scriptEntrypoint,
    required this.sha256,
    required this.ledgerSeq,
  });

  /// Decodes optional provenance fields from a `file_view` or `file_diff` JSON object.
  /// Returns `null` when no provenance metadata was attached.
  static FileAccessProvenance? fromOptionalJson(JsonObjectReader reader) {
    final String? badge =
        reader.optionalString(ToolVisualizationJson.actorBadge);
    final String? agentId =
        reader.optionalString(ToolVisualizationJson.agentId);
    final String? scriptEntrypoint = reader.optionalString(
      ToolVisualizationJson.scriptEntrypoint,
    );
    final String? sha256 = reader.optionalString(ToolVisualizationJson.sha256);
    final int? ledgerSeq = reader.optionalInt(ToolVisualizationJson.ledgerSeq);
    if (badge == null &&
        agentId == null &&
        scriptEntrypoint == null &&
        sha256 == null &&
        ledgerSeq == null) {
      return null;
    }
    return FileAccessProvenance(
      actorBadge: badge ?? (agentId ?? 'main'),
      agentId: agentId ?? 'main',
      scriptEntrypoint: scriptEntrypoint,
      sha256: sha256,
      ledgerSeq: ledgerSeq,
    );
  }

  /// Compact display badge (`main · edit_file`, `sub_1 [coder] · py#a1b2c3d4 · open(w)`).
  final String actorBadge;

  /// Identifier of the agent (`main` or subagent ID).
  final String agentId;

  /// Python VFS entrypoint (`open(w)`, `replace_file_content`, etc.) when executed by a script.
  final String? scriptEntrypoint;

  /// Lowercase hex SHA-256 digest of the file snapshot.
  final String? sha256;

  /// Monotonic sequence number in the workspace `FileAccessLedger`.
  final int? ledgerSeq;

  /// Classifies the actor kind for badge styling and iconography.
  ActorProvenanceKind get kind {
    if (scriptEntrypoint != null && scriptEntrypoint!.isNotEmpty) {
      return ActorProvenanceKind.pythonScript;
    }
    if (agentId != 'main' && agentId.isNotEmpty) {
      return ActorProvenanceKind.subagent;
    }
    return ActorProvenanceKind.mainAgent;
  }

  /// First 12 hex characters of [sha256], if present.
  String? get shortSha256 {
    final String? full = sha256;
    if (full == null || full.isEmpty) {
      return null;
    }
    return full.length > 12 ? full.substring(0, 12) : full;
  }
}
