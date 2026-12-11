import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/timeline_constants.dart';
import 'package:flutter/foundation.dart';

enum RewindMode {
  continueOnly(
    StringConstants.continueFromHere,
    TimelineConstants.rewindSlashModeConversation,
  ),
  restoreAndContinue(
    StringConstants.restoreFilesAndContinue,
    TimelineConstants.rewindSlashModeBoth,
  ),
  restoreOnly(
    StringConstants.restoreFilesOnly,
    TimelineConstants.rewindSlashModeCode,
  );

  final String label;
  final String slashToken;
  const RewindMode(this.label, this.slashToken);
}

enum SideEffectKind {
  shellExecution('Shell execution'),
  networkMutation('Network mutation'),
  externalMcpCall('External MCP call');

  final String label;
  const SideEffectKind(this.label);
}

@immutable
class SideEffectRecord {
  final SideEffectKind kind;
  final String description;

  const SideEffectRecord({required this.kind, required this.description});
}

/// How a file was touched inside a rewindable range.
///
/// [label] is the human-readable verb rendered next to the path. It never
/// carries a VCS sigil: the dialog is read by users, not by `patch`.
enum FileChangeType {
  added('added'),
  modified('modified'),
  deleted('deleted');

  const FileChangeType(this.label);

  final String label;
}

@immutable
class FileChange {
  final String path;
  final FileChangeType changeType;

  const FileChange({required this.path, required this.changeType});
}

@immutable
class TurnTimelineNode {
  final String turnId;
  final String branchId;
  final String promptSnippet;
  final String tokenCostBadge;
  final int touchedFilesCountBadge;
  final DateTime timestamp;
  final List<TurnTimelineNode> childrenBranches;

  const TurnTimelineNode({
    required this.turnId,
    required this.branchId,
    required this.promptSnippet,
    required this.tokenCostBadge,
    required this.touchedFilesCountBadge,
    required this.timestamp,
    required this.childrenBranches,
  });

  /// Returns this node and all descendant branch nodes in pre-order traversal.
  List<TurnTimelineNode> flatten() {
    final List<TurnTimelineNode> result = <TurnTimelineNode>[this];
    for (final TurnTimelineNode child in childrenBranches) {
      result.addAll(child.flatten());
    }
    return result;
  }
}

@immutable
class RewindPlan {
  final RewindMode mode;
  final List<FileChange> filesRestored;
  final List<SideEffectRecord> irreversible;

  const RewindPlan({
    required this.mode,
    required this.filesRestored,
    required this.irreversible,
  });

  RewindPlan copyWith({
    RewindMode? mode,
    List<FileChange>? filesRestored,
    List<SideEffectRecord>? irreversible,
  }) {
    return RewindPlan(
      mode: mode ?? this.mode,
      filesRestored: filesRestored ?? this.filesRestored,
      irreversible: irreversible ?? this.irreversible,
    );
  }
}

@immutable
class RewindPreviewState {
  final RewindPlan? plan;
  final bool isAnonymousMode;

  const RewindPreviewState({this.plan, this.isAnonymousMode = false});
}
