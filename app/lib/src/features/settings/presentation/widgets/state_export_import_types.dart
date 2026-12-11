export '../../../../core/constants/state_export_import_constants.dart'
    show StateExportImportConstants;
export '../../../../rust/api/state_bundle.dart' show DeepStorageRecoverySummary;

/// Trajectory export window preset options.
enum TrajectoryWindowPreset {
  all,
  last1Day,
  last7Days,
  last30Days,
  custom,
  settingsOnly,
}

/// Conflict resolution policy for cross-device state bundle import (`L73.F.2`).
enum StateImportPolicy { replaceAll, mergeKeepNewer }

/// Options controlling portable `.flmstate` state bundle export (`L73.F.1`).
class StateExportOptions {
  final int? trajectoryDays;
  final bool includeAttachments;
  final bool includeBoxVfsWorkspace;
  final bool includeSecrets;

  const StateExportOptions({
    this.trajectoryDays,
    this.includeAttachments = true,
    this.includeBoxVfsWorkspace = true,
    this.includeSecrets = false,
  });

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is StateExportOptions &&
          runtimeType == other.runtimeType &&
          trajectoryDays == other.trajectoryDays &&
          includeAttachments == other.includeAttachments &&
          includeBoxVfsWorkspace == other.includeBoxVfsWorkspace &&
          includeSecrets == other.includeSecrets;

  @override
  int get hashCode =>
      trajectoryDays.hashCode ^
      includeAttachments.hashCode ^
      includeBoxVfsWorkspace.hashCode ^
      includeSecrets.hashCode;
}

/// Summary metrics returned after importing a `.flmstate` bundle (`L73.F.2`).
class StateImportSummary {
  final int conversationsImported;
  final int timersRearmed;
  final int scriptsRestored;
  final int permissionGrantsLoaded;
  final int checkpointsResumed;
  final int workspaceFilesRestored;

  const StateImportSummary({
    required this.conversationsImported,
    required this.timersRearmed,
    required this.scriptsRestored,
    required this.permissionGrantsLoaded,
    required this.checkpointsResumed,
    this.workspaceFilesRestored = 0,
  });
}
