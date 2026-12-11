import '../data/trajectory_maintenance_policy.dart';
import 'settings_provider.dart';

/// Extension on [ConfigProjectionNotifier] coordinating session trajectory maintenance settings.
extension SettingsTrajectoryMaintenanceCoordinator on ConfigProjectionNotifier {
  /// Sets `[session].compression_mode`.
  Future<void> setTrajectoryCompressionMode(TrajectoryCompressionMode mode) =>
      setTrajectoryMaintenance(
        currentState.trajectoryMaintenance.copyWith(compressionMode: mode),
      );

  /// Sets `[session].compress_after_days`.
  Future<void> setCompressAfterDays(int days) => setTrajectoryMaintenance(
        currentState.trajectoryMaintenance.copyWith(compressAfterDays: days),
      );

  /// Sets `[session].retention_days`.
  Future<void> setConversationRetentionDays(int days) =>
      setTrajectoryMaintenance(
        currentState.trajectoryMaintenance.copyWith(retentionDays: days),
      );

  /// Sets `[session].artifact_cleanup_policy`.
  Future<void> setArtifactCleanupPolicy(ArtifactCleanupPolicy policy) =>
      setTrajectoryMaintenance(
        currentState.trajectoryMaintenance
            .copyWith(artifactCleanupPolicy: policy),
      );

  /// Sets `[session].preserve_bookmarked_conversations`.
  Future<void> setPreserveBookmarkedConversations(bool preserve) =>
      setTrajectoryMaintenance(
        currentState.trajectoryMaintenance.copyWith(
          preserveBookmarkedConversations: preserve,
        ),
      );
}
