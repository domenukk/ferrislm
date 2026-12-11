import '../models/composer_state.dart';
import '../models/trajectory_quote_link.dart';
import '../models/trajectory_ref.dart';

/// Reconciles, combines, and filters [TrajectoryRef] chips and [TrajectoryQuoteLink] markdown links.
abstract final class ComposerTrajectoryReconciler {
  const ComposerTrajectoryReconciler._();

  /// Combines extracted trajectory markdown [links] with [visibleText].
  static String combineQuoteLinksAndText(
    List<TrajectoryQuoteLink> links,
    String visibleText,
  ) {
    if (links.isEmpty) {
      return visibleText;
    }
    final prefix = links.map((q) => q.rawMarkdown).join('\n');
    final trimmedVisible = visibleText.trim();
    if (trimmedVisible.isEmpty) {
      return '$prefix ';
    }
    return '$prefix\n$visibleText';
  }

  /// Reconciles a list of [refs] against active and inactive message branches.
  static List<TrajectoryRef> reconcileRefs({
    required List<TrajectoryRef> refs,
    required Set<String> activeMessageIds,
    Set<String> inactiveBranchMessageIds = const <String>{},
    Map<String, int>? activeTurnNumbersByMessageId,
  }) {
    return refs
        .map(
          (ref) => ref.reconcileWithTrajectory(
            activeMessageIds: activeMessageIds,
            inactiveBranchMessageIds: inactiveBranchMessageIds,
            activeTurnNumbersByMessageId: activeTurnNumbersByMessageId,
          ),
        )
        .toList(growable: false);
  }

  /// Resolves the lifecycle statuses of all [links] against active/inactive branches.
  static Map<String, TrajectoryRefResolutionStatus> resolveQuoteStatuses({
    required List<TrajectoryQuoteLink> links,
    required Set<String> activeMessageIds,
    Set<String> inactiveBranchMessageIds = const <String>{},
  }) {
    final Map<String, TrajectoryRefResolutionStatus> statuses =
        <String, TrajectoryRefResolutionStatus>{};
    for (final link in links) {
      final status = TrajectoryRef.resolveQuoteLinkStatus(
        link,
        activeMessageIds: activeMessageIds,
        inactiveBranchMessageIds: inactiveBranchMessageIds,
      );
      statuses[link.rawMarkdown] = status;
      statuses[link.messageId] = status;
    }
    return statuses;
  }

  /// Filters out obsolete/deleted [TrajectoryRef] chips.
  static List<TrajectoryRef> filterObsoleteRefs(
    List<TrajectoryRef> refs, {
    bool includeInactiveBranches = false,
  }) {
    bool keep(TrajectoryRefResolutionStatus s) =>
        !s.isDeletedOrObsolete &&
        (!includeInactiveBranches || !s.isBranchInactive);
    return refs
        .where((ref) => keep(ref.effectiveResolutionStatus))
        .toList(growable: false);
  }

  /// Filters out obsolete/deleted [TrajectoryQuoteLink] items based on [state].
  static List<TrajectoryQuoteLink> filterObsoleteQuoteLinks(
    List<TrajectoryQuoteLink> links,
    ComposerState state, {
    bool includeInactiveBranches = false,
  }) {
    bool keep(TrajectoryRefResolutionStatus s) =>
        !s.isDeletedOrObsolete &&
        (!includeInactiveBranches || !s.isBranchInactive);
    return links
        .where((link) => keep(state.resolutionStatusForQuoteLink(link)))
        .toList(growable: false);
  }
}
