import '../../../rust/api/workspace_inspect.dart';
import 'artifact.dart';
import 'studio_tab.dart';
import 'webview_observation_event.dart';

/// Immutable UI state for the Studio surface across desktop, tablet, and mobile (L27.8, L27.13–L27.15).
class StudioState {
  /// All known artifacts registered in the active session, keyed by artifact ID.
  final Map<String, ArtifactRecord> artifacts;

  /// Identifier of the currently viewed/scrubbed artifact.
  final String? activeArtifactId;

  /// Direct active artifact reference if supplied.
  final ArtifactRecord? explicitActiveArtifact;

  /// Whether the Studio workbench/sheet is currently open.
  final bool isOpen;

  /// Whether full-screen immersive mode is active (100% viewport).
  final bool isFullScreen;

  /// Current mobile sheet snap fraction (`0.45` Peek, `0.92` Expanded, `1.0` Full-Screen).
  final double sheetSnapPoint;

  /// Currently selected tab in Expanded/Desktop workbench view.
  final StudioTab activeTab;

  /// Whether inline version diff comparison mode is enabled.
  final bool compareDiff;

  /// Baseline version index used for diff comparison (e.g. compare v1 against current v2).
  final int compareOldVersion;

  /// Desktop resizable split panel width in logical pixels.
  final double splitWidth;

  /// Live telemetry and console observation events captured from WebView sandbox.
  final List<WebViewObservationEvent> events;

  /// Latest Rust workspace & terminal snapshot from `inspectStudioSnapshot()` (`L92.B.2`).
  final StudioSnapshot? workspaceSnapshot;

  /// Most recent error recorded while refreshing [workspaceSnapshot].
  final String? workspaceSnapshotError;

  const StudioState({
    this.artifacts = const <String, ArtifactRecord>{},
    this.activeArtifactId,
    this.explicitActiveArtifact,
    this.isOpen = true,
    this.isFullScreen = false,
    this.sheetSnapPoint = 0.45,
    this.activeTab = StudioTab.preview,
    this.compareDiff = false,
    this.compareOldVersion = 1,
    this.splitWidth = 460.0,
    this.events = const <WebViewObservationEvent>[],
    this.workspaceSnapshot,
    this.workspaceSnapshotError,
  });

  /// The currently active artifact record.
  ArtifactRecord? get activeArtifact {
    if (explicitActiveArtifact != null) return explicitActiveArtifact;
    if (activeArtifactId != null && artifacts.containsKey(activeArtifactId)) {
      return artifacts[activeArtifactId];
    }
    return artifacts.isNotEmpty ? artifacts.values.last : null;
  }

  /// True if an artifact is selected and available.
  bool get hasActiveArtifact => activeArtifact != null;

  /// Total count of artifacts in the active conversation.
  int get artifactCount => artifacts.length;

  /// Alias for `isOpen`.
  bool get isSheetOpen => isOpen;

  /// Count of runtime error observation events.
  int get errorCount {
    var count = 0;
    for (final ev in events) {
      if (ev is RuntimeErrorObservationEvent ||
          ev is UnhandledRejectionObservationEvent) {
        count++;
      } else if (ev is ConsoleLogObservationEvent &&
          ev.level == LogLevel.error) {
        count++;
      }
    }
    return count;
  }

  /// Count of runtime warning observation events.
  int get warningCount {
    var count = 0;
    for (final ev in events) {
      if (ev is ConsoleLogObservationEvent && ev.level == LogLevel.warn) {
        count++;
      }
    }
    return count;
  }

  StudioState copyWith({
    Map<String, ArtifactRecord>? artifacts,
    String? activeArtifactId,
    ArtifactRecord? Function()? activeArtifact,
    bool? isOpen,
    bool? isFullScreen,
    double? sheetSnapPoint,
    StudioTab? activeTab,
    bool? compareDiff,
    int? compareOldVersion,
    double? splitWidth,
    List<WebViewObservationEvent>? events,
    bool? isSheetOpen,
    bool clearActiveArtifact = false,
    StudioSnapshot? workspaceSnapshot,
    String? workspaceSnapshotError,
    bool clearWorkspaceSnapshotError = false,
  }) {
    return StudioState(
      artifacts: artifacts ?? this.artifacts,
      activeArtifactId: clearActiveArtifact
          ? null
          : (activeArtifactId ?? this.activeArtifactId),
      explicitActiveArtifact: activeArtifact != null
          ? activeArtifact()
          : (clearActiveArtifact ? null : explicitActiveArtifact),
      isOpen: isOpen ?? (isSheetOpen ?? this.isOpen),
      isFullScreen: isFullScreen ?? this.isFullScreen,
      sheetSnapPoint: sheetSnapPoint ?? this.sheetSnapPoint,
      activeTab: activeTab ?? this.activeTab,
      compareDiff: compareDiff ?? this.compareDiff,
      compareOldVersion: compareOldVersion ?? this.compareOldVersion,
      splitWidth: splitWidth ?? this.splitWidth,
      events: events ?? this.events,
      workspaceSnapshot: workspaceSnapshot ?? this.workspaceSnapshot,
      workspaceSnapshotError: clearWorkspaceSnapshotError
          ? null
          : (workspaceSnapshotError ?? this.workspaceSnapshotError),
    );
  }
}
