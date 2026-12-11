import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/services/turn_control_and_handoff_ffi_bridge.dart';
import '../../../rust/api/workspace_inspect.dart';
import '../../../rust/frb_generated.dart';
import '../models/artifact.dart';
import '../models/studio_state.dart';
import '../models/studio_tab.dart';
import '../models/webview_observation_event.dart';

export '../models/studio_state.dart';

/// Notifier managing responsive studio surface state, active artifacts, version scrubbing, and WebView telemetry (L27.8, L27.13–L27.15).
class StudioNotifier extends StateNotifier<StudioState> {
  static const String _loopbackDataAttr = 'data-flm-loopback-url="';
  static const String _loopbackIpHost = '127.0.0.1';
  static const String _localhostHost = 'localhost';
  static const String _httpScheme = 'http';
  static const String _loopbackArtifactIdPrefix = 'live_loopback_';
  static const String _htmlFileArtifactIdPrefix = 'art_';

  StudioNotifier() : super(const StudioState());

  final Map<String, String> _htmlSourcePathsByArtifactId = <String, String>{};

  /// Workspace-relative HTML source path backing [artifactId], if opened from Files (`P1-3`).
  String? sourceFilePathForArtifact(String artifactId) =>
      _htmlSourcePathsByArtifactId[artifactId];

  /// Immutable view of all tracked HTML artifact ID -> workspace file path bindings (`P1-3`).
  Map<String, String> get htmlSourcePathsByArtifactId =>
      Map<String, String>.unmodifiable(_htmlSourcePathsByArtifactId);

  static String _escapeHtmlAttr(String input) => input
      .replaceAll('&', '&amp;')
      .replaceAll('"', '&quot;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;');

  /// Validates that [uri] targets an explicit `http://127.0.0.1:<port>` or
  /// `http://localhost:<port>` loopback dev server.
  static bool isAllowedLoopbackUri(Uri uri) =>
      uri.scheme.toLowerCase() == _httpScheme &&
      (uri.host == _loopbackIpHost ||
          uri.host.toLowerCase() == _localhostHost) &&
      uri.hasPort &&
      uri.port >= 1 &&
      uri.port <= 65535;

  /// Extracts the live loopback server [Uri] when [htmlContent] wraps a local
  /// dev server preview created by [openLiveLoopbackPreview].
  static Uri? extractLiveLoopbackUri(String htmlContent) {
    final int attrIdx = htmlContent.indexOf(_loopbackDataAttr);
    if (attrIdx < 0) return null;
    final int valStart = attrIdx + _loopbackDataAttr.length;
    final int valEnd = htmlContent.indexOf('"', valStart);
    if (valEnd <= valStart) return null;
    final String rawUrl = htmlContent
        .substring(valStart, valEnd)
        .replaceAll('&quot;', '"')
        .replaceAll('&amp;', '&');
    final Uri? parsed = Uri.tryParse(rawUrl);
    if (parsed == null || !isAllowedLoopbackUri(parsed)) return null;
    return parsed;
  }

  /// Builds a sandboxed Studio WebView HTML shell embedding a live loopback URL.
  static String buildLiveLoopbackPreviewHtml(Uri uri) {
    final String escapedUrl = _escapeHtmlAttr(uri.toString());
    final String escapedLabel = _escapeHtmlAttr('${uri.host}:${uri.port}');
    return '''
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Live Preview · $escapedLabel</title>
  <style>
    html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; }
    iframe { border: 0; width: 100%; height: 100%; display: block; }
  </style>
</head>
<body data-flm-loopback-url="$escapedUrl">
  <iframe src="$escapedUrl" title="Live Preview $escapedLabel"></iframe>
  <noscript><a href="$escapedUrl">Open $escapedUrl</a></noscript>
</body>
</html>
''';
  }

  /// Opens a workspace `.html` / `.htm` file directly in Studio's interactive Web Sandbox,
  /// tracking [filePath] so workspace mutations auto-refresh the preview (`P1-3`).
  ArtifactRecord openHtmlLivePreview({
    required String filePath,
    required String fileName,
    required String htmlContent,
    String projectId = 'workspace',
    double snapPoint = 0.92,
  }) {
    final String artifactId = '$_htmlFileArtifactIdPrefix${filePath.hashCode}';
    _htmlSourcePathsByArtifactId[artifactId] = filePath;
    final ArtifactRecord? existing = state.artifacts[artifactId];
    final ArtifactRecord artifact = existing != null
        ? (existing.latestContent == htmlContent
            ? existing
            : existing.addVersion(
                htmlContent,
                summary: 'Updated from $filePath',
              ))
        : ArtifactRecord.initial(
            id: artifactId,
            projectId: projectId,
            kind: ArtifactKind.interactiveWebApp,
            title: fileName,
            content: htmlContent,
          );
    openArtifact(artifact, snapPoint: snapPoint, tab: StudioTab.preview);
    return artifact;
  }

  /// Refreshes a previously opened HTML live preview artifact in-place when its source
  /// workspace file or relative CSS/JS assets change (`P1-3`).
  void refreshHtmlLivePreview({
    required String artifactId,
    required String htmlContent,
  }) {
    final ArtifactRecord? existing = state.artifacts[artifactId];
    if (existing == null || existing.latestContent == htmlContent) return;
    final String sourcePath =
        _htmlSourcePathsByArtifactId[artifactId] ?? existing.title;
    final ArtifactRecord updated = existing.addVersion(
      htmlContent,
      summary: 'Refreshed from $sourcePath',
    );
    final Map<String, ArtifactRecord> updatedArtifacts =
        Map<String, ArtifactRecord>.from(state.artifacts);
    updatedArtifacts[artifactId] = updated;
    final bool isActive = state.activeArtifactId == artifactId ||
        state.activeArtifact?.id == artifactId;
    state = state.copyWith(
      artifacts: updatedArtifacts,
      activeArtifact: isActive ? () => updated : null,
    );
  }

  /// Opens a running local dev server (`http://127.0.0.1:<port>` or `http://localhost:<port>`)
  /// directly inside Studio's interactive Web Sandbox preview.
  ArtifactRecord openLiveLoopbackPreview(
    Uri uri, {
    String? title,
    String projectId = 'workspace',
    double snapPoint = 0.92,
  }) {
    if (!isAllowedLoopbackUri(uri)) {
      throw ArgumentError.value(
        uri,
        'uri',
        'Live preview only accepts http://127.0.0.1:<port> or http://localhost:<port>.',
      );
    }
    final ArtifactRecord artifact = ArtifactRecord.initial(
      id: '$_loopbackArtifactIdPrefix${uri.port}',
      projectId: projectId,
      kind: ArtifactKind.interactiveWebApp,
      title: title ?? '${uri.host}:${uri.port}',
      content: buildLiveLoopbackPreviewHtml(uri),
    );
    openArtifact(artifact, snapPoint: snapPoint, tab: StudioTab.preview);
    return artifact;
  }

  /// Refreshes the Rust workspace and terminal snapshot via `inspectStudioSnapshot()` (`L92.B.2`).
  Future<StudioSnapshot?> refreshWorkspaceSnapshot() async {
    try {
      final StudioSnapshot snapshot =
          await TurnControlAndHandoffFfiBridge.instance.inspectStudioSnapshot();
      if (!mounted) return snapshot;
      state = state.copyWith(
        workspaceSnapshot: snapshot,
        clearWorkspaceSnapshotError: true,
      );
      return snapshot;
    } catch (err, st) {
      if (!RustLib.instance.initialized &&
          (err is UnimplementedError || err is StateError)) {
        return state.workspaceSnapshot;
      }
      debugPrint('[StudioNotifier] inspectStudioSnapshot failed: $err\n$st');
      if (mounted) {
        state = state.copyWith(workspaceSnapshotError: err.toString());
      }
      return null;
    }
  }

  /// Opens an artifact in the studio and focuses it.
  void openArtifact(
    ArtifactRecord artifact, {
    double snapPoint = 0.45,
    StudioTab tab = StudioTab.preview,
  }) {
    final updatedArtifacts = Map<String, ArtifactRecord>.from(state.artifacts);
    updatedArtifacts[artifact.id] = artifact;

    state = state.copyWith(
      artifacts: updatedArtifacts,
      activeArtifactId: artifact.id,
      activeArtifact: () => artifact,
      isOpen: true,
      isFullScreen: snapPoint >= 0.99,
      sheetSnapPoint: snapPoint,
      activeTab: tab,
      compareDiff: false,
    );
    if (tab == StudioTab.activityConsole || tab == StudioTab.files) {
      unawaited(refreshWorkspaceSnapshot());
    }
  }

  /// Opens an existing registered artifact by identifier.
  void openArtifactById(String id, {double snapPoint = 0.45}) {
    if (!state.artifacts.containsKey(id)) return;
    final artifact = state.artifacts[id];
    state = state.copyWith(
      activeArtifactId: id,
      activeArtifact: () => artifact,
      isOpen: true,
      isFullScreen: snapPoint >= 0.99,
      sheetSnapPoint: snapPoint,
    );
  }

  /// Sets the active artifact or clears it.
  void setActiveArtifact(ArtifactRecord? artifact) {
    if (artifact == null) {
      state = state.copyWith(clearActiveArtifact: true, isOpen: false);
    } else {
      openArtifact(artifact);
    }
  }

  /// Closes the studio sheet / workbench.
  void closeStudio() {
    state = state.copyWith(isOpen: false, isFullScreen: false);
  }

  /// Toggles visibility of the studio workbench / sheet.
  void toggleStudio() {
    state = state.copyWith(isOpen: !state.isOpen, isFullScreen: false);
  }

  /// Toggles or sets full-screen immersive mode.
  void setFullScreen(bool fullScreen) {
    state = state.copyWith(
      isFullScreen: fullScreen,
      sheetSnapPoint: fullScreen ? 1.0 : 0.92,
    );
  }

  /// Updates the mobile bottom sheet snap point fraction.
  void setSheetSnapPoint(double snapPoint) {
    state = state.copyWith(
      sheetSnapPoint: snapPoint,
      isFullScreen: snapPoint >= 0.99,
    );
  }

  /// Direct setter for sheet open state.
  void setSheetOpen(bool open) {
    state = state.copyWith(isOpen: open, isFullScreen: false);
  }

  /// Switches active tab in Expanded / Desktop workbench.
  void selectTab(StudioTab tab) {
    state = state.copyWith(activeTab: tab);
    if (tab == StudioTab.activityConsole || tab == StudioTab.files) {
      unawaited(refreshWorkspaceSnapshot());
    }
  }

  /// Alias for `selectTab`.
  void setTab(StudioTab tab) => selectTab(tab);

  /// Opens the interactive terminal & IPython console in the Studio workbench.
  void openTerminalConsole({double snapPoint = 0.55}) {
    state = state.copyWith(
      isOpen: true,
      isFullScreen: snapPoint >= 0.99,
      sheetSnapPoint: snapPoint,
      activeTab: StudioTab.terminal,
    );
    unawaited(refreshWorkspaceSnapshot());
  }

  /// Scrubs active version for a given artifact.
  void scrubVersion(String artifactId, int version) {
    final current = state.artifacts[artifactId] ?? state.activeArtifact;
    if (current == null) return;

    final scrubbed = current.scrubToVersion(version);
    final updatedArtifacts = Map<String, ArtifactRecord>.from(state.artifacts);
    updatedArtifacts[current.id] = scrubbed;

    final int nextCompareOldVersion = (state.compareDiff &&
            scrubbed.currentVersion == state.compareOldVersion)
        ? (scrubbed.currentVersion > 1
            ? scrubbed.currentVersion - 1
            : (scrubbed.versions.length > 1 ? 2 : 1))
        : state.compareOldVersion;

    state = state.copyWith(
      artifacts: updatedArtifacts,
      activeArtifact: () => scrubbed,
      compareOldVersion: nextCompareOldVersion,
    );
  }

  /// Toggles inline version diff comparison mode.
  void toggleCompareDiff({bool? enabled, int? oldVersion}) {
    final newEnabled = enabled ?? !state.compareDiff;
    final defaultOld = (state.activeArtifact?.currentVersion ?? 2) > 1
        ? (state.activeArtifact!.currentVersion - 1)
        : 1;

    state = state.copyWith(
      compareDiff: newEnabled,
      compareOldVersion:
          oldVersion ?? (newEnabled ? defaultOld : state.compareOldVersion),
    );
  }

  /// Selects the baseline version for diff comparison.
  void setCompareOldVersion(int oldVersion) {
    state = state.copyWith(compareOldVersion: oldVersion);
  }

  /// Updates the desktop split panel width (clamped 320 to 800 dp).
  void setSplitWidth(double width) {
    final clamped = width.clamp(320.0, 800.0);
    state = state.copyWith(splitWidth: clamped);
  }

  /// Upserts or adds a new version to an artifact.
  void upsertArtifact(ArtifactRecord artifact) {
    final updatedArtifacts = Map<String, ArtifactRecord>.from(state.artifacts);
    updatedArtifacts[artifact.id] = artifact;

    final shouldActivate =
        state.activeArtifactId == null || state.activeArtifactId == artifact.id;

    state = state.copyWith(
      artifacts: updatedArtifacts,
      activeArtifactId: shouldActivate ? artifact.id : state.activeArtifactId,
      activeArtifact: shouldActivate ? () => artifact : null,
    );
  }

  /// Appends a live telemetry event from the WebView sandbox.
  void recordObservationEvent(WebViewObservationEvent event) {
    final updatedEvents = List<WebViewObservationEvent>.from(state.events)
      ..add(event);
    state = state.copyWith(events: updatedEvents);
  }

  /// Clears recorded telemetry events.
  void clearObservationEvents() {
    state = state.copyWith(events: const <WebViewObservationEvent>[]);
  }

  /// Alias for `clearObservationEvents`.
  void clearLogs() => clearObservationEvents();

  /// Alias for `closeStudio`.
  void closeArtifact() => closeStudio();

  /// Selects active version by 0-based index.
  void selectVersion(int index) {
    final active = state.activeArtifact;
    if (active != null) {
      scrubVersion(active.id, index + 1);
    }
  }

  /// Patches active artifact with new content and switches to preview.
  void patchArtifact({required String newContent, String summary = ''}) {
    final active = state.activeArtifact ??
        (state.artifacts.isNotEmpty ? state.artifacts.values.last : null);
    if (active == null) return;
    final updated = active.addVersion(newContent, summary: summary);
    final updatedArtifacts = Map<String, ArtifactRecord>.from(state.artifacts);
    updatedArtifacts[active.id] = updated;
    clearObservationEvents();
    state = state.copyWith(
      artifacts: updatedArtifacts,
      activeArtifactId: active.id,
      activeArtifact: () => updated,
      activeTab: StudioTab.preview,
    );
  }

  /// Scans assistant message text for `<flm-artifact ...>...</flm-artifact>` tags and registers them.
  List<ArtifactRecord> parseAndRegisterEnvelopes(String messageText) {
    final detected = ArtifactRecord.parseEnvelopes(messageText);
    if (detected.isEmpty) return const <ArtifactRecord>[];

    final updatedArtifacts = Map<String, ArtifactRecord>.from(state.artifacts);
    ArtifactRecord? lastRegistered;

    for (final env in detected) {
      final existing = updatedArtifacts[env.id];
      if (existing != null) {
        if (existing.latestContent != env.latestContent) {
          final updated = existing.addVersion(env.latestContent);
          final withMeta = updated.copyWith(
            title: env.title.isNotEmpty ? env.title : existing.title,
            kind: env.kind,
          );
          updatedArtifacts[env.id] = withMeta;
          lastRegistered = withMeta;
        } else {
          lastRegistered = existing;
        }
      } else {
        updatedArtifacts[env.id] = env;
        lastRegistered = env;
      }
    }

    state = state.copyWith(
      artifacts: updatedArtifacts,
      activeArtifactId: lastRegistered?.id ?? state.activeArtifactId,
      activeArtifact: lastRegistered != null ? () => lastRegistered : null,
    );

    return detected
        .map((e) => updatedArtifacts[e.id])
        .whereType<ArtifactRecord>()
        .toList();
  }

  /// Clears all artifacts and closes studio (e.g. on new chat).
  void clear() {
    _htmlSourcePathsByArtifactId.clear();
    state = const StudioState();
  }
}

/// Global provider for ferrisLM Studio state and controls.
final studioProvider = StateNotifierProvider<StudioNotifier, StudioState>((
  ref,
) {
  return StudioNotifier();
});
