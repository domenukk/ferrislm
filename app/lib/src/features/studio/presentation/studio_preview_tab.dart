import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../project/providers/project_provider.dart';
import '../models/artifact.dart';
import '../models/webview_observation_event.dart';
import 'webview_sandbox_bridge.dart';

/// Resolves relative workspace assets (`.css`, `.js`, sibling `.html`) from [projectProvider]
/// when [context] sits inside a [ProviderScope] (returning `null` in isolated widget tests).
String? resolveStudioWorkspaceAsset(BuildContext context, String relativePath) {
  final bool hasProviderScope =
      context.findAncestorWidgetOfExactType<UncontrolledProviderScope>() !=
              null ||
          context.findAncestorWidgetOfExactType<ProviderScope>() != null;
  if (!hasProviderScope) {
    return null;
  }
  return ProviderScope.containerOf(context, listen: false)
      .read(projectProvider.notifier)
      .resolveLoadedAssetContent(relativePath);
}

/// Preview canvas supporting responsive device frames and sandboxed execution.
class StudioPreviewTab extends StatefulWidget {
  final ArtifactRecord artifact;
  final ValueChanged<WebViewObservationEvent>? onObservationEvent;
  final WebViewSandboxController? sandboxController;

  const StudioPreviewTab({
    super.key,
    required this.artifact,
    this.onObservationEvent,
    this.sandboxController,
  });

  @override
  State<StudioPreviewTab> createState() => _StudioPreviewTabState();
}

class _StudioPreviewTabState extends State<StudioPreviewTab> {
  @override
  Widget build(BuildContext context) {
    final activeVer = widget.artifact.activeVersion;

    if (widget.artifact.kind == ArtifactKind.interactiveWebApp) {
      return WebViewSandboxBridgeWidget(
        key: ValueKey<String>(
          'wv_${widget.artifact.id}_${activeVer.versionNumber}',
        ),
        htmlContent: activeVer.content,
        projectId: widget.artifact.projectId,
        artifactId: widget.artifact.id,
        initialPath: widget.artifact.title,
        resolvePageHtml: (rel) => resolveStudioWorkspaceAsset(context, rel),
        onObservationEvent: widget.onObservationEvent,
        controller: widget.sandboxController,
      );
    }

    // Default typography reader for Document / Code / other artifact kinds
    final theme = Theme.of(context);
    return Container(
      padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
      child: SingleChildScrollView(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              widget.artifact.title,
              style: theme.textTheme.headlineSmall?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            Text(activeVer.content, style: theme.textTheme.bodyMedium),
          ],
        ),
      ),
    );
  }
}
