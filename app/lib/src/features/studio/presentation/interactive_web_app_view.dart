import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/widgets/flm_commentable_selection_area.dart';
import '../models/artifact.dart';
import '../providers/studio_provider.dart';
import 'studio_preview_tab.dart' show resolveStudioWorkspaceAsset;
import 'webview_sandbox_bridge.dart';

/// Sandboxed interactive web application preview and source inspector.
class InteractiveWebAppView extends StatefulWidget {
  final ArtifactRecord artifact;

  const InteractiveWebAppView({super.key, required this.artifact});

  @override
  State<InteractiveWebAppView> createState() => _InteractiveWebAppViewState();
}

enum ViewportMode { desktop, mobile, tablet }

class _InteractiveWebAppViewState extends State<InteractiveWebAppView> {
  bool _showSource = false;
  ViewportMode _viewportMode = ViewportMode.desktop;
  int _reloadKey = 0;

  @override
  void didUpdateWidget(covariant InteractiveWebAppView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.artifact.currentContent != widget.artifact.currentContent) {
      _reloadKey++;
    }
  }

  void _reload() {
    setState(() {
      _reloadKey++;
    });
  }

  void _setViewport(ViewportMode mode) {
    setState(() {
      _viewportMode = mode;
    });
  }

  void _copyBundle() {
    Clipboard.setData(ClipboardData(text: widget.artifact.currentContent));
    NotificationCoordinator.notifyFromSnackBar(
      context,
      const SnackBar(
        content: Text(StudioAndAttachmentStrings.htmlBundleCopied),
        duration: Duration(seconds: 2),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final content = widget.artifact.currentContent;

    return Material(
      color: theme.colorScheme.surface,
      child: Column(
        children: <Widget>[
          _buildToolbar(theme),
          const Divider(height: 1.0),
          Expanded(
            child: _showSource
                ? _buildSourceView(theme, content)
                : _buildSandboxPreview(theme, content),
          ),
        ],
      ),
    );
  }

  Widget _buildToolbar(ThemeData theme) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isNarrow =
            constraints.maxWidth < LayoutConstants.phoneBreakpoint;
        final bool isUltraNarrow = constraints.maxWidth < 340.0;
        return Container(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
            vertical: LayoutConstants.spacingSmall,
          ),
          color: theme.colorScheme.surfaceContainerLowest,
          child: Row(
            children: <Widget>[
              Expanded(
                child: _buildSandboxUrlBadge(
                  theme,
                  isUltraNarrow: isUltraNarrow,
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingTiny),
              if (!isNarrow && !_showSource) ..._buildViewportButtons(theme),
              IconButton(
                visualDensity: VisualDensity.compact,
                style: IconButton.styleFrom(
                  tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                ),
                icon: const Icon(
                  Icons.refresh,
                  size: LayoutConstants.iconSizeSmall,
                ),
                tooltip: StringConstants.reloadApp,
                constraints: const BoxConstraints(
                  minWidth: 28.0,
                  minHeight: 28.0,
                ),
                padding: EdgeInsets.zero,
                onPressed: _reload,
              ),
              IconButton(
                visualDensity: VisualDensity.compact,
                style: IconButton.styleFrom(
                  tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                ),
                icon: const Icon(
                  Icons.copy,
                  size: LayoutConstants.iconSizeSmall,
                ),
                tooltip: StudioAndAttachmentStrings.copyHtmlBundle,
                constraints: const BoxConstraints(
                  minWidth: 28.0,
                  minHeight: 28.0,
                ),
                padding: EdgeInsets.zero,
                onPressed: _copyBundle,
              ),
              const SizedBox(width: 4.0),
              _buildModeSegmentedButton(isNarrow: isNarrow),
            ],
          ),
        );
      },
    );
  }

  Widget _buildSandboxUrlBadge(ThemeData theme, {required bool isUltraNarrow}) {
    final Uri? liveLoopback = StudioNotifier.extractLiveLoopbackUri(
      widget.artifact.currentContent,
    );
    final String addressText = liveLoopback != null
        ? liveLoopback.toString()
        : '${StringConstants.flmSandboxScheme}${widget.artifact.projectId}/${widget.artifact.id}.html';
    return Tooltip(
      message: liveLoopback != null
          ? liveLoopback.toString()
          : StringConstants.sandboxedRuntimeBanner,
      child: Container(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingSmall,
          vertical: 4.0,
        ),
        decoration: BoxDecoration(
          color: Colors.teal.withValues(alpha: 0.15),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            const Icon(Icons.shield_outlined, size: 14.0, color: Colors.teal),
            if (!isUltraNarrow) ...<Widget>[
              const SizedBox(width: LayoutConstants.spacingTiny),
              Flexible(
                child: Text(
                  addressText,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: Colors.teal,
                    fontWeight: FontWeight.bold,
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  List<Widget> _buildViewportButtons(ThemeData theme) {
    return <Widget>[
      _buildViewportIconButton(
        theme: theme,
        mode: ViewportMode.desktop,
        icon: Icons.desktop_windows_outlined,
        tooltip: 'Desktop viewport',
      ),
      _buildViewportIconButton(
        theme: theme,
        mode: ViewportMode.tablet,
        icon: Icons.tablet_mac_outlined,
        tooltip: 'Tablet viewport (768px)',
      ),
      _buildViewportIconButton(
        theme: theme,
        mode: ViewportMode.mobile,
        icon: Icons.smartphone_outlined,
        tooltip: 'Mobile viewport (390px)',
      ),
    ];
  }

  Widget _buildViewportIconButton({
    required ThemeData theme,
    required ViewportMode mode,
    required IconData icon,
    required String tooltip,
  }) {
    return IconButton(
      visualDensity: VisualDensity.compact,
      style: IconButton.styleFrom(
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
      ),
      icon: Icon(
        icon,
        size: LayoutConstants.iconSizeSmall,
        color: _viewportMode == mode ? theme.colorScheme.primary : null,
      ),
      tooltip: tooltip,
      constraints: const BoxConstraints(minWidth: 28.0, minHeight: 28.0),
      padding: EdgeInsets.zero,
      onPressed: () => _setViewport(mode),
    );
  }

  Widget _buildModeSegmentedButton({required bool isNarrow}) {
    return SegmentedButton<bool>(
      showSelectedIcon: false,
      segments: <ButtonSegment<bool>>[
        ButtonSegment<bool>(
          value: false,
          icon: const Icon(Icons.play_circle_outline, size: 14.0),
          label: isNarrow ? null : const Text(StringConstants.appTabLabel),
          tooltip: StringConstants.appTabLabel,
        ),
        ButtonSegment<bool>(
          value: true,
          icon: const Icon(Icons.code, size: 14.0),
          label: isNarrow ? null : const Text(StringConstants.source),
          tooltip: StringConstants.source,
        ),
      ],
      selected: <bool>{_showSource},
      onSelectionChanged: (Set<bool> selected) {
        setState(() => _showSource = selected.first);
      },
      style: const ButtonStyle(
        visualDensity: VisualDensity(horizontal: -4.0, vertical: -4.0),
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        padding: WidgetStatePropertyAll<EdgeInsets>(
          EdgeInsets.symmetric(horizontal: 5.0, vertical: 2.0),
        ),
      ),
    );
  }

  Widget _buildSandboxPreview(ThemeData theme, String htmlContent) {
    double? widthConstraint;
    if (_viewportMode == ViewportMode.mobile) widthConstraint = 390.0;
    if (_viewportMode == ViewportMode.tablet) widthConstraint = 768.0;

    return Center(
      key: ValueKey<int>(_reloadKey),
      child: Container(
        width: widthConstraint,
        height: double.infinity,
        decoration: BoxDecoration(
          color: theme.colorScheme.surface,
          border: widthConstraint != null
              ? Border.symmetric(
                  vertical: BorderSide(
                    color: theme.colorScheme.outlineVariant,
                    width: 2.0,
                  ),
                )
              : null,
        ),
        child: WebViewSandboxBridgeWidget(
          key: ValueKey<String>(
            '${widget.artifact.id}-${widget.artifact.currentVersion}-$_reloadKey',
          ),
          htmlContent: htmlContent,
          projectId: widget.artifact.projectId,
          artifactId: widget.artifact.id,
          initialPath: widget.artifact.title,
          resolvePageHtml: (rel) => resolveStudioWorkspaceAsset(context, rel),
          showHeader: false,
        ),
      ),
    );
  }

  Widget _buildSourceView(ThemeData theme, String content) {
    return Container(
      width: double.infinity,
      color: theme.colorScheme.surfaceContainerLowest,
      child: FlmCommentableSelectionArea(
        sourceLabel: widget.artifact.title,
        fullSourceText: content,
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
          child: Text(
            content,
            style: TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: 13.0,
              color: theme.colorScheme.onSurface,
              height: 1.5,
            ),
          ),
        ),
      ),
    );
  }
}
