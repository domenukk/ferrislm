import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/studio_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../../core/widgets/flm_commentable_selection_area.dart';
import '../models/artifact.dart';
import '../models/mermaid_diagram_parser.dart';
import 'mermaid_graph_canvas.dart';

export '../models/mermaid_diagram_parser.dart';
export 'mermaid_graph_canvas.dart';

/// Interactive vector diagram view supporting Mermaid diagrams and SVG with pan/zoom (`L145.C.2`, `L173.B.2`).
class VisualDiagramView extends StatefulWidget {
  final ArtifactRecord artifact;
  final bool embeddedInStudio;

  const VisualDiagramView({
    super.key,
    required this.artifact,
    this.embeddedInStudio = false,
  });

  @override
  State<VisualDiagramView> createState() => _VisualDiagramViewState();
}

class _VisualDiagramViewState extends State<VisualDiagramView> {
  static const MermaidDiagramParser _parser = MermaidDiagramParser();
  static const double _maxZoomScale = 4.0;
  static const double _minZoomScale = 0.3;
  static const double _zoomFactor = 1.25;
  static const double _narrowBreakpoint = 480.0;
  static const double _veryNarrowBreakpoint = 400.0;
  static const double _badgeVerticalPad = 2.0;
  static const double _zoomButtonExtent = 28.0;
  static const double _modeToggleIconSize = 14.0;
  static const double _modeToggleHorizontalPad = 5.0;
  static const double _modeToggleVerticalPad = 2.0;
  static const double _modeToggleDensity = -4.0;
  static const double _sourceFontSize = 13.0;
  static const double _sourceLineHeight = 1.5;
  static const double _viewerBoundaryMargin = 200.0;
  static const double _viewerMinScale = 0.2;
  static const double _viewerMaxScale = 5.0;
  static const double _embeddedToolbarVerticalPad = 4.0;
  static const String _svgOpenPrefix = '<svg';
  static const String _svgNamespaceMarker =
      'xmlns="http://www.w3.org/2000/svg"';
  static const String _compactSvgLabel = 'SVG';
  static const String _compactDiagramLabel = 'Diagram';

  final TransformationController _transformController =
      TransformationController();
  bool _showSource = false;
  String? _selectedNode;
  String? _cachedMermaidSource;
  MermaidParsedGraph? _cachedMermaidGraph;

  @override
  void didUpdateWidget(covariant VisualDiagramView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.artifact.id != widget.artifact.id ||
        oldWidget.artifact.currentVersion != widget.artifact.currentVersion) {
      _selectedNode = null;
    }
  }

  @override
  void dispose() {
    _transformController.dispose();
    super.dispose();
  }

  void _resetZoom() {
    _transformController.value = Matrix4.identity();
  }

  void _zoomIn() {
    final double scale = _transformController.value.getMaxScaleOnAxis();
    if (scale < _maxZoomScale) {
      final current = _transformController.value.getTranslation();
      _transformController.value = Matrix4.diagonal3Values(
        scale * _zoomFactor,
        scale * _zoomFactor,
        1.0,
      )..setTranslation(current);
    }
  }

  void _zoomOut() {
    final double scale = _transformController.value.getMaxScaleOnAxis();
    if (scale > _minZoomScale) {
      final current = _transformController.value.getTranslation();
      _transformController.value = Matrix4.diagonal3Values(
        scale / _zoomFactor,
        scale / _zoomFactor,
        1.0,
      )..setTranslation(current);
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String content = widget.artifact.currentContent;
    final bool isSvg = content.trim().startsWith(_svgOpenPrefix) ||
        content.contains(_svgNamespaceMarker);
    final bool effectiveShowSource = !widget.embeddedInStudio && _showSource;

    return Material(
      color: theme.colorScheme.surface,
      child: Column(
        children: <Widget>[
          _buildControlsBar(theme, isSvg, effectiveShowSource),
          const Divider(height: StudioConstants.hairlineThickness),
          Expanded(
            child: effectiveShowSource
                ? _buildSourceView(theme, content)
                : _buildDiagramCanvas(theme, content, isSvg),
          ),
        ],
      ),
    );
  }

  void _copySource() {
    unawaited(
      Clipboard.setData(ClipboardData(text: widget.artifact.currentContent)),
    );
    NotificationCoordinator.notifyFromSnackBar(
      context,
      const SnackBar(
        content: Text(StringConstants.copiedToClipboard),
        duration: SelectionCommentConstants.copyNoticeDuration,
      ),
    );
  }

  Widget _buildCopyButton(ThemeData theme) {
    return IconButton(
      key: const Key('visual_diagram_copy_source_button'),
      visualDensity: VisualDensity.compact,
      icon: Icon(
        Icons.copy_outlined,
        size: LayoutConstants.iconSizeSmall,
        color: theme.colorScheme.onSurfaceVariant,
      ),
      tooltip: StudioAndAttachmentStrings.copyCode,
      constraints: const BoxConstraints(
        minWidth: _zoomButtonExtent,
        minHeight: _zoomButtonExtent,
      ),
      padding: EdgeInsets.zero,
      onPressed: _copySource,
    );
  }

  Widget _buildControlsBar(
    ThemeData theme,
    bool isSvg,
    bool effectiveShowSource,
  ) {
    if (widget.embeddedInStudio) {
      return Container(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingSmall,
          vertical: _embeddedToolbarVerticalPad,
        ),
        color: theme.colorScheme.surfaceContainerLowest,
        child: Row(
          mainAxisAlignment: MainAxisAlignment.end,
          children: <Widget>[
            ..._buildZoomButtons(theme),
            _buildCopyButton(theme),
          ],
        ),
      );
    }

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isNarrow = constraints.maxWidth < _narrowBreakpoint;
        final bool isVeryNarrow = constraints.maxWidth < _veryNarrowBreakpoint;
        return Container(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
            vertical: LayoutConstants.spacingSmall,
          ),
          color: theme.colorScheme.surfaceContainerLowest,
          child: Row(
            children: <Widget>[
              _buildFormatBadge(theme, isSvg, isVeryNarrow),
              const Spacer(),
              if (!effectiveShowSource) ...<Widget>[
                ..._buildZoomButtons(theme),
                const SizedBox(width: LayoutConstants.spacingTiny),
              ],
              _buildCopyButton(theme),
              const SizedBox(width: LayoutConstants.spacingTiny),
              _buildModeToggle(isNarrow),
            ],
          ),
        );
      },
    );
  }

  Widget _buildFormatBadge(ThemeData theme, bool isSvg, bool isVeryNarrow) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: _badgeVerticalPad,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.secondaryContainer,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Text(
        isVeryNarrow
            ? (isSvg ? _compactSvgLabel : _compactDiagramLabel)
            : (isSvg
                ? StringConstants.svgVectorBadge
                : StringConstants.mermaidDiagramBadge),
        style: theme.textTheme.labelSmall?.copyWith(
          color: theme.colorScheme.onSecondaryContainer,
          fontWeight: FontWeight.w600,
        ),
      ),
    );
  }

  List<Widget> _buildZoomButtons(ThemeData theme) {
    final Color iconColor = theme.colorScheme.onSurfaceVariant;
    return <Widget>[
      IconButton(
        visualDensity: VisualDensity.compact,
        icon: Icon(
          Icons.zoom_in,
          size: LayoutConstants.iconSizeSmall,
          color: iconColor,
        ),
        tooltip: StudioAndAttachmentStrings.zoomIn,
        constraints: const BoxConstraints(
          minWidth: _zoomButtonExtent,
          minHeight: _zoomButtonExtent,
        ),
        padding: EdgeInsets.zero,
        onPressed: _zoomIn,
      ),
      IconButton(
        visualDensity: VisualDensity.compact,
        icon: Icon(
          Icons.zoom_out,
          size: LayoutConstants.iconSizeSmall,
          color: iconColor,
        ),
        tooltip: StudioAndAttachmentStrings.zoomOut,
        constraints: const BoxConstraints(
          minWidth: _zoomButtonExtent,
          minHeight: _zoomButtonExtent,
        ),
        padding: EdgeInsets.zero,
        onPressed: _zoomOut,
      ),
      IconButton(
        visualDensity: VisualDensity.compact,
        icon: Icon(
          Icons.center_focus_strong,
          size: LayoutConstants.iconSizeSmall,
          color: iconColor,
        ),
        tooltip: StudioAndAttachmentStrings.resetZoom,
        constraints: const BoxConstraints(
          minWidth: _zoomButtonExtent,
          minHeight: _zoomButtonExtent,
        ),
        padding: EdgeInsets.zero,
        onPressed: _resetZoom,
      ),
    ];
  }

  Widget _buildModeToggle(bool isNarrow) {
    return SegmentedButton<bool>(
      showSelectedIcon: false,
      segments: <ButtonSegment<bool>>[
        ButtonSegment<bool>(
          value: false,
          icon:
              const Icon(Icons.visibility_outlined, size: _modeToggleIconSize),
          label: isNarrow ? null : const Text(StringConstants.preview),
          tooltip: StringConstants.preview,
        ),
        ButtonSegment<bool>(
          value: true,
          icon: const Icon(Icons.code, size: _modeToggleIconSize),
          label: isNarrow ? null : const Text(StringConstants.source),
          tooltip: StringConstants.source,
        ),
      ],
      selected: <bool>{_showSource},
      onSelectionChanged: (Set<bool> selected) {
        setState(() => _showSource = selected.first);
      },
      style: const ButtonStyle(
        visualDensity: VisualDensity(
          horizontal: _modeToggleDensity,
          vertical: _modeToggleDensity,
        ),
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        padding: WidgetStatePropertyAll<EdgeInsets>(
          EdgeInsets.symmetric(
            horizontal: _modeToggleHorizontalPad,
            vertical: _modeToggleVerticalPad,
          ),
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
              fontSize: _sourceFontSize,
              color: theme.colorScheme.onSurface,
              height: _sourceLineHeight,
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildDiagramCanvas(ThemeData theme, String content, bool isSvg) {
    MermaidParsedGraph? parsedGraph;
    if (!isSvg) {
      if (_cachedMermaidSource == content && _cachedMermaidGraph != null) {
        parsedGraph = _cachedMermaidGraph;
      } else {
        parsedGraph = _parser.parse(content);
        _cachedMermaidSource = content;
        _cachedMermaidGraph = parsedGraph;
      }
    }
    MermaidNode? selectedMermaidNode;
    if (parsedGraph != null && _selectedNode != null) {
      for (final MermaidNode node in parsedGraph.nodes) {
        if (node.id == _selectedNode) {
          selectedMermaidNode = node;
          break;
        }
      }
    }

    return Container(
      color: theme.brightness == Brightness.dark
          ? ThemeConstants.githubLineDark
          : ThemeConstants.githubLineLight,
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints constraints) {
          return Stack(
            children: <Widget>[
              InteractiveViewer(
                transformationController: _transformController,
                boundaryMargin: const EdgeInsets.all(_viewerBoundaryMargin),
                minScale: _viewerMinScale,
                maxScale: _viewerMaxScale,
                constrained: false,
                child: ConstrainedBox(
                  constraints: BoxConstraints(
                    minWidth: constraints.maxWidth,
                    minHeight: constraints.maxHeight,
                  ),
                  child: Center(
                    child: Padding(
                      padding: const EdgeInsets.all(
                        LayoutConstants.spacingLarge,
                      ),
                      child: isSvg
                          ? SvgGraphicCard(svgText: content)
                          : MermaidGraphCanvas(
                              graph: parsedGraph!,
                              availableWidth: constraints.maxWidth,
                              selectedNodeId: _selectedNode,
                              onSelectNode: (String? id) {
                                setState(() => _selectedNode = id);
                              },
                            ),
                    ),
                  ),
                ),
              ),
              if (_selectedNode != null)
                Positioned(
                  left: LayoutConstants.spacingMedium,
                  bottom: LayoutConstants.spacingMedium,
                  right: LayoutConstants.spacingMedium,
                  child: MermaidNodeDetailCard(
                    selectedNodeId: _selectedNode!,
                    selectedNode: selectedMermaidNode,
                    onDeselect: () => setState(() => _selectedNode = null),
                  ),
                ),
            ],
          );
        },
      ),
    );
  }
}
