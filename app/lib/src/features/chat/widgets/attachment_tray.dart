import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/utils/formatting_utils.dart';
import '../models/wire_attachment.dart';
import 'attachment_chip.dart';
import 'voice_recording_pill.dart';

export '../models/wire_attachment.dart';
export 'attachment_chip.dart';
export 'unified_context_pill.dart';
export 'voice_recording_pill.dart';

/// Unified collapsible 1-line & expandable strip for all attachments and context items
/// (files, images, audio, video, documents, `@` trajectory references, quote links, and line comments).
///
/// Defaults to a compact single-line (`1-line`) horizontal strip so context items never
/// take up vertical screen space, while allowing one-click expansion ("openable again")
/// into a bounded multi-row wrap view and one-click collapse back to a single line.
class AttachmentTray extends StatefulWidget {
  final List<WireAttachment> attachments;
  final List<Widget> extraContextItems;
  final List<Widget> expandedExtraContent;
  final bool isRecordingVoice;
  final Duration voiceRecordingElapsed;
  final List<double> voiceWaveformBars;
  final Widget? voiceRecordingPill;
  final bool isDragHovering;
  final bool initiallyExpanded;
  final bool initiallyMinimized;
  final bool isOnPrimaryBubble;
  final ValueChanged<String>? onRemoveAttachment;
  final VoidCallback? onStopVoiceRecording;
  final VoidCallback? onCancelVoiceRecording;
  final VoidCallback? onClearAll;

  const AttachmentTray({
    super.key,
    required this.attachments,
    this.extraContextItems = const <Widget>[],
    this.expandedExtraContent = const <Widget>[],
    this.isRecordingVoice = false,
    this.voiceRecordingElapsed = Duration.zero,
    this.voiceWaveformBars = const <double>[0.3, 0.7, 1.0, 0.6, 0.85, 0.4],
    this.voiceRecordingPill,
    this.isDragHovering = false,
    this.initiallyExpanded = false,
    this.initiallyMinimized = false,
    this.isOnPrimaryBubble = false,
    this.onRemoveAttachment,
    this.onStopVoiceRecording,
    this.onCancelVoiceRecording,
    this.onClearAll,
  });

  int get totalEstimatedTokens => attachments.fold<int>(
        0,
        (int acc, WireAttachment item) => acc + item.estimatedTokens,
      );

  int get totalItemCount => attachments.length + extraContextItems.length;

  @override
  State<AttachmentTray> createState() => _AttachmentTrayState();
}

enum _TrayDisplayMode {
  minimized,
  oneLine,
  expanded,
}

class _AttachmentTrayState extends State<AttachmentTray> {
  late _TrayDisplayMode _displayMode = widget.initiallyMinimized
      ? _TrayDisplayMode.minimized
      : (widget.initiallyExpanded
          ? _TrayDisplayMode.expanded
          : _TrayDisplayMode.oneLine);

  bool get _isExpanded => _displayMode == _TrayDisplayMode.expanded;
  bool get _isMinimized => _displayMode == _TrayDisplayMode.minimized;

  void _toggleExpanded() {
    setState(() {
      _displayMode =
          _isExpanded ? _TrayDisplayMode.oneLine : _TrayDisplayMode.expanded;
    });
  }

  void _setMinimized(bool minimized) {
    setState(() {
      _displayMode =
          minimized ? _TrayDisplayMode.minimized : _TrayDisplayMode.oneLine;
    });
  }

  static const double _darkPrimaryTrayBgAlpha = 0.22;
  static const double _darkPrimarySummaryBgAlpha = 0.28;
  static const double _lightPrimaryTrayBgAlpha = 0.08;
  static const double _lightPrimarySummaryBgAlpha = 0.12;

  Color _resolveTrayBg(ThemeData theme) {
    if (widget.isDragHovering) {
      return theme.colorScheme.primaryContainer.withValues(alpha: 0.3);
    }
    if (widget.isOnPrimaryBubble) {
      return theme.brightness == Brightness.dark
          ? Colors.black.withValues(alpha: _darkPrimaryTrayBgAlpha)
          : theme.colorScheme.onPrimaryContainer.withValues(
              alpha: _lightPrimaryTrayBgAlpha,
            );
    }
    return theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.85);
  }

  Color _resolveSummaryBg(ThemeData theme) {
    if (widget.isOnPrimaryBubble) {
      return theme.brightness == Brightness.dark
          ? Colors.black.withValues(alpha: _darkPrimarySummaryBgAlpha)
          : theme.colorScheme.onPrimaryContainer.withValues(
              alpha: _lightPrimarySummaryBgAlpha,
            );
    }
    return theme.colorScheme.surfaceContainerHighest;
  }

  Color _resolveSecondaryFg(ThemeData theme) {
    if (widget.isOnPrimaryBubble) {
      return theme.brightness == Brightness.dark
          ? ThemeConstants.darkOnPrimaryBubbleVariant
          : theme.colorScheme.onPrimaryContainer;
    }
    return theme.colorScheme.onSurfaceVariant;
  }

  Color _resolvePrimaryFg(ThemeData theme) {
    if (widget.isOnPrimaryBubble) {
      return theme.brightness == Brightness.dark
          ? ThemeConstants.darkOnPrimaryBubble
          : theme.colorScheme.onPrimaryContainer;
    }
    return theme.colorScheme.onSurface;
  }

  List<Widget> _buildAllPills() {
    return <Widget>[
      ...widget.extraContextItems,
      for (final WireAttachment item in widget.attachments)
        Draggable<WireAttachment>(
          data: item,
          feedback: Material(
            color: Colors.transparent,
            child: AttachmentChip(
              attachment: item,
              isOnPrimaryBubble: widget.isOnPrimaryBubble,
            ),
          ),
          child: AttachmentChip(
            attachment: item,
            isOnPrimaryBubble: widget.isOnPrimaryBubble,
            onRemove: widget.onRemoveAttachment != null
                ? () => widget.onRemoveAttachment!(item.hash)
                : null,
          ),
        ),
    ];
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final int totalCount = widget.totalItemCount;
    if (totalCount == 0 && !widget.isRecordingVoice && !widget.isDragHovering) {
      return const SizedBox.shrink();
    }

    final bool isPhone =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    final List<Widget> allPills = _buildAllPills();
    final int totalTokens = widget.totalEstimatedTokens;
    final String summaryLabel = isPhone
        ? '$totalCount ctx'
        : (totalCount == 1 ? '1 context' : '$totalCount context');
    final String tokenSuffix = totalTokens > 0
        ? (isPhone
            ? (totalTokens >= 1000
                ? ' · ${FormattingUtils.formatCompactNumber(totalTokens)} tok'
                : ' · $totalTokens tok')
            : ' · $totalTokens tok')
        : '';

    if (_isMinimized && !widget.isRecordingVoice && !widget.isDragHovering) {
      return _buildMinimizedTray(theme, summaryLabel, tokenSuffix);
    }

    return Container(
      key: const Key('multimodal_attachment_tray'),
      padding: EdgeInsets.symmetric(
        horizontal: _isExpanded ? 10 : 8,
        vertical: _isExpanded ? 8 : 4,
      ),
      decoration: BoxDecoration(
        color: _resolveTrayBg(theme),
        borderRadius: BorderRadius.circular(_isExpanded ? 14 : 999),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          if (widget.isDragHovering)
            Padding(
              padding: const EdgeInsets.only(bottom: 4, left: 4),
              child: Text(
                'Drop PNG, JPEG, WebP, WAV, MP4, or workspace files to attach',
                key: const Key('attachment_tray_dropzone_banner'),
                style: theme.textTheme.labelSmall?.copyWith(
                  color: theme.colorScheme.primary,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
          if (widget.isRecordingVoice)
            Padding(
              padding: EdgeInsets.only(bottom: totalCount > 0 ? 4 : 0),
              child: widget.voiceRecordingPill ??
                  VoiceRecordingPill(
                    elapsed: widget.voiceRecordingElapsed,
                    waveformBars: widget.voiceWaveformBars,
                    onStopAndAttachWav: widget.onStopVoiceRecording,
                    onCancel: widget.onCancelVoiceRecording,
                  ),
            ),
          if (totalCount > 0) ...<Widget>[
            if (!_isExpanded)
              _buildSingleLineTrayRow(
                theme,
                summaryLabel,
                tokenSuffix,
                allPills,
              )
            else
              _buildExpandedTrayContent(
                theme,
                summaryLabel,
                tokenSuffix,
                allPills,
              ),
          ],
        ],
      ),
    );
  }

  Widget _buildMinimizedTray(
    ThemeData theme,
    String summaryLabel,
    String tokenSuffix,
  ) {
    return Align(
      alignment: Alignment.centerLeft,
      child: Container(
        key: const Key('multimodal_attachment_tray'),
        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 3),
        decoration: BoxDecoration(
          color: _resolveTrayBg(theme),
          borderRadius: BorderRadius.circular(999),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            InkWell(
              key: const Key('attachment_tray_toggle_button'),
              borderRadius: BorderRadius.circular(999),
              onTap: () => _setMinimized(false),
              child: Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 6,
                  vertical: 2,
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    Icon(
                      Icons.layers_outlined,
                      size: 12.5,
                      color: _resolveSecondaryFg(theme),
                    ),
                    const SizedBox(width: 4),
                    Text(
                      '$summaryLabel$tokenSuffix',
                      style: theme.textTheme.labelSmall?.copyWith(
                        fontSize: 10.5,
                        fontWeight: FontWeight.w600,
                        color: _resolvePrimaryFg(theme),
                        fontFeatures: const <FontFeature>[
                          FontFeature.tabularFigures(),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
            ),
            InkWell(
              key: const Key('attachment_tray_expand_chevron'),
              borderRadius: BorderRadius.circular(999),
              onTap: () {
                setState(() {
                  _displayMode = _TrayDisplayMode.expanded;
                });
              },
              child: Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 4,
                  vertical: 2,
                ),
                child: Icon(
                  Icons.unfold_more_rounded,
                  size: 14,
                  color: _resolveSecondaryFg(theme),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildSummaryTogglePill(
    ThemeData theme,
    String summaryLabel,
    String tokenSuffix, {
    required bool isExpanded,
  }) {
    return InkWell(
      key: const Key('attachment_tray_toggle_button'),
      borderRadius: BorderRadius.circular(999),
      onTap: _toggleExpanded,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
        decoration: BoxDecoration(
          color: _resolveSummaryBg(theme),
          borderRadius: BorderRadius.circular(999),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              isExpanded ? Icons.layers_rounded : Icons.layers_outlined,
              size: 12.5,
              color: _resolveSecondaryFg(theme),
            ),
            const SizedBox(width: 4),
            Text(
              '$summaryLabel$tokenSuffix',
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: 10.5,
                fontWeight: FontWeight.w600,
                color: _resolveSecondaryFg(theme),
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
            ),
            const SizedBox(width: 2),
            Icon(
              isExpanded
                  ? Icons.keyboard_arrow_up_rounded
                  : Icons.keyboard_arrow_down_rounded,
              size: 14,
              color: _resolveSecondaryFg(theme),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildSingleLineTrayRow(
    ThemeData theme,
    String summaryLabel,
    String tokenSuffix,
    List<Widget> allPills,
  ) {
    return SizedBox(
      height: 26,
      child: Row(
        children: <Widget>[
          _buildSummaryTogglePill(
            theme,
            summaryLabel,
            tokenSuffix,
            isExpanded: false,
          ),
          const SizedBox(width: 6),
          Expanded(
            child: Stack(
              children: <Widget>[
                Scrollable(
                  key: const Key('attachment_tray_single_line_scroll'),
                  axisDirection: AxisDirection.right,
                  excludeFromSemantics: true,
                  viewportBuilder: (
                    BuildContext context,
                    ViewportOffset offset,
                  ) {
                    return Viewport(
                      axisDirection: AxisDirection.right,
                      offset: offset,
                      slivers: <Widget>[
                        SliverToBoxAdapter(
                          child: Padding(
                            padding: const EdgeInsets.only(right: 16),
                            child: Row(
                              mainAxisSize: MainAxisSize.min,
                              children: <Widget>[
                                for (int i = 0;
                                    i < allPills.length;
                                    i++) ...<Widget>[
                                  if (i > 0) const SizedBox(width: 6),
                                  allPills[i],
                                ],
                              ],
                            ),
                          ),
                        ),
                      ],
                    );
                  },
                ),
                Positioned(
                  top: 0,
                  bottom: 0,
                  right: 0,
                  width: 18,
                  child: IgnorePointer(
                    child: DecoratedBox(
                      decoration: BoxDecoration(
                        gradient: LinearGradient(
                          begin: Alignment.centerLeft,
                          end: Alignment.centerRight,
                          colors: <Color>[
                            _resolveTrayBg(theme).withValues(alpha: 0.0),
                            _resolveTrayBg(theme),
                          ],
                        ),
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(width: 4),
          InkWell(
            key: const Key('attachment_tray_minimize_button'),
            borderRadius: BorderRadius.circular(999),
            onTap: () => _setMinimized(true),
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 2),
              child: Icon(
                Icons.remove_rounded,
                size: 14,
                color: _resolveSecondaryFg(theme),
              ),
            ),
          ),
          InkWell(
            key: const Key('attachment_tray_expand_chevron'),
            borderRadius: BorderRadius.circular(999),
            onTap: _toggleExpanded,
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 2),
              child: Icon(
                Icons.unfold_more_rounded,
                size: 14,
                color: _resolveSecondaryFg(theme),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildExpandedTrayContent(
    ThemeData theme,
    String summaryLabel,
    String tokenSuffix,
    List<Widget> allPills,
  ) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Row(
          children: <Widget>[
            _buildSummaryTogglePill(
              theme,
              summaryLabel,
              tokenSuffix,
              isExpanded: true,
            ),
            const Spacer(),
            if (widget.onClearAll != null)
              InkWell(
                key: const Key('attachment_tray_clear_all_button'),
                borderRadius: BorderRadius.circular(999),
                onTap: widget.onClearAll,
                child: Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 6,
                    vertical: 2,
                  ),
                  child: Text(
                    'Clear all',
                    style: theme.textTheme.labelSmall?.copyWith(
                      fontSize: 10.5,
                      color: theme.colorScheme.error,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
              ),
            InkWell(
              key: const Key('attachment_tray_minimize_button'),
              borderRadius: BorderRadius.circular(999),
              onTap: () => _setMinimized(true),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 2),
                child: Icon(
                  Icons.remove_rounded,
                  size: 14,
                  color: _resolveSecondaryFg(theme),
                ),
              ),
            ),
            InkWell(
              key: const Key('attachment_tray_expand_chevron'),
              borderRadius: BorderRadius.circular(999),
              onTap: _toggleExpanded,
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 2),
                child: Icon(
                  Icons.unfold_less_rounded,
                  size: 14,
                  color: _resolveSecondaryFg(theme),
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: 6),
        ConstrainedBox(
          constraints: const BoxConstraints(maxHeight: 140),
          child: SingleChildScrollView(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Wrap(spacing: 6, runSpacing: 6, children: allPills),
                if (widget.expandedExtraContent.isNotEmpty) ...<Widget>[
                  const SizedBox(height: 6),
                  ...widget.expandedExtraContent,
                ],
              ],
            ),
          ),
        ),
      ],
    );
  }
}
