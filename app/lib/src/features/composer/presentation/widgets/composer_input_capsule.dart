import 'package:flutter/gestures.dart'
    show PointerDeviceKind, kLongPressTimeout;
import 'package:flutter/material.dart';

import '../../../../core/constants/composer_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../chat/presentation/empty_chat_onboarding_coordinator.dart'
    show kZeroModelGuardPrompt, kZeroModelGuardPromptCompact;
import '../../domain/composer_ghost_completion.dart';
import '../composer_leading_actions.dart';
import '../composer_overlay_popups.dart';
import 'composer_submit_button.dart';

export 'composer_submit_button.dart' show EnsembleDispatchPreset;

/// Keyboard-aware multi-line input capsule container for [ChatComposer].
///
/// Encapsulates:
/// - Visual capsule container styling: rounded outline border, focus glow, and
///   M3 elevation shadows.
/// - Pointer drag & swipe gesture detection for vertical prompt history navigation.
/// - Animated fold/unfold [ComposerLeadingActions] (attach file, voice recording,
///   slash command catalog).
/// - Inline shell mode pill (`!cargo check`) with quick exit affordance.
/// - Expanding multi-line [TextField] with model-ready prompt placeholders.
/// - Contextual [ComposerSubmitButton] supporting send, queue, stop, and presets.
class ComposerInputCapsule extends StatefulWidget {
  static const Key ghostOverlayKey = Key('composer_ghost_completion_overlay');
  static const Key ghostAcceptChipKey = Key('composer_ghost_accept_chip');

  static const double _compactFontSize = 13.5;

  /// Shared text line height used by the composer [TextField] and caret anchor measurements.
  static const double textLineHeight = 1.25;
  static const double _textLineHeight = textLineHeight;
  static const double _textFieldCompactHorizontalPadding = 4.0;
  static const double _textFieldVerticalPadding = 10.0;
  static const int _collapsedLeadingActionCount = 1;
  static const int _expandedLeadingActionCount = 3;

  /// Computes the horizontal x-offset (in dp) where text glyphs begin inside a
  /// wide (`>= phoneBreakpoint`) [ComposerInputCapsule], accounting for outer
  /// horizontal padding, inner capsule padding, leading action buttons, and
  /// [TextField] content padding.
  static double computeWideTextOriginX({
    required bool areLeadingActionsCollapsed,
    required bool isRecordingVoice,
  }) {
    final int visibleLeadingButtons =
        (areLeadingActionsCollapsed && !isRecordingVoice)
            ? _collapsedLeadingActionCount
            : _expandedLeadingActionCount;
    return LayoutConstants.spacingMedium +
        LayoutConstants.spacingSmall +
        (visibleLeadingButtons * LayoutConstants.minTouchTargetSize) +
        LayoutConstants.spacingTiny +
        LayoutConstants.spacingSmall;
  }

  static const double _ghostSuffixAlpha = 0.42;
  static const double _ghostChipBgAlpha = 0.65;
  static const double _ghostChipTextAlpha = 0.80;
  static const double _ghostChipFontSize = 10.5;
  static const double _ghostChipCompactHorizontalPadding = 6.0;
  static const double _ghostChipWideHorizontalPadding = 7.0;
  static const double _ghostChipVerticalPadding = 3.0;
  static const String _ghostChipTooltip = 'Accept suggestion (Tab or →)';
  static const String _ghostChipSemanticsLabel = 'Accept completion';

  final TextEditingController controller;
  final FocusNode focusNode;
  final bool isFocused;
  final bool areLeadingActionsCollapsed;
  final bool isRecordingVoice;
  final bool inlineShellMode;
  final bool isStreaming;
  final bool isTurnPaused;
  final bool isAddingQueueStep;
  final bool isEditingQueueItem;
  final bool hasReadyModel;
  final bool hasInlineSlashCommand;
  final bool hasAttachments;
  final bool canSubmit;
  final String? activeGhostSuffix;
  final VoidCallback? onAcceptGhostSuggestion;
  final VoidCallback onUnfold;
  final VoidCallback onFold;
  final VoidCallback onAttachFile;
  final VoidCallback onToggleVoice;
  final VoidCallback onOpenSlashSheet;
  final VoidCallback onExitShellMode;
  final VoidCallback? onExitQueueStepMode;
  final ValueChanged<String> onTextChanged;
  final VoidCallback? onPasteRequested;
  final ValueChanged<KeyboardInsertedContent>? onContentInserted;
  final VoidCallback onSend;
  final VoidCallback onQueue;
  final VoidCallback onStop;
  final VoidCallback? onTogglePauseTurn;
  final ValueChanged<EnsembleDispatchPreset>? onSelectPreset;
  final ValueChanged<double> onVerticalSwipe;

  const ComposerInputCapsule({
    super.key,
    required this.controller,
    required this.focusNode,
    required this.isFocused,
    required this.areLeadingActionsCollapsed,
    required this.isRecordingVoice,
    required this.inlineShellMode,
    required this.isStreaming,
    this.isTurnPaused = false,
    this.isAddingQueueStep = false,
    this.isEditingQueueItem = false,
    required this.hasReadyModel,
    this.hasInlineSlashCommand = false,
    required this.hasAttachments,
    required this.canSubmit,
    this.activeGhostSuffix,
    this.onAcceptGhostSuggestion,
    required this.onUnfold,
    required this.onFold,
    required this.onAttachFile,
    required this.onToggleVoice,
    required this.onOpenSlashSheet,
    required this.onExitShellMode,
    this.onExitQueueStepMode,
    required this.onTextChanged,
    this.onPasteRequested,
    this.onContentInserted,
    required this.onSend,
    required this.onQueue,
    required this.onStop,
    this.onTogglePauseTurn,
    this.onSelectPreset,
    required this.onVerticalSwipe,
  });

  @override
  State<ComposerInputCapsule> createState() => _ComposerInputCapsuleState();
}

class _ComposerInputCapsuleState extends State<ComposerInputCapsule> {
  int? _pointerDownId;
  double? _pointerDownX;
  double? _pointerDownY;
  Duration? _pointerDownTimeStamp;
  PointerDeviceKind? _pointerDownDeviceKind;
  String? _pointerDownText;
  TextSelection? _pointerDownSelection;
  VoidCallback? _pointerDownAcceptCallback;
  bool _pointerDownSelectionCollapsed = false;
  bool _swipeHandledForPointer = false;

  bool get _canTriggerVerticalHistorySwipe =>
      (!widget.isFocused || widget.controller.text.isEmpty) &&
      !widget.controller.text.contains('\n');

  bool get _canTriggerHorizontalAcceptSwipe {
    if (widget.onAcceptGhostSuggestion == null) return false;
    final TextSelection selection = widget.controller.selection;
    return selection.isValid && selection.isCollapsed;
  }

  static bool _isDirectTouchPointer(PointerDeviceKind? kind) =>
      kind == PointerDeviceKind.touch ||
      kind == PointerDeviceKind.stylus ||
      kind == PointerDeviceKind.invertedStylus;

  void _clearPointerTracking() {
    _pointerDownId = null;
    _pointerDownX = null;
    _pointerDownY = null;
    _pointerDownTimeStamp = null;
    _pointerDownDeviceKind = null;
    _pointerDownText = null;
    _pointerDownSelection = null;
    _pointerDownAcceptCallback = null;
    _pointerDownSelectionCollapsed = false;
  }

  static TextStyle _stripVisualPaintKeepMetrics(TextStyle? style) {
    if (style == null) {
      return const TextStyle(color: Colors.transparent);
    }
    return TextStyle(
      inherit: style.inherit,
      color: Colors.transparent,
      fontSize: style.fontSize,
      fontWeight: style.fontWeight,
      fontStyle: style.fontStyle,
      letterSpacing: style.letterSpacing,
      wordSpacing: style.wordSpacing,
      textBaseline: style.textBaseline,
      height: style.height,
      leadingDistribution: style.leadingDistribution,
      locale: style.locale,
      fontFamily: style.fontFamily,
      fontFamilyFallback: style.fontFamilyFallback,
      fontFeatures: style.fontFeatures,
      fontVariations: style.fontVariations,
      decoration: TextDecoration.none,
    );
  }

  static InlineSpan _toTransparentMetricSpan(InlineSpan span) {
    if (span is! TextSpan) {
      return span;
    }
    final List<InlineSpan>? children = span.children;
    return TextSpan(
      text: span.text,
      style: _stripVisualPaintKeepMetrics(span.style),
      children: children?.map(_toTransparentMetricSpan).toList(growable: false),
    );
  }

  bool _prefixFitsSingleVisualLine({
    required InlineSpan prefixSpan,
    required double maxWidth,
    required TextDirection textDirection,
    required TextScaler textScaler,
  }) {
    if (!maxWidth.isFinite || maxWidth <= 0.0) {
      return true;
    }
    final TextPainter painter = TextPainter(
      text: prefixSpan,
      textDirection: textDirection,
      textScaler: textScaler,
      maxLines: LayoutConstants.composerMinLines,
    );
    try {
      painter.layout(maxWidth: maxWidth);
      return !painter.didExceedMaxLines;
    } finally {
      painter.dispose();
    }
  }

  BoxDecoration _buildCapsuleDecoration(Color capsuleFill) {
    return BoxDecoration(
      color: capsuleFill,
      borderRadius: BorderRadius.circular(ComposerConstants.capsuleRadius),
    );
  }

  Widget _buildGhostOverlay({
    required BuildContext context,
    required ThemeData theme,
    required TextStyle? effectiveTextStyle,
    required EdgeInsets contentPadding,
    required String ghostSuffix,
  }) {
    final TextDirection textDirection = Directionality.of(context);
    final TextScaler textScaler = MediaQuery.textScalerOf(context);
    final InlineSpan transparentPrefix = _toTransparentMetricSpan(
      widget.controller.buildTextSpan(
        context: context,
        style: effectiveTextStyle,
        withComposing: false,
      ),
    );
    final TextStyle ghostStyle =
        (effectiveTextStyle ?? const TextStyle()).copyWith(
      color: theme.colorScheme.onSurfaceVariant.withValues(
        alpha: ComposerInputCapsule._ghostSuffixAlpha,
      ),
    );
    return Positioned.fill(
      child: IgnorePointer(
        child: ExcludeSemantics(
          child: LayoutBuilder(
            builder: (BuildContext _, BoxConstraints fieldConstraints) {
              final double availableTextWidth =
                  fieldConstraints.maxWidth - contentPadding.horizontal;
              if (!_prefixFitsSingleVisualLine(
                prefixSpan: transparentPrefix,
                maxWidth: availableTextWidth,
                textDirection: textDirection,
                textScaler: textScaler,
              )) {
                return const SizedBox.shrink();
              }
              return Align(
                alignment: Alignment.centerLeft,
                child: Padding(
                  padding: contentPadding,
                  child: RichText(
                    key: ComposerInputCapsule.ghostOverlayKey,
                    textDirection: textDirection,
                    textScaler: textScaler,
                    softWrap: false,
                    maxLines: LayoutConstants.composerMinLines,
                    overflow: TextOverflow.clip,
                    text: TextSpan(
                      style: _stripVisualPaintKeepMetrics(effectiveTextStyle),
                      children: <InlineSpan>[
                        transparentPrefix,
                        TextSpan(
                          text: ghostSuffix,
                          style: ghostStyle,
                        ),
                      ],
                    ),
                  ),
                ),
              );
            },
          ),
        ),
      ),
    );
  }

  Widget _buildGhostAcceptChip(ThemeData theme, bool isCompact) {
    final bool useCompactGlyph =
        isCompact || ComposerGhostCompletion.isTouchPlatform(theme.platform);
    final String label = useCompactGlyph
        ? ComposerGhostCompletion.acceptCueGlyph
        : ComposerGhostCompletion.wideAcceptChipLabel;
    return Semantics(
      button: true,
      label: ComposerInputCapsule._ghostChipSemanticsLabel,
      child: Tooltip(
        message: ComposerInputCapsule._ghostChipTooltip,
        child: Material(
          type: MaterialType.transparency,
          child: InkWell(
            key: ComposerInputCapsule.ghostAcceptChipKey,
            borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
            onTap: widget.onAcceptGhostSuggestion,
            child: Container(
              padding: EdgeInsets.symmetric(
                horizontal: useCompactGlyph
                    ? ComposerInputCapsule._ghostChipCompactHorizontalPadding
                    : ComposerInputCapsule._ghostChipWideHorizontalPadding,
                vertical: ComposerInputCapsule._ghostChipVerticalPadding,
              ),
              decoration: BoxDecoration(
                color: theme.colorScheme.surfaceContainerHighest.withValues(
                  alpha: ComposerInputCapsule._ghostChipBgAlpha,
                ),
                borderRadius: BorderRadius.circular(
                  LayoutConstants.radiusSmall,
                ),
              ),
              child: Text(
                label,
                maxLines: 1,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: ComposerInputCapsule._ghostChipFontSize,
                  fontWeight: FontWeight.w700,
                  color: theme.colorScheme.onSurfaceVariant.withValues(
                    alpha: ComposerInputCapsule._ghostChipTextAlpha,
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  static const List<String> _supportedImeImageMimeTypes = <String>[
    'image/png',
    'image/jpeg',
    'image/webp',
    'image/gif',
  ];

  Widget _buildComposerContextMenu(
    BuildContext menuContext,
    EditableTextState editableTextState,
  ) {
    final VoidCallback? onPaste = widget.onPasteRequested;
    final List<ContextMenuButtonItem> items = List<ContextMenuButtonItem>.of(
      editableTextState.contextMenuButtonItems,
    );
    if (onPaste != null) {
      bool replacedPaste = false;
      for (int i = 0; i < items.length; i++) {
        if (items[i].type == ContextMenuButtonType.paste) {
          items[i] = ContextMenuButtonItem(
            type: ContextMenuButtonType.paste,
            label: items[i].label,
            onPressed: () {
              editableTextState.hideToolbar();
              onPaste();
            },
          );
          replacedPaste = true;
          break;
        }
      }
      if (!replacedPaste) {
        items.add(
          ContextMenuButtonItem(
            type: ContextMenuButtonType.paste,
            onPressed: () {
              editableTextState.hideToolbar();
              onPaste();
            },
          ),
        );
      }
    }
    return AdaptiveTextSelectionToolbar.buttonItems(
      anchors: editableTextState.contextMenuAnchors,
      buttonItems: items,
    );
  }

  Widget _buildTextField(
      BuildContext context, ThemeData theme, bool isCompact) {
    final String? ghostSuffix = widget.activeGhostSuffix;
    final bool showGhostOverlay = ghostSuffix != null &&
        ghostSuffix.isNotEmpty &&
        !widget.controller.text.contains('\n');
    final TextStyle? effectiveTextStyle = theme.textTheme.bodyMedium?.copyWith(
      fontSize: isCompact ? ComposerInputCapsule._compactFontSize : null,
      height: ComposerInputCapsule._textLineHeight,
      letterSpacing: widget.controller.text.contains('--')
          ? ThemeConstants.inlineCodeLetterSpacing
          : null,
    );
    final EdgeInsets contentPadding = EdgeInsets.symmetric(
      horizontal: isCompact
          ? ComposerInputCapsule._textFieldCompactHorizontalPadding
          : LayoutConstants.spacingSmall,
      vertical: ComposerInputCapsule._textFieldVerticalPadding,
    );

    return Expanded(
      child: ConstrainedBox(
        constraints: const BoxConstraints(
          minHeight: LayoutConstants.minTouchTargetSize,
        ),
        child: Align(
          alignment: Alignment.centerLeft,
          child: Stack(
            alignment: Alignment.centerLeft,
            children: <Widget>[
              if (showGhostOverlay)
                _buildGhostOverlay(
                  context: context,
                  theme: theme,
                  effectiveTextStyle: effectiveTextStyle,
                  contentPadding: contentPadding,
                  ghostSuffix: ghostSuffix,
                ),
              TextField(
                key: const Key(ComposerConstants.textFieldKey),
                controller: widget.controller,
                focusNode: widget.focusNode,
                minLines: LayoutConstants.composerMinLines,
                maxLines: LayoutConstants.composerMaxLines,
                textInputAction: TextInputAction.newline,
                textAlignVertical: TextAlignVertical.center,
                style: effectiveTextStyle,
                decoration: InputDecoration(
                  hintText: !widget.hasReadyModel
                      ? (isCompact
                          ? kZeroModelGuardPromptCompact
                          : kZeroModelGuardPrompt)
                      : (isCompact
                          ? ComposerConstants.placeholderMobile
                          : ComposerConstants.placeholderDefault),
                  hintMaxLines: 1,
                  hintStyle: theme.textTheme.bodyMedium?.copyWith(
                    fontSize: isCompact
                        ? ComposerInputCapsule._compactFontSize
                        : null,
                    height: ComposerInputCapsule._textLineHeight,
                    color: theme.colorScheme.onSurfaceVariant.withValues(
                      alpha: 0.85,
                    ),
                  ),
                  filled: false,
                  isCollapsed: true,
                  contentPadding: contentPadding,
                  border: InputBorder.none,
                  enabledBorder: InputBorder.none,
                  focusedBorder: InputBorder.none,
                  errorBorder: InputBorder.none,
                  disabledBorder: InputBorder.none,
                ),
                contextMenuBuilder: _buildComposerContextMenu,
                contentInsertionConfiguration: widget.onContentInserted == null
                    ? null
                    : ContentInsertionConfiguration(
                        allowedMimeTypes: _supportedImeImageMimeTypes,
                        onContentInserted: widget.onContentInserted!,
                      ),
                onChanged: widget.onTextChanged,
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildCapsuleRow(
    BuildContext context,
    ThemeData theme,
    bool isCompact,
  ) {
    final String? ghostSuffix = widget.activeGhostSuffix;
    final bool showGhostChip = ghostSuffix != null &&
        ghostSuffix.isNotEmpty &&
        widget.onAcceptGhostSuggestion != null;
    return Row(
      crossAxisAlignment: CrossAxisAlignment.center,
      children: <Widget>[
        ComposerLeadingActions(
          isCollapsed: widget.areLeadingActionsCollapsed,
          isRecordingVoice: widget.isRecordingVoice,
          isCompact: isCompact,
          onUnfold: widget.onUnfold,
          onFold: widget.onFold,
          onAttachFile: widget.onAttachFile,
          onToggleVoice: widget.onToggleVoice,
          onOpenSlashSheet: widget.onOpenSlashSheet,
        ),
        if (widget.inlineShellMode) ...<Widget>[
          SizedBox(width: isCompact ? 2.0 : LayoutConstants.spacingTiny),
          ComposerInlineShellPill(onExitShellMode: widget.onExitShellMode),
        ],
        if (widget.isAddingQueueStep &&
            widget.onExitQueueStepMode != null) ...<Widget>[
          SizedBox(width: isCompact ? 2.0 : LayoutConstants.spacingTiny),
          ComposerQueueStepPill(
            isEditing: widget.isEditingQueueItem,
            onExitQueueStepMode: widget.onExitQueueStepMode!,
          ),
        ],
        SizedBox(width: isCompact ? 2.0 : LayoutConstants.spacingTiny),
        _buildTextField(context, theme, isCompact),
        if (showGhostChip) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingTiny),
          _buildGhostAcceptChip(theme, isCompact),
        ],
        const SizedBox(width: LayoutConstants.spacingTiny),
        ComposerSubmitButton(
          isStreaming: widget.isStreaming,
          isTurnPaused: widget.isTurnPaused,
          hasInput:
              widget.controller.text.trim().isNotEmpty || widget.hasAttachments,
          canSubmit: widget.canSubmit,
          isQueueMode: widget.isAddingQueueStep ||
              (!widget.hasReadyModel &&
                  !widget.hasInlineSlashCommand &&
                  !widget.controller.text.trimLeft().startsWith('/')),
          onStop: widget.onStop,
          onTogglePauseTurn: widget.onTogglePauseTurn,
          onQueue: widget.onQueue,
          onSend: widget.onSend,
          onSelectPreset: widget.onSelectPreset,
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;

    final Color capsuleFill = isDark
        ? theme.colorScheme.surfaceContainerHigh.withValues(
            alpha: widget.isFocused
                ? 0.96
                : ComposerConstants.capsuleFillAlphaDark,
          )
        : (widget.isFocused
            ? theme.colorScheme.surfaceContainer
            : theme.colorScheme.surfaceContainerLow);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.phoneBreakpoint;
        final double hPad = isCompact
            ? LayoutConstants.spacingSmall
            : LayoutConstants.spacingMedium;

        return Padding(
          padding: EdgeInsets.fromLTRB(
            hPad,
            LayoutConstants.spacingTiny,
            hPad,
            LayoutConstants.spacingMedium,
          ),
          child: Listener(
            behavior: HitTestBehavior.translucent,
            onPointerDown: (PointerDownEvent event) {
              if (_pointerDownId != null) {
                return;
              }
              _pointerDownId = event.pointer;
              _pointerDownX = event.position.dx;
              _pointerDownY = event.position.dy;
              _pointerDownTimeStamp = event.timeStamp;
              _pointerDownDeviceKind = event.kind;
              _pointerDownText = widget.controller.text;
              final TextSelection selection = widget.controller.selection;
              _pointerDownSelection = selection;
              _pointerDownSelectionCollapsed =
                  selection.isValid && selection.isCollapsed;
              _pointerDownAcceptCallback = widget.onAcceptGhostSuggestion;
              _swipeHandledForPointer = false;
            },
            onPointerCancel: (PointerCancelEvent event) {
              if (_pointerDownId != null && event.pointer != _pointerDownId) {
                return;
              }
              _clearPointerTracking();
              _swipeHandledForPointer = false;
            },
            onPointerUp: (PointerUpEvent event) {
              if (_pointerDownId != null && event.pointer != _pointerDownId) {
                return;
              }
              final double? startX = _pointerDownX;
              final double? startY = _pointerDownY;
              final Duration? downTime = _pointerDownTimeStamp;
              final PointerDeviceKind? deviceKind = _pointerDownDeviceKind;
              final String? downText = _pointerDownText;
              final TextSelection? downSelection = _pointerDownSelection;
              final VoidCallback? downAcceptCallback =
                  _pointerDownAcceptCallback;
              final bool wasSelectionCollapsed = _pointerDownSelectionCollapsed;
              _clearPointerTracking();
              final bool wasLongPress = downTime != null &&
                  (event.timeStamp - downTime) >= kLongPressTimeout;
              if (wasLongPress || startX == null || startY == null) {
                return;
              }
              final double dx = event.position.dx - startX;
              final double dy = event.position.dy - startY;
              final bool currentSelectionCollapsed =
                  widget.controller.selection.isValid &&
                      widget.controller.selection.isCollapsed;
              final bool selectionSafeForAccept = wasSelectionCollapsed &&
                  (_isDirectTouchPointer(deviceKind) ||
                      currentSelectionCollapsed);
              if (downAcceptCallback != null &&
                  downText == widget.controller.text &&
                  selectionSafeForAccept &&
                  ComposerSwipeThresholds.isSwipeRightOffset(dx: dx, dy: dy)) {
                _swipeHandledForPointer = true;
                if (downSelection != null &&
                    downSelection.isValid &&
                    downSelection.isCollapsed &&
                    downSelection.baseOffset <= widget.controller.text.length) {
                  widget.controller.selection = downSelection;
                }
                downAcceptCallback();
                return;
              }
              if (_canTriggerVerticalHistorySwipe &&
                  dy.abs() >= ComposerConstants.verticalSwipeThreshold) {
                _swipeHandledForPointer = true;
                widget.onVerticalSwipe(dy);
              }
            },
            child: GestureDetector(
              key: const Key(ComposerConstants.swipeAreaKey),
              excludeFromSemantics: true,
              behavior: HitTestBehavior.translucent,
              onHorizontalDragEnd: _canTriggerHorizontalAcceptSwipe
                  ? (DragEndDetails details) {
                      if (_swipeHandledForPointer) {
                        _swipeHandledForPointer = false;
                        return;
                      }
                      if (!_canTriggerHorizontalAcceptSwipe) {
                        return;
                      }
                      if (ComposerSwipeThresholds.isSwipeRightVelocity(
                        details.primaryVelocity,
                      )) {
                        widget.onAcceptGhostSuggestion?.call();
                      }
                    }
                  : null,
              onVerticalDragEnd: widget.isFocused
                  ? null
                  : (DragEndDetails details) {
                      if (_swipeHandledForPointer) {
                        _swipeHandledForPointer = false;
                        return;
                      }
                      if (!_canTriggerVerticalHistorySwipe) {
                        return;
                      }
                      final double? velocity = details.primaryVelocity;
                      if (velocity != null &&
                          velocity.abs() >
                              ComposerConstants
                                  .verticalSwipeVelocityThreshold) {
                        widget.onVerticalSwipe(velocity);
                      }
                    },
              child: AnimatedContainer(
                duration: ComposerConstants.leadingActionsAnimationDuration,
                curve: Curves.easeOutCubic,
                padding: EdgeInsets.symmetric(
                  horizontal: isCompact ? 6.0 : LayoutConstants.spacingSmall,
                  vertical: 4.0,
                ),
                decoration: _buildCapsuleDecoration(capsuleFill),
                child: _buildCapsuleRow(context, theme, isCompact),
              ),
            ),
          ),
        );
      },
    );
  }
}
