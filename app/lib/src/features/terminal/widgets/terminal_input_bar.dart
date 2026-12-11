import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/terminal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../models/terminal_models.dart';
import '../terminal_input_assist_helper.dart';
import '../terminal_syntax_text_editing_controller.dart';

/// Multi-line console prompt (`$` / `In [N]:`) with real-terminal keyboard
/// semantics, inline single-line ghost-text suffixes, horizontal swipe-right
/// completion acceptance, and smart delimiter auto-closing:
///
/// | Input | Behaviour |
/// | --- | --- |
/// | `Enter` | Run — or, when the input is incomplete (open brackets, trailing `:` / `\`, unterminated quote, inside an indented Python block), insert a newline with auto-indent, exactly like IPython. |
/// | `Shift+Enter` | Always insert a newline. |
/// | `Tab` | Apply the selected suggestion, otherwise indent 4 spaces (Python). |
/// | `→` (at EOL) | Accept the active inline ghost-text suggestion when the caret is collapsed at `text.length`. |
/// | Swipe right | Accept the active completion on touch (`dx >= 32` or velocity `>= 280`). |
/// | `Ctrl+N`/`Ctrl+P`, `Alt+↑`/`Alt+↓` | Cycle highlighted completion popup candidate. |
/// | `↑` / `↓` | History — or popup cycling when popup navigation is active. |
/// | `Esc` | Dismiss the completion popup for the current query. |
/// | `Ctrl+C` | Cancel the current input (or interrupt) when nothing is selected. |
/// | `Ctrl+Z` | Suspend the foreground job. |
///
/// Continuation lines get `...:` (IPython) / `>` (POSIX `PS2`) prompts in the
/// gutter, aligned line-by-line with the text field.
class TerminalInputBar extends StatefulWidget {
  final String sessionId;
  final TerminalSyntaxTextEditingController controller;
  final FocusNode focusNode;
  final TerminalEngineKind engine;
  final int cellNumber;
  final List<TerminalCompletionCandidate> candidates;
  final TerminalCompletionSnapshot completionSnapshot;
  final int selectedCandidateIndex;
  final bool isPopupOpen;
  final bool popupNavigationActive;
  final bool enableSmartPairs;
  final ValueChanged<String> onSubmit;
  final ValueChanged<int> onCycleHistory;
  final ValueChanged<TerminalCompletionCandidate> onApplyCandidate;
  final ValueChanged<int>? onCycleCandidate;
  final VoidCallback? onDismissPopup;
  final VoidCallback onCtrlC;
  final VoidCallback onCtrlZ;
  final VoidCallback? onCtrlR;

  const TerminalInputBar({
    super.key,
    required this.sessionId,
    required this.controller,
    required this.focusNode,
    required this.engine,
    required this.cellNumber,
    required this.candidates,
    this.completionSnapshot = TerminalCompletionSnapshot.empty,
    this.selectedCandidateIndex = 0,
    this.isPopupOpen = false,
    this.popupNavigationActive = false,
    this.enableSmartPairs = true,
    required this.onSubmit,
    required this.onCycleHistory,
    required this.onApplyCandidate,
    this.onCycleCandidate,
    this.onDismissPopup,
    required this.onCtrlC,
    required this.onCtrlZ,
    this.onCtrlR,
  });

  /// Whether pressing `Enter` should continue the input on a new line instead
  /// of executing it (IPython / POSIX `PS2` semantics).
  static bool needsContinuation(String text, {required bool isPython}) {
    if (text.trim().isEmpty) return false;
    int depth = 0;
    String? quote;
    bool tripleQuote = false;
    for (int i = 0; i < text.length; i++) {
      final String c = text[i];
      if (quote != null) {
        if (c == '\\') {
          i++;
          continue;
        }
        if (tripleQuote) {
          if (text.startsWith(quote * 3, i)) {
            quote = null;
            tripleQuote = false;
            i += 2;
          }
        } else if (c == quote) {
          quote = null;
        } else if (c == '\n' && isPython) {
          quote = null; // unterminated single-line string: let Python report it
        }
        continue;
      }
      if (c == '#' && isPython) {
        final int nl = text.indexOf('\n', i);
        if (nl < 0) break;
        i = nl;
        continue;
      }
      if (c == '"' || c == "'") {
        quote = c;
        tripleQuote = isPython && text.startsWith(c * 3, i);
        if (tripleQuote) i += 2;
        continue;
      }
      if (c == '(' || c == '[' || c == '{') depth++;
      if (c == ')' || c == ']' || c == '}') depth--;
    }
    if (quote != null && (tripleQuote || !isPython)) return true;
    if (depth > 0) return true;
    final List<String> lines = text.split('\n');
    final String last = lines.last.trimRight();
    if (last.endsWith('\\')) return true;
    if (!isPython) {
      return last.endsWith('|') || last.endsWith('&&') || last.endsWith('||');
    }
    if (last.endsWith(':')) return true;
    // Inside an indented block: keep going until the user submits a blank line.
    final bool opensBlock =
        lines.any((String l) => l.trimRight().endsWith(':'));
    return opensBlock && lines.length > 1 && last.trim().isNotEmpty;
  }

  @override
  State<TerminalInputBar> createState() => _TerminalInputBarState();
}

class _TerminalInputBarState extends State<TerminalInputBar> {
  static const int _maxVisibleLines = 8;
  static const double _verticalPad = 9.0;
  static const double _cursorWidth = 7.0;
  static const String _pythonHintText = 'Python code, %magic or obj?…';
  static const String _shellHintText = 'Type a command…';
  static const String _pythonSubmitTooltip = 'Run cell (Enter)';
  static const String _shellSubmitTooltip = 'Run command (Enter)';

  static const double _verticalCancelThresholdPx = 16.0;
  static const double _horizontalDominanceRatio = 1.5;

  int? _activePointer;
  Offset? _pointerDownPos;
  VelocityTracker? _velocityTracker;
  bool _verticalSwipeCancelled = false;

  @override
  void initState() {
    super.initState();
    widget.focusNode.addListener(_onFocusChanged);
  }

  @override
  void didUpdateWidget(covariant TerminalInputBar oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.focusNode != widget.focusNode) {
      oldWidget.focusNode.removeListener(_onFocusChanged);
      widget.focusNode.addListener(_onFocusChanged);
    }
  }

  @override
  void dispose() {
    widget.focusNode.removeListener(_onFocusChanged);
    super.dispose();
  }

  void _onFocusChanged() {
    if (mounted) {
      setState(() {});
    }
  }

  void _resetPointerTracking() {
    _activePointer = null;
    _pointerDownPos = null;
    _velocityTracker = null;
    _verticalSwipeCancelled = false;
  }

  void _onPointerDown(PointerDownEvent event) {
    if (_activePointer != null) {
      return;
    }
    _activePointer = event.pointer;
    _pointerDownPos = event.position;
    _verticalSwipeCancelled = false;
    _velocityTracker = VelocityTracker.withKind(event.kind)
      ..addPosition(event.timeStamp, event.position);
  }

  void _onPointerMove(PointerMoveEvent event) {
    if (event.pointer != _activePointer || _pointerDownPos == null) {
      return;
    }
    _velocityTracker?.addPosition(event.timeStamp, event.position);
    final Offset delta = event.position - _pointerDownPos!;
    if (delta.dy.abs() > _verticalCancelThresholdPx &&
        delta.dy.abs() > delta.dx.abs()) {
      _verticalSwipeCancelled = true;
    }
  }

  void _onPointerUp(
    PointerUpEvent event, {
    required bool hasText,
    required TerminalCompletionCandidate? activeCandidate,
  }) {
    if (event.pointer != _activePointer || _pointerDownPos == null) {
      return;
    }
    final Offset delta = event.position - _pointerDownPos!;
    final VelocityTracker? tracker = _velocityTracker;
    tracker?.addPosition(event.timeStamp, event.position);
    final double velocityX = tracker?.getVelocity().pixelsPerSecond.dx ?? 0.0;
    final bool cancelled = _verticalSwipeCancelled;
    _resetPointerTracking();
    if (cancelled || !hasText || activeCandidate == null) {
      return;
    }
    if (widget.controller.selection.isValid &&
        !widget.controller.selection.isCollapsed) {
      return;
    }
    if (delta.dx <= 0.0 ||
        delta.dx < delta.dy.abs() * _horizontalDominanceRatio) {
      return;
    }
    if (TerminalInputAssistHelper.isSwipeRightAccept(
      dragDeltaX: delta.dx,
      primaryVelocity: velocityX,
    )) {
      widget.onApplyCandidate(activeCandidate);
    }
  }

  bool get _isPython => widget.engine == TerminalEngineKind.montyRepl;

  TerminalCompletionSnapshot get _effectiveSnapshot {
    if (widget.completionSnapshot.candidates.isNotEmpty) {
      return widget.completionSnapshot;
    }
    if (widget.candidates.isEmpty) {
      return TerminalCompletionSnapshot.empty;
    }
    final String safeText =
        TerminalUtf8Bounds.stripLoneSurrogates(widget.controller.text);
    return TerminalCompletionSnapshot(
      replaceStartByte: 0,
      replaceEndByte: TerminalUtf8Bounds.utf8ByteLength(safeText),
      commonPrefix: '',
      candidates: widget.candidates,
    );
  }

  TerminalCompletionCandidate? get _activeCandidate {
    final List<TerminalCompletionCandidate> list = widget.candidates;
    if (list.isEmpty) {
      return null;
    }
    final int safeIndex =
        widget.selectedCandidateIndex.clamp(0, list.length - 1);
    return list[safeIndex];
  }

  String? _currentGhostSuffix() => TerminalInputAssistHelper.computeGhostSuffix(
        widget.controller.text,
        widget.controller.selection,
        _effectiveSnapshot,
        widget.selectedCandidateIndex,
      );

  void _insertNewline() {
    TerminalInputAssistHelper.insertIndentedNewline(
      widget.controller,
      isPython: _isPython,
    );
  }

  void _handleSubmit(String value) {
    if (TerminalInputBar.needsContinuation(value, isPython: _isPython)) {
      _insertNewline();
      widget.focusNode.requestFocus();
      return;
    }
    widget.onSubmit(value.trimRight());
    widget.focusNode.requestFocus();
  }

  KeyEventResult _onKey(FocusNode node, KeyEvent event) {
    if (event is! KeyDownEvent && event is! KeyRepeatEvent) {
      return KeyEventResult.ignored;
    }
    final HardwareKeyboard kb = HardwareKeyboard.instance;
    final LogicalKeyboardKey key = event.logicalKey;
    final String text = widget.controller.text;
    final TextSelection sel = widget.controller.selection;
    final TerminalCompletionCandidate? active = _activeCandidate;

    if (key == LogicalKeyboardKey.escape &&
        widget.isPopupOpen &&
        widget.onDismissPopup != null) {
      widget.onDismissPopup!();
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.enter ||
        key == LogicalKeyboardKey.numpadEnter) {
      if (kb.isShiftPressed) {
        _insertNewline();
      } else {
        _handleSubmit(text);
      }
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.tab && !kb.isShiftPressed) {
      if (active != null && text.trim().isNotEmpty) {
        widget.onApplyCandidate(active);
      } else if (_isPython) {
        final int at = TerminalUtf8Bounds.clampUtf16Offset(
          text,
          sel.isValid ? sel.start : text.length,
        );
        final int rawEnd = TerminalUtf8Bounds.clampUtf16Offset(
          text,
          sel.isValid ? sel.end : at,
        );
        final int end = rawEnd < at ? at : rawEnd;
        widget.controller.value = TextEditingValue(
          text: text.replaceRange(at, end, TerminalConstants.pythonIndentUnit),
          selection: TextSelection.collapsed(
            offset: at + TerminalConstants.pythonIndentWidth,
          ),
        );
      } else if (active != null) {
        widget.onApplyCandidate(active);
      }
      return KeyEventResult.handled;
    }
    final bool hasModifier = kb.isControlPressed ||
        kb.isAltPressed ||
        kb.isMetaPressed ||
        kb.isShiftPressed;
    if (key == LogicalKeyboardKey.arrowRight && !hasModifier) {
      final String? ghost = _currentGhostSuffix();
      if (ghost != null &&
          ghost.isNotEmpty &&
          active != null &&
          sel.isValid &&
          sel.isCollapsed &&
          sel.baseOffset == text.length) {
        widget.onApplyCandidate(active);
        return KeyEventResult.handled;
      }
      return KeyEventResult.ignored;
    }
    final bool canCyclePopup = widget.isPopupOpen &&
        widget.candidates.length > 1 &&
        widget.onCycleCandidate != null;
    if (canCyclePopup) {
      if ((kb.isControlPressed && key == LogicalKeyboardKey.keyN) ||
          (kb.isAltPressed && key == LogicalKeyboardKey.arrowDown)) {
        widget.onCycleCandidate!(1);
        return KeyEventResult.handled;
      }
      if ((kb.isControlPressed && key == LogicalKeyboardKey.keyP) ||
          (kb.isAltPressed && key == LogicalKeyboardKey.arrowUp)) {
        widget.onCycleCandidate!(-1);
        return KeyEventResult.handled;
      }
    }
    final int caret = TerminalUtf8Bounds.clampUtf16Offset(
      text,
      sel.isValid ? sel.baseOffset : text.length,
    );
    if (key == LogicalKeyboardKey.arrowUp) {
      if (canCyclePopup && widget.popupNavigationActive) {
        widget.onCycleCandidate!(-1);
        return KeyEventResult.handled;
      }
      if (!text.substring(0, caret.clamp(0, text.length)).contains('\n')) {
        widget.onCycleHistory(-1);
        return KeyEventResult.handled;
      }
      return KeyEventResult.ignored;
    }
    if (key == LogicalKeyboardKey.arrowDown) {
      if (canCyclePopup && widget.popupNavigationActive) {
        widget.onCycleCandidate!(1);
        return KeyEventResult.handled;
      }
      if (!text.substring(caret.clamp(0, text.length)).contains('\n')) {
        widget.onCycleHistory(1);
        return KeyEventResult.handled;
      }
      return KeyEventResult.ignored;
    }
    if (kb.isControlPressed && key == LogicalKeyboardKey.keyC) {
      if (sel.isValid && !sel.isCollapsed) return KeyEventResult.ignored;
      widget.onCtrlC();
      return KeyEventResult.handled;
    }
    if (kb.isControlPressed && key == LogicalKeyboardKey.keyZ) {
      widget.onCtrlZ();
      return KeyEventResult.handled;
    }
    if (kb.isControlPressed &&
        key == LogicalKeyboardKey.keyR &&
        widget.onCtrlR != null) {
      widget.onCtrlR!();
      return KeyEventResult.handled;
    }
    return KeyEventResult.ignored;
  }

  static bool _isTouchPlatform(TargetPlatform platform) =>
      platform == TargetPlatform.android || platform == TargetPlatform.iOS;

  Widget _buildGhostOverlay({
    required BuildContext context,
    required String ghostSuffix,
    required TextStyle lineStyle,
  }) {
    return Positioned.fill(
      child: IgnorePointer(
        child: ClipRect(
          child: LayoutBuilder(
            builder: (BuildContext context, BoxConstraints constraints) {
              final TextSpan typedSpan = widget.controller.buildTextSpan(
                context: context,
                style: lineStyle,
                withComposing: false,
              );
              final TextPainter painter = TextPainter(
                text: typedSpan,
                maxLines: 1,
                textDirection: Directionality.of(context),
                textScaler: MediaQuery.textScalerOf(context),
              )..layout();
              final double typedWidth = painter.width;
              painter.dispose();
              final double remaining = constraints.maxWidth - typedWidth;
              if (remaining <=
                  TerminalConstants.ghostOverlayMinRemainingWidthPx) {
                return const SizedBox.shrink();
              }
              return Stack(
                children: <Widget>[
                  Positioned(
                    left: typedWidth,
                    top: _verticalPad,
                    right: 0,
                    child: Text(
                      ghostSuffix,
                      key: TerminalConstants.ghostTextOverlayKey(
                        widget.sessionId,
                      ),
                      maxLines: 1,
                      softWrap: false,
                      overflow: TextOverflow.clip,
                      style: lineStyle.copyWith(
                        color: TerminalConstants.textMuted.withValues(
                          alpha: TerminalConstants.ghostTextAlpha,
                        ),
                      ),
                    ),
                  ),
                ],
              );
            },
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final Color promptColor = _isPython
        ? TerminalConstants.ipythonInPrompt
        : TerminalConstants.shellPrompt;
    final String promptText = _isPython ? 'In [${widget.cellNumber}]:' : '\$';
    final int lineCount = '\n'.allMatches(widget.controller.text).length + 1;
    final String continuation =
        TerminalSyntaxTextEditingController.continuationPromptFor(
      promptPrefix: '$promptText ',
      engineKind: widget.engine,
    ).trimRight();
    const TextStyle lineStyle = TextStyle(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      fontSize: TerminalConstants.inputFontSize,
      height: TerminalConstants.inputLineHeight,
      fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
    );
    final bool hasText = widget.controller.text.trim().isNotEmpty;
    final bool showIdleCursor =
        !widget.focusNode.hasFocus && widget.controller.text.isEmpty;
    final TerminalCompletionCandidate? activeCandidate = _activeCandidate;
    final String? ghostSuffix = _currentGhostSuffix();
    final bool showGhostCue = ghostSuffix != null &&
        ghostSuffix.isNotEmpty &&
        activeCandidate != null;
    final TargetPlatform platform = Theme.of(context).platform;
    final double screenWidth = MediaQuery.sizeOf(context).width;
    final bool isCompact =
        screenWidth < TerminalConstants.compactCommandCardBreakpoint;
    final bool useSwipeLabel =
        screenWidth < TerminalConstants.ghostCueNarrowBreakpoint ||
            _isTouchPlatform(platform);
    final double leftPad = isCompact
        ? TerminalConstants.inputHorizontalPadCompact
        : TerminalConstants.inputHorizontalPadWide;
    final double rightPad = isCompact
        ? TerminalConstants.inputRightPadCompact
        : TerminalConstants.inputRightPadWide;
    final double promptGap = isCompact
        ? TerminalConstants.inputPromptGapCompact
        : TerminalConstants.inputPromptGapWide;
    final String hintText = _isPython ? _pythonHintText : _shellHintText;

    return Listener(
      behavior: HitTestBehavior.translucent,
      onPointerDown: _onPointerDown,
      onPointerMove: _onPointerMove,
      onPointerUp: (PointerUpEvent event) => _onPointerUp(
        event,
        hasText: hasText,
        activeCandidate: activeCandidate,
      ),
      onPointerCancel: (PointerCancelEvent event) {
        if (event.pointer == _activePointer) {
          _resetPointerTracking();
        }
      },
      child: Container(
        decoration: BoxDecoration(
          color: TerminalConstants.cellBackground,
          border: Border(
            top: BorderSide(
              color: TerminalConstants.borderSubtle.withValues(
                alpha: TerminalConstants.inputTopHairlineAlpha,
              ),
            ),
          ),
        ),
        padding: EdgeInsets.only(left: leftPad, right: rightPad),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.end,
          children: <Widget>[
            Padding(
              padding: const EdgeInsets.symmetric(vertical: _verticalPad),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.end,
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Text(
                    promptText,
                    key: Key('terminal_prompt_prefix_${widget.sessionId}'),
                    style: lineStyle.copyWith(
                      color: promptColor,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                  for (int i = 1; i < lineCount.clamp(1, _maxVisibleLines); i++)
                    Text(
                      continuation,
                      style: lineStyle.copyWith(
                        color: promptColor.withValues(alpha: 0.6),
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                ],
              ),
            ),
            SizedBox(width: promptGap),
            Expanded(
              child: Focus(
                onKeyEvent: _onKey,
                child: Stack(
                  alignment: Alignment.centerLeft,
                  children: <Widget>[
                    TextField(
                      key: Key('terminal_input_${widget.sessionId}'),
                      focusNode: widget.focusNode,
                      controller: widget.controller,
                      minLines: 1,
                      maxLines: _maxVisibleLines,
                      keyboardType: TextInputType.multiline,
                      textInputAction: TextInputAction.done,
                      autocorrect: false,
                      enableSuggestions: false,
                      smartQuotesType: SmartQuotesType.disabled,
                      smartDashesType: SmartDashesType.disabled,
                      inputFormatters: widget.enableSmartPairs
                          ? <TextInputFormatter>[
                              TerminalSmartInputFormatter(isPython: _isPython),
                            ]
                          : const <TextInputFormatter>[],
                      cursorColor: promptColor,
                      cursorWidth: _cursorWidth,
                      cursorRadius: const Radius.circular(1),
                      cursorOpacityAnimates: false,
                      style: lineStyle.copyWith(
                        color: TerminalConstants.textPrimary,
                      ),
                      decoration: InputDecoration(
                        isDense: true,
                        filled: false,
                        border: InputBorder.none,
                        enabledBorder: InputBorder.none,
                        focusedBorder: InputBorder.none,
                        contentPadding: const EdgeInsets.symmetric(
                          vertical: _verticalPad,
                        ),
                        hintText: showIdleCursor ? null : hintText,
                        hintMaxLines: 1,
                        hintStyle: lineStyle.copyWith(
                          color: TerminalConstants.textMuted,
                          fontSize: 12,
                        ),
                      ),
                      onSubmitted: _handleSubmit,
                      onEditingComplete: () {},
                    ),
                    if (showIdleCursor)
                      Positioned.fill(
                        child: IgnorePointer(
                          child: Row(
                            children: <Widget>[
                              Container(
                                key: const Key(
                                  TerminalConstants.promptCursorWidgetKey,
                                ),
                                width: TerminalConstants.promptCursorWidth,
                                height: TerminalConstants.promptCursorHeight,
                                decoration: BoxDecoration(
                                  color: promptColor.withValues(
                                    alpha:
                                        TerminalConstants.idleCursorFillAlpha,
                                  ),
                                  border: Border.all(
                                    color: promptColor.withValues(
                                      alpha: TerminalConstants
                                          .idleCursorBorderAlpha,
                                    ),
                                    width:
                                        TerminalConstants.idleCursorBorderWidth,
                                  ),
                                  borderRadius: BorderRadius.circular(1),
                                ),
                              ),
                              const SizedBox(
                                width: TerminalConstants.idleHintGapPx,
                              ),
                              Expanded(
                                child: Text(
                                  hintText,
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                  style: lineStyle.copyWith(
                                    color: TerminalConstants.textMuted,
                                    fontSize: 12,
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    if (showGhostCue)
                      _buildGhostOverlay(
                        context: context,
                        ghostSuffix: ghostSuffix,
                        lineStyle: lineStyle,
                      ),
                  ],
                ),
              ),
            ),
            if (showGhostCue)
              Padding(
                padding: const EdgeInsets.only(bottom: 7, left: 4),
                child: Tooltip(
                  message: TerminalConstants.ghostCueAcceptTooltip,
                  child: Material(
                    color: promptColor.withValues(alpha: 0.14),
                    borderRadius: BorderRadius.circular(5),
                    child: InkWell(
                      key: TerminalConstants.ghostTextCueKey(widget.sessionId),
                      borderRadius: BorderRadius.circular(5),
                      onTap: () => widget.onApplyCandidate(activeCandidate),
                      child: Padding(
                        padding: EdgeInsets.symmetric(
                          horizontal: useSwipeLabel
                              ? TerminalConstants.ghostCueCompactHorizontalPad
                              : TerminalConstants.ghostCueWideHorizontalPad,
                          vertical: 3,
                        ),
                        child: Text(
                          useSwipeLabel
                              ? TerminalConstants.ghostCueSwipeLabel
                              : TerminalConstants.ghostCueTabLabel,
                          style: TextStyle(
                            color: promptColor,
                            fontFamily: ThemeConstants.monospaceFontFamily,
                            fontFamilyFallback:
                                ThemeConstants.monospaceFontFallback,
                            fontSize: useSwipeLabel ? 11.5 : 10,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            Padding(
              padding: const EdgeInsets.only(bottom: 4, left: 4),
              child: IconButton(
                key: Key('terminal_submit_button_${widget.sessionId}'),
                icon: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.sendUp,
                  fallbackIcon: Icons.keyboard_return_rounded,
                  size: 16,
                  color: hasText
                      ? TerminalConstants.canvasBackground
                      : TerminalConstants.textMuted,
                ),
                style: IconButton.styleFrom(
                  backgroundColor: hasText ? promptColor : Colors.transparent,
                  tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                ),
                tooltip: _isPython ? _pythonSubmitTooltip : _shellSubmitTooltip,
                visualDensity: VisualDensity.compact,
                constraints: const BoxConstraints(minWidth: 32, minHeight: 32),
                padding: const EdgeInsets.all(6),
                onPressed: () =>
                    widget.onSubmit(widget.controller.text.trimRight()),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
