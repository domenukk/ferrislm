import 'package:flutter/material.dart';

import '../../../core/constants/terminal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../models/terminal_models.dart';
import '../terminal_completion_helper.dart';
import '../terminal_input_assist_helper.dart';
import '../terminal_syntax_text_editing_controller.dart';
import 'terminal_completion_popup.dart';
import 'terminal_input_bar.dart';
import 'terminal_toolbar.dart';

/// Stateful footer coordinating [TerminalCompletionPopup],
/// [TerminalAutocompleteStrip] (with touch caret/newline/dedent/symbol keys),
/// and [TerminalInputBar] (inline ghost suffix + swipe-right acceptance).
class TerminalInputFooter extends StatefulWidget {
  final String sessionId;
  final TerminalSyntaxTextEditingController controller;
  final FocusNode focusNode;
  final TerminalEngineKind activeEngine;
  final String? rustPtySessionId;
  final int cellNumber;
  final List<String> commandHistory;
  final List<String> asyncRustSuggestions;
  final String asyncSuggestionInput;
  final bool canSuspendWithCtrlZ;
  final ValueChanged<String> onSubmit;
  final ValueChanged<int> onCycleHistory;
  final VoidCallback onCtrlC;
  final VoidCallback onCtrlZ;
  final VoidCallback onCtrlR;

  const TerminalInputFooter({
    super.key,
    required this.sessionId,
    required this.controller,
    required this.focusNode,
    required this.activeEngine,
    required this.rustPtySessionId,
    required this.cellNumber,
    required this.commandHistory,
    required this.asyncRustSuggestions,
    required this.asyncSuggestionInput,
    required this.canSuspendWithCtrlZ,
    required this.onSubmit,
    required this.onCycleHistory,
    required this.onCtrlC,
    required this.onCtrlZ,
    required this.onCtrlR,
  });

  @override
  State<TerminalInputFooter> createState() => _TerminalInputFooterState();
}

class _TerminalInputFooterState extends State<TerminalInputFooter> {
  int _selectedCandidateIndex = 0;
  String? _dismissedForText;
  bool _userCollapsedPopup = false;
  bool _manualHintsRequested = false;
  bool _popupNavigationActive = false;
  String _lastObservedText = '';

  bool get _isPython => widget.activeEngine == TerminalEngineKind.montyRepl;

  @override
  void initState() {
    super.initState();
    _lastObservedText = widget.controller.text;
    widget.controller.addListener(_onControllerChanged);
  }

  @override
  void didUpdateWidget(covariant TerminalInputFooter oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.controller != widget.controller) {
      oldWidget.controller.removeListener(_onControllerChanged);
      _lastObservedText = widget.controller.text;
      widget.controller.addListener(_onControllerChanged);
    }
    if (oldWidget.activeEngine != widget.activeEngine) {
      _selectedCandidateIndex = 0;
      _popupNavigationActive = false;
      _manualHintsRequested = false;
      _dismissedForText = null;
    }
  }

  @override
  void dispose() {
    widget.controller.removeListener(_onControllerChanged);
    super.dispose();
  }

  void _onControllerChanged() {
    final String nextText = widget.controller.text;
    if (nextText != _lastObservedText) {
      _lastObservedText = nextText;
      _selectedCandidateIndex = 0;
      _popupNavigationActive = false;
      _manualHintsRequested = false;
      if (_dismissedForText != null && _dismissedForText != nextText) {
        _dismissedForText = null;
      }
    }
  }

  void _cycleCandidate(int delta, int candidateCount) {
    if (candidateCount <= 1) {
      return;
    }
    setState(() {
      _selectedCandidateIndex =
          (_selectedCandidateIndex + delta) % candidateCount;
      if (_selectedCandidateIndex < 0) {
        _selectedCandidateIndex += candidateCount;
      }
      _popupNavigationActive = true;
    });
  }

  void _dismissPopupForCurrentQuery() {
    setState(() {
      _dismissedForText = widget.controller.text;
      _manualHintsRequested = false;
      _popupNavigationActive = false;
    });
  }

  void _togglePopup(bool currentlyVisible) {
    setState(() {
      if (currentlyVisible) {
        _userCollapsedPopup = true;
        _manualHintsRequested = false;
        _popupNavigationActive = false;
      } else {
        _userCollapsedPopup = false;
        _manualHintsRequested = true;
        _dismissedForText = null;
        _popupNavigationActive = true;
      }
    });
    widget.focusNode.requestFocus();
  }

  double _measureCaretOffsetPx({
    required BuildContext context,
    required String text,
    required TerminalCompletionSnapshot snapshot,
  }) {
    final bool isCompact = MediaQuery.sizeOf(context).width <
        TerminalConstants.compactCommandCardBreakpoint;
    final double leftPad = isCompact
        ? TerminalConstants.inputHorizontalPadCompact
        : TerminalConstants.inputHorizontalPadWide;
    final double promptGap = isCompact
        ? TerminalConstants.inputPromptGapCompact
        : TerminalConstants.inputPromptGapWide;
    final String promptText = _isPython ? 'In [${widget.cellNumber}]:' : '\$';
    final TextDirection direction = Directionality.of(context);
    final TextScaler scaler = MediaQuery.textScalerOf(context);
    const TextStyle baseStyle = TextStyle(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      fontSize: TerminalConstants.inputFontSize,
      height: TerminalConstants.inputLineHeight,
      fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
    );
    final TextPainter promptPainter = TextPainter(
      text: TextSpan(
        text: promptText,
        style: baseStyle.copyWith(fontWeight: FontWeight.w700),
      ),
      maxLines: 1,
      textDirection: direction,
      textScaler: scaler,
    )..layout();
    final double promptWidth = promptPainter.width;
    promptPainter.dispose();

    final String safeText = TerminalUtf8Bounds.stripLoneSurrogates(text);
    final int totalBytes = TerminalUtf8Bounds.utf8ByteLength(safeText);
    final int replaceStartUnit = TerminalUtf8Bounds.utf8ByteToUtf16Offset(
      safeText,
      snapshot.replaceStartByte.clamp(0, totalBytes),
    );
    final int lineStart = replaceStartUnit > 0
        ? safeText.lastIndexOf('\n', replaceStartUnit - 1)
        : -1;
    final String linePrefix = lineStart >= 0
        ? safeText.substring(lineStart + 1, replaceStartUnit)
        : safeText.substring(0, replaceStartUnit);

    double prefixWidth = 0.0;
    if (linePrefix.isNotEmpty) {
      final TextPainter prefixPainter = TextPainter(
        text: TextSpan(text: linePrefix, style: baseStyle),
        maxLines: 1,
        textDirection: direction,
        textScaler: scaler,
      )..layout();
      prefixWidth = prefixPainter.width;
      prefixPainter.dispose();
    }
    return leftPad +
        promptWidth +
        promptGap +
        prefixWidth -
        TerminalConstants.completionPopupRowHorizontalPad;
  }

  @override
  Widget build(BuildContext context) {
    return ValueListenableBuilder<TextEditingValue>(
      valueListenable: widget.controller,
      builder: (BuildContext context, TextEditingValue textVal, Widget? child) {
        final TerminalCompletionSnapshot completionSnapshot =
            TerminalCompletionHelper.resolveEffectiveSnapshot(
          controller: widget.controller,
          activeEngine: widget.activeEngine,
          sessionId: widget.rustPtySessionId,
          commandHistory: widget.commandHistory,
          asyncRustSuggestions: widget.asyncRustSuggestions,
          asyncSuggestionInput: widget.asyncSuggestionInput,
        );
        final List<TerminalCompletionCandidate> candidates =
            completionSnapshot.candidates;
        final int safeSelected = candidates.isEmpty
            ? 0
            : _selectedCandidateIndex.clamp(0, candidates.length - 1);
        final bool hasActiveQuery =
            textVal.text.trim().isNotEmpty && candidates.isNotEmpty;
        final bool allExactMatch = hasActiveQuery &&
            TerminalCompletionHelper.allCandidatesExactlyMatchToken(
              textVal.text,
              completionSnapshot,
            );
        final bool isPopupVisible = hasActiveQuery &&
            !_userCollapsedPopup &&
            _dismissedForText != textVal.text &&
            (!allExactMatch || _manualHintsRequested);
        final bool isCompactViewport = MediaQuery.sizeOf(context).width <
            TerminalConstants.compactCommandCardBreakpoint;
        final double caretOffsetPx = (isPopupVisible && !isCompactViewport)
            ? _measureCaretOffsetPx(
                context: context,
                text: textVal.text,
                snapshot: completionSnapshot,
              )
            : 0.0;

        void applyCandidate(TerminalCompletionCandidate candidate) {
          TerminalCompletionHelper.applyStructuredCandidate(
            widget.controller,
            completionSnapshot,
            candidate,
          );
          setState(() {
            _dismissedForText = widget.controller.text;
            _manualHintsRequested = false;
            _popupNavigationActive = false;
          });
          widget.focusNode.requestFocus();
        }

        return Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            if (isPopupVisible)
              TerminalCompletionPopup(
                sessionId: widget.sessionId,
                engine: widget.activeEngine,
                candidates: candidates,
                selectedIndex: safeSelected,
                caretOffsetPx: caretOffsetPx,
                onApplyCandidate: applyCandidate,
                onDismiss: _dismissPopupForCurrentQuery,
              ),
            TerminalInputBar(
              sessionId: widget.sessionId,
              controller: widget.controller,
              focusNode: widget.focusNode,
              engine: widget.activeEngine,
              cellNumber: widget.cellNumber,
              candidates: candidates,
              completionSnapshot: completionSnapshot,
              selectedCandidateIndex: safeSelected,
              isPopupOpen: isPopupVisible,
              popupNavigationActive: _popupNavigationActive,
              onSubmit: widget.onSubmit,
              onCycleHistory: widget.onCycleHistory,
              onApplyCandidate: applyCandidate,
              onCycleCandidate: (int delta) =>
                  _cycleCandidate(delta, candidates.length),
              onDismissPopup: _dismissPopupForCurrentQuery,
              onCtrlC: widget.onCtrlC,
              onCtrlZ: widget.canSuspendWithCtrlZ ? widget.onCtrlZ : () {},
              onCtrlR: widget.onCtrlR,
            ),
            TerminalAutocompleteStrip(
              sessionId: widget.sessionId,
              engine: widget.activeEngine,
              candidates: candidates,
              selectedCandidateIndex: safeSelected,
              isPopupOpen: isPopupVisible,
              canTogglePopup: hasActiveQuery,
              onTogglePopup: () => _togglePopup(isPopupVisible),
              onApplyCandidate: applyCandidate,
              onCycleHistory: widget.onCycleHistory,
              onNudgeCaret: (int delta) {
                TerminalInputAssistHelper.nudgeCaret(widget.controller, delta);
                widget.focusNode.requestFocus();
              },
              onInsertNewline: () {
                TerminalInputAssistHelper.insertIndentedNewline(
                  widget.controller,
                  isPython: _isPython,
                );
                widget.focusNode.requestFocus();
              },
              onDedent: () {
                TerminalInputAssistHelper.dedentCurrentLine(widget.controller);
                widget.focusNode.requestFocus();
              },
              onInsertSymbol: (TerminalSymbolKey symbolKey) {
                TerminalInputAssistHelper.applySymbolKey(
                  widget.controller,
                  symbolKey,
                );
                widget.focusNode.requestFocus();
              },
              onSendCtrlZ: widget.canSuspendWithCtrlZ ? widget.onCtrlZ : null,
              onSendCtrlC: widget.onCtrlC,
            ),
          ],
        );
      },
    );
  }
}
