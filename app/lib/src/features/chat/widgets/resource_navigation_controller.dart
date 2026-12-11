import 'dart:async';

import 'package:flutter/material.dart';

import 'terminal_execution_card.dart';
import 'wire_resource_link.dart';

/// Coordinates bidirectional navigation between [ResourcePill], [StudioDrawerPane],
/// [SourceDiffViewer], and [ChatTranscriptView] (`L94.C.1`).
class ResourceNavigationController extends ChangeNotifier {
  static const Duration highlightPulseDuration = Duration(milliseconds: 1500);

  StudioTab _activeTab = StudioTab.preview;
  String? _activeSourcePath;
  int? _scrolledLine;
  int? _highlightStartLine;
  int? _highlightEndLine;
  bool _isPulseActive = false;
  TerminalBlockId? _focusedTerminalBlockId;
  String? _focusedToolCallId;
  String? _lastCopiedPath;
  String? _lastAttachedComposerToken;
  String? _lastExternalEditorPath;
  Timer? _pulseTimer;

  StudioTab get activeTab => _activeTab;
  String? get activeSourcePath => _activeSourcePath;
  int? get scrolledLine => _scrolledLine;
  int? get highlightStartLine => _highlightStartLine;
  int? get highlightEndLine => _highlightEndLine;
  bool get isPulseActive => _isPulseActive;
  TerminalBlockId? get focusedTerminalBlockId => _focusedTerminalBlockId;
  String? get focusedToolCallId => _focusedToolCallId;
  String? get lastCopiedPath => _lastCopiedPath;
  String? get lastAttachedComposerToken => _lastAttachedComposerToken;
  String? get lastExternalEditorPath => _lastExternalEditorPath;

  /// Dispatches one-tap navigation for `link`.
  void navigate(WireResourceLink link) {
    switch (link.kind) {
      case ResourceLinkKind.file:
      case ResourceLinkKind.symbol:
        _activeTab = StudioTab.source;
        _activeSourcePath = link.effectivePath;
        _scrolledLine = link.line ?? 1;
        _highlightStartLine = link.line ?? 1;
        _highlightEndLine = link.endLine ?? link.line ?? 1;
        _triggerPulse();
        notifyListeners();
      case ResourceLinkKind.terminalBlock:
      case ResourceLinkKind.pythonExecution:
        _activeTab = StudioTab.terminal;
        _focusedTerminalBlockId =
            link.terminalBlockId ?? const TerminalBlockId(1);
        notifyListeners();
      case ResourceLinkKind.toolCall:
        _focusedToolCallId = link.callId ?? link.toolName;
        notifyListeners();
      case ResourceLinkKind.web:
      case ResourceLinkKind.artifact:
        notifyListeners();
    }
  }

  void _triggerPulse() {
    _pulseTimer?.cancel();
    _isPulseActive = true;
    _pulseTimer = Timer(highlightPulseDuration, () {
      _isPulseActive = false;
      notifyListeners();
    });
  }

  void recordCopiedPath(String path) {
    _lastCopiedPath = path;
    notifyListeners();
  }

  void recordAttachedComposerToken(String token) {
    _lastAttachedComposerToken = token;
    notifyListeners();
  }

  void recordOpenedExternalEditor(String path) {
    _lastExternalEditorPath = path;
    notifyListeners();
  }

  @override
  void dispose() {
    _pulseTimer?.cancel();
    super.dispose();
  }
}
