part of 'composer_provider.dart';

/// Trajectory references, inline line review comments, Markdown quote links,
/// prompt backlog rotation, and turn moving extension for [ComposerNotifier].
extension ComposerProviderTrajectoryExtension on ComposerNotifier {
  /// Adds a structured trajectory reference chip (`@turn`, `@think`, `@tool`, `@artifact`) to the composer tray.
  void addReference(TrajectoryRef ref) {
    final TrajectoryRef resolvedRef = _knownActiveMessageIds != null
        ? ref.reconcileWithTrajectory(
            activeMessageIds: _knownActiveMessageIds!,
            inactiveBranchMessageIds: _knownInactiveBranchMessageIds,
            activeTurnNumbersByMessageId: _knownActiveTurnNumbers,
          )
        : ref.copyWith(resolutionStatus: ref.effectiveResolutionStatus);
    final int existingIdx = _currentState.references
        .indexWhere((r) => r.handle == resolvedRef.handle);
    final updated = List<TrajectoryRef>.from(_currentState.references);
    if (existingIdx != -1) {
      if (updated[existingIdx] == resolvedRef) return;
      updated[existingIdx] = resolvedRef;
    } else {
      updated.add(resolvedRef);
    }
    final tokens =
        _estimateTokens(_currentState.text, _currentState.attachments, updated);
    _currentState =
        _currentState.copyWith(references: updated, estimatedTokens: tokens);
  }

  /// Removes a trajectory reference chip by its handle.
  void removeReference(String handle) {
    final updated =
        _currentState.references.where((r) => r.handle != handle).toList();
    final tokens =
        _estimateTokens(_currentState.text, _currentState.attachments, updated);
    _currentState =
        _currentState.copyWith(references: updated, estimatedTokens: tokens);
  }

  /// Reconciles active composer [TrajectoryRef] chips and [TrajectoryQuoteLink] items
  /// against [activeMessageIds] and optional [inactiveBranchMessageIds] (`L150.G.3`).
  void reconcileTrajectoryRefsWithMessages(
    Set<String> activeMessageIds, {
    Set<String>? inactiveBranchMessageIds,
    Map<String, int>? activeTurnNumbersByMessageId,
  }) {
    final inactiveSet = inactiveBranchMessageIds ?? const <String>{};
    _knownActiveMessageIds = Set<String>.unmodifiable(activeMessageIds);
    _knownInactiveBranchMessageIds = Set<String>.unmodifiable(inactiveSet);
    _knownActiveTurnNumbers = activeTurnNumbersByMessageId != null
        ? Map<String, int>.unmodifiable(activeTurnNumbersByMessageId)
        : null;
    final updatedRefs = ComposerTrajectoryReconciler.reconcileRefs(
      refs: _currentState.references,
      activeMessageIds: activeMessageIds,
      inactiveBranchMessageIds: inactiveSet,
      activeTurnNumbersByMessageId: activeTurnNumbersByMessageId,
    );
    final updatedQuoteStatuses =
        ComposerTrajectoryReconciler.resolveQuoteStatuses(
      links: _currentState.quoteLinks,
      activeMessageIds: activeMessageIds,
      inactiveBranchMessageIds: inactiveSet,
    );
    _currentState = _currentState.copyWith(
      references: updatedRefs,
      quoteLinkStatuses: updatedQuoteStatuses,
      estimatedTokens: _estimateTokens(
          _currentState.text, _currentState.attachments, updatedRefs),
    );
  }

  /// Removes any [TrajectoryRef] or [TrajectoryQuoteLink] marked as deleted/obsolete
  /// (and optionally inactive-branch references when [includeInactiveBranches] is true).
  void removeObsoleteTrajectoryRefs({bool includeInactiveBranches = false}) {
    final remainingRefs = ComposerTrajectoryReconciler.filterObsoleteRefs(
      _currentState.references,
      includeInactiveBranches: includeInactiveBranches,
    );
    final remainingLinks =
        ComposerTrajectoryReconciler.filterObsoleteQuoteLinks(
      _currentState.quoteLinks,
      _currentState,
      includeInactiveBranches: includeInactiveBranches,
    );
    if (remainingRefs.length == _currentState.references.length &&
        remainingLinks.length == _currentState.quoteLinks.length) {
      return;
    }
    final combined = ComposerTrajectoryReconciler.combineQuoteLinksAndText(
      remainingLinks,
      _currentState.displayText,
    );
    _currentState = _currentState.copyWith(
      text: combined,
      references: remainingRefs,
      quoteLinks: remainingLinks,
      estimatedTokens:
          _estimateTokens(combined, _currentState.attachments, remainingRefs),
    );
  }

  /// Converts a quoted string or message into a structured `TrajectoryRef` chip instead of copy-pasting raw text.
  void prefillQuote(String quote, {String? messageId, int? turnNumber}) {
    addReference(TrajectoryRef.message(
      messageId: messageId ?? 'quoted',
      turnNumber: turnNumber,
      roleName: 'Message',
      content: quote,
    ));
  }

  /// Inserts a marked trajectory text selection into the composer prompt as a canonical
  /// `[“<snippet>”](trajectory://<msg_id>?text=...)` Markdown link.
  void insertTrajectoryQuote(TrajectoryQuoteLink link) {
    final existingLinks =
        List<TrajectoryQuoteLink>.from(_currentState.quoteLinks);
    if (!existingLinks.any((q) => q.rawMarkdown == link.rawMarkdown)) {
      existingLinks.add(link);
    }
    final cleanVisible = _currentState.displayText;
    final combined = ComposerTrajectoryReconciler.combineQuoteLinksAndText(
      existingLinks,
      cleanVisible,
    );
    _currentState = _currentState.copyWith(
      text: combined,
      quoteLinks: existingLinks,
      estimatedTokens: _estimateTokens(
          combined, _currentState.attachments, _currentState.references),
      matchedCommands: _matchSlashCommands(cleanVisible),
    );
    if (_knownActiveMessageIds != null) {
      reconcileTrajectoryRefsWithMessages(
        _knownActiveMessageIds!,
        inactiveBranchMessageIds: _knownInactiveBranchMessageIds,
        activeTurnNumbersByMessageId: _knownActiveTurnNumbers,
      );
    }
  }

  /// Removes a [TrajectoryQuoteLink] Markdown link occurrence from the composer prompt text.
  void removeTrajectoryQuoteLink(TrajectoryQuoteLink link) {
    final remaining = _currentState.quoteLinks
        .where((q) => q.rawMarkdown != link.rawMarkdown)
        .toList();
    final cleanVisible = _currentState.displayText;
    final combined = ComposerTrajectoryReconciler.combineQuoteLinksAndText(
      remaining,
      cleanVisible,
    );
    _currentState = _currentState.copyWith(
      text: combined,
      quoteLinks: remaining,
      estimatedTokens: _estimateTokens(
          combined, _currentState.attachments, _currentState.references),
      matchedCommands: _matchSlashCommands(cleanVisible),
    );
  }

  /// Removes a linked [LineReviewComment] by ID.
  void removeLineComment(String id) {
    final updated =
        _currentState.lineComments.where((item) => item.id != id).toList();
    _currentState = _currentState.copyWith(
      lineComments: updated,
      estimatedTokens: _estimateTokens(_currentState.text,
          _currentState.attachments, _currentState.references, updated),
    );
  }

  /// Moves a prompt [promptText] down into the composer input panel (e.g., from the "Edit" button next to "Resend"),
  /// re-hydrating any embedded `<code_review_comments>` and `trajectory://` quote links into tray chips.
  void movePromptToInput(
    String promptText, {
    List<AttachmentItem> attachments = const <AttachmentItem>[],
  }) {
    final String stashedCurrent = serializeActiveDraftSnapshot();
    final updatedBacklog = ComposerPromptHistory.movePromptToInput(
      backlog: _currentState.backlogEntries,
      currentText: stashedCurrent,
      promptText: promptText,
    );
    final mergedAttachments =
        attachments.isNotEmpty ? attachments : _currentState.attachments;
    final parsed = _extractStructuredDraftPayloads(
      promptText,
      existingQuoteLinks: const <TrajectoryQuoteLink>[],
      existingLineComments: const <LineReviewComment>[],
    );
    final String combined = parsed.quoteLinks.isEmpty
        ? parsed.visibleText
        : ComposerTrajectoryReconciler.combineQuoteLinksAndText(
            parsed.quoteLinks,
            parsed.visibleText,
          );
    _currentState = _currentState.copyWith(
      text: combined,
      references: const <TrajectoryRef>[],
      quoteLinks: parsed.quoteLinks,
      quoteLinkStatuses: const <String, TrajectoryRefResolutionStatus>{},
      lineComments: parsed.lineComments,
      attachments: mergedAttachments,
      backlogEntries: updatedBacklog,
      estimatedTokens: _estimateTokens(
        combined,
        mergedAttachments,
        const <TrajectoryRef>[],
        parsed.lineComments,
      ),
      matchedCommands: _matchSlashCommands(parsed.visibleText),
    );
  }

  /// Scrolls upwards through the prompt backlog (or history when the backlog is empty),
  /// rotating the active composer input with the backlog entries and returning visible display text.
  String? scrollBacklogUp([String? currentText]) {
    final String effectiveCurrent = serializeActiveDraftSnapshot(currentText);
    final rotation = ComposerPromptHistory.rotateBacklogUp(
      backlog: _currentState.backlogEntries,
      currentText: effectiveCurrent,
    );
    if (rotation != null) {
      return replaceDraftFromSnapshot(
        rotation.nextText,
        backlogEntries: rotation.remainingBacklog,
      );
    }
    return navigateUp(currentText ?? _currentState.displayText);
  }

  /// Scrolls downwards through the prompt backlog (or history when the backlog is empty),
  /// rotating the active composer input with the backlog entries and returning visible display text.
  String? scrollBacklogDown([String? currentText]) {
    final String effectiveCurrent = serializeActiveDraftSnapshot(currentText);
    final rotation = ComposerPromptHistory.rotateBacklogDown(
      backlog: _currentState.backlogEntries,
      currentText: effectiveCurrent,
    );
    if (rotation != null) {
      return replaceDraftFromSnapshot(
        rotation.nextText,
        backlogEntries: rotation.remainingBacklog,
      );
    }
    return navigateDown();
  }
}
