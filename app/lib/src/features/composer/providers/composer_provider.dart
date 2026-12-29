import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/widgets.dart' show WidgetsBinding;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/markdown/rust_markdown_bridge.dart';
import '../../../core/services/backend_service.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../core/services/runtime_permission_service.dart';
import '../../../core/services/tts_service.dart';
import '../../../core/services/voice_dictation_service.dart';
import '../../../core/services/voice_transcript_accumulator.dart';
import '../../../core/utils/file_ingestion_helper.dart';
import '../../../rust/api/mirror/ids.dart';
import '../../../rust/api/mirror/models.dart';
import '../../chat/providers/chat_session_restore.dart';
import '../../layout/providers/desktop_layout_provider.dart';
import '../../settings/providers/settings_provider.dart';
import '../models/attachment_item.dart';
import '../models/composer_state.dart';
import '../models/line_review_comment.dart';
import '../models/slash_command.dart';
import '../models/thinking_mode.dart';
import '../models/trajectory_quote_link.dart';
import '../models/trajectory_ref.dart';
import '../utils/wav_audio_encoder.dart';
import 'composer_history_manager.dart';
import 'composer_token_counter.dart';
import 'composer_trajectory_reconciler.dart';

export '../models/composer_state.dart';
export '../utils/wav_audio_encoder.dart';
export 'composer_history_manager.dart';
export 'composer_token_counter.dart' show ComposerTokenCounter;
export 'composer_trajectory_reconciler.dart';

part 'composer_provider_voice_extension.dart';
part 'composer_provider_trajectory_extension.dart';

/// Callback for persisting composer draft and prompt history to the backend session state.
typedef ComposerDraftPersistCallback = void Function(
  String? conversationId,
  String draftText, [
  List<String> historyEntries,
]);

/// Callback for persisting composer model override and thinking mode preferences.
typedef ComposerPreferencesPersistCallback = void Function(
  String? conversationId,
  String? modelOverride,
  ThinkingMode thinkingMode,
);

/// Composer state notifier managing draft text, attachments, trajectory references, thinking mode, voice dictation, per-message model override, and slash commands.
class ComposerNotifier extends StateNotifier<ComposerState> {
  ComposerState get _currentState => state;
  set _currentState(ComposerState next) => state = next;

  /// Error surfaced when a dictation session ends without any speech-to-text transcript.
  static const String noTranscriptError =
      'Voice dictation produced no transcript. Check microphone permission and speech recognition availability, then try again.';

  /// Error surfaced when an audio file is attached for STT but no transcript was supplied.
  static const String missingAudioTranscriptError =
      'No speech-to-text transcript is available for the attached audio file.';

  final VoiceDictationService _voiceService = VoiceDictationService();
  final RuntimePermissionService _runtimePermissionService;
  final Future<void> Function()? _onMicrophonePermissionGranted;
  final VoidCallback? _onVoiceBargeInDetected;
  final ComposerDraftPersistCallback? _onPersistDraft;
  final ComposerPreferencesPersistCallback? _onPersistPreferences;
  String? _activeConversationId;
  Set<String>? _knownActiveMessageIds;
  Set<String> _knownInactiveBranchMessageIds = const <String>{};
  Map<String, int>? _knownActiveTurnNumbers;
  bool _receivedTranscriptDuringRecording = false;
  bool _receivedAudioClipDuringRecording = false;
  bool _activeRecordingSupportsNativeAudio = false;
  bool _isCancellingVoiceRecording = false;
  bool _isTransitioningVoiceRecording = false;
  String _voiceSessionBaseText = '';
  bool _voiceSessionBaseHadStt = false;
  bool _voiceSessionBaseHadMic = false;
  String _activeVoiceSessionTranscript = '';
  AttachmentItem? _lastRecordedAudioClip;
  final Set<String> _voiceSessionAddedAttachmentIds = <String>{};
  Timer? _voiceElapsedTimer;
  List<SlashCommand> _availableCommands = SlashCommand.defaultCommands;
  String? _lastCountedText;
  int _lastCountedTextTokens = 0;
  bool _deferredTokenizerHydrationScheduled = false;

  /// Optional test hook overriding [RustMarkdownBridge.ensureWebBridgeLoaded] when testing deferred hydration.
  @visibleForTesting
  Future<void> Function()? debugEnsureTokenizerBridgeLoadedOverride;

  /// Current active catalog of built-in and dynamically discovered slash commands.
  List<SlashCommand> get availableCommands => _availableCommands;

  ComposerNotifier({
    RuntimePermissionService? runtimePermissionService,
    Future<void> Function()? onMicrophonePermissionGranted,
    VoidCallback? onVoiceBargeInDetected,
    ComposerDraftPersistCallback? onPersistDraft,
    ComposerPreferencesPersistCallback? onPersistPreferences,
    String? activeConversationId,
  })  : _runtimePermissionService =
            runtimePermissionService ?? createRuntimePermissionService(),
        _onMicrophonePermissionGranted = onMicrophonePermissionGranted,
        _onVoiceBargeInDetected = onVoiceBargeInDetected,
        _onPersistDraft = onPersistDraft,
        _onPersistPreferences = onPersistPreferences,
        _activeConversationId = activeConversationId,
        super(const ComposerState());

  /// Merges dynamic runtime slash command descriptors JSON (`getSlashCommandDescriptorsJson`,
  /// including workspace/user `SkillLoader` skills and MCP server commands) into the active
  /// autocomplete catalog and re-evaluates any open `/` filter (`L78.A.1`, `L79.A.2`, `L83.H.3`).
  void applyRuntimeCatalogJson(String jsonStr) {
    if (!mounted) return;
    _availableCommands = SlashCommand.mergeRuntimeCatalogJson(jsonStr);
    final bool hasSlashInput = state.text.trim().startsWith('/');
    state = state.copyWith(
      matchedCommands: hasSlashInput
          ? _matchSlashCommands(state.text)
          : state.matchedCommands,
      runtimeCatalogRefreshCount: state.runtimeCatalogRefreshCount + 1,
    );
  }

  /// Alias for [applyRuntimeCatalogJson] providing backward compatibility for catalog consumers.
  void mergeRuntimeSlashCommandCatalogJson(String jsonStr) =>
      applyRuntimeCatalogJson(jsonStr);

  @visibleForTesting
  void setVoiceRecordingStateForTest({
    required bool isRecording,
    required Duration elapsed,
    required List<double> waveformBars,
  }) {
    state = state.copyWith(
      isRecordingVoice: isRecording,
      voiceRecordingElapsed: elapsed,
      voiceWaveformBars: waveformBars,
    );
  }

  /// Fetches the live runtime capability and slash command descriptor catalogs from [backend]
  /// (`getSlashCommandDescriptorsJson`, `getThinkingModeDescriptorsJson`,
  /// `getCompactionModeDescriptorsJson`, `getSessionModeDescriptorsJson`,
  /// `getBuiltinToolDescriptorsJson`) and updates the active composer catalog (`L83.H.3`).
  Future<void> refreshRuntimeCatalogFromBackend(BackendService backend) async {
    final (
      String slashJson,
      String thinkingJson,
      String compactionJson,
      String sessionJson,
      String builtinToolsJson,
    ) = await (
      backend.getSlashCommandDescriptorsJson(),
      backend.getThinkingModeDescriptorsJson(),
      backend.getCompactionModeDescriptorsJson(),
      backend.getSessionModeDescriptorsJson(),
      backend.getBuiltinToolDescriptorsJson(),
    ).wait;
    if (!mounted) return;
    applyRuntimeCatalogJson(slashJson);
    state = state.copyWith(
      thinkingModeDescriptorsJson: thinkingJson,
      compactionModeDescriptorsJson: compactionJson,
      sessionModeDescriptorsJson: sessionJson,
      builtinToolDescriptorsJson: builtinToolsJson,
    );
  }

  /// Sets whether plan mode is enabled in the composer chip tray (`L83.H.2`).
  void setPlanModeEnabled(bool enabled) {
    state = state.copyWith(planModeEnabled: enabled);
  }

  /// Sets the active conversation ID used when forwarding `composer_set_draft` updates (`L80.F.3`).
  void setActiveConversationId(String? conversationId) {
    if (_activeConversationId != conversationId) {
      _knownActiveMessageIds = null;
      _knownInactiveBranchMessageIds = const <String>{};
      _knownActiveTurnNumbers = null;
      removeObsoleteTrajectoryRefs();
      if (state.isAddingQueueStep || state.editingQueueItemId != null) {
        state = state.copyWith(
          isAddingQueueStep: false,
          clearEditingQueueItemId: true,
          editingQueueAttachmentIds: const <String>[],
        );
      }
    }
    _activeConversationId = conversationId;
  }

  /// Returns the active conversation ID used when forwarding `composer_set_draft` updates (`L80.F.3`).
  String? get activeConversationId => _activeConversationId;

  /// Sets or clears a per-message model checkpoint override (`None` / `null` uses the conversation default model).
  void setModelOverride(String? modelId, {bool persist = true}) {
    state = state.copyWith(
      selectedModelOverride: modelId,
      clearModelOverride: modelId == null,
    );
    if (persist) {
      _onPersistPreferences?.call(
        _activeConversationId,
        state.selectedModelOverride,
        state.thinkingMode,
      );
    }
  }

  /// Clears any active composer error message.
  void clearError() {
    state = state.copyWith(clearError: true);
  }

  /// Requests focus on the normal [ChatComposer] input window and enters queue-step mode
  /// so submitting the next prompt appends it to the turn queue.
  void startAddingQueueStep() {
    state = state.copyWith(
      isAddingQueueStep: true,
      clearEditingQueueItemId: true,
      editingQueueAttachmentIds: const <String>[],
      focusRequestVersion: state.focusRequestVersion + 1,
    );
  }

  /// Enters non-destructive queue-item edit mode in the normal [ChatComposer] window,
  /// keeping the queued item in place until the user submits the updated text.
  void startEditingQueueItem({
    required String queueId,
    required String promptText,
    List<String> attachmentIds = const <String>[],
  }) {
    movePromptToInput(promptText);
    state = state.copyWith(
      isAddingQueueStep: true,
      editingQueueItemId: queueId,
      editingQueueAttachmentIds: List<String>.unmodifiable(attachmentIds),
      focusRequestVersion: state.focusRequestVersion + 1,
    );
  }

  /// Cancels active queue-step or queue-item edit mode without losing any queued items.
  ///
  /// When cancelling an in-progress item edit, restores any previously stashed draft from backlog.
  void cancelQueueStepMode() {
    if (state.editingQueueItemId != null) {
      clear();
      return;
    }
    state = state.copyWith(
      isAddingQueueStep: false,
      clearEditingQueueItemId: true,
      editingQueueAttachmentIds: const <String>[],
    );
  }

  /// Marks or clears the speech-to-text provenance flag on the current draft.
  void setSpeechToTextFlag(bool value) {
    state = state.copyWith(isFromSpeechToText: value);
  }

  /// Marks or clears the microphone provenance flag on the current draft.
  void setMicrophoneFlag(bool value) {
    state = state.copyWith(isFromMicrophone: value);
  }

  /// Updates input text, re-evaluates slash command matches and token estimations,
  /// extracts any pasted `trajectory://` links and `<code_review_comments>` blocks into
  /// structured composer tray chips, and forwards the draft to the Rust backend (`L80.F.3`).
  void updateText(String newText) {
    final ({
      String visibleText,
      List<TrajectoryQuoteLink> quoteLinks,
      List<LineReviewComment> lineComments,
    }) parsed = _extractStructuredDraftPayloads(
      newText,
      existingQuoteLinks: state.quoteLinks,
      existingLineComments: state.lineComments,
    );
    final List<TrajectoryQuoteLink> mergedLinks = parsed.quoteLinks;
    final List<LineReviewComment> mergedComments = parsed.lineComments;
    final String cleanVisible = parsed.visibleText;
    final String combined = mergedLinks.isEmpty
        ? cleanVisible
        : ComposerTrajectoryReconciler.combineQuoteLinksAndText(
            mergedLinks,
            cleanVisible,
          );
    if (combined == state.text &&
        identical(mergedLinks, state.quoteLinks) &&
        identical(mergedComments, state.lineComments) &&
        ComposerTokenCounter.ffiCountTokensOverride == null) {
      return;
    }
    final int tokens = _estimateTokens(
      combined,
      state.attachments,
      state.references,
      mergedComments,
    );
    final List<SlashCommand> matched = _matchSlashCommands(cleanVisible);
    final bool clearStt = cleanVisible.trim().isEmpty;
    final bool hasAudioAttachment = state.attachments.any((a) => a.isAudio);
    state = state.copyWith(
      text: combined,
      quoteLinks: mergedLinks,
      lineComments: mergedComments,
      estimatedTokens: tokens,
      matchedCommands: matched,
      isFromSpeechToText: clearStt ? false : state.isFromSpeechToText,
      isFromMicrophone:
          (clearStt && !hasAudioAttachment) ? false : state.isFromMicrophone,
    );
    setComposerDraft(combined, conversationId: _activeConversationId);
  }

  /// Extracts pasted or restored `trajectory://` quote links and `<code_review_comments>`
  /// review blocks from [rawText], merging them with existing tray chips without duplication.
  ({
    String visibleText,
    List<TrajectoryQuoteLink> quoteLinks,
    List<LineReviewComment> lineComments,
  }) _extractStructuredDraftPayloads(
    String rawText, {
    required List<TrajectoryQuoteLink> existingQuoteLinks,
    required List<LineReviewComment> existingLineComments,
  }) {
    String working = rawText;
    List<LineReviewComment> mergedComments = existingLineComments;
    if (working.contains(LineReviewComment.promptBlockOpenTag)) {
      final List<LineReviewComment> pastedComments =
          LineReviewComment.parseFromPromptBlock(working);
      if (pastedComments.isNotEmpty) {
        final List<LineReviewComment> updated =
            List<LineReviewComment>.from(existingLineComments);
        for (final LineReviewComment comment in pastedComments) {
          final bool duplicate = updated.any(
            (LineReviewComment existing) =>
                existing.filePath == comment.filePath &&
                existing.lineNumber == comment.lineNumber &&
                existing.comment == comment.comment,
          );
          if (!duplicate) {
            updated.add(comment);
          }
        }
        mergedComments = updated;
        working = LineReviewComment.stripPromptBlock(working);
      }
    }

    List<TrajectoryQuoteLink> mergedLinks = existingQuoteLinks;
    if (working.contains(TrajectoryQuoteLink.schemePrefix)) {
      final List<TrajectoryQuoteLink> newlyPasted =
          TrajectoryQuoteLink.extractAll(working);
      if (newlyPasted.isNotEmpty) {
        final List<TrajectoryQuoteLink> updated =
            List<TrajectoryQuoteLink>.from(existingQuoteLinks);
        for (final TrajectoryQuoteLink link in newlyPasted) {
          if (!updated.any((q) => q.rawMarkdown == link.rawMarkdown)) {
            updated.add(link);
          }
        }
        mergedLinks = updated;
        working = TrajectoryQuoteLink.stripAllFromMarkdown(working);
      }
    }

    return (
      visibleText: working,
      quoteLinks: mergedLinks,
      lineComments: mergedComments,
    );
  }

  /// Serializes the active composer draft (`lineComments` + `quoteLinks` + visible text)
  /// into a self-contained snapshot string suitable for backlog/history stashing.
  String serializeActiveDraftSnapshot([String? visibleTextOverride]) {
    final String visible = visibleTextOverride ?? state.displayText;
    final String combinedText = state.quoteLinks.isEmpty
        ? visible
        : ComposerTrajectoryReconciler.combineQuoteLinksAndText(
            state.quoteLinks,
            visible,
          );
    if (state.lineComments.isEmpty) {
      return combinedText;
    }
    final String block =
        LineReviewComment.formatPromptBlock(state.lineComments);
    final String trimmed = combinedText.trim();
    return trimmed.isEmpty ? block : '$block\n$trimmed';
  }

  /// Replaces the composer draft wholesale from a serialized snapshot string (used by
  /// backlog rotation, prompt history recall, and `applyBackendDraft`), returning the
  /// stripped visible display text for `TextEditingController`.
  String replaceDraftFromSnapshot(
    String snapshot, {
    List<String>? backlogEntries,
    List<String>? historyEntries,
    int? historyCursor,
    String? savedDraft,
    bool persistToBackend = true,
  }) {
    final parsed = _extractStructuredDraftPayloads(
      snapshot,
      existingQuoteLinks: const <TrajectoryQuoteLink>[],
      existingLineComments: const <LineReviewComment>[],
    );
    final String combined = parsed.quoteLinks.isEmpty
        ? parsed.visibleText
        : ComposerTrajectoryReconciler.combineQuoteLinksAndText(
            parsed.quoteLinks,
            parsed.visibleText,
          );
    final int tokens = _estimateTokens(
      combined,
      state.attachments,
      state.references,
      parsed.lineComments,
    );
    state = state.copyWith(
      text: combined,
      quoteLinks: parsed.quoteLinks,
      quoteLinkStatuses: const <String, TrajectoryRefResolutionStatus>{},
      lineComments: parsed.lineComments,
      backlogEntries: backlogEntries,
      historyEntries: historyEntries,
      historyCursor: historyCursor,
      savedDraft: savedDraft,
      matchedCommands: _matchSlashCommands(parsed.visibleText),
      estimatedTokens: tokens,
    );
    if (persistToBackend) {
      setComposerDraft(
        serializeActiveDraftSnapshot(parsed.visibleText),
        conversationId: _activeConversationId,
      );
    }
    return parsed.visibleText;
  }

  /// Records a submitted user prompt in history and resets the history cursor to the bottom.
  void recordSubmission(String submittedText) {
    final updatedEntries = ComposerPromptHistory.recordSubmission(
      entries: state.historyEntries,
      submittedText: submittedText,
    );
    state = state.copyWith(
      historyEntries: updatedEntries,
      historyCursor: updatedEntries.length,
      savedDraft: '',
    );
    setComposerDraft(state.text, conversationId: _activeConversationId);
  }

  /// Traverses prompt history upwards (older), saving the current draft if leaving the bottom.
  String? navigateUp(String currentText) {
    final String currentSnapshot = serializeActiveDraftSnapshot(currentText);
    final result = ComposerPromptHistory.navigateUp(
      entries: state.historyEntries,
      cursor: state.historyCursor,
      savedDraft: state.savedDraft,
      currentText: currentSnapshot,
    );
    if (result == null) return null;
    return replaceDraftFromSnapshot(
      result.targetText,
      historyCursor: result.cursor,
      savedDraft: result.savedDraft,
    );
  }

  /// Traverses prompt history downwards (newer), restoring the saved draft when returning to the bottom.
  String? navigateDown() {
    final result = ComposerPromptHistory.navigateDown(
      entries: state.historyEntries,
      cursor: state.historyCursor,
      savedDraft: state.savedDraft,
    );
    if (result == null) return null;
    return replaceDraftFromSnapshot(
      result.targetText,
      historyCursor: result.cursor,
    );
  }

  /// Cycles active thinking mode (`Auto -> Deep (8K) -> Fast (No Think)`).
  void cycleThinkingMode() {
    state = state.copyWith(thinkingMode: state.thinkingMode.next);
    _onPersistPreferences?.call(
      _activeConversationId,
      state.selectedModelOverride,
      state.thinkingMode,
    );
  }

  /// Explicitly selects a thinking mode.
  void setThinkingMode(ThinkingMode mode, {bool persist = true}) {
    state = state.copyWith(thinkingMode: mode);
    if (persist) {
      _onPersistPreferences?.call(
        _activeConversationId,
        state.selectedModelOverride,
        state.thinkingMode,
      );
    }
  }

  @override
  void dispose() {
    _stopVoiceElapsedTimer();
    super.dispose();
  }

  /// Adds a new attachment file.
  void addAttachment(AttachmentItem attachment) {
    final updated = List<AttachmentItem>.from(state.attachments)
      ..add(attachment);
    state = state.copyWith(
      attachments: updated,
      estimatedTokens: _estimateTokens(state.text, updated, state.references),
    );
  }

  /// Surfaces an attachment pick / ingestion failure in [ComposerState.errorMessage].
  void reportAttachmentFailure(String message) {
    state = state.copyWith(errorMessage: message);
  }

  /// Removes an attachment by ID.
  void removeAttachment(String id) {
    final updated = state.attachments.where((item) => item.id != id).toList();
    final hasRemainingAudio = updated.any((item) => item.isAudio);
    state = state.copyWith(
      attachments: updated,
      estimatedTokens: _estimateTokens(state.text, updated, state.references),
      isFromMicrophone: (hasRemainingAudio || state.isFromSpeechToText) &&
          state.isFromMicrophone,
    );
  }

  /// Adds an inline `(filePath, lineNumber)` review comment linked to the next reply.
  void addLineComment(LineReviewComment comment) {
    final updated = List<LineReviewComment>.from(state.lineComments)
      ..add(comment);
    state = state.copyWith(
      lineComments: updated,
      estimatedTokens: _estimateTokens(
          state.text, state.attachments, state.references, updated),
    );
  }

  /// Clears draft composer input, attachments, line comments, and references after sending,
  /// or automatically restores the next draft from [ComposerState.backlogEntries] if one is waiting.
  void clear() {
    if (state.backlogEntries.isNotEmpty) {
      final restoredDraft = state.backlogEntries.first;
      final remainingBacklog = state.backlogEntries.sublist(1);
      final parsed = _extractStructuredDraftPayloads(
        restoredDraft,
        existingQuoteLinks: const <TrajectoryQuoteLink>[],
        existingLineComments: const <LineReviewComment>[],
      );
      final String combinedRestored = parsed.quoteLinks.isEmpty
          ? parsed.visibleText
          : ComposerTrajectoryReconciler.combineQuoteLinksAndText(
              parsed.quoteLinks,
              parsed.visibleText,
            );
      final tokens = _estimateTokens(
        combinedRestored,
        const <AttachmentItem>[],
        const <TrajectoryRef>[],
        parsed.lineComments,
      );
      state = ComposerState(
        text: combinedRestored,
        quoteLinks: parsed.quoteLinks,
        lineComments: parsed.lineComments,
        estimatedTokens: tokens,
        matchedCommands: _matchSlashCommands(parsed.visibleText),
        thinkingMode: state.thinkingMode,
        planModeEnabled: state.planModeEnabled,
        historyEntries: state.historyEntries,
        historyCursor: state.historyEntries.length,
        savedDraft: '',
        backlogEntries: remainingBacklog,
        selectedModelOverride: state.selectedModelOverride,
        focusRequestVersion: state.focusRequestVersion,
        thinkingModeDescriptorsJson: state.thinkingModeDescriptorsJson,
        compactionModeDescriptorsJson: state.compactionModeDescriptorsJson,
        sessionModeDescriptorsJson: state.sessionModeDescriptorsJson,
        builtinToolDescriptorsJson: state.builtinToolDescriptorsJson,
        runtimeCatalogRefreshCount: state.runtimeCatalogRefreshCount,
      );
      setComposerDraft(combinedRestored, conversationId: _activeConversationId);
      return;
    }
    state = ComposerState(
      thinkingMode: state.thinkingMode,
      planModeEnabled: state.planModeEnabled,
      historyEntries: state.historyEntries,
      historyCursor: state.historyEntries.length,
      savedDraft: '',
      selectedModelOverride: state.selectedModelOverride,
      focusRequestVersion: state.focusRequestVersion,
      thinkingModeDescriptorsJson: state.thinkingModeDescriptorsJson,
      compactionModeDescriptorsJson: state.compactionModeDescriptorsJson,
      sessionModeDescriptorsJson: state.sessionModeDescriptorsJson,
      builtinToolDescriptorsJson: state.builtinToolDescriptorsJson,
      runtimeCatalogRefreshCount: state.runtimeCatalogRefreshCount,
    );
    setComposerDraft('', conversationId: _activeConversationId);
  }

  /// Recomputes [ComposerState.estimatedTokens] via the Rust BPE tokenizer bridge
  /// once deferred Web WASM hydration finishes.
  void recomputeEstimatedTokens() {
    if (!mounted || !ComposerTokenCounter.isBridgeReady) {
      return;
    }
    final int tokens = _estimateTokens(
      state.text,
      state.attachments,
      state.references,
      state.lineComments,
    );
    if (tokens != state.estimatedTokens) {
      state = state.copyWith(estimatedTokens: tokens);
    }
  }

  void _scheduleDeferredTokenizerRecompute() {
    if (_deferredTokenizerHydrationScheduled) {
      return;
    }
    _deferredTokenizerHydrationScheduled = true;
    final Future<void> Function() loader =
        debugEnsureTokenizerBridgeLoadedOverride ??
            RustMarkdownBridge.ensureWebBridgeLoaded;
    unawaited(
      loader().whenComplete(() {
        _deferredTokenizerHydrationScheduled = false;
        if (mounted && ComposerTokenCounter.isBridgeReady) {
          recomputeEstimatedTokens();
        }
      }),
    );
  }

  int _estimateTokens(
    String text,
    List<AttachmentItem> attachments,
    List<TrajectoryRef> references, [
    List<LineReviewComment>? lineComments,
  ]) {
    final List<LineReviewComment> effectiveComments =
        lineComments ?? state.lineComments;
    if (!ComposerTokenCounter.isBridgeReady) {
      final int attachmentOnlyTokens = attachments.fold<int>(
        0,
        (int acc, AttachmentItem item) =>
            acc + item.toWireAttachment().estimatedTokens,
      );
      if (text.trim().isNotEmpty ||
          references.isNotEmpty ||
          effectiveComments.isNotEmpty) {
        _scheduleDeferredTokenizerRecompute();
      }
      return attachmentOnlyTokens;
    }
    final bool canUseMemo = ComposerTokenCounter.ffiCountTokensOverride == null;
    final int textTokens;
    if (canUseMemo && text == _lastCountedText) {
      textTokens = _lastCountedTextTokens;
    } else if (canUseMemo && text.trim().isEmpty) {
      _lastCountedText = text;
      _lastCountedTextTokens = 0;
      textTokens = 0;
    } else {
      textTokens = ComposerTokenCounter.countTokens(text);
      if (canUseMemo) {
        _lastCountedText = text;
        _lastCountedTextTokens = textTokens;
      }
    }
    if (attachments.isEmpty &&
        references.isEmpty &&
        effectiveComments.isEmpty) {
      return textTokens;
    }
    final int nonTextTokens = ComposerTokenCounter.estimateComposerTokens(
      text: '',
      attachments: attachments,
      references: references,
      lineComments: effectiveComments,
    );
    final int emptyBaseline =
        canUseMemo ? 0 : ComposerTokenCounter.countTokens('');
    return textTokens + (nonTextTokens - emptyBaseline);
  }

  List<SlashCommand> _matchSlashCommands(String input) {
    final leadingTrimmed = input.trimLeft();
    if (!leadingTrimmed.startsWith('/')) return const <SlashCommand>[];
    final bool hasTrailingWhitespace =
        leadingTrimmed.length > 1 && leadingTrimmed.endsWith(' ');
    final query = leadingTrimmed.toLowerCase();
    return _availableCommands.where((cmd) {
      if (hasTrailingWhitespace && cmd.commandLower == query.trimRight()) {
        return false;
      }
      return cmd.commandLower.startsWith(query);
    }).toList(growable: false);
  }

  /// Forwards `draftText` to the Rust backend `composer_set_draft` debouncer (`L80.F.3`).
  void setComposerDraft(String draftText, {String? conversationId}) {
    _onPersistDraft?.call(
      conversationId ?? _activeConversationId,
      draftText,
      state.historyEntries,
    );
  }

  /// Applies a persisted composer draft and prompt history loaded from the backend (`L80.F.3`),
  /// re-hydrating any embedded `<code_review_comments>` and `trajectory://` quote links.
  void applyBackendDraft({
    required String composerDraft,
    List<String> promptHistory = const <String>[],
  }) {
    final entries = List<String>.unmodifiable(promptHistory);
    replaceDraftFromSnapshot(
      composerDraft,
      historyEntries: entries,
      historyCursor: entries.length,
      savedDraft: composerDraft,
      persistToBackend: false,
    );
  }
}

/// Global provider for the active message composer.
final StateNotifierProvider<ComposerNotifier, ComposerState> composerProvider =
    StateNotifierProvider<ComposerNotifier, ComposerState>(
  (ref) {
    final runtimePermissions = ref.watch(runtimePermissionServiceProvider);
    Timer? draftPersistDebounce;
    ref.onDispose(() {
      draftPersistDebounce?.cancel();
      draftPersistDebounce = null;
    });
    return ComposerNotifier(
      runtimePermissionService: runtimePermissions,
      onMicrophonePermissionGranted: () async {
        if (!ref.read(settingsProvider).microphonePermissionGranted) {
          await ref
              .read(settingsProvider.notifier)
              .setMicrophonePermissionGranted(true);
        }
      },
      onVoiceBargeInDetected: () {
        if (ref.read(ttsProvider).isSpeaking ||
            ref.read(ttsProvider).isPaused) {
          unawaited(ref.read(ttsProvider.notifier).stop());
        }
      },
      onPersistDraft: (
        String? conversationId,
        String draftText, [
        List<String> currentHistory = const <String>[],
      ]) {
        void persistNow() {
          unawaited(() async {
            try {
              final backend = ref.read(backendServiceProvider);
              await ChatSessionLifecycleHelpers.patchSessionState(
                backend,
                (SessionState? existing) => SessionState(
                  activeConversationId: conversationId != null
                      ? ConversationId(field0: conversationId)
                      : existing?.activeConversationId,
                  scrollAnchor: existing?.scrollAnchor,
                  composerDraft: draftText,
                  backlog: currentHistory.isNotEmpty
                      ? currentHistory
                      : (existing?.backlog ?? const <String>[]),
                  modelOverride: existing?.modelOverride,
                  sessionModeOverride: existing?.sessionModeOverride,
                  workbenchLayout: existing?.workbenchLayout,
                  inFlight: existing?.inFlight,
                ),
              );
            } catch (err, stackTrace) {
              // Best-effort session draft persistence across backends.
              debugPrint(
                  '[ComposerProvider] Best-effort session draft persistence skipped: $err\n$stackTrace');
            }
          }());
        }

        draftPersistDebounce?.cancel();
        final bool isTestBinding =
            WidgetsBinding.instance.runtimeType.toString().contains('Test');
        if (draftText.isEmpty || isTestBinding) {
          draftPersistDebounce = null;
          persistNow();
        } else {
          draftPersistDebounce = Timer(
            const Duration(milliseconds: 350),
            () {
              draftPersistDebounce = null;
              persistNow();
            },
          );
        }
      },
      onPersistPreferences: (
        String? conversationId,
        String? modelOverride,
        ThinkingMode thinkingMode,
      ) {
        unawaited(() async {
          try {
            final backend = ref.read(backendServiceProvider);
            await ChatSessionLifecycleHelpers.patchSessionState(
              backend,
              (SessionState? existing) => SessionState(
                activeConversationId: conversationId != null
                    ? ConversationId(field0: conversationId)
                    : existing?.activeConversationId,
                scrollAnchor: existing?.scrollAnchor,
                composerDraft: existing?.composerDraft ?? '',
                backlog: existing?.backlog ?? const <String>[],
                modelOverride: modelOverride,
                sessionModeOverride: existing?.sessionModeOverride,
                workbenchLayout:
                    DesktopLayoutState.mergeThinkingModeIntoLayoutJson(
                  existing?.workbenchLayout,
                  thinkingMode.name,
                ),
                inFlight: existing?.inFlight,
              ),
            );
          } catch (err, stackTrace) {
            debugPrint(
                '[ComposerProvider] Best-effort session preferences persistence skipped: $err\n$stackTrace');
          }
        }());
      },
    );
  },
);
