import 'package:flutter/foundation.dart' show immutable;

import 'attachment_item.dart';
import 'line_review_comment.dart';
import 'slash_command.dart';
import 'thinking_mode.dart';
import 'trajectory_quote_link.dart';
import 'trajectory_ref.dart';

/// State of the active prompt composer.
class ComposerState {
  /// Canonical `<SYSTEM>` notice injected when prompt text was dictated or transcribed via Speech-to-Text (`speech_to_text` / `flm-stt`).
  static const String speechToTextSystemTag =
      '<SYSTEM> The following text is from speech to text and may be misheard, assume it might be a similar sounding word, homophone, or codebase identifier. </SYSTEM>';

  /// Default 6-band waveform heights when voice recording starts before live PCM frames arrive.
  static const List<double> defaultVoiceWaveformBars = <double>[
    0.3,
    0.7,
    1.0,
    0.6,
    0.85,
    0.4,
  ];

  final String text;
  final List<AttachmentItem> attachments;
  final List<TrajectoryRef> references;
  final List<TrajectoryQuoteLink> quoteLinks;
  final Map<String, TrajectoryRefResolutionStatus> quoteLinkStatuses;
  final List<LineReviewComment> lineComments;
  final List<SlashCommand> matchedCommands;
  final int estimatedTokens;
  final ThinkingMode thinkingMode;
  final bool planModeEnabled;
  final bool isRecordingVoice;
  final Duration voiceRecordingElapsed;
  final List<double> voiceWaveformBars;
  final bool isFromSpeechToText;
  final bool isFromMicrophone;
  final List<String> historyEntries;
  final int historyCursor;
  final String savedDraft;
  final List<String> backlogEntries;
  final String? selectedModelOverride;
  final String? errorMessage;
  final bool isAddingQueueStep;
  final String? editingQueueItemId;
  final List<String> editingQueueAttachmentIds;
  final int focusRequestVersion;
  final String thinkingModeDescriptorsJson;
  final String compactionModeDescriptorsJson;
  final String sessionModeDescriptorsJson;
  final String builtinToolDescriptorsJson;
  final int runtimeCatalogRefreshCount;

  const ComposerState({
    this.text = '',
    this.attachments = const <AttachmentItem>[],
    this.references = const <TrajectoryRef>[],
    this.quoteLinks = const <TrajectoryQuoteLink>[],
    this.quoteLinkStatuses = const <String, TrajectoryRefResolutionStatus>{},
    this.lineComments = const <LineReviewComment>[],
    this.matchedCommands = const <SlashCommand>[],
    this.estimatedTokens = 0,
    this.thinkingMode = ThinkingMode.auto,
    this.planModeEnabled = false,
    this.isRecordingVoice = false,
    this.voiceRecordingElapsed = Duration.zero,
    this.voiceWaveformBars = defaultVoiceWaveformBars,
    this.isFromSpeechToText = false,
    this.isFromMicrophone = false,
    this.historyEntries = const <String>[],
    this.historyCursor = 0,
    this.savedDraft = '',
    this.backlogEntries = const <String>[],
    this.selectedModelOverride,
    this.errorMessage,
    this.isAddingQueueStep = false,
    this.editingQueueItemId,
    this.editingQueueAttachmentIds = const <String>[],
    this.focusRequestVersion = 0,
    this.thinkingModeDescriptorsJson = '[]',
    this.compactionModeDescriptorsJson = '[]',
    this.sessionModeDescriptorsJson = '[]',
    this.builtinToolDescriptorsJson = '[]',
    this.runtimeCatalogRefreshCount = 0,
  });

  /// Clean user-facing draft text without raw `[“...”](trajectory://...)` URLs,
  /// since those links are rendered as [TrajectoryLinkChip] pills in the composer tray.
  String get displayText => TrajectoryQuoteLink.stripAllFromMarkdown(text);

  /// Returns the effective [TrajectoryRefResolutionStatus] for [link].
  TrajectoryRefResolutionStatus resolutionStatusForQuoteLink(
    TrajectoryQuoteLink link,
  ) {
    return quoteLinkStatuses[link.rawMarkdown] ??
        quoteLinkStatuses[link.messageId] ??
        TrajectoryRef.fromQuoteLink(link).effectiveResolutionStatus;
  }

  bool get canSubmit =>
      text.trim().isNotEmpty ||
      attachments.isNotEmpty ||
      references.isNotEmpty ||
      quoteLinks.isNotEmpty ||
      lineComments.isNotEmpty;

  /// Formats the final submission text combining `<SYSTEM>` speech-to-text warning tag,
  /// `<code_review_comments>` `(filename, line)` inline comments, structured trajectory reference handles,
  /// and user prompt text.
  String buildSubmissionPrompt() {
    final parts = <String>[];
    if (isFromSpeechToText &&
        text.trim().isNotEmpty &&
        !text.contains('<SYSTEM>')) {
      parts.add(speechToTextSystemTag);
    }
    if (lineComments.isNotEmpty &&
        !LineReviewComment.alreadyContainsComments(text, lineComments)) {
      parts.add(LineReviewComment.formatPromptBlock(lineComments));
    }
    if (references.isNotEmpty) {
      final handles = references
          .where((r) => r.handle.trim().isNotEmpty)
          .map((r) => r.handle)
          .toList(growable: false);
      if (handles.isNotEmpty) {
        parts.add(handles.join(' '));
      }
    }
    if (quoteLinks.isNotEmpty) {
      final seenQuotes = <String>{};
      final missingQuotes = <String>[];
      for (final link in quoteLinks) {
        final raw = link.rawMarkdown;
        if (raw.isNotEmpty && !text.contains(raw) && seenQuotes.add(raw)) {
          missingQuotes.add(raw);
        }
      }
      if (missingQuotes.isNotEmpty) {
        parts.add(missingQuotes.join('\n'));
      }
    }
    final trimmedText = text.trim();
    if (trimmedText.isNotEmpty) {
      parts.add(trimmedText);
    }
    return parts.isEmpty ? text : parts.join('\n');
  }

  ComposerState copyWith({
    String? text,
    List<AttachmentItem>? attachments,
    List<TrajectoryRef>? references,
    List<TrajectoryQuoteLink>? quoteLinks,
    Map<String, TrajectoryRefResolutionStatus>? quoteLinkStatuses,
    List<LineReviewComment>? lineComments,
    List<SlashCommand>? matchedCommands,
    int? estimatedTokens,
    ThinkingMode? thinkingMode,
    bool? planModeEnabled,
    bool? isRecordingVoice,
    Duration? voiceRecordingElapsed,
    List<double>? voiceWaveformBars,
    bool? isFromSpeechToText,
    bool? isFromMicrophone,
    List<String>? historyEntries,
    int? historyCursor,
    String? savedDraft,
    List<String>? backlogEntries,
    String? selectedModelOverride,
    bool clearModelOverride = false,
    String? errorMessage,
    bool clearError = false,
    bool? isAddingQueueStep,
    String? editingQueueItemId,
    bool clearEditingQueueItemId = false,
    List<String>? editingQueueAttachmentIds,
    int? focusRequestVersion,
    String? thinkingModeDescriptorsJson,
    String? compactionModeDescriptorsJson,
    String? sessionModeDescriptorsJson,
    String? builtinToolDescriptorsJson,
    int? runtimeCatalogRefreshCount,
  }) {
    return ComposerState(
      text: text ?? this.text,
      attachments: attachments ?? this.attachments,
      references: references ?? this.references,
      quoteLinks: quoteLinks ?? this.quoteLinks,
      quoteLinkStatuses: quoteLinkStatuses ?? this.quoteLinkStatuses,
      lineComments: lineComments ?? this.lineComments,
      matchedCommands: matchedCommands ?? this.matchedCommands,
      estimatedTokens: estimatedTokens ?? this.estimatedTokens,
      thinkingMode: thinkingMode ?? this.thinkingMode,
      planModeEnabled: planModeEnabled ?? this.planModeEnabled,
      isRecordingVoice: isRecordingVoice ?? this.isRecordingVoice,
      voiceRecordingElapsed:
          voiceRecordingElapsed ?? this.voiceRecordingElapsed,
      voiceWaveformBars: voiceWaveformBars ?? this.voiceWaveformBars,
      isFromSpeechToText: isFromSpeechToText ?? this.isFromSpeechToText,
      isFromMicrophone: isFromMicrophone ?? this.isFromMicrophone,
      historyEntries: historyEntries ?? this.historyEntries,
      historyCursor: historyCursor ?? this.historyCursor,
      savedDraft: savedDraft ?? this.savedDraft,
      backlogEntries: backlogEntries ?? this.backlogEntries,
      selectedModelOverride: clearModelOverride
          ? null
          : (selectedModelOverride ?? this.selectedModelOverride),
      errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
      isAddingQueueStep: isAddingQueueStep ?? this.isAddingQueueStep,
      editingQueueItemId: clearEditingQueueItemId
          ? null
          : (editingQueueItemId ?? this.editingQueueItemId),
      editingQueueAttachmentIds:
          editingQueueAttachmentIds ?? this.editingQueueAttachmentIds,
      focusRequestVersion: focusRequestVersion ?? this.focusRequestVersion,
      thinkingModeDescriptorsJson:
          thinkingModeDescriptorsJson ?? this.thinkingModeDescriptorsJson,
      compactionModeDescriptorsJson:
          compactionModeDescriptorsJson ?? this.compactionModeDescriptorsJson,
      sessionModeDescriptorsJson:
          sessionModeDescriptorsJson ?? this.sessionModeDescriptorsJson,
      builtinToolDescriptorsJson:
          builtinToolDescriptorsJson ?? this.builtinToolDescriptorsJson,
      runtimeCatalogRefreshCount:
          runtimeCatalogRefreshCount ?? this.runtimeCatalogRefreshCount,
    );
  }
}

/// Equality slice over [ComposerState] excluding high-frequency live voice
/// telemetry (`voiceWaveformBars` and `voiceRecordingElapsed`) so [ChatComposer]
/// does not rebuild its toolbar, model picker, and text field on every audio frame.
@immutable
final class ComposerStaticUiSlice {
  final ComposerState state;

  const ComposerStaticUiSlice(this.state);

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) return true;
    if (other is! ComposerStaticUiSlice) return false;
    final ComposerState a = state;
    final ComposerState b = other.state;
    return identical(a, b) ||
        (a.text == b.text &&
            identical(a.attachments, b.attachments) &&
            identical(a.references, b.references) &&
            identical(a.quoteLinks, b.quoteLinks) &&
            identical(a.quoteLinkStatuses, b.quoteLinkStatuses) &&
            identical(a.lineComments, b.lineComments) &&
            identical(a.matchedCommands, b.matchedCommands) &&
            a.estimatedTokens == b.estimatedTokens &&
            a.thinkingMode == b.thinkingMode &&
            a.planModeEnabled == b.planModeEnabled &&
            a.isRecordingVoice == b.isRecordingVoice &&
            a.isFromSpeechToText == b.isFromSpeechToText &&
            a.isFromMicrophone == b.isFromMicrophone &&
            identical(a.historyEntries, b.historyEntries) &&
            a.historyCursor == b.historyCursor &&
            a.savedDraft == b.savedDraft &&
            identical(a.backlogEntries, b.backlogEntries) &&
            a.selectedModelOverride == b.selectedModelOverride &&
            a.errorMessage == b.errorMessage &&
            a.isAddingQueueStep == b.isAddingQueueStep &&
            a.editingQueueItemId == b.editingQueueItemId &&
            identical(
              a.editingQueueAttachmentIds,
              b.editingQueueAttachmentIds,
            ) &&
            a.focusRequestVersion == b.focusRequestVersion &&
            a.thinkingModeDescriptorsJson == b.thinkingModeDescriptorsJson &&
            a.compactionModeDescriptorsJson ==
                b.compactionModeDescriptorsJson &&
            a.sessionModeDescriptorsJson == b.sessionModeDescriptorsJson &&
            a.builtinToolDescriptorsJson == b.builtinToolDescriptorsJson &&
            a.runtimeCatalogRefreshCount == b.runtimeCatalogRefreshCount);
  }

  @override
  int get hashCode => Object.hashAll(<Object?>[
        state.text,
        identityHashCode(state.attachments),
        identityHashCode(state.references),
        identityHashCode(state.quoteLinks),
        identityHashCode(state.quoteLinkStatuses),
        identityHashCode(state.lineComments),
        identityHashCode(state.matchedCommands),
        state.estimatedTokens,
        state.thinkingMode,
        state.planModeEnabled,
        state.isRecordingVoice,
        state.isFromSpeechToText,
        state.isFromMicrophone,
        identityHashCode(state.historyEntries),
        state.historyCursor,
        state.savedDraft,
        identityHashCode(state.backlogEntries),
        state.selectedModelOverride,
        state.errorMessage,
        state.isAddingQueueStep,
        state.editingQueueItemId,
        identityHashCode(state.editingQueueAttachmentIds),
        state.focusRequestVersion,
        state.thinkingModeDescriptorsJson,
        state.compactionModeDescriptorsJson,
        state.sessionModeDescriptorsJson,
        state.builtinToolDescriptorsJson,
        state.runtimeCatalogRefreshCount,
      ]);
}
