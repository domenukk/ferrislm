import 'dart:async';
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show HapticFeedback;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../../../core/providers/ferris_mood_provider.dart';
import '../../../../core/services/known_hub_aliases_generated.dart';
import '../../../../core/services/webgpu_worker_providers.dart'
    show hfBrowserDownloadProvider;
import '../../../chat/presentation/empty_chat_view.dart'
    show hasReadyInferenceModel, showOnboardingWizardDialog;
import '../../../chat/providers/turn_queue_provider.dart';
import '../../../chat/widgets/attachment_tray.dart';
import '../../../model/presentation/cloud_tier_controls.dart'
    show unifiedTierCatalogueProvider;
import '../../../model/providers/model_manager_provider.dart';
import '../../../settings/providers/settings_provider.dart';
import '../../chat_composer.dart' show composerRoutingOverrideProvider;
import '../../domain/composer_inline_tokenizer.dart';
import '../../domain/prompt_history_controller.dart';
import '../../models/attachment_item.dart';
import '../../models/slash_command.dart';
import '../../providers/composer_provider.dart';

/// Coordinates validation, prompt construction, history logging, and dispatching
/// for sends, queues, and newline insertions in the chat composer.
class ComposerSubmissionCoordinator {
  final WidgetRef ref;
  final TextEditingController controller;
  final PromptHistoryController historyController;
  final ValueChanged<String> onSubmit;
  final void Function(String prompt, List<WireAttachment> attachments)?
      onSubmitWithAttachments;
  final ValueGetter<bool> getInlineShellMode;
  final ValueChanged<bool> setInlineShellMode;
  final ValueChanged<bool> setLeadingActionsCollapsed;
  final VoidCallback syncControllerFromComposer;

  const ComposerSubmissionCoordinator({
    required this.ref,
    required this.controller,
    required this.historyController,
    required this.onSubmit,
    this.onSubmitWithAttachments,
    required this.getInlineShellMode,
    required this.setInlineShellMode,
    required this.setLeadingActionsCollapsed,
    required this.syncControllerFromComposer,
  });

  bool hasReadyModel({bool watch = false}) {
    if (watch) {
      final String? selectedOverride = ref.watch(
        composerProvider.select((ComposerState c) => c.selectedModelOverride),
      );
      ref.watch(
        composerRoutingOverrideProvider.select((r) => r.pinnedTier),
      );
      ref.watch(
        settingsProvider.select(
          (s) => (
            s.demoMode,
            s.isRemoteBackend,
            s.backendMode,
            s.hasCompletedOnboarding,
          ),
        ),
      );
      // Watch only readiness-affecting slices of modelManagerProvider so live
      // download byte ticks never rebuild the entire composer.
      ref.watch(
        modelManagerProvider.select(
          (ModelManagerState m) => (
            m.hasActiveModel,
            m.catalogueState,
            m.models
                .where((item) => item.isReady)
                .map((item) => item.id)
                .join(','),
          ),
        ),
      );
      ref.watch(
        unifiedTierCatalogueProvider.select(
          (t) => (
            t.cloudCatalogueModels.length,
            t.activeTierRoster.values.whereType<String>().join(','),
            t.osSystemModelsEnabled.entries
                .where((MapEntry<String, bool> e) => e.value)
                .map((MapEntry<String, bool> e) => e.key)
                .join(','),
          ),
        ),
      );
      if (kIsWeb) {
        ref.watch(
          hfBrowserDownloadProvider.select((h) => h.isVerifiedInOpfs),
        );
      }
      return hasReadyInferenceModel(
        modelState: ref.read(modelManagerProvider),
        settings: ref.read(settingsProvider),
        tierState: ref.read(unifiedTierCatalogueProvider),
        selectedModelOverride: selectedOverride,
        routingState: ref.read(composerRoutingOverrideProvider),
        hfDownloadState: kIsWeb ? ref.read(hfBrowserDownloadProvider) : null,
      );
    }
    return hasReadyInferenceModel(
      modelState: ref.read(modelManagerProvider),
      settings: ref.read(settingsProvider),
      tierState: ref.read(unifiedTierCatalogueProvider),
      selectedModelOverride: ref.read(composerProvider).selectedModelOverride,
      routingState: ref.read(composerRoutingOverrideProvider),
      hfDownloadState: kIsWeb ? ref.read(hfBrowserDownloadProvider) : null,
    );
  }

  void handleSend(BuildContext context) {
    final String text = controller.text.trim();
    ref.read(composerProvider.notifier).updateText(text);
    final ComposerState composer = ref.read(composerProvider);
    if (!composer.canSubmit && text.isEmpty) {
      if (controller.text.isNotEmpty) {
        controller.clear();
        ref.read(composerProvider.notifier).clear();
      }
      setLeadingActionsCollapsed(false);
      return;
    }
    if (composer.isAddingQueueStep) {
      handleQueue();
      setLeadingActionsCollapsed(false);
      return;
    }
    final List<SlashCommand> availableCommands =
        ref.read(composerProvider.notifier).availableCommands;
    final List<SlashCommand> effectiveCatalog = availableCommands.isNotEmpty
        ? availableCommands
        : SlashCommand.defaultCommands;
    final bool hasSlashInvocation = text.startsWith('/') ||
        extractInlineSlashCommand(
              prompt: text,
              catalog: effectiveCatalog,
            ) !=
            null;
    if (!hasSlashInvocation && !hasReadyModel()) {
      handleQueue();
      setLeadingActionsCollapsed(false);
      final bool isWebDownloading =
          kIsWeb && ref.read(hfBrowserDownloadProvider).isDownloading;
      final bool isNativeProvisioning = ref
          .read(modelManagerProvider)
          .models
          .any((m) => m.isDownloading || m.isRepacking);
      if (isWebDownloading || isNativeProvisioning) {
        NotificationCoordinator.notifyFromSnackBar(
          context,
          const SnackBar(
            content: Text(
              'Model download is in progress. Message queued and will send when ready.',
            ),
            duration: Duration(seconds: 3),
          ),
        );
        return;
      }
      final ModelManagerState mmState = ref.read(modelManagerProvider);
      final String? selected = mmState.activeModelId;
      final bool selectedIsDownloadable = selected != null &&
          selected.isNotEmpty &&
          !selected.startsWith('os/') &&
          !mmState.models.any(
            (m) =>
                ModelManagerNotifier.matchesModelId(m, selected) &&
                !m.isDownloadable,
          );
      if (selectedIsDownloadable) {
        if (kIsWeb) {
          final repoId = KnownHubAliases.tryResolve(selected)?.repo ?? selected;
          unawaited(ref
              .read(hfBrowserDownloadProvider.notifier)
              .startDownload(repoId: repoId));
        } else {
          ref.read(modelManagerProvider.notifier).downloadModel(selected);
        }
        NotificationCoordinator.notifyFromSnackBar(
          context,
          SnackBar(
            content: Text(
              'Starting download for $selected... Message queued and will send when ready.',
            ),
            duration: const Duration(seconds: 3),
          ),
        );
        return;
      }
      showOnboardingWizardDialog(context, ref);
      return;
    }
    final bool isPhone =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    if (isPhone) {
      FocusManager.instance.primaryFocus?.unfocus();
      unawaited(HapticFeedback.lightImpact());
    }
    final String rawPrompt = composer.buildSubmissionPrompt();
    final bool inlineShell = getInlineShellMode();
    final String finalPrompt =
        inlineShell && !rawPrompt.startsWith('!') ? '!$rawPrompt' : rawPrompt;
    if (inlineShell) {
      setInlineShellMode(false);
    }
    final String recordedText = text.isNotEmpty ? finalPrompt : rawPrompt;
    historyController.recordSubmission(recordedText);
    ref.read(composerProvider.notifier).recordSubmission(recordedText);
    final List<WireAttachment> wireAttachments = composer.attachments
        .map((AttachmentItem a) => a.toWireAttachment())
        .toList(growable: false);
    onSubmitWithAttachments?.call(finalPrompt, wireAttachments);
    onSubmit(finalPrompt);
    ref.read(composerProvider.notifier).clear();
    setLeadingActionsCollapsed(false);
    syncControllerFromComposer();
  }

  void handleQueue() {
    final String text = controller.text.trim();
    ref.read(composerProvider.notifier).updateText(text);
    final ComposerState composer = ref.read(composerProvider);
    if (text.isEmpty &&
        composer.attachments.isEmpty &&
        composer.references.isEmpty &&
        composer.quoteLinks.isEmpty &&
        composer.lineComments.isEmpty) {
      if (controller.text.isNotEmpty) {
        controller.clear();
        ref.read(composerProvider.notifier).clear();
      }
      return;
    }
    final String finalPrompt = composer.buildSubmissionPrompt();
    final String recordedText = text.isNotEmpty ? text : finalPrompt;
    historyController.recordSubmission(recordedText);
    ref.read(composerProvider.notifier).recordSubmission(recordedText);
    final List<String> attachmentIds = composer.attachments
        .map((AttachmentItem a) => a.id)
        .toList(growable: false);
    final String? editingQueueId = composer.editingQueueItemId;
    if (editingQueueId != null &&
        ref
            .read(turnQueueProvider)
            .items
            .any((it) => it.queueId == editingQueueId)) {
      final List<String> mergedAttachments = <String>{
        ...composer.editingQueueAttachmentIds,
        ...attachmentIds,
      }.toList(growable: false);
      ref
          .read(turnQueueProvider.notifier)
          .editItem(editingQueueId, finalPrompt, mergedAttachments);
    } else {
      ref.read(turnQueueProvider.notifier).enqueuePrompt(
            finalPrompt,
            attachmentIds: attachmentIds,
            attachments: composer.attachments,
          );
    }
    ref.read(composerProvider.notifier).clear();
    syncControllerFromComposer();
  }

  void insertNewline() {
    final String text = controller.text;
    final TextSelection selection = controller.selection;
    final int rawStart = selection.start >= 0 ? selection.start : text.length;
    final int rawEnd = selection.end >= 0 ? selection.end : text.length;
    final int start = rawStart.clamp(0, text.length);
    final int end = rawEnd.clamp(start, text.length);
    final String updatedText = text.replaceRange(start, end, '\n');
    controller.value = TextEditingValue(
      text: updatedText,
      selection: TextSelection.collapsed(offset: start + 1),
    );
    ref.read(composerProvider.notifier).updateText(updatedText);
    ref.read(ferrisMoodProvider.notifier).onUserKeystroke(updatedText);
  }
}
