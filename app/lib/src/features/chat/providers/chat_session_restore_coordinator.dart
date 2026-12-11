import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/services/backend_service.dart';
import '../../../rust/api/mirror/models.dart' show SessionExecutionMode;
import '../../settings/data/autoresume_policy.dart';
import '../../settings/models/settings_state.dart';
import '../../settings/providers/settings_provider.dart';
import '../models/chat_state.dart';
import 'chat_session_restore.dart';

/// Coordinates session persistence, autoresume policy subscription, and session restoration (`L107.C.1`).
abstract final class ChatSessionRestoreCoordinator {
  /// Sets up an autoresume listener to restore the last active conversation.
  static ProviderSubscription<SettingsState>? scheduleRestoreLastSession({
    required Ref ref,
    required Future<void> Function(AutoresumePolicy) onRestore,
  }) {
    final AutoresumePolicy? known = ref.read(settingsProvider).autoresumePolicy;
    if (known != null) {
      unawaited(onRestore(known));
      return null;
    }
    ProviderSubscription<SettingsState>? subscription;
    subscription = ref.listen<SettingsState>(settingsProvider, (
      SettingsState? previous,
      SettingsState next,
    ) {
      final AutoresumePolicy? resolved = next.autoresumePolicy;
      if (resolved == null) return;
      subscription?.close();
      unawaited(onRestore(resolved));
    });
    return subscription;
  }

  /// Reopens the conversation that was active when the previous session was persisted (`[session].autoresume`).
  static Future<void> restoreLastSession({
    required BackendService backend,
    required Ref? ref,
    required AutoresumePolicy policy,
    required ChatState Function() readState,
    required Future<void> Function(String convId) loadConversation,
    required void Function(String convId, ChatState Function(ChatState) fn)
        updateConversationState,
    required void Function(String error) onError,
    DateTime Function()? clock,
  }) async {
    try {
      await ChatSessionLifecycleHelpers.restoreLastSession(
        backend: backend,
        ref: ref,
        policy: policy,
        readState: readState,
        loadConversation: loadConversation,
        updateConversationState: updateConversationState,
        clock: clock,
      );
    } on UnsupportedBackendOperation catch (err, st) {
      debugPrint(
          '[ChatSessionRestoreCoordinator] restoreLastSession unsupported: $err\n$st');
    } catch (e, st) {
      debugPrint(
          '[ChatSessionRestoreCoordinator] restoreLastSession failed: $e\n$st');
      onError(e.toString());
    }
  }

  /// Persists the active conversation ID (and optional live session mode) to session storage.
  static Future<void> persistActiveConversation({
    required BackendService backend,
    required String? convId,
    required void Function(String error)? onError,
    SessionExecutionMode? sessionModeOverride,
    bool updateSessionMode = false,
  }) async {
    try {
      await ChatSessionLifecycleHelpers.persistActiveConversation(
        backend,
        convId,
        sessionModeOverride: sessionModeOverride,
        updateSessionMode: updateSessionMode,
      );
    } on UnsupportedBackendOperation catch (err, st) {
      debugPrint(
          '[ChatSessionRestoreCoordinator] persistActiveConversation unsupported: $err\n$st');
    } catch (e, st) {
      debugPrint(
          '[ChatSessionRestoreCoordinator] persistActiveConversation failed: $e\n$st');
      if (convId != null) {
        onError?.call(e.toString());
      }
    }
  }
}
