import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../rust/api/config.dart' show ConfigOverviewDto;
import '../data/settings_config_error.dart';
import '../data/settings_patch.dart';
import '../models/agent_config.dart';
import '../models/builtin_tool_name.dart';
import 'settings_provider.dart';

/// State of the agent configuration and session execution modes.
///
/// `config.defaultMode` (`[execution].default_mode`) is the persisted choice
/// every new session starts in; [activeExecutionMode] is the live mode of the
/// current session, which the composer's session-mode chip may override
/// without touching the default.
class AgentConfigState {
  final AgentConfig config;
  final SessionExecutionMode activeExecutionMode;

  /// Orthogonal privacy toggle (`[ext]."session.ephemeral" = "true"`).
  ///
  /// Can be enabled alongside [SessionExecutionMode.standard],
  /// [SessionExecutionMode.yolo], or [SessionExecutionMode.planReadOnly].
  final bool isEphemeralSession;
  final bool isSaved;
  final String? errorMessage;

  const AgentConfigState({
    this.config = const AgentConfig(),
    this.activeExecutionMode = SessionExecutionMode.standard,
    this.isEphemeralSession = false,
    this.isSaved = true,
    this.errorMessage,
  });

  /// Active tool-permission posture (`standard`, `yolo`, or `planReadOnly`),
  /// mapping legacy `anonymous` to `standard` permission rules.
  SessionExecutionMode get activePermissionMode =>
      activeExecutionMode == SessionExecutionMode.anonymous
          ? SessionExecutionMode.standard
          : activeExecutionMode;

  /// Whether chat history saving is disabled for the current session.
  bool get effectiveIsEphemeral =>
      isEphemeralSession ||
      activeExecutionMode == SessionExecutionMode.anonymous;

  AgentConfigState copyWith({
    AgentConfig? config,
    SessionExecutionMode? activeExecutionMode,
    bool? isEphemeralSession,
    bool? isSaved,
    String? Function()? errorMessage,
  }) {
    return AgentConfigState(
      config: config ?? this.config,
      activeExecutionMode: activeExecutionMode ?? this.activeExecutionMode,
      isEphemeralSession: isEphemeralSession ?? this.isEphemeralSession,
      isSaved: isSaved ?? this.isSaved,
      errorMessage: errorMessage != null ? errorMessage() : this.errorMessage,
    );
  }
}

/// Persists `[execution].default_mode` through the settings gateway.
///
/// Resolves to `null` once Rust accepted the change, otherwise to the typed error.
typedef AgentConfigPersistCallback = Future<SettingsConfigError?> Function(
  SessionExecutionMode mode,
);

/// Persists `[ext]."session.ephemeral"` through the settings gateway.
typedef AgentConfigSyncEphemeralCallback = Future<SettingsConfigError?>
    Function(bool ephemeral);

/// Persists a typed `[policy]`, `[sandbox]`, or `[shell]` [SettingsPatch] through the settings gateway.
typedef AgentConfigApplyPatchCallback = Future<SettingsConfigError?> Function(
  SettingsPatch patch,
);

/// Provider notifier for managing `[policy]`, `[sandbox]`, `[shell]`, and execution modes.
class AgentConfigNotifier extends StateNotifier<AgentConfigState> {
  AgentConfigNotifier({
    SessionExecutionMode? initialDefaultMode,
    AgentConfig? initialConfig,
    bool? initialEphemeralSession,
    required AgentConfigPersistCallback onPersistDefaultMode,
    AgentConfigApplyPatchCallback? onApplyPatch,
    AgentConfigSyncEphemeralCallback? onSyncEphemeral,
  })  : _onPersistDefaultMode = onPersistDefaultMode,
        _onApplyPatch = onApplyPatch,
        _onSyncEphemeral = onSyncEphemeral,
        _lastProjectedDtoEphemeral = initialEphemeralSession ?? false,
        super(_initialState(
          initialDefaultMode: initialDefaultMode,
          initialConfig: initialConfig,
          initialEphemeralSession: initialEphemeralSession,
        ));

  final AgentConfigPersistCallback _onPersistDefaultMode;
  final AgentConfigApplyPatchCallback? _onApplyPatch;
  final AgentConfigSyncEphemeralCallback? _onSyncEphemeral;
  final List<Future<SettingsConfigError?>> _pendingPatches =
      <Future<SettingsConfigError?>>[];
  int _pendingEphemeralSyncs = 0;
  bool _lastProjectedDtoEphemeral;

  static AgentConfigState _initialState({
    SessionExecutionMode? initialDefaultMode,
    AgentConfig? initialConfig,
    bool? initialEphemeralSession,
  }) {
    if (initialConfig != null) {
      final SessionExecutionMode mode =
          initialDefaultMode ?? initialConfig.defaultMode;
      final bool ephemeral = (initialEphemeralSession ?? false) ||
          mode == SessionExecutionMode.anonymous;
      final SessionExecutionMode effectiveMode =
          (mode == SessionExecutionMode.standard && ephemeral)
              ? SessionExecutionMode.anonymous
              : mode;
      return AgentConfigState(
        config: initialConfig.copyWith(defaultMode: mode),
        activeExecutionMode: effectiveMode,
        isEphemeralSession: ephemeral,
      );
    }
    final SessionExecutionMode defaultMode =
        initialDefaultMode ?? SessionExecutionMode.standard;
    final bool ephemeral = (initialEphemeralSession ?? false) ||
        defaultMode == SessionExecutionMode.anonymous;
    final SessionExecutionMode effectiveMode =
        (defaultMode == SessionExecutionMode.standard && ephemeral)
            ? SessionExecutionMode.anonymous
            : defaultMode;
    return AgentConfigState(
      config: AgentConfig(defaultMode: defaultMode),
      activeExecutionMode: effectiveMode,
      isEphemeralSession: ephemeral,
    );
  }

  static SessionExecutionMode _combineModeAndEphemeral(
    SessionExecutionMode permission,
    bool ephemeral,
  ) {
    final SessionExecutionMode normalizedPermission =
        permission == SessionExecutionMode.anonymous
            ? SessionExecutionMode.standard
            : permission;
    if (normalizedPermission == SessionExecutionMode.standard && ephemeral) {
      return SessionExecutionMode.anonymous;
    }
    return normalizedPermission;
  }

  void _syncEphemeralExtFlag(bool ephemeral) {
    final AgentConfigSyncEphemeralCallback? sync = _onSyncEphemeral;
    if (sync == null) {
      return;
    }
    _pendingEphemeralSyncs++;
    sync(ephemeral).then((SettingsConfigError? error) {
      _pendingEphemeralSyncs--;
      if (mounted && error != null && error is! ConfigStoreUnavailable) {
        state = state.copyWith(errorMessage: () => error.message);
      }
    }, onError: (Object _) {
      _pendingEphemeralSyncs--;
    });
  }

  void _dispatchPatch(SettingsPatch patch) {
    final AgentConfigApplyPatchCallback? apply = _onApplyPatch;
    if (apply == null) {
      return;
    }
    late final Future<SettingsConfigError?> future;
    future = apply(patch).then((SettingsConfigError? error) {
      _pendingPatches.remove(future);
      if (mounted && error != null) {
        state = state.copyWith(errorMessage: () => error.message);
      }
      return error;
    });
    _pendingPatches.add(future);
  }

  /// Sets the live execution mode of the current session only.
  void setExecutionMode(SessionExecutionMode mode) {
    if (mode == SessionExecutionMode.anonymous) {
      state = state.copyWith(
        activeExecutionMode: SessionExecutionMode.anonymous,
        isEphemeralSession: true,
      );
      return;
    }
    final bool nextEphemeral =
        state.activeExecutionMode == SessionExecutionMode.anonymous
            ? false
            : state.isEphemeralSession;
    state = state.copyWith(
      activeExecutionMode: mode,
      isEphemeralSession: nextEphemeral,
    );
  }

  /// Updates the tool-permission mode (`standard`, `yolo`, or `planReadOnly`)
  /// while preserving the orthogonal `Anonymous` ([AgentConfigState.isEphemeralSession]) flag.
  SessionExecutionMode setPermissionMode(SessionExecutionMode permission) {
    final bool ephemeral = state.effectiveIsEphemeral;
    final SessionExecutionMode effectiveMode =
        _combineModeAndEphemeral(permission, ephemeral);
    state = state.copyWith(
      activeExecutionMode: effectiveMode,
      isEphemeralSession: ephemeral,
    );
    if (ephemeral) {
      _syncEphemeralExtFlag(true);
    }
    return effectiveMode;
  }

  /// Sets or clears the orthogonal `Anonymous` (`session.ephemeral`) privacy flag
  /// while preserving the active permission mode (`standard`, `yolo`, or `planReadOnly`).
  SessionExecutionMode setEphemeralSession(
    bool ephemeral, {
    bool syncToSettings = true,
  }) {
    final SessionExecutionMode permission = state.activePermissionMode;
    final SessionExecutionMode effectiveMode =
        _combineModeAndEphemeral(permission, ephemeral);
    state = state.copyWith(
      activeExecutionMode: effectiveMode,
      isEphemeralSession: ephemeral,
    );
    if (syncToSettings) {
      _syncEphemeralExtFlag(ephemeral);
    }
    return effectiveMode;
  }

  /// Flips the orthogonal `Anonymous` (`session.ephemeral`) privacy toggle.
  SessionExecutionMode toggleEphemeralSession() =>
      setEphemeralSession(!state.effectiveIsEphemeral);

  /// Persists `execution.default_mode` — the mode every new session starts
  /// in — and applies it to the current session as well.
  ///
  /// Same semantics as [ConfigProjectionNotifier]: when the store is
  /// unavailable the chosen mode stays live for this session and only the
  /// missing persistence is reported (through the settings load state and
  /// [AgentConfigState.errorMessage]); when Rust rejects the change both
  /// values roll back to what they were.
  Future<SettingsConfigError?> setDefaultExecutionMode(
    SessionExecutionMode mode,
  ) async {
    final SessionExecutionMode previousDefault = state.config.defaultMode;
    final SessionExecutionMode previousActive = state.activeExecutionMode;
    final bool previousEphemeral = state.isEphemeralSession;
    state = state.copyWith(
      config: state.config.copyWith(defaultMode: mode),
      activeExecutionMode: mode,
      isEphemeralSession: mode == SessionExecutionMode.anonymous,
      errorMessage: () => null,
    );
    final SettingsConfigError? error = await _onPersistDefaultMode(mode);
    if (!mounted) {
      return error;
    }
    switch (error) {
      case null:
        break;
      case ConfigStoreUnavailable():
        state = state.copyWith(errorMessage: () => error.message);
      case ConfigStoreFailure() || ConfigSnapshotInvalid():
        state = state.copyWith(
          config: state.config.copyWith(defaultMode: previousDefault),
          activeExecutionMode: previousActive,
          isEphemeralSession: previousEphemeral,
          errorMessage: () => error.message,
        );
    }
    return error;
  }

  /// Mirrors a default mode read from the Rust snapshot; never writes back.
  void syncDefaultModeFromSettings(SessionExecutionMode mode) {
    if (state.config.defaultMode != mode) {
      state = state.copyWith(config: state.config.copyWith(defaultMode: mode));
    }
  }

  /// Mirrors the full `[policy]`, `[sandbox]`, `[shell]`, and `[ext]."session.ephemeral"` state from [dto].
  void syncFromOverviewDto(ConfigOverviewDto dto) {
    final AgentConfig projected = AgentConfig.fromOverviewDto(dto);
    final bool dtoEphemeral = AgentConfig.parseSessionEphemeralFromDto(dto);
    final bool prevDtoEphemeral = _lastProjectedDtoEphemeral;
    final bool shouldSyncEphemeral = _pendingEphemeralSyncs == 0;
    if (shouldSyncEphemeral) {
      _lastProjectedDtoEphemeral = dtoEphemeral;
    }
    final bool nextEphemeral;
    if (!shouldSyncEphemeral) {
      nextEphemeral = state.isEphemeralSession;
    } else if (dtoEphemeral) {
      nextEphemeral = true;
    } else if (prevDtoEphemeral) {
      nextEphemeral = projected.defaultMode == SessionExecutionMode.anonymous;
    } else {
      nextEphemeral = state.isEphemeralSession;
    }
    final SessionExecutionMode nextActiveMode = shouldSyncEphemeral
        ? _combineModeAndEphemeral(state.activePermissionMode, nextEphemeral)
        : state.activeExecutionMode;
    if (_pendingPatches.isEmpty && state.isSaved) {
      state = state.copyWith(
        config: projected,
        activeExecutionMode: nextActiveMode,
        isEphemeralSession: nextEphemeral,
      );
    } else if (state.config.defaultMode != projected.defaultMode ||
        state.isEphemeralSession != nextEphemeral) {
      state = state.copyWith(
        config: state.config.copyWith(defaultMode: projected.defaultMode),
        activeExecutionMode: nextActiveMode,
        isEphemeralSession: nextEphemeral,
      );
    }
  }

  /// Appends a file path to the filesystem allowlist.
  void addAllowlistFile(String path) {
    final String clean = path.trim();
    if (clean.isEmpty || state.config.allowlistFiles.contains(clean)) {
      return;
    }

    final List<String> updated = List<String>.from(state.config.allowlistFiles)
      ..add(clean);
    final AgentConfig newConfig = state.config.copyWith(
      allowlistFiles: updated,
    );
    state = state.copyWith(
      config: newConfig,
      isSaved: false,
      errorMessage: () => null,
    );
    _dispatchPatch(PolicyAllowlistFilesPatch(updated));
  }

  /// Removes a file path from the filesystem allowlist.
  void removeAllowlistFile(String path) {
    final List<String> updated =
        state.config.allowlistFiles.where((String p) => p != path).toList();
    final AgentConfig newConfig = state.config.copyWith(
      allowlistFiles: updated,
    );
    state = state.copyWith(
      config: newConfig,
      isSaved: false,
      errorMessage: () => null,
    );
    _dispatchPatch(PolicyAllowlistFilesPatch(updated));
  }

  /// Appends a directory prefix to the filesystem allowlist.
  void addAllowlistDirectory(String dir) {
    final String clean = dir.trim();
    if (clean.isEmpty || state.config.allowlistDirectories.contains(clean)) {
      return;
    }

    final List<String> updated =
        List<String>.from(state.config.allowlistDirectories)..add(clean);
    final AgentConfig newConfig = state.config.copyWith(
      allowlistDirectories: updated,
    );
    state = state.copyWith(
      config: newConfig,
      isSaved: false,
      errorMessage: () => null,
    );
    _dispatchPatch(PolicyAllowlistDirectoriesPatch(updated));
  }

  /// Removes a directory prefix from the filesystem allowlist.
  void removeAllowlistDirectory(String dir) {
    final List<String> updated = state.config.allowlistDirectories
        .where((String d) => d != dir)
        .toList();
    final AgentConfig newConfig = state.config.copyWith(
      allowlistDirectories: updated,
    );
    state = state.copyWith(
      config: newConfig,
      isSaved: false,
      errorMessage: () => null,
    );
    _dispatchPatch(PolicyAllowlistDirectoriesPatch(updated));
  }

  /// Appends a shell command pattern to the allowlist.
  void addShellCommandPattern(String pattern) {
    final String clean = pattern.trim();
    if (clean.isEmpty || state.config.shellCommandPatterns.contains(clean)) {
      return;
    }

    final List<String> updated =
        List<String>.from(state.config.shellCommandPatterns)..add(clean);
    final AgentConfig newConfig = state.config.copyWith(
      shellCommandPatterns: updated,
    );
    state = state.copyWith(
      config: newConfig,
      isSaved: false,
      errorMessage: () => null,
    );
    _dispatchPatch(ShellCommandPatternsPatch(updated));
  }

  /// Removes a shell command pattern from the allowlist.
  void removeShellCommandPattern(String pattern) {
    final List<String> updated = state.config.shellCommandPatterns
        .where((String p) => p != pattern)
        .toList();
    final AgentConfig newConfig = state.config.copyWith(
      shellCommandPatterns: updated,
    );
    state = state.copyWith(
      config: newConfig,
      isSaved: false,
      errorMessage: () => null,
    );
    _dispatchPatch(ShellCommandPatternsPatch(updated));
  }

  /// Toggles LAN access permission.
  void toggleLanAccess(bool enabled) {
    final AgentConfig newConfig = state.config.copyWith(
      allowLanAccess: enabled,
    );
    state = state.copyWith(
      config: newConfig,
      isSaved: false,
      errorMessage: () => null,
    );
    _dispatchPatch(SandboxAllowLanPatch(enabled));
  }

  /// Toggles desktop shell enabled flag.
  void toggleShellEnabled(bool enabled) {
    final AgentConfig newConfig = state.config.copyWith(
      shellEnabledOnDesktop: enabled,
    );
    state = state.copyWith(
      config: newConfig,
      isSaved: false,
      errorMessage: () => null,
    );
    _dispatchPatch(
      ToolEnabledPatch(
        tool: BuiltinToolName.shell.wireName,
        enabled: enabled,
      ),
    );
  }

  /// Updates the hard tool & script RAM ceiling (`[sandbox].max_tool_memory_mb`).
  void setMaxToolMemoryMb(int mb) {
    final AgentConfig newConfig = state.config.copyWith(maxToolMemoryMb: mb);
    state = state.copyWith(
      config: newConfig,
      isSaved: false,
      errorMessage: () => null,
    );
    _dispatchPatch(
      SandboxLimitsPatch(
        maxToolMemoryMb: newConfig.maxToolMemoryMb,
        maxPythonSuspensions: newConfig.maxPythonSuspensions,
        maxTraversalEntries: newConfig.maxTraversalEntries,
      ),
    );
  }

  /// Updates the max Python (`monty`) tool-call suspension ceiling (`[sandbox].max_python_suspensions`).
  void setMaxPythonSuspensions(int count) {
    final AgentConfig newConfig = state.config.copyWith(
      maxPythonSuspensions: count,
    );
    state = state.copyWith(
      config: newConfig,
      isSaved: false,
      errorMessage: () => null,
    );
    _dispatchPatch(
      SandboxLimitsPatch(
        maxToolMemoryMb: newConfig.maxToolMemoryMb,
        maxPythonSuspensions: newConfig.maxPythonSuspensions,
        maxTraversalEntries: newConfig.maxTraversalEntries,
      ),
    );
  }

  /// Updates the max recursive find/list_dir traversal ceiling (`[sandbox].max_traversal_entries`).
  void setMaxTraversalEntries(int count) {
    final AgentConfig newConfig = state.config.copyWith(
      maxTraversalEntries: count,
    );
    state = state.copyWith(
      config: newConfig,
      isSaved: false,
      errorMessage: () => null,
    );
    _dispatchPatch(
      SandboxLimitsPatch(
        maxToolMemoryMb: newConfig.maxToolMemoryMb,
        maxPythonSuspensions: newConfig.maxPythonSuspensions,
        maxTraversalEntries: newConfig.maxTraversalEntries,
      ),
    );
  }

  /// Updates the default decision for a permission class (`pure`, `read_local`, `write_local`, `network`, `dangerous`).
  void setClassDecision(String className, PolicyDecisionOption decision) {
    final Map<String, PolicyDecisionOption> updated =
        Map<String, PolicyDecisionOption>.from(state.config.classDecisions)
          ..[className] = decision;
    final AgentConfig newConfig = state.config.copyWith(
      classDecisions: updated,
    );
    state = state.copyWith(
      config: newConfig,
      isSaved: false,
      errorMessage: () => null,
    );
    _dispatchPatch(
      PolicyClassDecisionPatch(
        className: className,
        decision: decision,
      ),
    );
  }

  /// Updates a per-tool decision override (`[policy.tool_overrides]`).
  void setToolOverride(String toolName, PolicyDecisionOption decision) {
    final String canonicalTool = AgentConfig.canonicalToolKey(toolName);
    final Map<String, PolicyDecisionOption> updated =
        Map<String, PolicyDecisionOption>.from(state.config.toolOverrides)
          ..remove(toolName.trim())
          ..[canonicalTool] = decision;
    final AgentConfig newConfig = state.config.copyWith(
      toolOverrides: updated,
    );
    state = state.copyWith(
      config: newConfig,
      isSaved: false,
      errorMessage: () => null,
    );
    _dispatchPatch(
      PolicyToolOverridePatch(
        tool: canonicalTool,
        decision: decision,
      ),
    );
  }

  /// Flushes any pending typed [SettingsPatch] operations and marks the configuration saved.
  Future<void> saveConfig() async {
    if (_pendingPatches.isNotEmpty) {
      await Future.wait(
          List<Future<SettingsConfigError?>>.from(_pendingPatches));
    }
    if (!mounted) {
      return;
    }
    state = state.copyWith(isSaved: true);
  }
}

/// Global provider for [AgentConfigState].
///
/// Writes go through typed [SettingsPatch] variants on [ConfigProjectionNotifier]; snapshot
/// changes made by any writer are mirrored back through [AgentConfigNotifier.syncFromOverviewDto],
/// which never re-applies a patch.
final agentConfigProvider =
    StateNotifierProvider<AgentConfigNotifier, AgentConfigState>((ref) {
  final ConfigProjectionNotifier settings = ref.read(
    settingsProvider.notifier,
  );
  final ConfigOverviewDto? initialDto = ref.read(settingsProvider).overviewDto;
  final AgentConfigNotifier notifier = AgentConfigNotifier(
    initialDefaultMode: initialDto?.defaultSessionMode.sessionExecutionMode,
    initialConfig:
        initialDto != null ? AgentConfig.fromOverviewDto(initialDto) : null,
    initialEphemeralSession: initialDto != null
        ? AgentConfig.parseSessionEphemeralFromDto(initialDto)
        : null,
    onPersistDefaultMode: settings.setDefaultSessionMode,
    onApplyPatch: settings.applyPolicyOrSandboxPatch,
    onSyncEphemeral: settings.setSessionEphemeral,
  );
  ref.listen<ConfigOverviewDto?>(
    settingsProvider.select((s) => s.overviewDto),
    (previous, next) {
      if (next != null) {
        notifier.syncFromOverviewDto(next);
      }
    },
  );
  return notifier;
});
