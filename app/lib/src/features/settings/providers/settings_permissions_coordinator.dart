import '../models/builtin_tool_name.dart';
import '../models/settings_state.dart';

/// Pre-configured permission postures selectable during onboarding or settings resets.
enum SettingsPermissionsPosture {
  /// Recommended out-of-the-box configuration enabling standard assistant tools with safe sandbox defaults.
  recommended,

  /// Strict read-only posture permitting only read and calculate operations without modification or shell tools.
  strictReadOnly,

  /// Full autonomous developer posture enabling all built-in tools, shell execution, requests, and agent self-configuration.
  autonomousDeveloper;

  /// Returns whether [tool] is permitted under this posture.
  bool isToolPermitted(BuiltinToolName tool) {
    switch (this) {
      case SettingsPermissionsPosture.recommended:
        return BuiltinToolName.recommended.contains(tool);
      case SettingsPermissionsPosture.strictReadOnly:
        return tool == BuiltinToolName.fileRead ||
            tool == BuiltinToolName.listDir ||
            tool == BuiltinToolName.calculator;
      case SettingsPermissionsPosture.autonomousDeveloper:
        return true;
    }
  }

  /// Derives the full tools map for [currentTools] under this posture.
  Map<String, bool> buildToolsMap(Map<String, bool> currentTools) {
    final Map<String, bool> next = Map<String, bool>.from(currentTools);
    for (final BuiltinToolName tool in BuiltinToolName.values) {
      next[tool.wireName] = isToolPermitted(tool);
    }
    return next;
  }

  /// Whether microphone / voice dictation is granted.
  bool get microphoneGranted {
    switch (this) {
      case SettingsPermissionsPosture.recommended:
      case SettingsPermissionsPosture.autonomousDeveloper:
        return true;
      case SettingsPermissionsPosture.strictReadOnly:
        return false;
    }
  }

  /// Whether background inference service / wake-lock is granted.
  bool get backgroundServiceGranted {
    switch (this) {
      case SettingsPermissionsPosture.recommended:
      case SettingsPermissionsPosture.autonomousDeveloper:
        return true;
      case SettingsPermissionsPosture.strictReadOnly:
        return false;
    }
  }

  /// Whether Python virtual filesystem is enabled.
  bool get pythonEnableVfs => true;

  /// Whether Python HTTP requests are enabled.
  bool get pythonEnableRequests {
    switch (this) {
      case SettingsPermissionsPosture.recommended:
      case SettingsPermissionsPosture.strictReadOnly:
        return false;
      case SettingsPermissionsPosture.autonomousDeveloper:
        return true;
    }
  }

  /// Whether agents are allowed to edit configuration files directly.
  bool get allowAgentConfigEdit {
    switch (this) {
      case SettingsPermissionsPosture.recommended:
      case SettingsPermissionsPosture.strictReadOnly:
        return false;
      case SettingsPermissionsPosture.autonomousDeveloper:
        return true;
    }
  }

  /// Whether internal virtual shell is enforced (vs host OS shell).
  bool get shellUseInternalShell {
    switch (this) {
      case SettingsPermissionsPosture.recommended:
      case SettingsPermissionsPosture.strictReadOnly:
        return true;
      case SettingsPermissionsPosture.autonomousDeveloper:
        return false;
    }
  }

  /// Derives the next optimistic [SettingsState] reflecting this posture in full.
  SettingsState applyOptimistic(SettingsState current) {
    return current.copyWith(
      microphonePermissionGranted: microphoneGranted,
      backgroundServicePermissionGranted: backgroundServiceGranted,
      enabledTools: buildToolsMap(current.enabledTools),
      pythonToolsSandbox: current.pythonToolsSandbox.copyWith(
        pythonEnableVfs: pythonEnableVfs,
        pythonEnableRequests: pythonEnableRequests,
      ),
      allowAgentConfigEdit: allowAgentConfigEdit,
      shellUseInternalShell: shellUseInternalShell,
    );
  }
}
