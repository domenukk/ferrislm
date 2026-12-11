import 'package:flutter/foundation.dart';

/// Centralized semantic constants, widget keys, and display strings for
/// [SecuritySettingsPage].
@immutable
abstract final class SecuritySettingsConstants {
  // Widget Keys
  static const String privacyRedactionCardKey =
      'settings_privacy_redaction_card';
  static const String anonymousModeSwitchKey =
      'settings_privacy_anonymous_mode';
  static const String redactSecretsSwitchKey =
      'settings_privacy_redact_secrets_in_logs';
  static const String networkQuarantineSwitchKey =
      'settings_privacy_network_quarantine_strict';
  static const String devicePermissionsCardKey =
      'settings_device_permissions_card';
  static const String openPermissionsOnboardingButtonKey =
      'settings_open_permissions_onboarding_button';
  static const String grantRecommendedPermissionsButtonKey =
      'settings_grant_recommended_permissions_button';
  static const String microphonePermissionSwitchKey =
      'settings_microphone_permission_switch';
  static const String backgroundServicePermissionSwitchKey =
      'settings_background_service_permission_switch';
  static const String sshKeysEntryKey = 'settings_ssh_keys_entry';
  static const String securityPermissionsEntryKey =
      'settings_security_permissions_entry';
  static const String privacyStatementEntryKey =
      'settings_privacy_statement_entry';

  // Card Titles & Subtitles
  static const String privacyCardTitle = 'Privacy & Network';
  static const String anonymousModeTitle = 'Anonymous Session Isolation';
  static const String anonymousModeSubtitle =
      'Nothing saved to disk for session history, caches, or scratch files when Anonymous is active';
  static const String redactSecretsTitle = 'Redact Secrets in Logs & Telemetry';
  static const String redactSecretsSubtitle =
      'Automatically scrub API keys, bearer tokens, and keychain references';
  static const String networkQuarantineTitle = 'Block Local Network Access';
  static const String networkQuarantineSubtitle =
      'Block outbound requests to local network (LAN) addresses';

  static const String devicePermissionsCardTitle = 'Device & OS Capabilities';
  static const String permissionsWizardButtonLabel = 'Permissions Wizard';
  static const String grantRecommendedButtonLabel = 'Grant Recommended';
  static const String microphonePermissionTitle =
      'Microphone & Voice Dictation';
  static const String microphonePermissionSubtitle =
      'Allow on-device voice input in the composer';
  static const String backgroundServicePermissionTitle = 'Background Execution';
  static const String backgroundServicePermissionSubtitle =
      'Keep active turns, downloads, and training jobs running in the background';

  static const String sshKeysTitle = 'SSH Keys & Repository Clone';
  static const String sshKeysSubtitle =
      'Manage SSH keys and clone Git repositories into your workspace';

  // Dimensions
  static const double wizardIconSize = 15.0;
}
