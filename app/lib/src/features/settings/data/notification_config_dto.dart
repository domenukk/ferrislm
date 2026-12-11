import '../../../rust/api/config.dart' as frb_config;
import 'settings_patch.dart';
import 'toml_config_mutator_helpers.dart';

/// Typed `[notifications]` system alerts, sound chime, and attention banner preferences DTO (`L150.C.1`).
final class ConfigNotificationDto {
  const ConfigNotificationDto({
    this.systemNotifications = defaultSystemNotifications,
    this.sound = defaultSound,
    this.attentionBanner = defaultAttentionBanner,
  });

  static const bool defaultSystemNotifications = true;
  static const bool defaultSound = true;
  static const bool defaultAttentionBanner = true;

  final bool systemNotifications;
  final bool sound;
  final bool attentionBanner;

  ConfigNotificationDto copyWith({
    bool? systemNotifications,
    bool? sound,
    bool? attentionBanner,
  }) {
    return ConfigNotificationDto(
      systemNotifications: systemNotifications ?? this.systemNotifications,
      sound: sound ?? this.sound,
      attentionBanner: attentionBanner ?? this.attentionBanner,
    );
  }

  /// Extracts `[notifications]` preferences from canonical `agent.toml` text, falling back to defaults.
  static ConfigNotificationDto fromTomlText(String tomlText) {
    final Map<String, String> section =
        TomlConfigTextHelpers.extractSectionMap(tomlText, 'notifications');
    if (section.isEmpty) {
      return const ConfigNotificationDto();
    }
    bool systemNotifications = defaultSystemNotifications;
    bool sound = defaultSound;
    bool attentionBanner = defaultAttentionBanner;

    for (final MapEntry<String, String> entry in section.entries) {
      final String valStr = entry.value.trim().toLowerCase();
      final bool? parsed = valStr == 'true'
          ? true
          : valStr == 'false'
              ? false
              : null;
      if (parsed == null) {
        continue;
      }
      switch (entry.key) {
        case 'os_notifications_on_decision':
        case 'os_notifications_on_completion':
        case 'system_notifications':
          systemNotifications = parsed;
        case 'cli_terminal_bell_on_decision':
        case 'sound':
          sound = parsed;
        case 'in_app_decision_banners':
        case 'in_app_completion_banners':
        case 'attention_banner':
          attentionBanner = parsed;
      }
    }
    return ConfigNotificationDto(
      systemNotifications: systemNotifications,
      sound: sound,
      attentionBanner: attentionBanner,
    );
  }

  /// Updates or inserts the `[notifications]` table keys in `tomlText`.
  String applyToTomlText(String tomlText) {
    String updated = TomlConfigTextHelpers.upsertSectionKey(
      tomlText,
      'notifications',
      'os_notifications_on_decision',
      '$systemNotifications',
    );
    updated = TomlConfigTextHelpers.upsertSectionKey(
      updated,
      'notifications',
      'os_notifications_on_completion',
      '$systemNotifications',
    );
    updated = TomlConfigTextHelpers.upsertSectionKey(
      updated,
      'notifications',
      'cli_terminal_bell_on_decision',
      '$sound',
    );
    updated = TomlConfigTextHelpers.upsertSectionKey(
      updated,
      'notifications',
      'in_app_decision_banners',
      '$attentionBanner',
    );
    return TomlConfigTextHelpers.upsertSectionKey(
      updated,
      'notifications',
      'in_app_completion_banners',
      '$attentionBanner',
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigNotificationDto &&
          runtimeType == other.runtimeType &&
          systemNotifications == other.systemNotifications &&
          sound == other.sound &&
          attentionBanner == other.attentionBanner;

  @override
  int get hashCode => Object.hash(
        systemNotifications,
        sound,
        attentionBanner,
      );
}

/// Extension projecting `[notifications]` preferences on [frb_config.ConfigOverviewDto] (`L150.C.1`).
extension ConfigOverviewDtoNotificationExtension
    on frb_config.ConfigOverviewDto {
  /// Resolved `[notifications]` system alerts, sound chime, and attention banner preferences.
  ConfigNotificationDto get notifications =>
      ConfigNotificationDto.fromTomlText(tomlText);
}

/// Typed patch updating `[notifications]` system alerts, sound chime, and attention banner preferences (`L150.C.1`).
final class NotificationSettingsPatch implements SettingsGatewayPatch {
  @override
  void validate() {}
  const NotificationSettingsPatch({
    required this.systemNotifications,
    required this.sound,
    required this.attentionBanner,
  });

  final bool systemNotifications;
  final bool sound;
  final bool attentionBanner;

  ConfigNotificationDto toDto() => ConfigNotificationDto(
        systemNotifications: systemNotifications,
        sound: sound,
        attentionBanner: attentionBanner,
      );

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is NotificationSettingsPatch &&
          runtimeType == other.runtimeType &&
          toDto() == other.toDto();

  @override
  int get hashCode => toDto().hashCode;
}

/// Strongly-typed `[notifications]` preferences patch factory (`L150.C.1`).
abstract final class SettingsNotificationPatch {
  static NotificationSettingsPatch notificationSettings({
    required bool systemNotifications,
    required bool sound,
    required bool attentionBanner,
  }) =>
      NotificationSettingsPatch(
        systemNotifications: systemNotifications,
        sound: sound,
        attentionBanner: attentionBanner,
      );

  static NotificationSettingsPatch fromDto(ConfigNotificationDto dto) =>
      NotificationSettingsPatch(
        systemNotifications: dto.systemNotifications,
        sound: dto.sound,
        attentionBanner: dto.attentionBanner,
      );
}
