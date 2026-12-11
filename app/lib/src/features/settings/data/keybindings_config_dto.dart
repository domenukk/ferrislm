import '../../../rust/api/config.dart' as frb_config;
import 'settings_patch.dart';
import 'toml_config_mutator_helpers.dart';

/// Typed `[keybindings]` modal Vim editing and leader key preferences DTO (`L150.C.2`).
final class ConfigKeybindingsDto {
  const ConfigKeybindingsDto({
    this.vimMode = defaultVimMode,
    this.leaderKey = defaultLeaderKey,
  });

  static const bool defaultVimMode = false;
  static const String defaultLeaderKey = '<Space>';
  static const List<String> presetLeaderKeys = <String>[
    '<Space>',
    ',',
    r'\',
  ];

  final bool vimMode;
  final String leaderKey;

  ConfigKeybindingsDto copyWith({
    bool? vimMode,
    String? leaderKey,
  }) {
    return ConfigKeybindingsDto(
      vimMode: vimMode ?? this.vimMode,
      leaderKey: leaderKey ?? this.leaderKey,
    );
  }

  /// Extracts `[keybindings]` preferences from canonical `agent.toml` text, falling back to defaults.
  static ConfigKeybindingsDto fromTomlText(String tomlText) {
    final Map<String, String> section =
        TomlConfigTextHelpers.extractSectionMap(tomlText, 'keybindings');
    if (section.isEmpty) {
      return const ConfigKeybindingsDto();
    }
    bool vimMode = defaultVimMode;
    final String? vimStr = section['vim_mode']?.toLowerCase();
    if (vimStr == 'true') {
      vimMode = true;
    } else if (vimStr == 'false') {
      vimMode = false;
    }
    String leaderKey = defaultLeaderKey;
    final String? rawLeader = section['leader_key'];
    if (rawLeader != null) {
      final String unquoted = TomlConfigTextHelpers.stripQuotes(rawLeader)
          .replaceAll(r'\\', r'\')
          .replaceAll(r'\"', '"')
          .trim();
      if (unquoted.isNotEmpty) {
        leaderKey = unquoted;
      }
    }
    return ConfigKeybindingsDto(
      vimMode: vimMode,
      leaderKey: leaderKey,
    );
  }

  /// Updates or inserts the `[keybindings]` table keys in `tomlText`.
  String applyToTomlText(String tomlText) {
    final String cleanLeader =
        leaderKey.trim().isEmpty ? defaultLeaderKey : leaderKey.trim();
    final String escapedLeader =
        cleanLeader.replaceAll(r'\', r'\\').replaceAll('"', r'\"');
    final String withVim = TomlConfigTextHelpers.upsertSectionKey(
      tomlText,
      'keybindings',
      'vim_mode',
      '$vimMode',
    );
    return TomlConfigTextHelpers.upsertSectionKey(
      withVim,
      'keybindings',
      'leader_key',
      '"$escapedLeader"',
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigKeybindingsDto &&
          runtimeType == other.runtimeType &&
          vimMode == other.vimMode &&
          leaderKey == other.leaderKey;

  @override
  int get hashCode => Object.hash(vimMode, leaderKey);
}

/// Extension projecting `[keybindings]` preferences on [frb_config.ConfigOverviewDto] (`L150.C.2`).
extension ConfigOverviewDtoKeybindingsExtension
    on frb_config.ConfigOverviewDto {
  /// Resolved `[keybindings]` modal Vim mode and leader key settings.
  ConfigKeybindingsDto get keybindings =>
      ConfigKeybindingsDto.fromTomlText(tomlText);
}

/// Typed patch updating `[keybindings]` modal Vim mode and leader key (`L150.C.2`).
final class KeybindingsConfigPatch implements SettingsGatewayPatch {
  const KeybindingsConfigPatch({
    required this.vimMode,
    required this.leaderKey,
  });

  final bool vimMode;
  final String leaderKey;

  /// Validates that `leaderKey.trim()` is non-empty.
  @override
  void validate() {
    if (leaderKey.trim().isEmpty) {
      throw ArgumentError.value(
        leaderKey,
        'leaderKey',
        'keybindings.leader_key must be non-empty',
      );
    }
  }

  ConfigKeybindingsDto toDto() => ConfigKeybindingsDto(
        vimMode: vimMode,
        leaderKey: leaderKey.trim(),
      );

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is KeybindingsConfigPatch &&
          runtimeType == other.runtimeType &&
          toDto() == other.toDto();

  @override
  int get hashCode => toDto().hashCode;
}

/// Strongly-typed `[keybindings]` patch factory (`L150.C.2`).
abstract final class SettingsKeybindingsPatch {
  static KeybindingsConfigPatch keybindings({
    required bool vimMode,
    required String leaderKey,
  }) =>
      KeybindingsConfigPatch(
        vimMode: vimMode,
        leaderKey: leaderKey,
      );

  static KeybindingsConfigPatch fromDto(ConfigKeybindingsDto dto) =>
      KeybindingsConfigPatch(
        vimMode: dto.vimMode,
        leaderKey: dto.leaderKey,
      );
}
