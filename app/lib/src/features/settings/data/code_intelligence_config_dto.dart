import 'package:flutter/foundation.dart' show listEquals;

import '../../../rust/api/config.dart';
import 'code_intelligence_models.dart';

export 'code_intelligence_models.dart';
export 'code_intelligence_patch.dart';

/// Combined `[lsp]` and `[formatters]` code intelligence status DTO (`L150.C.3`).
final class ConfigCodeIntelligenceDto {
  const ConfigCodeIntelligenceDto({
    this.lspEnabled = true,
    this.formattersEnabled = true,
    this.formatOnEdit = true,
    this.lspServers = defaultLspServers,
    this.formatters = defaultFormatters,
  });

  factory ConfigCodeIntelligenceDto.fromJson(Map<String, dynamic> json) {
    final List<ConfigLspServerDto> servers =
        (json['lsp_servers'] as List<dynamic>?)
                ?.whereType<Map<String, dynamic>>()
                .map(ConfigLspServerDto.fromJson)
                .toList(growable: false) ??
            const <ConfigLspServerDto>[];
    final List<ConfigFormatterDto> fmts = (json['formatters'] as List<dynamic>?)
            ?.whereType<Map<String, dynamic>>()
            .map(ConfigFormatterDto.fromJson)
            .toList(growable: false) ??
        const <ConfigFormatterDto>[];
    return ConfigCodeIntelligenceDto(
      lspEnabled: (json['lsp_enabled'] as bool?) ?? true,
      formattersEnabled: (json['formatters_enabled'] as bool?) ?? true,
      formatOnEdit: (json['format_on_edit'] as bool?) ?? true,
      lspServers: servers,
      formatters: fmts,
    );
  }

  static const List<ConfigLspServerDto> defaultLspServers =
      <ConfigLspServerDto>[
    ConfigLspServerDto(
      id: 'rust-analyzer',
      command: 'rust-analyzer',
      args: <String>[],
      extensions: <String>['rs'],
      enabled: true,
    ),
    ConfigLspServerDto(
      id: 'pyright',
      command: 'pyright-langserver',
      args: <String>['--stdio'],
      extensions: <String>['py', 'pyi'],
      enabled: true,
    ),
    ConfigLspServerDto(
      id: 'typescript',
      command: 'typescript-language-server',
      args: <String>['--stdio'],
      extensions: <String>['ts', 'tsx', 'js', 'jsx'],
      enabled: true,
    ),
    ConfigLspServerDto(
      id: 'gopls',
      command: 'gopls',
      args: <String>[],
      extensions: <String>['go'],
      enabled: true,
    ),
    ConfigLspServerDto(
      id: 'dart',
      command: 'dart',
      args: <String>['language-server', '--protocol=lsp'],
      extensions: <String>['dart'],
      enabled: true,
    ),
  ];

  static const List<ConfigFormatterDto> defaultFormatters =
      <ConfigFormatterDto>[
    ConfigFormatterDto(
      id: 'rustfmt',
      command: 'rustfmt',
      args: <String>['--edition', '2024'],
      extensions: <String>['rs'],
      enabled: true,
    ),
    ConfigFormatterDto(
      id: 'ruff',
      command: 'ruff',
      args: <String>['format'],
      extensions: <String>['py', 'pyi'],
      enabled: true,
    ),
    ConfigFormatterDto(
      id: 'prettier',
      command: 'prettier',
      args: <String>['--write'],
      extensions: <String>[
        'ts',
        'tsx',
        'js',
        'jsx',
        'json',
        'md',
        'yaml',
        'yml',
      ],
      enabled: true,
    ),
    ConfigFormatterDto(
      id: 'gofmt',
      command: 'gofmt',
      args: <String>['-w'],
      extensions: <String>['go'],
      enabled: true,
    ),
    ConfigFormatterDto(
      id: 'dart',
      command: 'dart',
      args: <String>['format'],
      extensions: <String>['dart'],
      enabled: true,
    ),
  ];

  final bool lspEnabled;
  final bool formattersEnabled;
  final bool formatOnEdit;
  final List<ConfigLspServerDto> lspServers;
  final List<ConfigFormatterDto> formatters;

  /// Alias for [formatOnEdit] (`[formatters].format_on_edit`).
  bool get formatOnSave => formatOnEdit;

  ConfigCodeIntelligenceDto copyWith({
    bool? lspEnabled,
    bool? formattersEnabled,
    bool? formatOnEdit,
    List<ConfigLspServerDto>? lspServers,
    List<ConfigFormatterDto>? formatters,
  }) {
    return ConfigCodeIntelligenceDto(
      lspEnabled: lspEnabled ?? this.lspEnabled,
      formattersEnabled: formattersEnabled ?? this.formattersEnabled,
      formatOnEdit: formatOnEdit ?? this.formatOnEdit,
      lspServers: lspServers ?? this.lspServers,
      formatters: formatters ?? this.formatters,
    );
  }

  /// Parses `[lsp]` and `[formatters]` settings from raw `agent.toml` text (`L150.C.3`).
  static ConfigCodeIntelligenceDto fromToml(String tomlText) {
    bool lspEnabled = true;
    bool formattersEnabled = true;
    bool formatOnEdit = true;
    bool serversExplicitlyCleared = false;
    bool rulesExplicitlyCleared = false;

    final Map<String, ConfigLspServerDto> serverMap =
        <String, ConfigLspServerDto>{
      for (final ConfigLspServerDto srv in defaultLspServers) srv.id: srv,
    };
    final Map<String, ConfigFormatterDto> formatterMap =
        <String, ConfigFormatterDto>{
      for (final ConfigFormatterDto fmt in defaultFormatters) fmt.id: fmt,
    };

    String currentSection = '';
    for (final String rawLine in tomlText.split('\n')) {
      final String line = _stripTomlComment(rawLine).trim();
      if (line.isEmpty) continue;
      if (line.startsWith('[') && line.endsWith(']')) {
        currentSection = line.substring(1, line.length - 1).trim();
        continue;
      }
      final int eqIdx = line.indexOf('=');
      if (eqIdx <= 0) continue;
      final String key = line.substring(0, eqIdx).trim();
      final String valStr = line.substring(eqIdx + 1).trim();

      if (currentSection == 'lsp') {
        if (key == 'enabled') {
          lspEnabled = _parseBool(valStr) ?? lspEnabled;
        } else if (key == 'servers') {
          final String compact = valStr.replaceAll(' ', '');
          if (compact == '{}' || compact == '[]') {
            serversExplicitlyCleared = true;
            serverMap.clear();
          }
        } else if (valStr.startsWith('{') && valStr.endsWith('}')) {
          _applyInlineLspTable(serverMap, key, valStr);
        }
      } else if (currentSection.startsWith('lsp.')) {
        final String srvId =
            _extractSubtableId(currentSection, 'lsp.', 'servers.');
        if (srvId.isNotEmpty) {
          _applyLspField(serverMap, srvId, key, valStr);
        }
      } else if (currentSection == 'formatters') {
        if (key == 'enabled') {
          formattersEnabled = _parseBool(valStr) ?? formattersEnabled;
        } else if (key == 'format_on_edit' || key == 'format_on_save') {
          formatOnEdit = _parseBool(valStr) ?? formatOnEdit;
        } else if (key == 'rules') {
          final String compact = valStr.replaceAll(' ', '');
          if (compact == '{}' || compact == '[]') {
            rulesExplicitlyCleared = true;
            formatterMap.clear();
          }
        } else if (valStr.startsWith('{') && valStr.endsWith('}')) {
          _applyInlineFormatterTable(formatterMap, key, valStr);
        }
      } else if (currentSection.startsWith('formatters.')) {
        final String ruleId =
            _extractSubtableId(currentSection, 'formatters.', 'rules.');
        if (ruleId.isNotEmpty) {
          _applyFormatterField(formatterMap, ruleId, key, valStr);
        }
      }
    }

    return _buildResolvedCodeIntelligence(
      lspEnabled: lspEnabled,
      formattersEnabled: formattersEnabled,
      formatOnEdit: formatOnEdit,
      serversExplicitlyCleared: serversExplicitlyCleared,
      rulesExplicitlyCleared: rulesExplicitlyCleared,
      serverMap: serverMap,
      formatterMap: formatterMap,
    );
  }

  static ConfigCodeIntelligenceDto _buildResolvedCodeIntelligence({
    required bool lspEnabled,
    required bool formattersEnabled,
    required bool formatOnEdit,
    required bool serversExplicitlyCleared,
    required bool rulesExplicitlyCleared,
    required Map<String, ConfigLspServerDto> serverMap,
    required Map<String, ConfigFormatterDto> formatterMap,
  }) {
    final List<ConfigLspServerDto> resolvedServers =
        (!lspEnabled || serversExplicitlyCleared || serverMap.isEmpty)
            ? const <ConfigLspServerDto>[]
            : serverMap.values.toList(growable: false);

    final List<ConfigFormatterDto> resolvedFormatters = rulesExplicitlyCleared
        ? const <ConfigFormatterDto>[]
        : formatterMap.values
            .map(
              (ConfigFormatterDto f) =>
                  f.copyWith(enabled: formattersEnabled && f.enabled),
            )
            .toList(growable: false);

    return ConfigCodeIntelligenceDto(
      lspEnabled: lspEnabled,
      formattersEnabled: formattersEnabled,
      formatOnEdit: formatOnEdit,
      lspServers: resolvedServers,
      formatters: resolvedFormatters,
    );
  }

  /// Updates `[lsp].enabled` in `tomlText` while preserving other sections and keys.
  static String updateLspEnabledInToml(String tomlText, bool enabled) {
    return _upsertSectionBooleanKey(tomlText, 'lsp', 'enabled', enabled);
  }

  /// Updates `[formatters].format_on_edit` in `tomlText` while preserving other sections and keys.
  static String updateFormatOnEditInToml(String tomlText, bool formatOnEdit) {
    return _upsertSectionBooleanKey(
      tomlText,
      'formatters',
      'format_on_edit',
      formatOnEdit,
    );
  }

  static String _upsertSectionBooleanKey(
    String tomlText,
    String section,
    String key,
    bool value,
  ) {
    final List<String> lines = tomlText.split('\n');
    bool inTargetSection = false;
    bool keyReplaced = false;
    bool targetSectionFound = false;
    int? sectionHeaderLineIdx;
    final List<String> newLines = <String>[];

    for (int idx = 0; idx < lines.length; idx++) {
      final String rawLine = lines[idx];
      final String trimmed = rawLine.trim();
      final String uncommented = trimmed.contains('#')
          ? trimmed.substring(0, trimmed.indexOf('#')).trim()
          : trimmed;
      if (uncommented.startsWith('[') &&
          uncommented.endsWith(']') &&
          !uncommented.startsWith('[[')) {
        final String secName =
            uncommented.substring(1, uncommented.length - 1).trim();
        if (secName == section) {
          inTargetSection = true;
          targetSectionFound = true;
          sectionHeaderLineIdx = idx;
          newLines.add(rawLine);
          continue;
        } else if (inTargetSection) {
          inTargetSection = false;
        }
      }

      if (inTargetSection && !keyReplaced) {
        final String uncommentedField = rawLine.contains('#')
            ? rawLine.substring(0, rawLine.indexOf('#'))
            : rawLine;
        final int eqIdx = uncommentedField.indexOf('=');
        if (eqIdx > 0) {
          final String k = uncommentedField.substring(0, eqIdx).trim();
          if (k == key) {
            final String v =
                uncommentedField.substring(eqIdx + 1).trim().toLowerCase();
            if (v == 'true' || v == 'false') {
              final int indentLen = rawLine.length - rawLine.trimLeft().length;
              final String indent = rawLine.substring(0, indentLen);
              final int commentIdx = rawLine.indexOf('#');
              final String comment =
                  commentIdx >= 0 ? ' ${rawLine.substring(commentIdx)}' : '';
              newLines.add('$indent$key = $value$comment');
              keyReplaced = true;
              continue;
            }
          }
        }
      }

      newLines.add(rawLine);
    }

    if (!targetSectionFound) {
      final String trimmed = tomlText.trimRight();
      if (trimmed.isEmpty) {
        return '[$section]\n$key = $value\n';
      }
      return '$trimmed\n\n[$section]\n$key = $value\n';
    }

    if (!keyReplaced && sectionHeaderLineIdx != null) {
      newLines.insert(sectionHeaderLineIdx + 1, '$key = $value');
    }

    String result = newLines.join('\n');
    if (tomlText.endsWith('\n') && !result.endsWith('\n')) {
      result = '$result\n';
    }
    return result;
  }

  static String _stripTomlComment(String line) {
    bool inQuotes = false;
    for (int i = 0; i < line.length; i++) {
      final String ch = line[i];
      if (ch == '"' && (i == 0 || line[i - 1] != r'\')) {
        inQuotes = !inQuotes;
      } else if (ch == '#' && !inQuotes) {
        return line.substring(0, i);
      }
    }
    return line;
  }

  static bool? _parseBool(String raw) {
    final String lower = raw.trim().toLowerCase();
    if (lower == 'true') {
      return true;
    }
    if (lower == 'false') {
      return false;
    }
    return null;
  }

  static String? _parseString(String raw) {
    final String trimmed = raw.trim();
    if (trimmed.length >= 2 &&
        ((trimmed.startsWith('"') && trimmed.endsWith('"')) ||
            (trimmed.startsWith("'") && trimmed.endsWith("'")))) {
      return trimmed.substring(1, trimmed.length - 1);
    }
    return null;
  }

  static List<String>? _parseStringList(String raw) {
    final String trimmed = raw.trim();
    if (!trimmed.startsWith('[') || !trimmed.endsWith(']')) {
      return null;
    }
    final String inner = trimmed.substring(1, trimmed.length - 1).trim();
    if (inner.isEmpty) {
      return const <String>[];
    }
    final List<String> items = <String>[];
    for (final String token in inner.split(',')) {
      final String? parsed = _parseString(token);
      if (parsed != null) {
        items.add(parsed);
      }
    }
    return items;
  }

  static String _extractSubtableId(
    String section,
    String prefix,
    String nestedPrefix,
  ) {
    String rest = section.substring(prefix.length).trim();
    if (rest.startsWith(nestedPrefix)) {
      rest = rest.substring(nestedPrefix.length).trim();
    }
    return rest.replaceAll('"', '').replaceAll("'", '').trim();
  }

  static void _applyInlineLspTable(
    Map<String, ConfigLspServerDto> map,
    String srvId,
    String inlineBraces,
  ) {
    final String inner =
        inlineBraces.substring(1, inlineBraces.length - 1).trim();
    if (inner.isEmpty) {
      return;
    }
    for (final String pair in _splitInlinePairs(inner)) {
      final int eq = pair.indexOf('=');
      if (eq <= 0) {
        continue;
      }
      final String k = pair.substring(0, eq).trim();
      final String v = pair.substring(eq + 1).trim();
      _applyLspField(map, srvId, k, v);
    }
  }

  static void _applyLspField(
    Map<String, ConfigLspServerDto> map,
    String srvId,
    String key,
    String valStr,
  ) {
    final ConfigLspServerDto current = map[srvId] ??
        ConfigLspServerDto(
          id: srvId,
          command: srvId,
        );
    switch (key) {
      case 'command':
        final String? cmd = _parseString(valStr);
        if (cmd != null) {
          map[srvId] = current.copyWith(command: cmd);
        }
      case 'args':
        final List<String>? args = _parseStringList(valStr);
        if (args != null) {
          map[srvId] = current.copyWith(args: args);
        }
      case 'extensions':
        final List<String>? exts = _parseStringList(valStr);
        if (exts != null) {
          map[srvId] = current.copyWith(extensions: exts);
        }
      case 'disabled':
        final bool? disabled = _parseBool(valStr);
        if (disabled != null) {
          map[srvId] = current.copyWith(enabled: !disabled);
        }
      case 'enabled':
        final bool? enabled = _parseBool(valStr);
        if (enabled != null) {
          map[srvId] = current.copyWith(enabled: enabled);
        }
    }
  }

  static void _applyInlineFormatterTable(
    Map<String, ConfigFormatterDto> map,
    String ruleId,
    String inlineBraces,
  ) {
    final String inner =
        inlineBraces.substring(1, inlineBraces.length - 1).trim();
    if (inner.isEmpty) {
      return;
    }
    for (final String pair in _splitInlinePairs(inner)) {
      final int eq = pair.indexOf('=');
      if (eq <= 0) {
        continue;
      }
      final String k = pair.substring(0, eq).trim();
      final String v = pair.substring(eq + 1).trim();
      _applyFormatterField(map, ruleId, k, v);
    }
  }

  static void _applyFormatterField(
    Map<String, ConfigFormatterDto> map,
    String ruleId,
    String key,
    String valStr,
  ) {
    final ConfigFormatterDto current = map[ruleId] ??
        ConfigFormatterDto(
          id: ruleId,
          command: ruleId,
        );
    switch (key) {
      case 'command':
        final String? cmd = _parseString(valStr);
        if (cmd != null) {
          map[ruleId] = current.copyWith(command: cmd);
        }
      case 'args':
        final List<String>? args = _parseStringList(valStr);
        if (args != null) {
          map[ruleId] = current.copyWith(args: args);
        }
      case 'extensions':
        final List<String>? exts = _parseStringList(valStr);
        if (exts != null) {
          map[ruleId] = current.copyWith(extensions: exts);
        }
      case 'disabled':
        final bool? disabled = _parseBool(valStr);
        if (disabled != null) {
          map[ruleId] = current.copyWith(enabled: !disabled);
        }
      case 'enabled':
        final bool? enabled = _parseBool(valStr);
        if (enabled != null) {
          map[ruleId] = current.copyWith(enabled: enabled);
        }
    }
  }

  static List<String> _splitInlinePairs(String inner) {
    final List<String> result = <String>[];
    int bracketDepth = 0;
    bool inQuotes = false;
    int start = 0;
    for (int i = 0; i < inner.length; i++) {
      final String ch = inner[i];
      if (ch == '"' && (i == 0 || inner[i - 1] != r'\')) {
        inQuotes = !inQuotes;
      } else if (!inQuotes) {
        if (ch == '[') {
          bracketDepth++;
        } else if (ch == ']') {
          bracketDepth--;
        } else if (ch == ',' && bracketDepth == 0) {
          result.add(inner.substring(start, i).trim());
          start = i + 1;
        }
      }
    }
    if (start < inner.length) {
      result.add(inner.substring(start).trim());
    }
    return result;
  }

  Map<String, dynamic> toJson() => <String, dynamic>{
        'lsp_enabled': lspEnabled,
        'formatters_enabled': formattersEnabled,
        'format_on_edit': formatOnEdit,
        'lsp_servers':
            lspServers.map((ConfigLspServerDto s) => s.toJson()).toList(),
        'formatters':
            formatters.map((ConfigFormatterDto f) => f.toJson()).toList(),
      };

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigCodeIntelligenceDto &&
          runtimeType == other.runtimeType &&
          lspEnabled == other.lspEnabled &&
          formattersEnabled == other.formattersEnabled &&
          formatOnEdit == other.formatOnEdit &&
          listEquals(lspServers, other.lspServers) &&
          listEquals(formatters, other.formatters);

  @override
  int get hashCode => Object.hash(
        lspEnabled,
        formattersEnabled,
        formatOnEdit,
        Object.hashAll(lspServers),
        Object.hashAll(formatters),
      );
}

/// Extension projecting `[lsp]` and `[formatters]` status on [ConfigOverviewDto] (`L150.C.3`).
extension ConfigOverviewDtoCodeIntelligenceExtension on ConfigOverviewDto {
  /// Resolved `[lsp]` and `[formatters]` code intelligence status from [tomlText].
  ConfigCodeIntelligenceDto get codeIntelligence =>
      ConfigCodeIntelligenceDto.fromToml(tomlText);
}
