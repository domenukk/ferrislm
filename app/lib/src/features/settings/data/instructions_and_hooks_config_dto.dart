import 'package:flutter/foundation.dart';

import '../../../rust/api/config.dart' as frb_config;
import 'settings_patch.dart';

/// Lifecycle hook events in agent execution (`crates/flm-config/src/hooks.rs:8-34`, `L151.B.4`).
enum HookEventNameUi {
  sessionStart('SessionStart', 'Session Start'),
  userPromptSubmit('UserPromptSubmit', 'User Prompt Submit'),
  preModelRequest('PreModelRequest', 'Pre Model Request'),
  postModelResponse('PostModelResponse', 'Post Model Response'),
  preToolUse('PreToolUse', 'Pre Tool Use'),
  postToolUse('PostToolUse', 'Post Tool Use'),
  subagentStart('SubagentStart', 'Subagent Start'),
  subagentStop('SubagentStop', 'Subagent Stop'),
  turnEnd('TurnEnd', 'Turn End'),
  preCompact('PreCompact', 'Pre Compact'),
  notification('Notification', 'Notification'),
  sessionEnd('SessionEnd', 'Session End');

  const HookEventNameUi(this.wireName, this.label);

  final String wireName;
  final String label;

  /// Parses [wireName] into [HookEventNameUi], throwing [ArgumentError] if unrecognized (Gate R).
  static HookEventNameUi fromString(String raw) {
    final HookEventNameUi? match = tryFromString(raw);
    if (match != null) {
      return match;
    }
    throw ArgumentError.value(
        raw, 'event', 'Unrecognized hook event name: "$raw"');
  }

  /// Parses [wireName] case-insensitively, returning `null` if unrecognized.
  static HookEventNameUi? tryFromString(String? raw) {
    if (raw == null) return null;
    final String clean = raw.trim().toLowerCase().replaceAll('_', '');
    for (final HookEventNameUi val in HookEventNameUi.values) {
      if (val.wireName.toLowerCase() == clean ||
          val.name.toLowerCase() == clean) {
        return val;
      }
    }
    return null;
  }
}

/// Evaluation error policy for lifecycle hooks (`crates/flm-config/src/hooks.rs:77-86`, `L151.B.4`).
enum HookErrorPolicyUi {
  failTurn('FailTurn', 'Fail Turn'),
  ask('Ask', 'Ask User'),
  skip('Skip', 'Skip');

  const HookErrorPolicyUi(this.wireName, this.label);

  final String wireName;
  final String label;

  static HookErrorPolicyUi fromString(String raw) {
    final HookErrorPolicyUi? match = tryFromString(raw);
    if (match != null) {
      return match;
    }
    throw ArgumentError.value(
        raw, 'onError', 'Unrecognized hook error policy: "$raw"');
  }

  static HookErrorPolicyUi? tryFromString(String? raw) {
    if (raw == null) return null;
    final String clean = raw.trim().toLowerCase().replaceAll('_', '');
    for (final HookErrorPolicyUi val in HookErrorPolicyUi.values) {
      if (val.wireName.toLowerCase() == clean ||
          val.name.toLowerCase() == clean) {
        return val;
      }
    }
    return null;
  }
}

/// Discovered zero-migration workspace instruction or rule document (`L132.A.1`, `L151.B.4`).
@immutable
final class InstructionDocumentDto {
  const InstructionDocumentDto({
    required this.path,
    required this.scope,
    this.description,
  });

  final String path;
  final String scope;
  final String? description;

  void validate() {
    if (path.trim().isEmpty) {
      throw ArgumentError.value(
          path, 'path', 'Instruction document path cannot be empty');
    }
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is InstructionDocumentDto &&
          other.path == path &&
          other.scope == scope &&
          other.description == description;

  @override
  int get hashCode => Object.hash(path, scope, description);

  @override
  String toString() => 'InstructionDocumentDto(path: "$path", scope: "$scope")';
}

/// Individual lifecycle hook configuration (`crates/flm-config/src/hooks.rs:89-105`, `L151.B.4`).
@immutable
final class HookConfigDto {
  const HookConfigDto({
    required this.event,
    required this.command,
    this.onError = HookErrorPolicyUi.failTurn,
    this.timeout,
    this.matcherTool,
  });

  factory HookConfigDto.checked({
    required HookEventNameUi event,
    required String command,
    HookErrorPolicyUi onError = HookErrorPolicyUi.failTurn,
    String? timeout,
    String? matcherTool,
  }) {
    validateBounds(event: event, command: command);
    return HookConfigDto(
      event: event,
      command: command.trim(),
      onError: onError,
      timeout: timeout?.trim(),
      matcherTool: matcherTool?.trim(),
    );
  }

  final HookEventNameUi event;
  final String command;
  final HookErrorPolicyUi onError;
  final String? timeout;
  final String? matcherTool;

  void validate() => validateBounds(event: event, command: command);

  static void validateBounds({
    required HookEventNameUi event,
    required String command,
  }) {
    if (command.trim().isEmpty) {
      throw ArgumentError.value(
          command, 'command', 'Hook command cannot be empty');
    }
  }

  HookConfigDto copyWith({
    HookEventNameUi? event,
    String? command,
    HookErrorPolicyUi? onError,
    String? timeout,
    String? matcherTool,
  }) {
    return HookConfigDto.checked(
      event: event ?? this.event,
      command: command ?? this.command,
      onError: onError ?? this.onError,
      timeout: timeout ?? this.timeout,
      matcherTool: matcherTool ?? this.matcherTool,
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is HookConfigDto &&
          other.event == event &&
          other.command == command &&
          other.onError == onError &&
          other.timeout == timeout &&
          other.matcherTool == matcherTool;

  @override
  int get hashCode =>
      Object.hash(event, command, onError, timeout, matcherTool);

  @override
  String toString() =>
      'HookConfigDto(event: ${event.wireName}, command: "$command", onError: ${onError.wireName})';
}

/// DTO representing workspace instruction documents and lifecycle hooks (`L151.B.4`).
final class ConfigInstructionsAndHooksDto {
  const ConfigInstructionsAndHooksDto({
    this.instructions = const <InstructionDocumentDto>[],
    this.hooks = const <HookConfigDto>[],
  });

  factory ConfigInstructionsAndHooksDto.checked({
    List<InstructionDocumentDto> instructions =
        const <InstructionDocumentDto>[],
    List<HookConfigDto> hooks = const <HookConfigDto>[],
  }) {
    validateBounds(instructions: instructions, hooks: hooks);
    return ConfigInstructionsAndHooksDto(
      instructions: List<InstructionDocumentDto>.unmodifiable(instructions),
      hooks: List<HookConfigDto>.unmodifiable(hooks),
    );
  }

  static const List<InstructionDocumentDto> defaultDiscoveredInstructions =
      <InstructionDocumentDto>[
    InstructionDocumentDto(
        path: 'CLAUDE.md', scope: 'Claude Project Instructions'),
    InstructionDocumentDto(
        path: 'AGENTS.md', scope: 'Agent System Instructions'),
    InstructionDocumentDto(path: '.cursor/rules/*.mdc', scope: 'Cursor Rules'),
  ];

  final List<InstructionDocumentDto> instructions;
  final List<HookConfigDto> hooks;

  void validate() => validateBounds(instructions: instructions, hooks: hooks);

  static void validateBounds({
    List<InstructionDocumentDto>? instructions,
    List<HookConfigDto>? hooks,
  }) {
    if (instructions != null) {
      for (final InstructionDocumentDto doc in instructions) {
        doc.validate();
      }
    }
    if (hooks != null) {
      for (final HookConfigDto hook in hooks) {
        hook.validate();
      }
    }
  }

  ConfigInstructionsAndHooksDto copyWith({
    List<InstructionDocumentDto>? instructions,
    List<HookConfigDto>? hooks,
  }) {
    return ConfigInstructionsAndHooksDto.checked(
      instructions: instructions ?? this.instructions,
      hooks: hooks ?? this.hooks,
    );
  }

  /// Parses `ConfigInstructionsAndHooksDto` from `agent.toml` contents.
  static ConfigInstructionsAndHooksDto fromToml(String tomlText) {
    final List<HookConfigDto> parsedHooks = _parseHooksFromToml(tomlText);
    final List<InstructionDocumentDto> parsedInstructions =
        _parseInstructionsFromToml(tomlText);

    return ConfigInstructionsAndHooksDto(
      instructions: List<InstructionDocumentDto>.unmodifiable(
        parsedInstructions,
      ),
      hooks: List<HookConfigDto>.unmodifiable(parsedHooks),
    );
  }

  /// Applies hook configuration into `tomlText` while strictly preserving comments.
  String applyToTomlText(String tomlText) {
    validate();
    return updateHooksInToml(tomlText, hooks);
  }

  static List<HookConfigDto> _parseHooksFromToml(String tomlText) {
    final List<String> lines = tomlText.split('\n');
    final List<HookConfigDto> hooks = <HookConfigDto>[];
    bool inHook = false;
    HookEventNameUi? event;
    String? command;
    HookErrorPolicyUi onError = HookErrorPolicyUi.failTurn;
    String? timeout;
    String? matcherTool;

    void flushHook() {
      if (inHook && event != null && command != null && command!.isNotEmpty) {
        hooks.add(
          HookConfigDto(
            event: event!,
            command: command!,
            onError: onError,
            timeout: timeout,
            matcherTool: matcherTool,
          ),
        );
      }
      event = null;
      command = null;
      onError = HookErrorPolicyUi.failTurn;
      timeout = null;
      matcherTool = null;
    }

    for (final String rawLine in lines) {
      final String line = _stripTomlComment(rawLine).trim();
      if (line.startsWith('[[hooks]]')) {
        flushHook();
        inHook = true;
        continue;
      }
      if (line.startsWith('[') && !line.startsWith('[[hooks]]')) {
        flushHook();
        inHook = false;
        continue;
      }
      if (!inHook) continue;

      final int eq = line.indexOf('=');
      if (eq <= 0) continue;
      final String k = line.substring(0, eq).trim();
      final String v = line.substring(eq + 1).trim();

      if (k == 'event') {
        event = HookEventNameUi.tryFromString(_unquote(v));
      } else if (k == 'on_error') {
        onError = HookErrorPolicyUi.tryFromString(_unquote(v)) ??
            HookErrorPolicyUi.failTurn;
      } else if (k == 'timeout') {
        timeout = _unquote(v);
      } else if (k == 'command') {
        command = _unquote(v);
      } else if (k == 'kind') {
        final String? parsedCmd = _extractNestedInlineQuotedField(v, 'command');
        if (parsedCmd != null && parsedCmd.isNotEmpty) {
          command = parsedCmd;
        }
      } else if (k == 'matcher') {
        final String? parsedTool = _extractNestedInlineQuotedField(v, 'tool');
        if (parsedTool != null && parsedTool.isNotEmpty) {
          matcherTool = parsedTool;
        }
      }
    }
    flushHook();
    return hooks;
  }

  static List<InstructionDocumentDto> _parseInstructionsFromToml(
      String tomlText) {
    final List<InstructionDocumentDto> result = <InstructionDocumentDto>[];
    final List<String> lines = tomlText.split('\n');
    bool inInstructions = false;
    for (final String rawLine in lines) {
      final String line = _stripTomlComment(rawLine).trim();
      if (line.startsWith('[[instructions]]') ||
          line.startsWith('[instructions]')) {
        inInstructions = true;
        continue;
      }
      if (line.startsWith('[') &&
          !line.startsWith('[[instructions]]') &&
          !line.startsWith('[instructions]')) {
        inInstructions = false;
        continue;
      }
      if (inInstructions) {
        final int eq = line.indexOf('=');
        if (eq > 0) {
          final String k = line.substring(0, eq).trim();
          final String v = _unquote(line.substring(eq + 1).trim());
          if (k == 'source_path' || k == 'path') {
            result.add(
                InstructionDocumentDto(path: v, scope: 'Explicit Instruction'));
          }
        }
      }
    }
    return result;
  }

  /// Updates or removes all `[[hooks]]` tables in `tomlText` while preserving surrounding comments.
  static String updateHooksInToml(String tomlText, List<HookConfigDto> hooks) {
    final List<String> lines = tomlText.split('\n');
    final List<String> result = <String>[];
    bool inHooksSection = false;
    bool hooksEmitted = false;

    void emitHooks() {
      if (hooksEmitted) return;
      hooksEmitted = true;
      for (final HookConfigDto h in hooks) {
        if (result.isNotEmpty && result.last.trim().isNotEmpty) {
          result.add('');
        }
        result.add('[[hooks]]');
        result.add('event = "${h.event.wireName}"');
        result.add(
            'kind = { command = { command = "${_escapeTomlString(h.command)}" } }');
        if (h.onError != HookErrorPolicyUi.failTurn) {
          result.add('on_error = "${h.onError.wireName}"');
        }
        if (h.timeout != null && h.timeout!.isNotEmpty) {
          result.add('timeout = "${h.timeout}"');
        }
        if (h.matcherTool != null && h.matcherTool!.isNotEmpty) {
          result.add('matcher = { tool = "${h.matcherTool}" }');
        }
      }
    }

    for (int i = 0; i < lines.length; i++) {
      final String line = lines[i];
      final String trimmed = _stripTomlComment(line).trim();

      if (trimmed.startsWith('[[hooks]]')) {
        inHooksSection = true;
        continue;
      }

      if (inHooksSection) {
        if (trimmed.startsWith('[') && !trimmed.startsWith('[[hooks]]')) {
          inHooksSection = false;
          emitHooks();
          result.add(line);
          continue;
        }
        continue;
      }

      result.add(line);
    }

    if (inHooksSection || !hooksEmitted) {
      emitHooks();
    }

    String text = result.join('\n');
    if (tomlText.endsWith('\n') && !text.endsWith('\n')) {
      text = '$text\n';
    }
    return text;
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

  static String _unquote(String val) {
    final String trimmed = val.trim();
    if (trimmed.length >= 2 &&
        ((trimmed.startsWith('"') && trimmed.endsWith('"')) ||
            (trimmed.startsWith("'") && trimmed.endsWith("'")))) {
      return trimmed.substring(1, trimmed.length - 1);
    }
    return trimmed;
  }

  static String? _extractNestedInlineQuotedField(String raw, String fieldName) {
    int cursor = 0;
    bool inQuotes = false;
    while (cursor < raw.length) {
      final String ch = raw[cursor];
      if (ch == '"' && (cursor == 0 || raw[cursor - 1] != r'\')) {
        inQuotes = !inQuotes;
        cursor++;
        continue;
      }
      if (!inQuotes && raw.startsWith(fieldName, cursor)) {
        final bool boundaryBefore =
            cursor == 0 || !_isIdentifierCodeUnit(raw.codeUnitAt(cursor - 1));
        final int afterKey = cursor + fieldName.length;
        final bool boundaryAfter = afterKey >= raw.length ||
            !_isIdentifierCodeUnit(raw.codeUnitAt(afterKey));
        if (boundaryBefore && boundaryAfter) {
          int i = afterKey;
          while (i < raw.length && raw[i].trim().isEmpty) {
            i++;
          }
          if (i < raw.length && raw[i] == '=') {
            i++;
            while (i < raw.length && raw[i].trim().isEmpty) {
              i++;
            }
            if (i < raw.length && raw[i] == '"') {
              return _readQuotedLiteral(raw, i + 1);
            }
          }
        }
      }
      cursor++;
    }
    return null;
  }

  static bool _isIdentifierCodeUnit(int cu) =>
      (cu >= 0x30 && cu <= 0x39) ||
      (cu >= 0x41 && cu <= 0x5A) ||
      (cu >= 0x61 && cu <= 0x7A) ||
      cu == 0x5F;

  static String? _readQuotedLiteral(String raw, int startAfterOpenQuote) {
    final StringBuffer buf = StringBuffer();
    bool escaped = false;
    for (int i = startAfterOpenQuote; i < raw.length; i++) {
      final String ch = raw[i];
      if (escaped) {
        buf.write(ch);
        escaped = false;
        continue;
      }
      if (ch == r'\') {
        escaped = true;
        continue;
      }
      if (ch == '"') {
        return buf.toString();
      }
      buf.write(ch);
    }
    return null;
  }

  static String _escapeTomlString(String val) {
    return val.replaceAll(r'\', r'\\').replaceAll('"', r'\"');
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigInstructionsAndHooksDto &&
          listEquals(other.instructions, instructions) &&
          listEquals(other.hooks, hooks);

  @override
  int get hashCode =>
      Object.hash(Object.hashAll(instructions), Object.hashAll(hooks));

  @override
  String toString() =>
      'ConfigInstructionsAndHooksDto(instructions: ${instructions.length}, hooks: ${hooks.length})';
}

/// Extension providing access to [ConfigInstructionsAndHooksDto] from [frb_config.ConfigOverviewDto].
extension ConfigOverviewDtoInstructionsAndHooksExtension
    on frb_config.ConfigOverviewDto {
  ConfigInstructionsAndHooksDto get instructionsAndHooksConfig =>
      ConfigInstructionsAndHooksDto.fromToml(tomlText);
}

/// Dynamic patch for lifecycle hooks (`L151.B.4`).
final class HooksConfigPatch implements SettingsGatewayPatch {
  HooksConfigPatch({
    this.hooks,
    this.clearHooks = false,
    this.addHook,
    this.removeHookIndex,
  });

  final List<HookConfigDto>? hooks;
  final bool clearHooks;
  final HookConfigDto? addHook;
  final int? removeHookIndex;

  @override
  void validate() => validateBounds();

  void validateBounds() {
    if (hooks == null &&
        !clearHooks &&
        addHook == null &&
        removeHookIndex == null) {
      throw ArgumentError(
          'HooksConfigPatch must specify at least one operation');
    }
    if (hooks != null) {
      for (final HookConfigDto h in hooks!) {
        h.validate();
      }
    }
    addHook?.validate();
  }

  ConfigInstructionsAndHooksDto toDto({ConfigInstructionsAndHooksDto? base}) {
    validate();
    final ConfigInstructionsAndHooksDto resolvedBase =
        base ?? const ConfigInstructionsAndHooksDto();

    List<HookConfigDto> nextHooks = clearHooks
        ? <HookConfigDto>[]
        : List<HookConfigDto>.from(hooks ?? resolvedBase.hooks);

    if (removeHookIndex != null &&
        removeHookIndex! >= 0 &&
        removeHookIndex! < nextHooks.length) {
      nextHooks.removeAt(removeHookIndex!);
    }

    if (addHook != null) {
      nextHooks.add(addHook!);
    }

    return resolvedBase.copyWith(hooks: nextHooks);
  }

  String applyToTomlText(String tomlText) {
    validate();
    final ConfigInstructionsAndHooksDto base =
        ConfigInstructionsAndHooksDto.fromToml(tomlText);
    final ConfigInstructionsAndHooksDto next = toDto(base: base);
    return next.applyToTomlText(tomlText);
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is HooksConfigPatch &&
          listEquals(other.hooks, hooks) &&
          other.clearHooks == clearHooks &&
          other.addHook == addHook &&
          other.removeHookIndex == removeHookIndex;

  @override
  int get hashCode => Object.hash(
        hooks == null ? null : Object.hashAll(hooks!),
        clearHooks,
        addHook,
        removeHookIndex,
      );
}
