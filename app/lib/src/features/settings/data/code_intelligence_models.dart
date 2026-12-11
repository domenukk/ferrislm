import 'package:flutter/foundation.dart' show listEquals;

/// Language server status entry projected from `[lsp]` (`L150.C.3`).
final class ConfigLspServerDto {
  const ConfigLspServerDto({
    required this.id,
    required this.command,
    this.args = const <String>[],
    this.extensions = const <String>[],
    this.enabled = true,
  });

  factory ConfigLspServerDto.fromJson(Map<String, dynamic> json) {
    final List<String> parsedArgs = (json['args'] as List<dynamic>?)
            ?.whereType<String>()
            .toList(growable: false) ??
        const <String>[];
    final List<String> parsedExts = (json['extensions'] as List<dynamic>?)
            ?.whereType<String>()
            .toList(growable: false) ??
        const <String>[];
    return ConfigLspServerDto(
      id: (json['id'] as String?) ?? '',
      command: (json['command'] as String?) ?? '',
      args: parsedArgs,
      extensions: parsedExts,
      enabled: (json['enabled'] as bool?) ?? true,
    );
  }

  final String id;
  final String command;
  final List<String> args;
  final List<String> extensions;
  final bool enabled;

  /// Formatted command invocation preview (`command + args`).
  String get commandLine =>
      args.isEmpty ? command : '$command ${args.join(' ')}';

  /// Formatted file extension badges with leading dots (e.g. `[".rs"]`).
  List<String> get formattedExtensions => extensions
      .map((String ext) => ext.startsWith('.') ? ext : '.$ext')
      .toList(growable: false);

  ConfigLspServerDto copyWith({
    String? id,
    String? command,
    List<String>? args,
    List<String>? extensions,
    bool? enabled,
  }) {
    return ConfigLspServerDto(
      id: id ?? this.id,
      command: command ?? this.command,
      args: args ?? this.args,
      extensions: extensions ?? this.extensions,
      enabled: enabled ?? this.enabled,
    );
  }

  Map<String, dynamic> toJson() => <String, dynamic>{
        'id': id,
        'command': command,
        'args': args,
        'extensions': extensions,
        'enabled': enabled,
      };

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigLspServerDto &&
          runtimeType == other.runtimeType &&
          id == other.id &&
          command == other.command &&
          listEquals(args, other.args) &&
          listEquals(extensions, other.extensions) &&
          enabled == other.enabled;

  @override
  int get hashCode => Object.hash(
        id,
        command,
        Object.hashAll(args),
        Object.hashAll(extensions),
        enabled,
      );
}

/// Post-edit code formatter status entry projected from `[formatters]` (`L150.C.3`).
final class ConfigFormatterDto {
  const ConfigFormatterDto({
    required this.id,
    required this.command,
    this.args = const <String>[],
    this.extensions = const <String>[],
    this.enabled = true,
  });

  factory ConfigFormatterDto.fromJson(Map<String, dynamic> json) {
    final List<String> parsedArgs = (json['args'] as List<dynamic>?)
            ?.whereType<String>()
            .toList(growable: false) ??
        const <String>[];
    final List<String> parsedExts = (json['extensions'] as List<dynamic>?)
            ?.whereType<String>()
            .toList(growable: false) ??
        const <String>[];
    return ConfigFormatterDto(
      id: (json['id'] as String?) ?? '',
      command: (json['command'] as String?) ?? '',
      args: parsedArgs,
      extensions: parsedExts,
      enabled: (json['enabled'] as bool?) ?? true,
    );
  }

  final String id;
  final String command;
  final List<String> args;
  final List<String> extensions;
  final bool enabled;

  /// Human-readable command invocation preview (`command + args`).
  String get commandLine =>
      args.isEmpty ? command : '$command ${args.join(' ')}';

  /// Formatted file extension badges with leading dots (e.g. `[".rs"]`).
  List<String> get formattedExtensions => extensions
      .map((String ext) => ext.startsWith('.') ? ext : '.$ext')
      .toList(growable: false);

  ConfigFormatterDto copyWith({
    String? id,
    String? command,
    List<String>? args,
    List<String>? extensions,
    bool? enabled,
  }) {
    return ConfigFormatterDto(
      id: id ?? this.id,
      command: command ?? this.command,
      args: args ?? this.args,
      extensions: extensions ?? this.extensions,
      enabled: enabled ?? this.enabled,
    );
  }

  Map<String, dynamic> toJson() => <String, dynamic>{
        'id': id,
        'command': command,
        'args': args,
        'extensions': extensions,
        'enabled': enabled,
      };

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigFormatterDto &&
          runtimeType == other.runtimeType &&
          id == other.id &&
          command == other.command &&
          listEquals(args, other.args) &&
          listEquals(extensions, other.extensions) &&
          enabled == other.enabled;

  @override
  int get hashCode => Object.hash(
        id,
        command,
        Object.hashAll(args),
        Object.hashAll(extensions),
        enabled,
      );
}
