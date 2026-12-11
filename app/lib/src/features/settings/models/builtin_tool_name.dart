import '../../composer/models/slash_command_descriptors_generated.dart';

/// Built-in tool identifiers the settings UI addresses by name.
///
/// Wire names mirror `flm_agent::names::TOOL_NAME_*`; `[tools].enabled_tools` in `agent.toml`
/// is keyed by these strings.
enum BuiltinToolName {
  fileRead('file_read'),
  fileWrite('file_write'),
  listDir('list_dir'),
  webSearch('web_search'),
  calculator('calculator'),
  shell('shell');

  const BuiltinToolName(this.wireName);

  /// Key used in `[tools].enabled_tools` and in `ConfigToolEntryDto.name`.
  final String wireName;

  /// Canonical descriptor mirrored from the Rust backend SSOT.
  CanonicalBuiltinToolDescriptor? get descriptor =>
      GeneratedBuiltinTools.tryResolve(wireName);

  /// Human-readable display name.
  String get displayName => descriptor?.displayName ?? wireName;

  /// Detailed description of the tool capability.
  String get description => descriptor?.description ?? '';

  /// Whether this tool is recommended by default for new agents.
  bool get isRecommended => descriptor?.isRecommended ?? false;

  /// All built-in tools recommended by default.
  static List<BuiltinToolName> get recommended =>
      values.where((t) => t.isRecommended).toList();
}
