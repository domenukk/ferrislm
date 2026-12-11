import '../../../rust/api/config.dart' as frb_config;
import '../../composer/models/slash_command_descriptors_generated.dart';
import '../data/toml_config_mutator_helpers.dart';

/// Strongly-typed execution mode matching Rust `SessionExecutionMode`.
enum SessionExecutionMode {
  standard('standard'),
  anonymous('anonymous'),
  yolo('yolo'),
  planReadOnly('plan_read_only');

  const SessionExecutionMode(this.id);

  /// Machine identifier matching Rust SSOT.
  final String id;

  /// Canonical metadata descriptor mirrored from the Rust backend SSOT.
  CanonicalSessionModeDescriptor get descriptor =>
      GeneratedSessionModes.all.firstWhere((d) => d.id == id);

  /// Human-readable title displayed in settings and menus.
  String get displayName => switch (this) {
        SessionExecutionMode.standard => 'Standard',
        SessionExecutionMode.anonymous => 'Anonymous',
        SessionExecutionMode.yolo => 'Auto-Approve',
        SessionExecutionMode.planReadOnly => 'Plan (Read-Only)',
      };

  /// Concise single-line description of the mode for menus and settings.
  String get description => switch (this) {
        SessionExecutionMode.standard => 'Ask before risky tools',
        SessionExecutionMode.anonymous => "Don't save chat history",
        SessionExecutionMode.yolo => 'Run tools automatically',
        SessionExecutionMode.planReadOnly => 'Read-only, no edits',
      };

  static SessionExecutionMode fromString(String val) {
    switch (val.toLowerCase()) {
      case 'anonymous':
        return SessionExecutionMode.anonymous;
      case 'yolo':
      case 'auto_approve':
      case 'auto-approve':
        return SessionExecutionMode.yolo;
      case 'plan_read_only':
      case 'planreadonly':
        return SessionExecutionMode.planReadOnly;
      default:
        return SessionExecutionMode.standard;
    }
  }
}

/// Strongly-typed policy decision matching Rust `flm_agent::Decision` (`approve`, `ask_user`, `deny`).
enum PolicyDecisionOption {
  approve(wireName: 'approve', displayName: 'Approve'),
  askUser(wireName: 'ask_user', displayName: 'Ask User'),
  deny(wireName: 'deny', displayName: 'Deny');

  final String wireName;
  final String displayName;

  const PolicyDecisionOption({
    required this.wireName,
    required this.displayName,
  });

  static PolicyDecisionOption fromWireName(String wireName) {
    switch (wireName.trim().toLowerCase()) {
      case 'approve':
      case 'allow':
        return PolicyDecisionOption.approve;
      case 'deny':
      case 'block':
        return PolicyDecisionOption.deny;
      default:
        return PolicyDecisionOption.askUser;
    }
  }
}

/// Strongly-typed model for `agent.toml` configuration projected from Rust [`frb_config.ConfigOverviewDto`].
class AgentConfig {
  final int schemaVersion;
  final SessionExecutionMode defaultMode;
  final bool confirmYoloActivation;
  final String appLocalRoot;
  final bool allowAppLocalWritesInStandard;
  final bool strictRamOnlyInAnonymous;
  final List<String> allowlistFiles;
  final List<String> allowlistDirectories;
  final List<String> denylistPaths;
  final bool shellEnabledOnDesktop;
  final List<String> shellCommandPatterns;
  final List<String> shellDenyPatterns;
  final List<String> shellExactCommands;
  final bool allowLanAccess;
  final List<String> networkAllowedDomains;
  final List<String> networkBlockedDomains;
  final int maxToolMemoryMb;
  final int maxPythonSuspensions;
  final int maxTraversalEntries;
  final Map<String, PolicyDecisionOption> classDecisions;
  final Map<String, PolicyDecisionOption> toolOverrides;

  static const Map<String, PolicyDecisionOption> defaultClassDecisions =
      <String, PolicyDecisionOption>{
    'pure': PolicyDecisionOption.approve,
    'read_local': PolicyDecisionOption.approve,
    'write_local': PolicyDecisionOption.askUser,
    'network': PolicyDecisionOption.askUser,
    'dangerous': PolicyDecisionOption.askUser,
  };

  static const Map<String, PolicyDecisionOption> defaultToolOverrides =
      <String, PolicyDecisionOption>{
    'python': PolicyDecisionOption.approve,
    'list_dir': PolicyDecisionOption.approve,
    'read_file': PolicyDecisionOption.approve,
    'write_file': PolicyDecisionOption.askUser,
    'web_fetch': PolicyDecisionOption.askUser,
    'web_search': PolicyDecisionOption.askUser,
    'shell': PolicyDecisionOption.askUser,
  };

  /// Canonical `[ext]` table name storing orthogonal per-session privacy flags.
  static const String extTomlSection = 'ext';

  /// Canonical `[ext]` key synced 1:1 with Rust's orthogonal ephemeral-session flag.
  static const String sessionEphemeralExtKey = 'session.ephemeral';

  /// Quoted `[ext]` key used in TOML document entries (`"session.ephemeral"`).
  static const String sessionEphemeralQuotedTomlKey = '"session.ephemeral"';

  /// Wire string value written when ephemeral privacy mode is enabled.
  static const String sessionEphemeralTrueWire = 'true';

  /// Quoted TOML string literal written for `[ext]."session.ephemeral"`.
  static const String sessionEphemeralTrueLiteral = '"true"';

  /// Reads whether `[ext]` sets `session.ephemeral = "true"` in [tomlText].
  static bool parseSessionEphemeralFromToml(String tomlText) {
    final Map<String, String> extMap = TomlConfigTextHelpers.extractSectionMap(
      tomlText,
      extTomlSection,
    );
    for (final MapEntry<String, String> entry in extMap.entries) {
      if (TomlConfigTextHelpers.stripQuotes(entry.key) ==
          sessionEphemeralExtKey) {
        final String cleanVal =
            TomlConfigTextHelpers.stripQuotes(entry.value).toLowerCase();
        return cleanVal == sessionEphemeralTrueWire;
      }
    }
    return false;
  }

  /// Reads whether `[ext]` sets `session.ephemeral = "true"` in [dto].
  static bool parseSessionEphemeralFromDto(frb_config.ConfigOverviewDto dto) {
    for (final frb_config.ConfigExtEntryDto entry in dto.extEntries) {
      if (entry.key == sessionEphemeralExtKey) {
        final String cleanVal =
            TomlConfigTextHelpers.stripQuotes(entry.valueDisplay).toLowerCase();
        return cleanVal == sessionEphemeralTrueWire;
      }
    }
    return parseSessionEphemeralFromToml(dto.tomlText);
  }

  /// Upserts (`"true"`) or removes `[ext]."session.ephemeral"` inside [tomlText].
  static String updateSessionEphemeralInToml(String tomlText, bool ephemeral) {
    final String clearedBare = TomlConfigTextHelpers.upsertSectionKey(
      tomlText,
      extTomlSection,
      sessionEphemeralExtKey,
      null,
    );
    return TomlConfigTextHelpers.upsertSectionKey(
      clearedBare,
      extTomlSection,
      sessionEphemeralQuotedTomlKey,
      ephemeral ? sessionEphemeralTrueLiteral : null,
    );
  }

  /// Canonicalizes legacy tool keys (`file_read` -> `read_file`, `file_write` -> `write_file`,
  /// `http_fetch` -> `web_fetch`) to match Rust `PermissionsMatrixConfig::canonical_tool_key`.
  static String canonicalToolKey(String raw) {
    final String clean = raw.trim();
    switch (clean) {
      case 'file_read':
        return 'read_file';
      case 'file_write':
        return 'write_file';
      case 'http_fetch':
        return 'web_fetch';
      default:
        return clean;
    }
  }

  const AgentConfig({
    this.schemaVersion = 1,
    this.defaultMode = SessionExecutionMode.standard,
    this.confirmYoloActivation = true,
    this.appLocalRoot = '~/.local/share/flm/workspaces',
    this.allowAppLocalWritesInStandard = true,
    this.strictRamOnlyInAnonymous = true,
    this.allowlistFiles = const <String>[],
    this.allowlistDirectories = const <String>[],
    this.denylistPaths = const <String>[
      '~/.ssh',
      '~/.gnupg',
      '~/.aws',
      '~/.config/gcloud',
      '/etc',
    ],
    this.shellEnabledOnDesktop = true,
    this.shellCommandPatterns = const <String>[
      'ls *',
      'pwd',
      'git status*',
      'git diff*',
      'git log*',
      'cargo check*',
      'cargo test*',
    ],
    this.shellDenyPatterns = const <String>[
      'rm -rf /*',
      'mkfs*',
      'dd if=*',
      ':(){ :|:& };:',
    ],
    this.shellExactCommands = const <String>[],
    this.allowLanAccess = false,
    this.networkAllowedDomains = const <String>[],
    this.networkBlockedDomains = const <String>[
      'metadata.google.internal',
      'instance-data',
    ],
    this.maxToolMemoryMb = 64,
    this.maxPythonSuspensions = 64,
    this.maxTraversalEntries = 5000,
    this.classDecisions = defaultClassDecisions,
    this.toolOverrides = defaultToolOverrides,
  });

  /// Hydrates an [AgentConfig] directly from the canonical Rust [frb_config.ConfigOverviewDto] (`L147.A.2`).
  factory AgentConfig.fromOverviewDto(frb_config.ConfigOverviewDto dto) {
    final SessionExecutionMode mode = switch (dto.defaultSessionMode) {
      frb_config.ConfigSessionMode.standard => SessionExecutionMode.standard,
      frb_config.ConfigSessionMode.anonymous => SessionExecutionMode.anonymous,
      frb_config.ConfigSessionMode.yolo => SessionExecutionMode.yolo,
      frb_config.ConfigSessionMode.planReadOnly =>
        SessionExecutionMode.planReadOnly,
    };

    final Map<String, PolicyDecisionOption> classes =
        Map<String, PolicyDecisionOption>.from(defaultClassDecisions);
    for (final frb_config.ConfigPolicyDecisionEntryDto entry
        in dto.policy.classDecisions) {
      classes[entry.key] = PolicyDecisionOption.fromWireName(entry.decision);
    }

    final Map<String, PolicyDecisionOption> tools =
        Map<String, PolicyDecisionOption>.from(defaultToolOverrides);
    for (final frb_config.ConfigPolicyDecisionEntryDto entry
        in dto.policy.toolOverrides) {
      tools[canonicalToolKey(entry.key)] =
          PolicyDecisionOption.fromWireName(entry.decision);
    }

    final bool shellEnabled = dto.enabledTools
            .where((frb_config.ConfigToolEntryDto t) => t.name == 'shell')
            .map((frb_config.ConfigToolEntryDto t) => t.enabled)
            .firstOrNull ??
        true;

    return AgentConfig(
      defaultMode: mode,
      allowlistFiles: List<String>.unmodifiable(dto.policy.allowlistFiles),
      allowlistDirectories:
          List<String>.unmodifiable(dto.policy.allowlistDirectories),
      shellEnabledOnDesktop: shellEnabled,
      shellCommandPatterns: dto.shell.allowedCommands.isNotEmpty
          ? List<String>.unmodifiable(dto.shell.allowedCommands)
          : const <String>[
              'ls *',
              'pwd',
              'git status*',
              'git diff*',
              'git log*',
              'cargo check*',
              'cargo test*',
            ],
      shellDenyPatterns: dto.shell.deniedCommands.isNotEmpty
          ? List<String>.unmodifiable(dto.shell.deniedCommands)
          : const <String>[
              'rm -rf /*',
              'mkfs*',
              'dd if=*',
              ':(){ :|:& };:',
            ],
      allowLanAccess: dto.sandbox.allowLan,
      maxToolMemoryMb: dto.sandbox.maxToolMemoryMb.toInt(),
      maxPythonSuspensions: dto.sandbox.maxPythonSuspensions.toInt(),
      maxTraversalEntries: dto.sandbox.maxTraversalEntries.toInt(),
      classDecisions: Map<String, PolicyDecisionOption>.unmodifiable(classes),
      toolOverrides: Map<String, PolicyDecisionOption>.unmodifiable(tools),
    );
  }

  AgentConfig copyWith({
    int? schemaVersion,
    SessionExecutionMode? defaultMode,
    bool? confirmYoloActivation,
    String? appLocalRoot,
    bool? allowAppLocalWritesInStandard,
    bool? strictRamOnlyInAnonymous,
    List<String>? allowlistFiles,
    List<String>? allowlistDirectories,
    List<String>? denylistPaths,
    bool? shellEnabledOnDesktop,
    List<String>? shellCommandPatterns,
    List<String>? shellDenyPatterns,
    List<String>? shellExactCommands,
    bool? allowLanAccess,
    List<String>? networkAllowedDomains,
    List<String>? networkBlockedDomains,
    int? maxToolMemoryMb,
    int? maxPythonSuspensions,
    int? maxTraversalEntries,
    Map<String, PolicyDecisionOption>? classDecisions,
    Map<String, PolicyDecisionOption>? toolOverrides,
  }) {
    return AgentConfig(
      schemaVersion: schemaVersion ?? this.schemaVersion,
      defaultMode: defaultMode ?? this.defaultMode,
      confirmYoloActivation:
          confirmYoloActivation ?? this.confirmYoloActivation,
      appLocalRoot: appLocalRoot ?? this.appLocalRoot,
      allowAppLocalWritesInStandard:
          allowAppLocalWritesInStandard ?? this.allowAppLocalWritesInStandard,
      strictRamOnlyInAnonymous:
          strictRamOnlyInAnonymous ?? this.strictRamOnlyInAnonymous,
      allowlistFiles: allowlistFiles ?? this.allowlistFiles,
      allowlistDirectories: allowlistDirectories ?? this.allowlistDirectories,
      denylistPaths: denylistPaths ?? this.denylistPaths,
      shellEnabledOnDesktop:
          shellEnabledOnDesktop ?? this.shellEnabledOnDesktop,
      shellCommandPatterns: shellCommandPatterns ?? this.shellCommandPatterns,
      shellDenyPatterns: shellDenyPatterns ?? this.shellDenyPatterns,
      shellExactCommands: shellExactCommands ?? this.shellExactCommands,
      allowLanAccess: allowLanAccess ?? this.allowLanAccess,
      networkAllowedDomains:
          networkAllowedDomains ?? this.networkAllowedDomains,
      networkBlockedDomains:
          networkBlockedDomains ?? this.networkBlockedDomains,
      maxToolMemoryMb: maxToolMemoryMb ?? this.maxToolMemoryMb,
      maxPythonSuspensions: maxPythonSuspensions ?? this.maxPythonSuspensions,
      maxTraversalEntries: maxTraversalEntries ?? this.maxTraversalEntries,
      classDecisions: classDecisions ?? this.classDecisions,
      toolOverrides: toolOverrides ?? this.toolOverrides,
    );
  }
}
