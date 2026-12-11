import 'toml_config_mutator_helpers.dart';

const String _agentSection = 'agent';
const String _keyToolTimeoutSecs = 'tool_timeout_secs';

/// Effective execution scope for a tool across the main LLM agent (`[tools.enabled_tools]`)
/// and the embedded Monty Python sandbox (`[tools.python_enabled_tools]`).
enum ToolExecutionScopeMode {
  both(
    wireName: 'both',
    badgeLabel: 'Agent + Python',
    description:
        'Callable directly by the LLM agent and inside Python scripts.',
  ),
  agentOnly(
    wireName: 'agent_only',
    badgeLabel: 'Agent Only',
    description:
        'Callable directly by the LLM agent; hidden from Python scripts.',
  ),
  pythonOnly(
    wireName: 'python_only',
    badgeLabel: 'Python Only',
    description:
        'Hidden from top-level LLM tool schema; callable inside Python scripts (`tools.<name>`).',
  ),
  disabled(
    wireName: 'disabled',
    badgeLabel: 'Disabled',
    description: 'Disabled in both the main agent and the Python sandbox.',
  );

  const ToolExecutionScopeMode({
    required this.wireName,
    required this.badgeLabel,
    required this.description,
  });

  final String wireName;
  final String badgeLabel;
  final String description;

  bool get isAgentEnabled =>
      this == ToolExecutionScopeMode.both ||
      this == ToolExecutionScopeMode.agentOnly;

  bool get isPythonEnabled =>
      this == ToolExecutionScopeMode.both ||
      this == ToolExecutionScopeMode.pythonOnly;

  static ToolExecutionScopeMode fromFlags({
    required bool agentEnabled,
    required bool pythonEnabled,
  }) {
    return switch ((agentEnabled, pythonEnabled)) {
      (true, true) => ToolExecutionScopeMode.both,
      (true, false) => ToolExecutionScopeMode.agentOnly,
      (false, true) => ToolExecutionScopeMode.pythonOnly,
      (false, false) => ToolExecutionScopeMode.disabled,
    };
  }
}

/// Strongly-typed `[tools]` Python sandbox configuration (`python_enable_requests`,
/// `python_enable_vfs`, and `[tools.python_enabled_tools]`).
///
/// Mirrors `flm_config::mcp::ToolsConfig` and is protected by `AGENT_LOCKED_KEYS` (`tools.*`)
/// so the agent can never escalate its own tool or sandbox privileges via `config_set`.
class PythonToolsSandboxConfig {
  const PythonToolsSandboxConfig({
    this.pythonEnableRequests = true,
    this.pythonEnableVfs = true,
    this.pythonEnabledTools = const <String, bool>{},
    this.toolTimeoutSecs = 30,
  });

  /// Whether virtual `import requests` HTTP calls (`requests.get`, `post`, etc.) are enabled in Python.
  final bool pythonEnableRequests;

  /// Whether virtual `open`, `os.path.*`, and `replace_file_content` VFS calls are enabled in Python.
  final bool pythonEnableVfs;

  /// Explicit per-tool enable/disable overrides inside the Python sandbox (`[tools.python_enabled_tools]`).
  final Map<String, bool> pythonEnabledTools;

  /// Tool execution timeout in seconds (`[agent].tool_timeout_secs`).
  final int toolTimeoutSecs;

  /// Returns whether `toolName` is effectively enabled inside the Python sandbox.
  bool isPythonToolEnabled(String toolName, {required bool agentEnabled}) {
    if (toolName == 'python') {
      return false;
    }
    return pythonEnabledTools[toolName] ?? agentEnabled;
  }

  /// Resolves the dual-scope [`ToolExecutionScopeMode`] for `toolName`.
  ToolExecutionScopeMode scopeModeFor(
    String toolName, {
    required bool agentEnabled,
  }) {
    if (toolName == 'python') {
      return agentEnabled
          ? ToolExecutionScopeMode.agentOnly
          : ToolExecutionScopeMode.disabled;
    }
    final bool pyEnabled = isPythonToolEnabled(
      toolName,
      agentEnabled: agentEnabled,
    );
    return ToolExecutionScopeMode.fromFlags(
      agentEnabled: agentEnabled,
      pythonEnabled: pyEnabled,
    );
  }

  PythonToolsSandboxConfig copyWith({
    bool? pythonEnableRequests,
    bool? pythonEnableVfs,
    Map<String, bool>? pythonEnabledTools,
  }) {
    return PythonToolsSandboxConfig(
      pythonEnableRequests: pythonEnableRequests ?? this.pythonEnableRequests,
      pythonEnableVfs: pythonEnableVfs ?? this.pythonEnableVfs,
      pythonEnabledTools: pythonEnabledTools ?? this.pythonEnabledTools,
    );
  }

  /// Parses `[tools]`, `[agent]`, and `[tools.python_enabled_tools]` from `agent.toml` text.
  factory PythonToolsSandboxConfig.fromTomlText(String tomlText) {
    bool enableRequests = true;
    bool enableVfs = true;
    int toolTimeoutSecs = 30;
    final Map<String, bool> pyTools = <String, bool>{};

    String currentSection = '';
    for (final String rawLine in tomlText.split('\n')) {
      final String line = rawLine.trim();
      if (line.isEmpty || line.startsWith('#')) {
        continue;
      }
      if (line.startsWith('[') && line.endsWith(']')) {
        currentSection = line.substring(1, line.length - 1).trim();
        continue;
      }
      final int eqIdx = line.indexOf('=');
      if (eqIdx <= 0) {
        continue;
      }
      final String key = line
          .substring(0, eqIdx)
          .trim()
          .replaceAll('"', '')
          .replaceAll("'", '');
      final String valStr = line.substring(eqIdx + 1).trim();
      if (currentSection == 'agent' && key == 'tool_timeout_secs') {
        final int? parsed = int.tryParse(valStr);
        if (parsed != null) {
          toolTimeoutSecs = parsed;
        }
        continue;
      }
      final bool? boolVal = switch (valStr) {
        'true' => true,
        'false' => false,
        _ => null,
      };
      if (boolVal == null) {
        continue;
      }
      if (currentSection == 'tools') {
        if (key == 'python_enable_requests') {
          enableRequests = boolVal;
        } else if (key == 'python_enable_vfs') {
          enableVfs = boolVal;
        }
      } else if (currentSection == 'tools.python_enabled_tools') {
        pyTools[key] = boolVal;
      }
    }

    return PythonToolsSandboxConfig(
      pythonEnableRequests: enableRequests,
      pythonEnableVfs: enableVfs,
      pythonEnabledTools: pyTools,
      toolTimeoutSecs: toolTimeoutSecs,
    );
  }

  /// Applies this [`PythonToolsSandboxConfig`] onto `tomlText`.
  String applyToTomlText(String tomlText) {
    String result = tomlText;
    final List<String> lines = result.split('\n');
    final List<String> kept = <String>[];
    String currentSection = '';
    bool sawToolsSection = false;

    for (final String rawLine in lines) {
      final String trimmed = rawLine.trim();
      if (trimmed.startsWith('[') && trimmed.endsWith(']')) {
        currentSection = trimmed.substring(1, trimmed.length - 1).trim();
        if (currentSection == 'tools.python_enabled_tools') {
          continue;
        }
        if (currentSection == 'tools') {
          sawToolsSection = true;
          kept.add(rawLine);
          kept.add('python_enable_requests = $pythonEnableRequests');
          kept.add('python_enable_vfs = $pythonEnableVfs');
          continue;
        }
      }
      if (currentSection == 'tools.python_enabled_tools') {
        continue;
      }
      if (currentSection == 'tools') {
        final int eqIdx = trimmed.indexOf('=');
        if (eqIdx > 0) {
          final String k = trimmed.substring(0, eqIdx).trim();
          if (k == 'python_enable_requests' || k == 'python_enable_vfs') {
            continue;
          }
        }
      }
      kept.add(rawLine);
    }

    if (!sawToolsSection) {
      kept.add('');
      kept.add('[tools]');
      kept.add('python_enable_requests = $pythonEnableRequests');
      kept.add('python_enable_vfs = $pythonEnableVfs');
    }

    if (pythonEnabledTools.isNotEmpty) {
      final List<String> sortedKeys = pythonEnabledTools.keys.toList()..sort();
      kept.add('');
      kept.add('[tools.python_enabled_tools]');
      for (final String k in sortedKeys) {
        kept.add('$k = ${pythonEnabledTools[k]}');
      }
    }

    result = kept.join('\n');
    return TomlConfigTextHelpers.upsertSectionKey(
      result,
      _agentSection,
      _keyToolTimeoutSecs,
      '$toolTimeoutSecs',
    );
  }
}
