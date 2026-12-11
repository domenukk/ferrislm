import '../../../core/services/script_runner_service.dart';

/// Script families the workbench can execute, with the runners that apply to each.
enum ScriptKind {
  python(
    extensions: <String>['.py'],
    runners: <ScriptRunner>[
      ScriptRunner.embeddedPython,
      ScriptRunner.systemPython,
    ],
  ),
  shell(
    extensions: <String>['.sh'],
    runners: <ScriptRunner>[ScriptRunner.systemShell],
  );

  final List<String> extensions;
  final List<ScriptRunner> runners;

  const ScriptKind({required this.extensions, required this.runners});

  /// Returns the script kind for [fileName], or null when no runner can execute it.
  static ScriptKind? forFileName(String fileName) {
    final lower = fileName.toLowerCase();
    for (final kind in ScriptKind.values) {
      if (kind.extensions.any(lower.endsWith)) {
        return kind;
      }
    }
    return null;
  }
}

/// Presentation metadata for each [ScriptRunner].
extension ScriptRunnerPresentation on ScriptRunner {
  String get label => switch (this) {
        ScriptRunner.embeddedPython => 'Embedded Python',
        ScriptRunner.systemPython => 'System python3',
        ScriptRunner.systemShell => 'System sh',
      };

  String get description => switch (this) {
        ScriptRunner.embeddedPython =>
          'Sandboxed monty interpreter inside the agent runtime',
        ScriptRunner.systemPython => 'python3 binary found on PATH',
        ScriptRunner.systemShell => 'POSIX sh governed by the shell policy',
      };

  /// Whether [caps] reports this runner as usable, plus the reason when it is not.
  ({bool available, String? reason}) availability(ScriptRunnerCaps caps) =>
      switch (this) {
        ScriptRunner.embeddedPython => (
            available: caps.embeddedPython,
            reason: caps.embeddedPythonReason,
          ),
        ScriptRunner.systemPython => (
            available: caps.systemPython != null,
            reason: caps.systemPythonReason,
          ),
        ScriptRunner.systemShell => (
            available: caps.systemShell,
            reason: caps.systemShellReason,
          ),
      };
}
