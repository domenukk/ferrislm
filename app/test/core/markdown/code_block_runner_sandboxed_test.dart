import 'dart:io';

import 'package:ferrislm_app/src/core/markdown/code_block_runner.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeBaseScriptRunnerService implements ScriptRunnerService {
  @override
  Future<ScriptRunnerCaps> capabilities() async => throw UnimplementedError();

  @override
  Stream<ScriptRunEvent> runScript(RunScriptRequest req) =>
      throw UnimplementedError();

  @override
  Future<bool> cancelScriptRun() async => false;

  @override
  Future<void> startScheduler() async => throw UnimplementedError();

  @override
  Future<List<ScheduledScriptTask>> listScheduledTasks() async =>
      throw UnimplementedError();

  @override
  Future<ScheduledScriptTask> scheduleScriptTask(
    ScheduleScriptRequest req,
  ) async =>
      throw UnimplementedError();

  @override
  Future<bool> cancelScheduledTask(String taskId) async =>
      throw UnimplementedError();

  @override
  Future<ScheduledScriptTask> removeScheduledTask(String taskId) async =>
      throw UnimplementedError();

  @override
  Future<ScriptRunSummary> runScheduledTaskNow(String taskId) async =>
      throw UnimplementedError();
}

class _DuckSyncScriptRunner extends _FakeBaseScriptRunnerService
    implements SyncCodeBlockScriptRunner {
  @override
  CodeBlockExecutionResult runSync({
    required String language,
    required String code,
  }) {
    return CodeBlockExecutionResult(
      language,
      'sync-out:$language:$code',
      '',
      0,
      12,
    );
  }
}

class _DuckAsyncScriptRunner extends _FakeBaseScriptRunnerService
    implements AsyncCodeBlockScriptRunner {
  @override
  Future<CodeBlockExecutionResult> run({
    required String language,
    required String code,
  }) async {
    return CodeBlockExecutionResult(
      language,
      'async-out:$language:$code',
      '',
      0,
      34,
    );
  }
}

class _StreamingScriptRunner extends _FakeBaseScriptRunnerService {
  @override
  Stream<ScriptRunEvent> runScript(RunScriptRequest req) async* {
    yield const ScriptRunEvent.stdout(line: 'streamed output');
    yield const ScriptRunEvent.stderr(line: 'streamed warning');
    yield const ScriptRunEvent.returnValue(valueJson: '{"key": "val"}');
    yield ScriptRunEvent.exited(code: 0, durationMs: BigInt.from(25));
  }
}

class _DeniedScriptRunner extends _FakeBaseScriptRunnerService {
  @override
  Stream<ScriptRunEvent> runScript(RunScriptRequest req) async* {
    yield const ScriptRunEvent.denied(
      reason: 'Shell execution disabled by security policy',
    );
  }
}

class _EventUnavailableScriptRunner extends _FakeBaseScriptRunnerService {
  @override
  Stream<ScriptRunEvent> runScript(RunScriptRequest req) async* {
    yield const ScriptRunEvent.unavailable(
      runner: ScriptRunner.embeddedPython,
      reason: 'No python interpreter found in PATH',
    );
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('CodeBlockRunner Sandboxed Execution & Verification', () {
    test('code_block_runner.dart line count is strictly <= 400 lines', () {
      final file = File('lib/src/core/markdown/code_block_runner.dart');
      expect(file.existsSync(), isTrue,
          reason: 'code_block_runner.dart must exist');
      final lines = file.readAsLinesSync();
      expect(lines.length, lessThanOrEqualTo(400),
          reason:
              'code_block_runner.dart must be <= 400 lines, was ${lines.length}');
    });

    test('empty snippet returns exitCode 0 and (empty snippet)', () async {
      final syncRes = CodeBlockRunner.executeSnippet(
        language: 'python',
        code: '   \n  \t ',
      );
      expect(syncRes.exitCode, equals(0));
      expect(syncRes.stdout, equals(CodeBlockRunner.emptySnippetMessage));
      expect(syncRes.stderr, isEmpty);
      expect(syncRes.succeeded, isTrue);

      final asyncRes = await CodeBlockRunner.executeSnippetAsync(
        language: 'python',
        code: '',
      );
      expect(asyncRes.exitCode, equals(0));
      expect(asyncRes.stdout, equals(CodeBlockRunner.emptySnippetMessage));
      expect(asyncRes.stderr, isEmpty);
      expect(asyncRes.succeeded, isTrue);
    });

    test(
        'no fake regex interpretation for python or bash snippets without runner',
        () async {
      const pyCode = 'import sys\nprint(sys.version)\nprint(2 + 2)';
      const shCode = 'echo "hello from bash"';

      final syncRes = CodeBlockRunner.executeSnippet(
        language: 'python',
        code: pyCode,
      );
      expect(syncRes.exitCode,
          equals(CodeBlockRunner.executionUnavailableExitCode));
      expect(
          syncRes.stderr, equals(CodeBlockRunner.executionUnavailableMessage));
      expect(syncRes.stdout, isEmpty);
      expect(syncRes.stdout.contains('3.13.2'), isFalse);
      expect(syncRes.stdout.contains('4'), isFalse);
      expect(syncRes.succeeded, isFalse);

      final asyncRes = await CodeBlockRunner.executeSnippetAsync(
        language: 'sh',
        code: shCode,
      );
      expect(asyncRes.exitCode,
          equals(CodeBlockRunner.executionUnavailableExitCode));
      expect(
          asyncRes.stderr, equals(CodeBlockRunner.executionUnavailableMessage));
      expect(asyncRes.stdout, isEmpty);
      expect(asyncRes.stdout.contains('hello from bash'), isFalse);
      expect(asyncRes.succeeded, isFalse);
    });

    test(
        'UnavailableScriptRunnerService returns honest unavailable exit code 127',
        () async {
      const runner = UnavailableScriptRunnerService(
        ScriptRunnerUnavailableReason.demoMode,
      );

      final syncRes = CodeBlockRunner.executeSnippet(
        language: 'python',
        code: 'print("test")',
        scriptRunner: runner,
      );
      expect(syncRes.exitCode,
          equals(CodeBlockRunner.executionUnavailableExitCode));
      expect(
          syncRes.stderr, equals(CodeBlockRunner.executionUnavailableMessage));

      final asyncRes = await CodeBlockRunner.executeSnippetAsync(
        language: 'python',
        code: 'print("test")',
        scriptRunner: runner,
      );
      expect(asyncRes.exitCode,
          equals(CodeBlockRunner.executionUnavailableExitCode));
      expect(
          asyncRes.stderr, equals(CodeBlockRunner.executionUnavailableMessage));
    });

    test('executeSnippet delegates to runSync on duck-typed runner', () {
      final runner = _DuckSyncScriptRunner();
      final res = CodeBlockRunner.executeSnippet(
        language: 'python',
        code: 'x = 1',
        scriptRunner: runner,
      );
      expect(res.exitCode, equals(0));
      expect(res.stdout, equals('sync-out:python:x = 1'));
      expect(res.succeeded, isTrue);
    });

    test('executeSnippetAsync delegates to run on duck-typed runner', () async {
      final runner = _DuckAsyncScriptRunner();
      final res = await CodeBlockRunner.executeSnippetAsync(
        language: 'python',
        code: 'x = 2',
        scriptRunner: runner,
      );
      expect(res.exitCode, equals(0));
      expect(res.stdout, equals('async-out:python:x = 2'));
      expect(res.succeeded, isTrue);
    });

    test(
        'executeSnippetAsync delegates to runScript stream on ScriptRunnerService',
        () async {
      final runner = _StreamingScriptRunner();
      final res = await CodeBlockRunner.executeSnippetAsync(
        language: 'python',
        code: 'print("hello")',
        scriptRunner: runner,
      );
      expect(res.exitCode, equals(0));
      expect(res.stdout, equals('streamed output\n{"key": "val"}'));
      expect(res.stderr, equals('streamed warning'));
    });

    test(
        'executeSnippetAsync reports ScriptRunEvent.denied as exit code 1 with Denied prefix',
        () async {
      final runner = _DeniedScriptRunner();
      final res = await CodeBlockRunner.executeSnippetAsync(
        language: 'bash',
        code: 'rm -rf /',
        scriptRunner: runner,
      );
      expect(res.exitCode, equals(1));
      expect(res.succeeded, isFalse);
      expect(
        res.stderr,
        equals('Denied: Shell execution disabled by security policy'),
      );
    });

    test(
        'executeSnippetAsync reports ScriptRunEvent.unavailable as exit code 127',
        () async {
      final runner = _EventUnavailableScriptRunner();
      final res = await CodeBlockRunner.executeSnippetAsync(
        language: 'python',
        code: 'import os',
        scriptRunner: runner,
      );
      expect(res.exitCode, equals(127));
      expect(res.succeeded, isFalse);
      expect(
        res.stderr,
        equals('No python interpreter found in PATH'),
      );
    });

    test(
        'executeSnippetAsync returns unavailable exit code 127 for language without runner backend',
        () async {
      final runner = _StreamingScriptRunner();
      final res = await CodeBlockRunner.executeSnippetAsync(
        language: 'rust',
        code: 'fn main() { println!("hi"); }',
        scriptRunner: runner,
      );
      expect(
          res.exitCode, equals(CodeBlockRunner.executionUnavailableExitCode));
      expect(res.succeeded, isFalse);
      expect(
        res.stderr,
        equals(CodeBlockRunner.executionUnavailableMessage),
      );
    });

    test('isRunnableLanguage and normalizeLanguage classify supported runtimes',
        () {
      expect(CodeBlockRunner.isRunnableLanguage('python'), isTrue);
      expect(CodeBlockRunner.isRunnableLanguage('python3'), isTrue);
      expect(CodeBlockRunner.isRunnableLanguage('py'), isTrue);
      expect(CodeBlockRunner.isRunnableLanguage('sh'), isTrue);
      expect(CodeBlockRunner.isRunnableLanguage('bash'), isTrue);
      expect(CodeBlockRunner.isRunnableLanguage('zsh'), isTrue);
      expect(CodeBlockRunner.isRunnableLanguage('rust'), isTrue);
      expect(CodeBlockRunner.isRunnableLanguage('rs'), isTrue);
      expect(CodeBlockRunner.isRunnableLanguage('dart'), isTrue);
      expect(CodeBlockRunner.isRunnableLanguage('js'), isTrue);
      expect(CodeBlockRunner.isRunnableLanguage('typescript'), isTrue);
      expect(CodeBlockRunner.isRunnableLanguage('json'), isFalse);
      expect(CodeBlockRunner.isRunnableLanguage('yaml'), isFalse);
      expect(CodeBlockRunner.isRunnableLanguage('xml'), isFalse);

      expect(CodeBlockRunner.normalizeLanguage('Python'), equals('python'));
      expect(CodeBlockRunner.normalizeLanguage('main.py'), equals('python'));
      expect(CodeBlockRunner.normalizeLanguage('lib.rs'), equals('rust'));
      expect(CodeBlockRunner.normalizeLanguage('run.sh'), equals('sh'));
      expect(CodeBlockRunner.normalizeLanguage('app.dart'), equals('dart'));
    });

    test('deriveWorkspaceScriptPath infers filenames appropriately', () {
      expect(
        CodeBlockRunner.deriveWorkspaceScriptPath(
          language: 'python',
          code: 'def compute_primes(n): pass',
        ),
        equals('scripts/compute_primes.py'),
      );
      expect(
        CodeBlockRunner.deriveWorkspaceScriptPath(
          language: 'rust',
          code: 'fn evaluate_metrics() {}',
        ),
        equals('scripts/evaluate_metrics.rs'),
      );
      expect(
        CodeBlockRunner.deriveWorkspaceScriptPath(
          language: 'python',
          code: '# unnamed script',
        ),
        equals('scripts/agent_script.py'),
      );
    });

    test(
        'SandboxScriptRunnerService evaluates Rust println! snippets and TerminalWorkspaceCommandRunner reports cargo/rustc unavailable in sandboxed shell',
        () {
      final sandboxRunner = SandboxScriptRunnerService();
      final res = CodeBlockRunner.executeSnippet(
        language: 'rust',
        code: 'fn main() {\n  println!("Hello from Rust 2024!");\n}',
        scriptRunner: sandboxRunner,
      );
      expect(res.exitCode, equals(0));
      expect(res.stdout, equals('Hello from Rust 2024!'));

      final versionRes = TerminalWorkspaceCommandRunner.executeCodeBlockSnippet(
        rawCommand: 'rustc --version',
      );
      expect(versionRes.exitCode, equals(kExitCodeBackendUnavailable));
      expect(versionRes.isBackendUnavailable, isTrue);
      expect(
        versionRes.stderr,
        contains('TerminalBackendUnavailableError [ffi_uninitialized]'),
      );

      final cargoRes = TerminalWorkspaceCommandRunner.executeCodeBlockSnippet(
        rawCommand: 'cargo new demo_crate && cargo check',
      );
      expect(cargoRes.exitCode, equals(kExitCodeBackendUnavailable));
      expect(cargoRes.isBackendUnavailable, isTrue);
      expect(
        cargoRes.stderr,
        contains('TerminalBackendUnavailableError [ffi_uninitialized]'),
      );
    });
  });
}
