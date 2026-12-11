import 'dart:convert';
import 'dart:io';

import '../constants/scenario_constants.dart';
import '../models/scripted_scenario.dart';

/// Utility to load and parse scenario fixture JSON files.
abstract final class FixtureLoader {
  static const List<String> allFixtureFiles = <String>[
    ScenarioConstants.basicChatFile,
    ScenarioConstants.toolCallWeatherFile,
    ScenarioConstants.toolApprovalPromptFile,
    ScenarioConstants.reasoningThinkFile,
    ScenarioConstants.branchingTreeFile,
    ScenarioConstants.errorBadRequestFile,
    ScenarioConstants.errorRateLimitFile,
    ScenarioConstants.errorConnectionDropFile,
    ScenarioConstants.emptyStateFile,
    ScenarioConstants.cancellationStormFile,
    ScenarioConstants.longTokenRunFile,
    ScenarioConstants.rtlLongWordsFile,
    ScenarioConstants.promptInjectionFile,
    ScenarioConstants.malformedSseFile,
    ScenarioConstants.offlineModelManagerFile,
    ScenarioConstants.e2eWebviewSandboxObserverLoopFile,
    ScenarioConstants.e2eMultiAgentRunsAndFairnessFile,
  ];

  /// Loads a [ScriptedScenario] from a JSON string.
  static ScriptedScenario fromJsonString(String jsonContent) {
    final dynamic decoded = jsonDecode(jsonContent);
    return ScriptedScenario.fromJson(decoded as Map<String, dynamic>);
  }

  /// Loads a [ScriptedScenario] from a local file path.
  static ScriptedScenario fromFile(String filePath) {
    final file = File(filePath);
    if (!file.existsSync()) {
      throw FileSystemException('Fixture file not found', filePath);
    }
    final content = file.readAsStringSync();
    return fromJsonString(content);
  }

  /// Resolves the default path for a fixture file.
  static String resolveFixturePath(String fileName) {
    const candidates = <String>[
      'integration_test/fixtures',
      'app/integration_test/fixtures',
    ];
    for (final dir in candidates) {
      final path = '$dir/$fileName';
      if (File(path).existsSync()) return path;
    }
    return '${ScenarioConstants.fixtureDirectory}/$fileName';
  }

  /// Loads all standard scenario fixtures.
  static List<ScriptedScenario> loadAllScenarios() {
    final scenarios = <ScriptedScenario>[];
    for (final fileName in allFixtureFiles) {
      final path = resolveFixturePath(fileName);
      scenarios.add(fromFile(path));
    }
    return scenarios;
  }
}
