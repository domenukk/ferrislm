import 'package:flutter_test/flutter_test.dart';

import '../../integration_test/constants/scenario_constants.dart';
import '../../integration_test/fixtures/fixture_loader.dart';
import '../../integration_test/models/scenario_event.dart';
import '../../integration_test/models/scripted_scenario.dart';

void main() {
  group('L19.11 Scripted-Response Fixtures Tests', () {
    test('test_scenario_fixtures_parse_and_cover_all_event_variants', () {
      final scenarios = FixtureLoader.loadAllScenarios();
      expect(scenarios.isNotEmpty, isTrue);
      expect(
        scenarios.length,
        equals(FixtureLoader.allFixtureFiles.length),
        reason: 'Every fixture file in allFixtureFiles must be loaded',
      );

      final observedEventTypes = <String>{};
      final observedFinishReasons = <String>{};

      for (final scenario in scenarios) {
        expect(scenario.id.isNotEmpty, isTrue);
        expect(scenario.title.isNotEmpty, isTrue);
        expect(scenario.description.isNotEmpty, isTrue);

        for (final turn in scenario.turns) {
          for (final event in turn.events) {
            observedEventTypes.add(event.type);
            if (event.finishReason != null) {
              observedFinishReasons.add(event.finishReason!);
            }
          }
        }

        // Test JSON round-trip serialization
        final jsonMap = scenario.toJson();
        final roundTripped = ScriptedScenario.fromJson(jsonMap);
        expect(roundTripped.id, equals(scenario.id));
        expect(roundTripped.title, equals(scenario.title));
        expect(roundTripped.turns.length, equals(scenario.turns.length));
        expect(
          roundTripped.checkpoints.length,
          equals(scenario.checkpoints.length),
        );
      }

      // Assert all required event variants are covered across scenarios
      const requiredEventTypes = <String>{
        ScenarioConstants.eventDelta,
        ScenarioConstants.eventReasoning,
        ScenarioConstants.eventToolCall,
        ScenarioConstants.eventToolResult,
        ScenarioConstants.eventApprovalRequest,
        ScenarioConstants.eventDone,
        ScenarioConstants.eventError,
      };

      for (final requiredType in requiredEventTypes) {
        expect(
          observedEventTypes.contains(requiredType),
          isTrue,
          reason: 'Event variant "$requiredType" must be covered by fixtures',
        );
      }

      expect(
        observedFinishReasons.contains(ScenarioConstants.finishReasonStop),
        isTrue,
      );
    });

    test('ScenarioEvent serialization preserves all fields', () {
      const event = ScenarioEvent(
        type: ScenarioConstants.eventToolResult,
        toolId: 'tool_123',
        toolName: ScenarioConstants.toolWeather,
        toolArguments: '{"city":"Berlin"}',
        toolResult: '{"temp": 15}',
        durationMs: 45,
        tokensPerSecond: 32.5,
        ttftMs: 120.0,
      );

      final json = event.toJson();
      final restored = ScenarioEvent.fromJson(json);

      expect(restored.type, equals(ScenarioConstants.eventToolResult));
      expect(restored.toolId, equals('tool_123'));
      expect(restored.toolName, equals(ScenarioConstants.toolWeather));
      expect(restored.durationMs, equals(45));
      expect(restored.tokensPerSecond, equals(32.5));
      expect(restored.ttftMs, equals(120.0));
    });
  });
}
