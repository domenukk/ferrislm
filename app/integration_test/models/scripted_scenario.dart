import '../constants/scenario_constants.dart';
import 'checkpoint_model.dart';
import 'scenario_event.dart';

/// Single conversational turn containing input and scripted stream events.
class ScenarioTurn {
  final String promptText;
  final List<String> attachments;
  final List<ScenarioEvent> events;
  final int stepDelayMs;

  const ScenarioTurn({
    required this.promptText,
    this.attachments = const <String>[],
    this.events = const <ScenarioEvent>[],
    this.stepDelayMs = 0,
  });

  factory ScenarioTurn.fromJson(Map<String, dynamic> json) {
    final rawEvents = json['events'] as List<dynamic>? ?? <dynamic>[];
    final events = rawEvents
        .map((e) => ScenarioEvent.fromJson(e as Map<String, dynamic>))
        .toList();

    final rawAtts = json['attachments'] as List<dynamic>? ?? <dynamic>[];
    final attachments = rawAtts.map((a) => a.toString()).toList();

    return ScenarioTurn(
      promptText: json['prompt_text'] as String? ?? '',
      attachments: attachments,
      events: events,
      stepDelayMs: json['step_delay_ms'] as int? ?? 0,
    );
  }

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'prompt_text': promptText,
      'attachments': attachments,
      'events': events.map((e) => e.toJson()).toList(),
      'step_delay_ms': stepDelayMs,
    };
  }
}

/// Declarative scripted scenario containing turns, events, and named checkpoints.
class ScriptedScenario {
  final String id;
  final String title;
  final String description;
  final String executionPath;
  final List<Map<String, dynamic>> initialConversations;
  final List<ScenarioTurn> turns;
  final List<ScenarioCheckpoint> checkpoints;

  const ScriptedScenario({
    required this.id,
    required this.title,
    required this.description,
    this.executionPath = ScenarioConstants.execMock,
    this.initialConversations = const <Map<String, dynamic>>[],
    this.turns = const <ScenarioTurn>[],
    this.checkpoints = const <ScenarioCheckpoint>[],
  });

  factory ScriptedScenario.fromJson(Map<String, dynamic> json) {
    final rawTurns = json['turns'] as List<dynamic>? ?? <dynamic>[];
    final turns = rawTurns
        .map((t) => ScenarioTurn.fromJson(t as Map<String, dynamic>))
        .toList();

    final rawCheckpoints = json['checkpoints'] as List<dynamic>? ?? <dynamic>[];
    final checkpoints = rawCheckpoints
        .map((c) => ScenarioCheckpoint.fromJson(c as Map<String, dynamic>))
        .toList();

    final rawConvs =
        json['initial_conversations'] as List<dynamic>? ?? <dynamic>[];
    final convs =
        rawConvs.map((c) => Map<String, dynamic>.from(c as Map)).toList();

    return ScriptedScenario(
      id: json['id'] as String? ?? 'scenario',
      title: json['title'] as String? ?? 'Scenario',
      description: json['description'] as String? ?? '',
      executionPath:
          json['execution_path'] as String? ?? ScenarioConstants.execMock,
      initialConversations: convs,
      turns: turns,
      checkpoints: checkpoints,
    );
  }

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'id': id,
      'title': title,
      'description': description,
      'execution_path': executionPath,
      'initial_conversations': initialConversations,
      'turns': turns.map((t) => t.toJson()).toList(),
      'checkpoints': checkpoints.map((c) => c.toJson()).toList(),
    };
  }
}
