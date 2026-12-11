import '../constants/scenario_constants.dart';

/// Represents an individual scripted event in a playback sequence.
class ScenarioEvent {
  final String type;
  final String? text;
  final String? reasoningChunk;
  final String? toolId;
  final String? toolName;
  final String? toolArguments;
  final String? toolResult;
  final int? durationMs;
  final String? approvalId;
  final String? finishReason;
  final String? errorMessage;
  final int? delayMs;
  final double? tokensPerSecond;
  final double? ttftMs;

  const ScenarioEvent({
    required this.type,
    this.text,
    this.reasoningChunk,
    this.toolId,
    this.toolName,
    this.toolArguments,
    this.toolResult,
    this.durationMs,
    this.approvalId,
    this.finishReason,
    this.errorMessage,
    this.delayMs,
    this.tokensPerSecond,
    this.ttftMs,
  });

  factory ScenarioEvent.fromJson(Map<String, dynamic> json) {
    return ScenarioEvent(
      type: json['type'] as String? ?? ScenarioConstants.eventDelta,
      text: json['text'] as String?,
      reasoningChunk: json['reasoning_chunk'] as String?,
      toolId: json['tool_id'] as String?,
      toolName: json['tool_name'] as String?,
      toolArguments: json['tool_arguments'] as String?,
      toolResult: json['tool_result'] as String?,
      durationMs: json['duration_ms'] as int?,
      approvalId: json['approval_id'] as String?,
      finishReason: json['finish_reason'] as String?,
      errorMessage: json['error_message'] as String?,
      delayMs: json['delay_ms'] as int?,
      tokensPerSecond: (json['tokens_per_second'] as num?)?.toDouble(),
      ttftMs: (json['ttft_ms'] as num?)?.toDouble(),
    );
  }

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'type': type,
      if (text != null) 'text': text,
      if (reasoningChunk != null) 'reasoning_chunk': reasoningChunk,
      if (toolId != null) 'tool_id': toolId,
      if (toolName != null) 'tool_name': toolName,
      if (toolArguments != null) 'tool_arguments': toolArguments,
      if (toolResult != null) 'tool_result': toolResult,
      if (durationMs != null) 'duration_ms': durationMs,
      if (approvalId != null) 'approval_id': approvalId,
      if (finishReason != null) 'finish_reason': finishReason,
      if (errorMessage != null) 'error_message': errorMessage,
      if (delayMs != null) 'delay_ms': delayMs,
      if (tokensPerSecond != null) 'tokens_per_second': tokensPerSecond,
      if (ttftMs != null) 'ttft_ms': ttftMs,
    };
  }
}
