/// Scenario fixture IDs, event tags, and file path constants.
abstract final class ScenarioConstants {
  // Fixture Directory
  static const String fixtureDirectory = 'integration_test/fixtures';

  // Scenario Identifiers
  static const String basicChatId = 'basic_chat';
  static const String toolCallWeatherId = 'tool_call_weather';
  static const String toolApprovalPromptId = 'tool_approval_prompt';
  static const String reasoningThinkId = 'reasoning_think';
  static const String branchingTreeId = 'branching_tree';
  static const String errorBadRequestId = 'error_bad_request';
  static const String errorRateLimitId = 'error_rate_limit';
  static const String errorConnectionDropId = 'error_connection_drop';
  static const String emptyStateId = 'empty_state';
  static const String cancellationStormId = 'cancellation_storm';
  static const String longTokenRunId = 'long_token_run';
  static const String rtlLongWordsId = 'rtl_long_words';
  static const String promptInjectionId = 'prompt_injection';
  static const String malformedSseId = 'malformed_sse';
  static const String offlineModelManagerId = 'offline_model_manager';
  static const String e2eWebviewSandboxObserverLoopId =
      'e2e_webview_sandbox_observer_loop';
  static const String e2eMultiAgentRunsAndFairnessId =
      'e2e_multi_agent_runs_and_fairness';

  // Fixture Filenames
  static const String basicChatFile = 'basic_chat.json';
  static const String toolCallWeatherFile = 'tool_call_weather.json';
  static const String toolApprovalPromptFile = 'tool_approval_prompt.json';
  static const String reasoningThinkFile = 'reasoning_think.json';
  static const String branchingTreeFile = 'branching_tree.json';
  static const String errorBadRequestFile = 'error_bad_request.json';
  static const String errorRateLimitFile = 'error_rate_limit.json';
  static const String errorConnectionDropFile = 'error_connection_drop.json';
  static const String emptyStateFile = 'empty_state.json';
  static const String cancellationStormFile = 'cancellation_storm.json';
  static const String longTokenRunFile = 'long_token_run.json';
  static const String rtlLongWordsFile = 'rtl_long_words.json';
  static const String promptInjectionFile = 'prompt_injection.json';
  static const String malformedSseFile = 'malformed_sse.json';
  static const String offlineModelManagerFile = 'offline_model_manager.json';
  static const String e2eWebviewSandboxObserverLoopFile =
      'e2e_webview_sandbox_observer_loop.json';
  static const String e2eMultiAgentRunsAndFairnessFile =
      'e2e_multi_agent_runs_and_fairness.json';

  // Event Types
  static const String eventDelta = 'delta';
  static const String eventReasoning = 'reasoning';
  static const String eventToolCall = 'tool_call';
  static const String eventToolResult = 'tool_result';
  static const String eventApprovalRequest = 'approval_request';
  static const String eventStats = 'stats';
  static const String eventDone = 'done';
  static const String eventError = 'error';

  // Finish Reasons
  static const String finishReasonStop = 'stop';
  static const String finishReasonLength = 'length';
  static const String finishReasonToolCalls = 'tool_calls';
  static const String finishReasonCancelled = 'cancelled';
  static const String finishReasonError = 'error';

  // Execution Paths
  static const String execGpuVulkan = 'gpu_vulkan';
  static const String execCpuReference = 'cpu_reference';
  static const String execRemote = 'remote';
  static const String execMock = 'mock';

  // Tool Identifiers
  static const String toolWeather = 'get_weather';
  static const String toolShell = 'shell_exec';
  static const String toolFileWrite = 'file_write';
  static const String toolHttpFetch = 'http_fetch';
}
