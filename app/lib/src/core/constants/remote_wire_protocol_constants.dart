/// Wire-protocol thinking-budget sentinels defined by external provider APIs
/// (Anthropic Messages API and Gemini `thinkingConfig`).
abstract final class RemoteWireProtocolConstants {
  /// Minimum `budget_tokens` accepted by the Anthropic extended thinking API.
  static const int anthropicMinThinkingBudgetTokens = 1024;

  /// Default `budget_tokens` sent to Anthropic when thinking is enabled without an explicit budget.
  static const int anthropicDefaultThinkingBudgetTokens = 2048;

  /// Gemini `thinkingBudget` sentinel that disables thinking on supported models.
  static const int geminiDisabledThinkingBudget = 0;

  /// Gemini `thinkingBudget` sentinel requesting dynamic model-managed thinking.
  static const int geminiDynamicThinkingBudget = -1;
}
