/// Conversational participant role.
enum MessageRole {
  /// System instruction prompt.
  system,

  /// End-user prompt.
  user,

  /// Assistant model response.
  assistant,

  /// Tool execution feedback.
  tool;

  bool get isUser => this == MessageRole.user;
  bool get isAssistant => this == MessageRole.assistant;
  bool get isSystem => this == MessageRole.system;
  String get displayName => name[0].toUpperCase() + name.substring(1);
}
