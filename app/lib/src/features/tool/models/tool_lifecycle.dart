/// Lifecycle states for an active or completed tool execution invocation.
enum ToolLifecycleState {
  /// Tool call is queued waiting for execution or approval.
  queued,

  /// Tool call is currently running with an active timer.
  running,

  /// Tool call promoted to a background `AsyncTaskId` handle (`PendingAsync`, `L81.G`).
  pendingAsync,

  /// Tool call completed successfully with duration.
  done,

  /// Tool call was rejected, denied, or encountered an execution failure.
  failed;

  /// Whether the tool call is actively in flight.
  bool get isInFlight =>
      this == ToolLifecycleState.queued ||
      this == ToolLifecycleState.running ||
      this == ToolLifecycleState.pendingAsync;
}
