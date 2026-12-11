/// Per-message model binding metadata (`L100.C.2`).
class MessageModelBinding {
  final String modelId;
  final String backend;
  final String reason;
  final int resolvedAtMs;

  const MessageModelBinding({
    required this.modelId,
    required this.backend,
    required this.reason,
    required this.resolvedAtMs,
  });
}
