/// Application-wide operational and configuration constants.
abstract final class AppConstants {
  /// Default context length limit in tokens.
  static const int defaultMaxContextLength = 32768;

  /// Full model architecture maximum context length (128K tokens).
  static const int fullModelMaxContextLength = 131072;

  /// Supported user-selectable context window sizes.
  static const List<int> supportedContextLengths = <int>[
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
  ];

  /// Default maximum tokens per turn generation.
  static const int defaultMaxTurnTokens = 2048;

  /// Maximum generation token cap for ephemeral `/btw` side questions.
  static const int ephemeralBtwMaxTokens = 256;

  /// Default snapshot interval in turns.
  static const int defaultSnapshotIntervalTurns = 5;

  /// Default maximum conversations kept in the local store.
  static const int defaultMaxConversations = 100;

  /// Maximum attachment size in bytes (10 MB).
  static const int maxAttachmentBytes = 10 * 1024 * 1024;

  /// Default estimated token cost for an image attachment (`~256 tok`, `L93.C.1`).
  static const int defaultImageAttachmentTokens = 256;

  /// Default estimated token cost for an audio recording attachment (`~128 tok`, `L93.C.1`).
  static const int defaultAudioAttachmentTokens = 128;

  /// Default estimated token cost for a video attachment (`~512 tok`, `L93.C.1`).
  static const int defaultVideoAttachmentTokens = 512;

  /// Approximate byte rate per second for 16 kHz 16-bit mono audio (32,000 bytes/sec).
  static const int audioBytesPerSecondApprox = 32000;

  /// Approximate tokens per second for audio downsampling (25 tok/sec).
  static const int audioTokensPerSecondApprox = 25;

  /// Approximate characters per token for document attachment token budgeting.
  static const int documentBytesPerTokenApprox = 4;

  /// Context budget threshold percentage for amber warning (70%).
  static const double budgetAmberThresholdRatio = 0.70;

  /// Context budget threshold percentage for red alert (90%).
  static const double budgetRedThresholdRatio = 0.90;

  /// UI flush interval in milliseconds.
  static const int uiFlushMs = 16;

  /// Default stream timer interval for live token rate updates in milliseconds.
  static const int statsUpdateIntervalMs = 250;

  /// Minimum scroll offset delta to show the "jump to latest" pill.
  static const double scrollThresholdJumpButton = 32.0;

  /// Live typing caret pulse animation duration in milliseconds.
  static const int caretBlinkPeriodMs = 600;

  /// Default page size for conversation pagination.
  static const int defaultPageSize = 25;

  /// Tool execution default mock duration in milliseconds.
  static const int toolDefaultDurationMs = 1200;

  /// Default local loopback host string.
  static const String localHostDefault = '127.0.0.1';

  /// Default local port number.
  static const int localPortDefault = 8080;

  /// Path to FerrisLM official brand icon PNG.
  static const String brandIconAsset = 'assets/brand/ferrislm-icon.png';

  /// Path to FerrisLM official horizontal logo banner PNG.
  static const String brandLogoAsset = 'assets/brand/ferrislm-logo.png';

  /// Path to FerrisLM official vector icon SVG.
  static const String brandIconSvgAsset = 'assets/brand/ferrislm-icon.svg';

  /// Path to FerrisLM official vector logo SVG.
  static const String brandLogoSvgAsset = 'assets/brand/ferrislm-logo.svg';

  /// Hard upper bound (in milliseconds) for the initial startup loading screen
  /// so cold start never blocks the UI shell for an overly long time.
  static const int startupMaxSplashDurationMs = 2500;

  /// Progress fraction for the initial runtime binding stage.
  static const double startupProgressInitializingRuntime = 0.35;

  /// Progress fraction for the local store and workspace open stage.
  static const double startupProgressOpeningWorkspace = 0.75;

  /// Progress fraction when startup initialization has completed.
  static const double startupProgressReady = 1.0;

  /// Default per-chunk / heartbeat SSE inactivity timeout in milliseconds (90s)
  /// so slow-internet connections never fail on a fixed total request wall-clock timeout.
  static const int defaultSseInactivityTimeoutMs = 90000;

  /// Default initial exponential backoff delay in milliseconds when an SSE stream drops mid-turn.
  static const int defaultSseInitialReconnectDelayMs = 150;

  /// Default maximum exponential backoff delay in milliseconds when reconnecting an SSE stream.
  static const int defaultSseMaxReconnectDelayMs = 8000;

  /// Default maximum automatic SSE reconnection attempts per stall/drop on slow internet.
  static const int defaultSseMaxReconnectAttempts = 4;

  /// Standard SSE `Last-Event-ID` header for resuming dropped streams without re-prefill.
  static const String headerLastEventId = 'last-event-id';

  /// Flm session affinity header (`x-flm-session`).
  static const String headerFlmSession = 'x-flm-session';

  /// Flm completion stream identifier header (`x-flm-completion-id`).
  static const String headerFlmCompletionId = 'x-flm-completion-id';

  /// Flm explicit stream resumption completion identifier header (`x-flm-resume-completion-id`).
  static const String headerFlmResumeCompletionId =
      'x-flm-resume-completion-id';

  /// SSE frame `id:` line prefix.
  static const String sseIdPrefix = 'id:';

  /// SSE frame `event:` line prefix.
  static const String sseEventPrefix = 'event:';

  /// SSE frame `retry:` line prefix.
  static const String sseRetryPrefix = 'retry:';

  /// SSE replay gap event name emitted when the server ring buffer rolled over.
  static const String sseEventReplayGap = 'flm.replay_gap';
}
