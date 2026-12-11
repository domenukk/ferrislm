import '../../../rust/api/mirror/errors.dart';

/// Why the Rust-owned configuration could not be read or written.
///
/// Surfaced verbatim in the Settings screen; never replaced by defaults.
sealed class SettingsConfigError implements Exception {
  const SettingsConfigError();

  /// Human-readable summary for the error card.
  String get message;
}

/// The Rust bridge is not available in this process, so there is no config store to talk to.
///
/// This is the documented state on web builds, where `RustLib` is never initialised.
final class ConfigStoreUnavailable extends SettingsConfigError {
  const ConfigStoreUnavailable({required this.reason});

  /// Platform-specific explanation.
  final String reason;

  @override
  String get message => 'Configuration store unavailable: $reason';
}

/// The Rust layer rejected the read or the patch with a typed [ChatError].
final class ConfigStoreFailure extends SettingsConfigError {
  const ConfigStoreFailure({required this.error});

  /// Underlying FFI error.
  final ChatError error;

  @override
  String get message => switch (error) {
        ChatError_Config(:final details) => 'Configuration error: $details',
        ChatError_InvalidArgument(:final reason) => 'Invalid value: $reason',
        ChatError_Io(:final details) => 'I/O error: $details',
        ChatError_Internal(:final details) => 'Internal error: $details',
        _ => 'Configuration request failed: $error',
      };
}

/// The snapshot carried a wire value the UI does not know.
///
/// Typically an `agent.toml` edited by hand with a misspelled enum value.
final class ConfigSnapshotInvalid extends SettingsConfigError {
  const ConfigSnapshotInvalid({required this.key, required this.value});

  /// Dotted configuration key.
  final String key;

  /// Offending wire value.
  final String value;

  @override
  String get message => 'Unknown value "$value" for $key in agent.toml';
}
