import 'dart:async';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/services/secure_token_storage.dart';
import '../../../rust/api/config.dart' as frb_config;
import 'browser_settings_config_gateway.dart';
import 'frb_settings_config_gateway.dart';
import 'settings_patch.dart';

export 'browser_settings_config_gateway.dart' show BrowserSettingsConfigGateway;
export 'frb_settings_config_gateway.dart' show FrbSettingsConfigGateway;
export 'settings_config_patches.dart';
export 'toml_config_mutator.dart' show TomlConfigMutator;

/// Boundary to the Rust-owned configuration store (`agent.toml`).
///
/// Reads return the canonical [frb_config.ConfigOverviewDto]; writes go through a typed
/// [SettingsPatch] and return the snapshot Rust produced after validating and persisting it.
/// Every failure is a [SettingsConfigError].
abstract interface class SettingsConfigGateway {
  /// Current resolved configuration.
  Future<frb_config.ConfigOverviewDto> snapshot();

  /// Applies one mutation and returns the resulting snapshot.
  Future<frb_config.ConfigOverviewDto> apply(SettingsPatch patch);

  /// Snapshots produced by any writer: this UI, the CLI, the agent or an external edit.
  Stream<frb_config.ConfigOverviewDto> updates();
}

/// Global provider for the Rust configuration gateway.
final settingsConfigGatewayProvider = Provider<SettingsConfigGateway>((ref) {
  if (kIsWeb) {
    final SecureTokenStorage tokenStorage =
        ref.watch(secureTokenStorageProvider);
    final BrowserSettingsConfigGateway gateway = BrowserSettingsConfigGateway(
      tokenStorage: tokenStorage,
    );
    ref.onDispose(gateway.dispose);
    return gateway;
  }
  return const FrbSettingsConfigGateway();
});
