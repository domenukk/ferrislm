import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/autoresume_policy.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';

/// Settings notifier whose `[session].autoresume` policy is fixed by the test.
///
/// The real [ConfigProjectionNotifier] only learns the policy from the first Rust config
/// snapshot, which never arrives in widget tests (the bridge is not initialised). This helper
/// seeds the policy directly so tests can exercise the resume ladder deterministically, and
/// [resolve] lets a test simulate the snapshot arriving after the chat notifier was created.
/// Token storage runs in volatile test mode so no platform channel is touched.
final class FixedAutoresumeSettingsNotifier extends ConfigProjectionNotifier {
  FixedAutoresumeSettingsNotifier({AutoresumePolicy? policy})
      : super(
          secureTokenStorage: KeystoreSecureTokenStorage(
            forceVolatileTestMode: true,
          ),
        ) {
    if (policy != null) {
      resolve(policy);
    }
  }

  /// Publishes [policy] as the projected autoresume policy.
  void resolve(AutoresumePolicy policy) {
    state = state.copyWith(autoresumePolicy: policy);
  }
}
