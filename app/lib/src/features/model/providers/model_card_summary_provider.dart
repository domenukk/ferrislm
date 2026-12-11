import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../rust/api/model.dart' as frb_hub;
import '../../../rust/frb_generated.dart' show isRealRustLibBridgeReady;

/// One-line description of a Hugging Face repository (`owner/name`), extracted in Rust from
/// its `README.md` model card. Resolves to `null` when offline, unavailable or card-less.
///
/// Results are cached for the app session; the card is fetched at most once per repository.
final FutureProviderFamily<String?, String> modelCardSummaryProvider =
    FutureProvider.family<String?, String>((Ref ref, String repoId) async {
  final String repo = repoId.trim();
  if (repo.isEmpty || !repo.contains('/') || !isRealRustLibBridgeReady) {
    return null;
  }
  try {
    return await frb_hub.fetchHubModelCardSummary(repoId: repo);
  } on Object catch (err) {
    debugPrint('[modelCardSummaryProvider] $repo: $err');
    return null;
  }
});
