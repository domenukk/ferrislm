import 'dart:async';

import 'package:flutter_test/flutter_test.dart';

import 'helpers/mock_backend_service.dart';
import 'support/golden_comparator_stub.dart'
    if (dart.library.io) 'support/golden_comparator_io.dart';

/// Global Flutter test harness configuration that loads real shipping Roboto,
/// monospace, and MaterialIcons fonts before executing any widget tests.
Future<void> testExecutable(FutureOr<void> Function() testMain) async {
  TestWidgetsFlutterBinding.ensureInitialized();
  ensureDefaultTestBackendRegistered();
  await loadRealTestFonts();
  configurePlatformGoldenComparator();
  await testMain();
}
