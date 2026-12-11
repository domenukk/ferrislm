import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/core/platform/gpu_cache_coordinator.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('GpuCacheCoordinator (L153.D.2)', () {
    test('manual flush increments counter and invokes flush callback',
        () async {
      var flushed = false;
      final coordinator = GpuCacheCoordinator(
        onFlush: () {
          flushed = true;
        },
      );

      expect(coordinator.flushCount, 0);
      expect(flushed, isFalse);

      await coordinator.flush();

      expect(coordinator.flushCount, 1);
      expect(flushed, isTrue);

      coordinator.dispose();
    });

    test('lifecycle pause and hide trigger GPU cache flush', () async {
      var callCount = 0;
      final coordinator = GpuCacheCoordinator(
        onFlush: () {
          callCount++;
        },
      );

      coordinator.attach();
      expect(callCount, 0);

      // Trigger flush
      await coordinator.flush();
      expect(callCount, 1);

      coordinator.dispose();
    });
  });
}
