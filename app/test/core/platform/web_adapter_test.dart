import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/platform/web_adapter.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('WebPlatformAdapter', () {
    test('Allows native local engine on desktop and WebGPU engine on web', () {
      const WebPlatformAdapter webAdapter = WebPlatformAdapter(
        detector: DefaultPlatformDetector(
          platformOverride: TargetPlatformType.web,
        ),
      );
      expect(webAdapter.allowsLocalEngine, isFalse);
      expect(webAdapter.allowsWebGpuEngine, isTrue);

      const WebPlatformAdapter desktopAdapter = WebPlatformAdapter(
        detector: DefaultPlatformDetector(
          platformOverride: TargetPlatformType.macos,
        ),
      );
      expect(desktopAdapter.allowsLocalEngine, isTrue);
      expect(desktopAdapter.allowsWebGpuEngine, isFalse);
    });

    test(
        'Throws UnsupportedError when attempting native Vulkan local backend on Web without WebGPU',
        () {
      const WebPlatformAdapter webAdapter = WebPlatformAdapter(
        detector: DefaultPlatformDetector(
          platformOverride: TargetPlatformType.web,
        ),
      );

      expect(
        () => webAdapter.validateBackendSelection(isRemote: false),
        throwsA(isA<UnsupportedError>()),
      );

      expect(
        () => webAdapter.validateBackendSelection(
          isRemote: false,
          isWebGpu: true,
        ),
        returnsNormally,
      );

      expect(
        () => webAdapter.validateBackendSelection(isRemote: true),
        returnsNormally,
      );
    });

    test('Validates endpoint URLs properly', () {
      const WebPlatformAdapter adapter = WebPlatformAdapter();
      expect(adapter.isValidRemoteEndpoint('https://api.flm.internal'), isTrue);
      expect(
        adapter.isValidRemoteEndpoint('wss://api.flm.internal/ws'),
        isTrue,
      );
      expect(adapter.isValidRemoteEndpoint('http://localhost:8080'), isTrue);
      expect(adapter.isValidRemoteEndpoint(''), isFalse);
      expect(adapter.isValidRemoteEndpoint('not-a-url'), isFalse);
    });
  });
}
