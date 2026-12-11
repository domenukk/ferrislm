import 'package:ferrislm_app/src/core/platform/desktop_lifecycle.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('DesktopLifecycleManager', () {
    test(
      'Initializes successfully when Vulkan 1.2 is supported on Desktop',
      () async {
        const DefaultPlatformDetector detector = DefaultPlatformDetector(
          platformOverride: TargetPlatformType.macos,
          vulkanStatusOverride: VulkanSupportStatus.supported,
        );

        final DesktopLifecycleManager manager = DesktopLifecycleManager(
          detector: detector,
        );
        expect(manager.state, equals(LocalBackendState.uninitialized));

        final DesktopVulkanDiagnostics diag = manager.checkDesktopVulkan();
        expect(diag.hasVulkanLoader, isTrue);
        expect(diag.hasVulkanDevice, isTrue);

        final bool initResult = await manager.initializeLocalBackend();
        expect(initResult, isTrue);
        expect(manager.state, equals(LocalBackendState.ready));

        await manager.shutdown();
        expect(manager.state, equals(LocalBackendState.stopped));
      },
    );

    test(
      'Fails cleanly when Vulkan is outdated or missing on Desktop',
      () async {
        const DefaultPlatformDetector outdatedDetector =
            DefaultPlatformDetector(
          platformOverride: TargetPlatformType.linux,
          vulkanStatusOverride: VulkanSupportStatus.outdated,
        );

        final DesktopLifecycleManager manager = DesktopLifecycleManager(
          detector: outdatedDetector,
        );
        final DesktopVulkanDiagnostics diag = manager.checkDesktopVulkan();
        expect(diag.hasVulkanDevice, isTrue);
        expect(diag.apiVersion, equals('1.1.0'));

        const DefaultPlatformDetector missingDetector = DefaultPlatformDetector(
          platformOverride: TargetPlatformType.linux,
          vulkanStatusOverride: VulkanSupportStatus.missing,
        );
        final DesktopLifecycleManager missingManager = DesktopLifecycleManager(
          detector: missingDetector,
        );
        final bool initResult = await missingManager.initializeLocalBackend();
        expect(initResult, isFalse);
        expect(missingManager.state, equals(LocalBackendState.error));
        expect(missingManager.lastError, isNotNull);
      },
    );

    test(
      'Refuses local desktop backend initialization on Mobile/Web',
      () async {
        const DefaultPlatformDetector webDetector = DefaultPlatformDetector(
          platformOverride: TargetPlatformType.web,
        );

        final DesktopLifecycleManager manager = DesktopLifecycleManager(
          detector: webDetector,
        );
        final bool initResult = await manager.initializeLocalBackend();
        expect(initResult, isFalse);
        expect(manager.state, equals(LocalBackendState.error));
      },
    );
  });
}
