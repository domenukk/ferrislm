import 'package:ferrislm_app/src/core/constants/platform_constants.dart';
import 'package:ferrislm_app/src/core/platform/ios_lifecycle.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('IosLifecycleHandler', () {
    test('Strictly forbids background GPU execution on iOS', () {
      final IosLifecycleHandler handler = IosLifecycleHandler();
      expect(handler.isBackgroundGpuAllowed, isFalse);
    });

    test('Assesses 6 GB physical RAM constraint properly', () {
      final IosLifecycleHandler handler6Gb = IosLifecycleHandler(
        detector: const DefaultPlatformDetector(
          platformOverride: TargetPlatformType.ios,
          memoryOverrideBytes: kIosMemoryBudgetCeilingBytes, // 6 GB
        ),
      );

      final IosMemoryAssessment assessment6Gb = handler6Gb.assessMemory();
      expect(assessment6Gb.isConstrained, isTrue);
      expect(assessment6Gb.shouldDefaultToRemote, isTrue);
      expect(assessment6Gb.warningMessage, isNotNull);

      final IosLifecycleHandler handler8Gb = IosLifecycleHandler(
        detector: const DefaultPlatformDetector(
          platformOverride: TargetPlatformType.ios,
          memoryOverrideBytes: 8589934592, // 8 GB
        ),
      );

      final IosMemoryAssessment assessment8Gb = handler8Gb.assessMemory();
      expect(assessment8Gb.isConstrained, isFalse);
      expect(assessment8Gb.shouldDefaultToRemote, isFalse);
      expect(assessment8Gb.warningMessage, isNull);
    });

    test(
      'Executes honest background stop sequence on didEnterBackground',
      () async {
        final IosLifecycleHandler handler = IosLifecycleHandler(
          detector: const DefaultPlatformDetector(
            platformOverride: TargetPlatformType.ios,
          ),
        );

        expect(handler.state, equals(IosExecutionState.active));

        bool tokenFinished = false;
        bool checkpointSaved = false;
        bool gpuStopped = false;

        await handler.didEnterBackground(
          onFinishToken: () async {
            tokenFinished = true;
          },
          onCheckpoint: () async {
            checkpointSaved = true;
          },
          onStopGpu: () {
            gpuStopped = true;
          },
        );

        expect(tokenFinished, isTrue);
        expect(checkpointSaved, isTrue);
        expect(gpuStopped, isTrue);
        expect(handler.state, equals(IosExecutionState.paused));

        bool gpuResumed = false;
        await handler.willEnterForeground(
          onResumeGpu: () async {
            gpuResumed = true;
          },
        );

        expect(gpuResumed, isTrue);
        expect(handler.state, equals(IosExecutionState.active));
      },
    );
  });
}
