import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_providers.dart';
import 'package:ferrislm_app/src/features/layout/models/execution_banner_notice.dart';
import 'package:ferrislm_app/src/features/layout/presentation/execution_path_banner.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';

const String _kRawProbeError = 'WebGpuCapabilityStatus is missing "status"';
const String _kTransportDetail = 'NetworkError: script not found';
const String _kTransportResource = 'flm_worker.js';
const WebWorkerTransportFailureStage _kTransportStage =
    WebWorkerTransportFailureStage.workerSpawn;

void main() {
  group('L18.17 Execution-Path Banner Tests', () {
    testWidgets('shows warning banner when running cpuReference path', (
      tester,
    ) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ExecutionPathBanner(
              executionPath: ExecutionPath.cpuReference,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.bannerCpuReference), findsOneWidget);
      expect(find.byIcon(Icons.warning_amber_rounded), findsOneWidget);
    });

    testWidgets('shows warning banner when running mock path', (tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ExecutionPathBanner(executionPath: ExecutionPath.mock),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.bannerMock), findsOneWidget);
      expect(find.byIcon(Icons.warning_amber_rounded), findsOneWidget);
    });

    testWidgets('hides banner when running full gpuVulkan path', (
      tester,
    ) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ExecutionPathBanner(executionPath: ExecutionPath.gpuVulkan),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(Icon), findsNothing);
      expect(find.text(StringConstants.bannerCpuReference), findsNothing);
      expect(find.text(StringConstants.bannerMock), findsNothing);
    });

    testWidgets('hides banner when running webGpu path', (tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ExecutionPathBanner(executionPath: ExecutionPath.webGpu),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(Icon), findsNothing);
      expect(find.byIcon(Icons.warning_amber_rounded), findsNothing);
    });

    testWidgets('hides banner when running remote path', (tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ExecutionPathBanner(executionPath: ExecutionPath.remote),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(Icon), findsNothing);
      expect(find.text(StringConstants.bannerCpuReference), findsNothing);
      expect(find.text(StringConstants.bannerMock), findsNothing);
    });

    testWidgets('warning banner exposes headline and a dismiss control', (
      tester,
    ) async {
      bool dismissed = false;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ExecutionPathBanner(
              executionPath: ExecutionPath.cpuReference,
              onDismiss: () => dismissed = true,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(ExecutionPathBanner.warningKey), findsOneWidget);
      expect(
        find.text(StringConstants.bannerCpuReferenceTitle),
        findsOneWidget,
      );
      expect(find.byKey(ExecutionPathBanner.detailsToggleKey), findsNothing);
      expect(find.byKey(ExecutionPathBanner.retryKey), findsNothing);

      await tester.tap(find.byKey(ExecutionPathBanner.dismissKey));
      expect(dismissed, isTrue);
    });
  });

  group('ExecutionPathBanner probe failure', () {
    testWidgets('hides the raw error behind a details toggle', (tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ExecutionPathBanner.error(
              probeError: const WebGpuWorkerException(
                requestId: WebWorkerTransportException.diagnosticRequestId,
                error: _kRawProbeError,
              ),
              onRetry: () {},
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(ExecutionPathBanner.errorKey), findsOneWidget);
      expect(find.text(StringConstants.probeFailedWorkerTitle), findsOneWidget);
      expect(
        find.text(StringConstants.probeFailedWorkerSummary),
        findsOneWidget,
      );
      expect(find.textContaining(_kRawProbeError), findsNothing);
      expect(find.text(StringConstants.bannerShowDetails), findsOneWidget);

      await tester.tap(find.byKey(ExecutionPathBanner.detailsToggleKey));
      await tester.pumpAndSettle();

      expect(find.textContaining(_kRawProbeError), findsOneWidget);
      expect(find.text(StringConstants.bannerHideDetails), findsOneWidget);
      expect(find.byKey(ExecutionPathBanner.retryKey), findsOneWidget);
    });

    testWidgets('retry and dismiss invoke their callbacks', (tester) async {
      int retries = 0;
      int dismissals = 0;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ExecutionPathBanner.error(
              probeError: StateError(_kRawProbeError),
              onRetry: () => retries += 1,
              onDismiss: () => dismissals += 1,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(ExecutionPathBanner.retryKey));
      await tester.tap(find.byKey(ExecutionPathBanner.dismissKey));
      expect(retries, 1);
      expect(dismissals, 1);
    });
  });

  group('ExecutionBannerNotice', () {
    test('maps probe exception types to typed headlines', () {
      const WebWorkerTransportException transport = WebWorkerTransportException(
        stage: _kTransportStage,
        resource: _kTransportResource,
        detail: _kTransportDetail,
      );
      expect(
        const ProbeFailureNotice(transport).headline,
        StringConstants.probeFailedTransportTitle,
      );
      expect(
        const ProbeFailureNotice(transport).summary,
        startsWith(_kTransportStage.label),
      );
      expect(
        ProbeFailureNotice(TimeoutException(_kRawProbeError)).headline,
        StringConstants.probeFailedTimeoutTitle,
      );
      expect(
        ProbeFailureNotice(StateError(_kRawProbeError)).headline,
        StringConstants.probeFailedGenericTitle,
      );
      expect(
        ProbeFailureNotice(StateError(_kRawProbeError)).details,
        StateError(_kRawProbeError).toString(),
      );
    });

    test('only transient failures offer a retry', () {
      expect(
        ProbeFailureNotice(TimeoutException(_kRawProbeError)).isRetryable,
        isTrue,
      );
      expect(
        ProbeFailureNotice(StateError(_kRawProbeError)).isRetryable,
        isTrue,
      );
      expect(
        const ProbeFailureNotice(
          WebGpuWorkerException(
            requestId: WebWorkerTransportException.diagnosticRequestId,
            error: _kRawProbeError,
          ),
        ).isRetryable,
        isFalse,
      );
      expect(
        const ProbeFailureNotice(
          WebWorkerTransportException(
            stage: _kTransportStage,
            resource: _kTransportResource,
            detail: _kTransportDetail,
          ),
        ).isRetryable,
        isFalse,
      );
      expect(const DegradedPathNotice(ExecutionPath.mock).isRetryable, isFalse);
    });

    test('compares by user-visible identity for dismissal', () {
      expect(
        ProbeFailureNotice(StateError(_kRawProbeError)),
        ProbeFailureNotice(StateError(_kRawProbeError)),
      );
      expect(
        ProbeFailureNotice(StateError(_kRawProbeError)),
        isNot(ProbeFailureNotice(StateError(_kTransportDetail))),
      );
      expect(
        const DegradedPathNotice(ExecutionPath.mock),
        const DegradedPathNotice(ExecutionPath.mock),
      );
      expect(
        const DegradedPathNotice(ExecutionPath.mock),
        isNot(const DegradedPathNotice(ExecutionPath.cpuReference)),
      );
      expect(
        ExecutionBannerNotice.forExecutionPath(ExecutionPath.gpuVulkan),
        isNull,
      );
    });
  });
}
