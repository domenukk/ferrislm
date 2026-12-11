import 'dart:io' show Platform;

import 'package:ferrislm_app/src/core/constants/platform_constants.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/utils/platform_utils.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('PlatformDetector', () {
    test('Detects desktop platform correctly with overrides', () {
      const DefaultPlatformDetector detectorMac = DefaultPlatformDetector(
        platformOverride: TargetPlatformType.macos,
      );
      expect(detectorMac.isDesktop, isTrue);
      expect(detectorMac.isMobile, isFalse);
      expect(detectorMac.isWeb, isFalse);
      expect(detectorMac.currentPlatform, equals(TargetPlatformType.macos));

      const DefaultPlatformDetector detectorLinux = DefaultPlatformDetector(
        platformOverride: TargetPlatformType.linux,
      );
      expect(detectorLinux.isDesktop, isTrue);

      const DefaultPlatformDetector detectorWin = DefaultPlatformDetector(
        platformOverride: TargetPlatformType.windows,
      );
      expect(detectorWin.isDesktop, isTrue);
    });

    test('Detects mobile and web platforms correctly', () {
      const DefaultPlatformDetector detectorAndroid = DefaultPlatformDetector(
        platformOverride: TargetPlatformType.android,
      );
      expect(detectorAndroid.isMobile, isTrue);
      expect(detectorAndroid.isDesktop, isFalse);

      const DefaultPlatformDetector detectorIos = DefaultPlatformDetector(
        platformOverride: TargetPlatformType.ios,
      );
      expect(detectorIos.isMobile, isTrue);
      expect(detectorIos.isDesktop, isFalse);

      const DefaultPlatformDetector detectorWeb = DefaultPlatformDetector(
        platformOverride: TargetPlatformType.web,
      );
      expect(detectorWeb.isWeb, isTrue);
      expect(detectorWeb.isDesktop, isFalse);
      expect(detectorWeb.isMobile, isFalse);
    });

    test('Memory ceiling evaluation detects <= 6GB constraint correctly', () {
      const DefaultPlatformDetector unconstrained = DefaultPlatformDetector(
        memoryOverrideBytes: 8589934592, // 8 GB
      );
      expect(unconstrained.isMemoryConstrained(), isFalse);

      const DefaultPlatformDetector constrained6Gb = DefaultPlatformDetector(
        memoryOverrideBytes: kIosMemoryBudgetCeilingBytes, // 6 GB
      );
      expect(constrained6Gb.isMemoryConstrained(), isTrue);

      const DefaultPlatformDetector constrained4Gb = DefaultPlatformDetector(
        memoryOverrideBytes: 4294967296, // 4 GB
      );
      expect(constrained4Gb.isMemoryConstrained(), isTrue);
    });

    test('DeviceInfo map matches expected schema fields', () {
      const DefaultPlatformDetector detector = DefaultPlatformDetector(
        platformOverride: TargetPlatformType.android,
        memoryOverrideBytes: 8589934592,
      );

      final Map<String, dynamic> info = detector.getDeviceInfo();
      expect(info['platform'], equals('android'));
      expect(info['device_name'], equals(Platform.localHostname));
      expect(info['total_ram_bytes'], equals(8589934592));
      expect(info['gpu'], isA<Map<String, dynamic>>());
      expect(info['granted_features'], isA<List<String>>());
      expect(info['subgroup_size'], equals(32));
    });
  });

  group('PlatformUtils', () {
    test('modifierKeyLabel and formatShortcut evaluate dynamically', () {
      expect(PlatformUtils.modifierKeyLabel, isNotEmpty);
      expect(PlatformUtils.formatShortcut('K'), contains('K'));
      expect(PlatformUtils.formatShortcutRange('1', '6'), contains('1..6'));
    });

    test('isValidTlsEndpoint permits loopbacks and enforces TLS elsewhere', () {
      expect(PlatformUtils.isValidTlsEndpoint('http://localhost:8080'), isTrue);
      expect(PlatformUtils.isValidTlsEndpoint('http://127.0.0.1:9000'), isTrue);
      expect(
        PlatformUtils.isValidTlsEndpoint(
          'http://${Platform.localHostname}:11434',
        ),
        isTrue,
      );
      expect(
        PlatformUtils.isValidTlsEndpoint('http://myhost.local:3000'),
        isTrue,
      );
      expect(
        PlatformUtils.isValidTlsEndpoint('https://api.ferrislm.ai'),
        isTrue,
      );
      expect(
        PlatformUtils.isValidTlsEndpoint('http://insecure.example.com'),
        isFalse,
      );
    });
  });
}
