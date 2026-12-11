import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/host_device_bridge.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const MethodChannel channel = MethodChannel(
    StringConstants.hostDeviceBridgeChannelName,
  );
  final TestDefaultBinaryMessenger messenger =
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
  final List<MethodCall> receivedCalls = <MethodCall>[];

  void setHandler(Future<Object?> Function(MethodCall call) handler) {
    messenger.setMockMethodCallHandler(channel, (MethodCall call) {
      receivedCalls.add(call);
      return handler(call);
    });
  }

  setUp(receivedCalls.clear);
  tearDown(() => messenger.setMockMethodCallHandler(channel, null));

  group('FlutterHostDeviceBridge Telemetry & Info (L73.B.1)', () {
    test(
      'getDeviceInfo and queryDeviceInfo invoke methodDeviceGetInfo',
      () async {
        setHandler(
          (MethodCall call) async => <String, Object?>{
            'os_family': 'android',
            'os_version': '15.0',
            'api_level': 35,
            'device_model': 'Pixel 9 Pro',
            'manufacturer': 'Google',
            'cpu_arch': 'aarch64',
            'cpu_cores': 8,
            'physical_cores': 8,
            'gpu_npu_adapter': 'Mali-G715 / Google Tensor TPU',
            'gpu_driver_info': 'Vulkan 1.3.275',
            'total_ram_bytes': 17179869184,
            'swap_ceiling_bytes': 4294967296,
            'display_width_px': 1280,
            'display_height_px': 2856,
            'display_dpi': 495.0,
            'display_refresh_rate_hz': 120.0,
            'locale': 'en_US',
            'timezone': 'America/New_York',
            'app_version': '1.0.0',
            'app_build_number': '100',
          },
        );

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: channel,
        );

        final HostBridgeResult<HostDeviceInfo> res =
            await bridge.getDeviceInfo();
        expect(res, isA<HostBridgeValue<HostDeviceInfo>>());
        final HostDeviceInfo info =
            (res as HostBridgeValue<HostDeviceInfo>).value;

        expect(info.osFamily, 'android');
        expect(info.osVersion, '15.0');
        expect(info.apiLevel, 35);
        expect(info.deviceModel, 'Pixel 9 Pro');
        expect(info.manufacturer, 'Google');
        expect(info.cpuArch, 'aarch64');
        expect(info.cpuCores, 8);
        expect(info.physicalCores, 8);
        expect(info.gpuNpuAdapter, 'Mali-G715 / Google Tensor TPU');
        expect(info.gpuDriverInfo, 'Vulkan 1.3.275');
        expect(info.totalRamBytes, 17179869184);
        expect(info.swapCeilingBytes, 4294967296);
        expect(info.displayWidthPx, 1280);
        expect(info.displayHeightPx, 2856);
        expect(info.displayDpi, 495.0);
        expect(info.displayRefreshRateHz, 120.0);
        expect(info.locale, 'en_US');
        expect(info.timezone, 'America/New_York');
        expect(info.appVersion, '1.0.0');
        expect(info.appBuildNumber, '100');

        expect(
          receivedCalls.single.method,
          StringConstants.methodDeviceGetInfo,
        );

        // Alias queryDeviceInfo
        receivedCalls.clear();
        final HostBridgeResult<HostDeviceInfo> aliasRes =
            await bridge.queryDeviceInfo();
        expect(aliasRes, isA<HostBridgeValue<HostDeviceInfo>>());
        expect(
          receivedCalls.single.method,
          StringConstants.methodDeviceGetInfo,
        );
      },
    );

    test(
      'getDeviceInfo parses iOS payload with system_version and nil swap',
      () async {
        setHandler(
          (MethodCall call) async => <String, Object?>{
            'os_family': 'ios',
            'os_version': '18.1',
            'ios_system_version': '18.1',
            'device_model': 'iPhone16,2',
            'manufacturer': 'Apple',
            'cpu_arch': 'aarch64',
            'cpu_cores': 6,
            'physical_cores': 6,
            'gpu_npu_adapter': 'Apple A18 Pro GPU / Apple Neural Engine',
            'total_ram_bytes': 8589934592,
            'display_width_px': 1179,
            'display_height_px': 2556,
            'display_dpi': 460.0,
            'display_refresh_rate_hz': 120.0,
            'locale': 'en_GB',
            'timezone': 'Europe/London',
            'app_version': '1.0.0',
            'app_build_number': '42',
          },
        );

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: channel,
        );

        final HostBridgeResult<HostDeviceInfo> res =
            await bridge.getDeviceInfo();
        expect(res, isA<HostBridgeValue<HostDeviceInfo>>());
        final HostDeviceInfo info =
            (res as HostBridgeValue<HostDeviceInfo>).value;

        expect(info.osFamily, 'ios');
        expect(info.systemVersion, '18.1');
        expect(info.deviceModel, 'iPhone16,2');
        expect(info.manufacturer, 'Apple');
        expect(info.swapCeilingBytes, isNull);
        expect(info.gpuDriverInfo, isNull);
      },
    );

    test(
      'getDeviceInfo throws FormatException on malformed field type',
      () async {
        setHandler(
          (MethodCall call) async => <String, Object?>{
            'os_family': 'android',
            'os_version': '15.0',
            'device_model': 'Pixel 9 Pro',
            'manufacturer': 'Google',
            'cpu_arch': 'aarch64',
            'cpu_cores': 8,
            'total_ram_bytes': 'not_a_valid_integer',
            'locale': 'en_US',
            'timezone': 'America/New_York',
            'app_version': '1.0.0',
            'app_build_number': '100',
          },
        );

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: channel,
        );

        expect(bridge.getDeviceInfo(), throwsA(isA<FormatException>()));
      },
    );

    test(
      'getDeviceStatus decodes comprehensive live telemetry fields',
      () async {
        setHandler(
          (MethodCall call) async => <String, Object?>{
            'battery_level': 0.85,
            'battery_percent': 85,
            'is_charging': true,
            'charging_status': 'charging',
            'battery_temperature_celsius': 31.5,
            'instantaneous_current_ua': 1500000,
            'is_battery_saver_active': false,
            'thermal_state': 'nominal',
            'process_rss_bytes': 104857600,
            'available_system_ram_bytes': 4294967296,
            'memory_trim_level': 'none',
            'free_disk_space_bytes': 68719476736,
            'total_disk_space_bytes': 274877906944,
            'network_type': 'wifi',
            'network_connectivity': 'wifi',
            'is_metered_network': false,
            'app_lifecycle_state': 'foreground',
            'audio_output_route': 'bluetooth_a2dp',
          },
        );

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: channel,
        );

        final HostBridgeResult<HostDeviceStatus> res =
            await bridge.getDeviceStatus();
        expect(res, isA<HostBridgeValue<HostDeviceStatus>>());
        final HostDeviceStatus status =
            (res as HostBridgeValue<HostDeviceStatus>).value;

        expect(status.batteryLevelPercent, 85);
        expect(status.isCharging, isTrue);
        expect(status.chargingStatus, 'charging');
        expect(status.batteryTemperatureCelsius, 31.5);
        expect(status.batteryCurrentMicroamps, 1500000);
        expect(status.isLowPowerMode, isFalse);
        expect(status.thermalState, 'nominal');
        expect(status.processRssBytes, 104857600);
        expect(status.availableRamBytes, 4294967296);
        expect(status.memoryTrimLevel, 'none');
        expect(status.freeStorageBytes, 68719476736);
        expect(status.totalStorageBytes, 274877906944);
        expect(status.networkType, 'wifi');
        expect(status.isMeteredConnection, isFalse);
        expect(status.appLifecycleState, 'foreground');
        expect(status.audioOutputRoute, 'bluetooth_a2dp');

        // Serialization round-trip
        final Map<String, Object?> map = status.toMap();
        expect(map['battery_percent'], 85);
        expect(map['charging_status'], 'charging');
        expect(map['battery_temperature_celsius'], 31.5);
        expect(map['app_lifecycle_state'], 'foreground');
      },
    );

    test(
      'missing plugin surfaces as HostBridgeUnavailable.missingPlugin',
      () async {
        setHandler((MethodCall call) async {
          throw MissingPluginException();
        });

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: channel,
        );
        final HostBridgeResult<HostDeviceInfo> res =
            await bridge.getDeviceInfo();
        expect(res, isA<HostBridgeUnavailable<HostDeviceInfo>>());
        final HostBridgeUnavailable<HostDeviceInfo> unavail =
            res as HostBridgeUnavailable<HostDeviceInfo>;
        expect(unavail.reason, HostBridgeUnavailableReason.missingPlugin);
        expect(unavail.method, StringConstants.methodDeviceGetInfo);
      },
    );

    test(
      'null response surfaces as HostBridgeUnavailable.nullResponse',
      () async {
        setHandler((MethodCall call) async => null);

        const FlutterHostDeviceBridge bridge = FlutterHostDeviceBridge(
          channel: channel,
        );
        final HostBridgeResult<HostDeviceInfo> res =
            await bridge.getDeviceInfo();
        expect(res, isA<HostBridgeUnavailable<HostDeviceInfo>>());
        final HostBridgeUnavailable<HostDeviceInfo> unavail =
            res as HostBridgeUnavailable<HostDeviceInfo>;
        expect(unavail.reason, HostBridgeUnavailableReason.nullResponse);
        expect(unavail.method, StringConstants.methodDeviceGetInfo);
      },
    );
  });
}
