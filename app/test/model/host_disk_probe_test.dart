import 'dart:io' show Platform;

import 'package:ferrislm_app/src/features/model/providers/host_disk_probe.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('probeWindowsDiskSpaceBytes reports positive capacity on Windows', () {
    final HostDiskSpaceSnapshot? snapshot = probeWindowsDiskSpaceBytes();
    if (Platform.isWindows) {
      expect(snapshot, isNotNull);
      expect(snapshot!.totalBytes, greaterThan(0));
      expect(snapshot.availableBytes, greaterThanOrEqualTo(0));
      expect(snapshot.availableBytes, lessThanOrEqualTo(snapshot.totalBytes));
    } else {
      expect(snapshot, isNull);
    }
  });
}
