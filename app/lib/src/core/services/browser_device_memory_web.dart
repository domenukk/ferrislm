import 'dart:js_interop';

const int _kMibPerGib = 1024;

@JS('navigator.deviceMemory')
external double? get _jsNavigatorDeviceMemoryGib;

/// Reads browser `navigator.deviceMemory` (GiB) and converts to MiB when exposed by the user agent.
int probeBrowserDeviceMemoryMib() {
  final double? gib = _jsNavigatorDeviceMemoryGib;
  if (gib == null || !gib.isFinite || gib <= 0) {
    return 0;
  }
  return (gib * _kMibPerGib).round();
}
