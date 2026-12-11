import 'remote_endpoint_probe.dart';

Future<EndpointProbeOutcome> performPlatformHttpProbe({
  required Uri uri,
  required Map<String, String> headers,
  required Duration timeout,
}) async {
  return const EndpointProbeOutcome(
    reachable: false,
    errorMessage: 'HTTP probe unavailable on stub platform',
  );
}

Future<bool> platformExecutableExists(String command) async => false;
