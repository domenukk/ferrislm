import 'http_transport.dart';

/// Stub implementation throwing on unsupported platforms.
HttpTransport createHttpTransport() =>
    throw UnsupportedError('HttpTransport is not implemented on this platform');

/// Stub platform transport error classifier.
bool isTransientPlatformTransportError(Object error) => false;
