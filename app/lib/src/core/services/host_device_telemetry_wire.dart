/// Strongly-typed wire methods, payload keys, defaults, and closed protocol
/// enums shared by `HostDeviceTelemetrySyncCoordinator`.
library;

/// Common contract for closed telemetry wire enums exposing [wireName].
abstract interface class HostTelemetryWireEnum {
  /// Canonical wire discriminator string.
  String get wireName;
}

Map<String, T> _indexByWire<T extends HostTelemetryWireEnum>(List<T> values) =>
    <String, T>{for (final T entry in values) entry.wireName: entry};

/// Native platform channel method names referenced by telemetry sync defaults
/// and contacts-create intent routing.
abstract final class HostTelemetryMethods {
  static const String contactsCreate = 'contacts_create';
  static const String iosShortcut = 'ios_shortcut';
  static const String iosLiveActivity = 'ios_live_activity';
}

/// Strongly-typed Android intent dispatch modes sent across the native bridge.
enum HostAndroidIntentDispatchMode implements HostTelemetryWireEnum {
  startActivity(HostTelemetryDefaults.defaultAndroidIntentMode),
  queryHandlers('query_handlers'),
  sendBroadcast('send_broadcast'),
  startActivityForResult('start_activity_for_result');

  @override
  final String wireName;

  const HostAndroidIntentDispatchMode(this.wireName);

  static final Map<String, HostAndroidIntentDispatchMode> _byWire =
      _indexByWire(values);

  /// Resolves [raw] into a [HostAndroidIntentDispatchMode], or `null`.
  static HostAndroidIntentDispatchMode? tryFromWire(String raw) =>
      _byWire[raw.trim().toLowerCase()];
}

/// Strongly-typed status tags returned by native Android intent and Apple
/// Shortcut dispatch responses.
enum HostIntentDispatchStatus implements HostTelemetryWireEnum {
  pendingAsync('pending_async'),
  completed('completed'),
  dispatched('dispatched'),
  handlersDiscovered('handlers_discovered');

  @override
  final String wireName;

  const HostIntentDispatchStatus(this.wireName);

  static final Map<String, HostIntentDispatchStatus> _byWire =
      _indexByWire(values);

  /// Resolves [raw] into a [HostIntentDispatchStatus], or `null`.
  static HostIntentDispatchStatus? tryFromWire(String raw) =>
      _byWire[raw.trim().toLowerCase()];
}

/// Strongly-typed drained external intent kinds handled directly by specialized
/// host bridge methods before falling back to generic OS URI launch.
enum HostDrainedExternalIntentKind implements HostTelemetryWireEnum {
  contactsCreate(
    wireName: HostTelemetryMethods.contactsCreate,
    uriSchemePrefix: HostTelemetryDefaults.contactsCreateUriPrefix,
  );

  @override
  final String wireName;

  /// Canonical lowercase URI prefix (`<kind>:`) accepted as an alias.
  final String uriSchemePrefix;

  const HostDrainedExternalIntentKind({
    required this.wireName,
    required this.uriSchemePrefix,
  });

  static final Map<String, HostDrainedExternalIntentKind> _byWire =
      _indexByWire(values);

  /// Resolves [raw] into a [HostDrainedExternalIntentKind], or `null`.
  static HostDrainedExternalIntentKind? tryFromWire(String raw) =>
      _byWire[raw.trim().toLowerCase()];

  /// Resolves a drained external intent's [kind] or [targetUri] into a
  /// specialized kind, or `null` for generic OS URI launching.
  static HostDrainedExternalIntentKind? matchIntent({
    required String? kind,
    required String targetUri,
  }) {
    if (kind != null) {
      final HostDrainedExternalIntentKind? byKind = tryFromWire(kind);
      if (byKind != null) {
        return byKind;
      }
    }
    final String lowerUri = targetUri.toLowerCase();
    for (final HostDrainedExternalIntentKind entry in values) {
      if (lowerUri.startsWith(entry.uriSchemePrefix)) {
        return entry;
      }
    }
    return null;
  }
}

/// Strongly-typed iOS Lock Screen / Dynamic Island Live Activity operations.
enum HostIosLiveActivityOperation implements HostTelemetryWireEnum {
  start('start'),
  update('update'),
  end('end');

  @override
  final String wireName;

  const HostIosLiveActivityOperation(this.wireName);

  static final Map<String, HostIosLiveActivityOperation> _byWire =
      _indexByWire(values);

  /// Resolves [raw] into a [HostIosLiveActivityOperation], or `null`.
  static HostIosLiveActivityOperation? tryFromWire(String raw) =>
      _byWire[raw.trim().toLowerCase()];
}

/// Strongly-typed host thermal pressure tiers matching Rust `ThermalState`.
enum HostTelemetryThermalState implements HostTelemetryWireEnum {
  nominal('nominal'),
  fair('fair'),
  serious('serious'),
  critical('critical');

  @override
  final String wireName;

  const HostTelemetryThermalState(this.wireName);

  static final Map<String, HostTelemetryThermalState> _byWire =
      _indexByWire(values);

  /// Resolves [raw] into a [HostTelemetryThermalState], or `null`.
  static HostTelemetryThermalState? tryFromWire(String raw) =>
      _byWire[raw.trim().toLowerCase()];
}

/// Strongly-typed host motion activity states matching Rust
/// `MotionActivityState`.
enum HostTelemetryMotionState implements HostTelemetryWireEnum {
  stationary('stationary'),
  walking('walking'),
  running('running'),
  driving('driving'),
  cycling('cycling'),
  unknown('unknown');

  @override
  final String wireName;

  const HostTelemetryMotionState(this.wireName);

  static final Map<String, HostTelemetryMotionState> _byWire =
      _indexByWire(values);

  /// Resolves [raw] into a [HostTelemetryMotionState], or `null`.
  static HostTelemetryMotionState? tryFromWire(String raw) =>
      _byWire[raw.trim().toLowerCase()];
}

/// Strongly-typed Android intent actions probed during handler discovery.
enum HostAndroidIntentAction implements HostTelemetryWireEnum {
  view('android.intent.action.VIEW'),
  send('android.intent.action.SEND'),
  sendTo('android.intent.action.SENDTO'),
  dial('android.intent.action.DIAL'),
  insert('android.intent.action.INSERT'),
  setAlarm('android.intent.action.SET_ALARM'),
  setTimer('android.intent.action.SET_TIMER'),
  processText('android.intent.action.PROCESS_TEXT'),
  termuxRunCommand('com.termux.RUN_COMMAND');

  @override
  final String wireName;

  const HostAndroidIntentAction(this.wireName);

  static final Map<String, HostAndroidIntentAction> _byWire =
      _indexByWire(values);

  /// Resolves [raw] into a [HostAndroidIntentAction], or `null`.
  static HostAndroidIntentAction? tryFromWire(String raw) =>
      _byWire[raw.trim()];
}

/// Strongly-typed telemetry synchronization stage labels used in diagnostics.
enum HostTelemetrySyncStage implements HostTelemetryWireEnum {
  deviceInfoAndIntentHandlers('device_info/intent handlers'),
  deviceStatus('device_status'),
  deviceLocation('device_location'),
  calendar('calendar'),
  contacts('contacts'),
  healthSummary('health_summary');

  @override
  final String wireName;

  const HostTelemetrySyncStage(this.wireName);

  static final Map<String, HostTelemetrySyncStage> _byWire =
      _indexByWire(values);

  /// Resolves [raw] into a [HostTelemetrySyncStage], or `null`.
  static HostTelemetrySyncStage? tryFromWire(String raw) => _byWire[raw.trim()];
}

/// Strongly-typed Android `PackageManager` query probe descriptor.
final class HostAndroidIntentProbe {
  final HostAndroidIntentAction action;
  final String? dataUri;
  final String? mimeType;

  /// Creates a [HostAndroidIntentProbe].
  const HostAndroidIntentProbe(this.action, {this.dataUri, this.mimeType});

  /// Default set of Android intent handler discovery probes.
  static const List<HostAndroidIntentProbe> defaultProbes =
      <HostAndroidIntentProbe>[
    HostAndroidIntentProbe(
      HostAndroidIntentAction.view,
      dataUri: HostTelemetryDefaults.probeHttpsUri,
    ),
    HostAndroidIntentProbe(
      HostAndroidIntentAction.view,
      dataUri: HostTelemetryDefaults.probeHttpUri,
    ),
    HostAndroidIntentProbe(
      HostAndroidIntentAction.send,
      mimeType: HostTelemetryDefaults.mimeTextPlain,
    ),
    HostAndroidIntentProbe(
      HostAndroidIntentAction.sendTo,
      dataUri: HostTelemetryDefaults.probeMailtoUri,
    ),
    HostAndroidIntentProbe(
      HostAndroidIntentAction.dial,
      dataUri: HostTelemetryDefaults.probeTelUri,
    ),
    HostAndroidIntentProbe(
      HostAndroidIntentAction.insert,
      mimeType: HostTelemetryDefaults.mimeAndroidCalendarEvent,
    ),
    HostAndroidIntentProbe(HostAndroidIntentAction.setAlarm),
    HostAndroidIntentProbe(HostAndroidIntentAction.setTimer),
    HostAndroidIntentProbe(
      HostAndroidIntentAction.processText,
      mimeType: HostTelemetryDefaults.mimeTextPlain,
    ),
    HostAndroidIntentProbe(HostAndroidIntentAction.termuxRunCommand),
  ];
}

/// Wire payload keys exchanged between Flutter `HostDeviceTelemetrySyncCoordinator`,
/// native plugins, and Rust `SystemHostDeviceBridge` / `MobileIntentRuntimeHandle`.
abstract final class HostTelemetryKeys {
  // Rust calendar wire fields (supplementing HostCalendarEvent.*Key)
  static const String eventId = 'event_id';
  static const String startTimeIso = 'start_time_iso';
  static const String endTimeIso = 'end_time_iso';

  // External intent and contacts-create fields
  static const String targetUri = 'target_uri';
  static const String uri = 'uri';
  static const String kind = 'kind';
  static const String body = 'body';
  static const String phone = 'phone';
  static const String email = 'email';

  // Installed Android intent handler discovery fields
  static const String handlers = 'handlers';
  static const String packageName = 'package_name';
  static const String componentName = 'component_name';
  static const String label = 'label';
  static const String supportedActions = 'supported_actions';
  static const String exported = 'exported';

  // Broadcast subscription and outbound Android intent fields
  static const String actions = 'actions';
  static const String categories = 'categories';
  static const String minIntervalMs = 'min_interval_ms';
  static const String action = 'action';
  static const String mode = 'mode';
  static const String intentId = 'intent_id';
  static const String dataUri = 'data_uri';
  static const String mimeType = 'mime_type';
  static const String extras = 'extras';
  static const String status = 'status';
  static const String resolvedHandler = 'resolved_handler';
  static const String resultCode = 'result_code';
  static const String tainted = 'tainted';

  // Apple Shortcut and iOS Live Activity fields
  static const String name = 'name';
  static const String input = 'input';
  static const String activityId = 'activity_id';
  static const String operation = 'operation';
  static const String subtitle = 'subtitle';
  static const String progress = 'progress';
  static const String badgeText = 'badge_text';

  // AI intent reply and mobile event poll envelope fields
  static const String nativeIntentId = 'native_intent_id';
  static const String expectsReply = 'expects_reply';
  static const String resultExtras = 'result_extras';
  static const String replacementText = 'replacement_text';
  static const String completedIntentResults = 'completed_intent_results';
  static const String broadcastEvents = 'broadcast_events';
  static const String senderPackage = 'sender_package';
  static const String pendingAiIntents = 'pending_ai_intents';
  static const String sharedUris = 'shared_uris';
  static const String sourcePackage = 'source_package';
  static const String instruction = 'instruction';
  static const String selectedText = 'selected_text';
}

/// Canonical wire defaults, URI/MIME literals, numeric ceilings, and diagnostic
/// formatters used by `HostDeviceTelemetrySyncCoordinator`.
abstract final class HostTelemetryDefaults {
  static const String emptyText = '';
  static const String defaultAndroidIntentMode = 'start_activity';
  static const String contactsCreateUriPrefix = 'contacts_create:';
  static const String jsonObjectPrefix = '{';
  static const String pendingCalendarEventId = 'pending_evt';
  static const String untitledCalendarEventTitle = 'Untitled';
  static const String contactIdPrefix = 'contact_';
  static const String defaultMainActivitySuffix = '.MainActivity';
  static const String handlerKeySeparator = '/';
  static const String appleShortcutHandlerUriPrefix =
      'shortcuts://run-shortcut?name=';
  static const String fallbackCompletedIntentHandler = 'os_bridge';
  static const String logTag = '[HostDeviceBridge]';

  // Android intent discovery probe URIs and MIME types
  static const String probeHttpsUri = 'https://example.com';
  static const String probeHttpUri = 'http://example.com';
  static const String probeMailtoUri = 'mailto:';
  static const String probeTelUri = 'tel:';
  static const String mimeTextPlain = 'text/plain';
  static const String mimeAndroidCalendarEvent = 'vnd.android.cursor.dir/event';

  // Numeric defaults, cache limits, windows, and OS result codes
  static const int defaultBroadcastMinIntervalMs = 250;
  static const int maxMissingMobileEventsBridgesCache = 64;
  static const Duration calendarLookbackWindow = Duration(days: 1);
  static const Duration calendarLookaheadWindow = Duration(days: 7);
  static const Duration drainCalendarWindow = Duration(hours: 1);
  static const int zeroBytes = 0;
  static const int androidResultOk = -1;
  static const int androidResultCanceled = 0;
  static const int appleShortcutResultOk = 0;
  static const int appleShortcutResultFailed = 1;

  static String fallbackContactId(int index) => '$contactIdPrefix$index';

  static String fallbackComponentName(String packageName) =>
      '$packageName$defaultMainActivitySuffix';

  static String handlerCompositeKey(String packageName, String componentName) =>
      '$packageName$handlerKeySeparator$componentName';

  static String fallbackShortcutHandlerUri(String shortcutName) =>
      '$appleShortcutHandlerUriPrefix$shortcutName';

  static String osModelSyncSkippedLog(Object err) =>
      '$logTag OS local model availability sync skipped: $err';

  static String syncFailedLog(
    HostTelemetrySyncStage stage,
    Object err,
    StackTrace st,
  ) =>
      '$logTag ${stage.wireName} sync failed: $err\n$st';

  static String invalidContactsCreateJsonLog(FormatException err) =>
      '$logTag Invalid JSON body in '
      '${HostTelemetryMethods.contactsCreate} payload: $err';
}
