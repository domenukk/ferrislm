// Host device personal context data models (Calendar, Contacts, Geolocation, Health).

import 'host_wire_map.dart';

/// Represents a calendar event returned or created via [FlutterHostDeviceBridge].
class HostCalendarEvent {
  /// Unique calendar event identifier.
  final String id;

  /// Title of the calendar event.
  final String title;

  /// Optional physical or virtual location.
  final String? location;

  /// ISO-8601 start timestamp.
  final String startIso;

  /// ISO-8601 end timestamp.
  final String endIso;

  /// List of attendee email addresses or display names.
  final List<String> attendees;

  /// Optional notes or event description.
  final String? notes;

  /// Optional alert reminder offset in minutes before event start.
  final int? reminderMinutes;

  static const String idKey = 'id';
  static const String titleKey = 'title';
  static const String locationKey = 'location';
  static const String startIsoKey = 'start_iso';
  static const String endIsoKey = 'end_iso';
  static const String attendeesKey = 'attendees';
  static const String notesKey = 'notes';
  static const String descriptionKey = 'description';
  static const String reminderMinutesKey = 'reminder_minutes';

  /// Creates a [HostCalendarEvent].
  const HostCalendarEvent({
    required this.id,
    required this.title,
    required this.startIso,
    required this.endIso,
    this.location,
    this.attendees = const <String>[],
    this.notes,
    this.reminderMinutes,
  });

  /// Serializes this calendar event to a platform channel map.
  Map<String, Object?> toMap() => <String, Object?>{
        idKey: id,
        titleKey: title,
        locationKey: location,
        startIsoKey: startIso,
        endIsoKey: endIso,
        attendeesKey: attendees,
        if (notes != null) notesKey: notes,
        if (reminderMinutes != null) reminderMinutesKey: reminderMinutes,
      };

  /// Deserializes a [HostCalendarEvent] from a platform channel map.
  factory HostCalendarEvent.fromMap(Map<Object?, Object?> map) {
    final HostWireMap wire = HostWireMap('HostCalendarEvent', map);
    return HostCalendarEvent(
      id: wire.requireString(idKey),
      title: wire.requireString(titleKey),
      location: wire.optionalString(locationKey),
      startIso: wire.requireString(startIsoKey),
      endIso: wire.requireString(endIsoKey),
      attendees: wire.optionalStringList(attendeesKey),
      notes:
          wire.optionalString(notesKey) ?? wire.optionalString(descriptionKey),
      reminderMinutes: wire.optionalInt(reminderMinutesKey),
    );
  }
}

/// Represents a contact entry returned from or created in the host address book.
class HostContactEntry {
  /// Optional native host contact identifier (`contact_id`).
  final String? id;

  /// Contact display name.
  final String displayName;

  /// Associated email addresses.
  final List<String> emails;

  /// Associated phone numbers.
  final List<String> phoneNumbers;

  /// Optional organization or company name.
  final String? organization;

  /// Optional freeform contact notes.
  final String? notes;

  /// Optional birthday string (ISO date or OS format).
  final String? birthday;

  static const String contactIdKey = 'contact_id';
  static const String idKey = 'id';
  static const String displayNameKey = 'display_name';
  static const String emailsKey = 'emails';
  static const String phoneNumbersKey = 'phone_numbers';
  static const String phonesKey = 'phones';
  static const String organizationKey = 'organization';
  static const String notesKey = 'notes';
  static const String noteKey = 'note';
  static const String birthdayKey = 'birthday';

  /// Creates a [HostContactEntry].
  const HostContactEntry({
    this.id,
    required this.displayName,
    this.emails = const <String>[],
    this.phoneNumbers = const <String>[],
    this.organization,
    this.notes,
    this.birthday,
  });

  /// Serializes this contact entry to a platform channel map.
  Map<String, Object?> toMap() => <String, Object?>{
        if (id != null) contactIdKey: id,
        displayNameKey: displayName,
        emailsKey: emails,
        phoneNumbersKey: phoneNumbers,
        organizationKey: organization,
        if (notes != null) notesKey: notes,
        if (birthday != null) birthdayKey: birthday,
      };

  /// Deserializes a [HostContactEntry] from a platform channel map.
  factory HostContactEntry.fromMap(Map<Object?, Object?> map) {
    final HostWireMap wire = HostWireMap('HostContactEntry', map);
    final List<String> phones = map.containsKey(phoneNumbersKey)
        ? wire.optionalStringList(phoneNumbersKey)
        : wire.optionalStringList(phonesKey);
    return HostContactEntry(
      id: wire.optionalString(contactIdKey) ?? wire.optionalString(idKey),
      displayName: wire.requireString(displayNameKey),
      emails: wire.optionalStringList(emailsKey),
      phoneNumbers: phones,
      organization: wire.optionalString(organizationKey),
      notes: wire.optionalString(notesKey) ?? wire.optionalString(noteKey),
      birthday: wire.optionalString(birthdayKey),
    );
  }
}

/// Represents host device geolocation coordinates and reverse-geocoded locality.
class HostGeoCoordinates {
  /// Latitude in decimal degrees.
  final double latitude;

  /// Longitude in decimal degrees.
  final double longitude;

  /// Horizontal accuracy radius in meters.
  final double accuracyMeters;

  /// Optional reverse-geocoded city or locality name.
  final String? locality;

  /// Optional altitude in meters above sea level.
  final double? altitudeMeters;

  /// Optional motion activity state (`stationary`, `walking`, etc.).
  final String? motionState;

  /// Optional reverse-geocoded street address.
  final String? streetAddress;

  /// Optional reverse-geocoded city name.
  final String? city;

  /// Optional country name or ISO code.
  final String? country;

  /// Optional IANA timezone identifier (e.g. `Europe/Zurich`).
  final String? timezone;

  /// Optional flag indicating whether headphones/headset audio output is connected.
  final bool? headphonesConnected;

  static const String latitudeKey = 'latitude';
  static const String longitudeKey = 'longitude';
  static const String accuracyMetersKey = 'accuracy_meters';
  static const String localityKey = 'locality';
  static const String altitudeMetersKey = 'altitude_m';
  static const String motionStateKey = 'motion_state';
  static const String streetAddressKey = 'street_address';
  static const String cityKey = 'city';
  static const String countryKey = 'country';
  static const String timezoneKey = 'timezone';
  static const String headphonesConnectedKey = 'headphones_connected';

  /// Creates a [HostGeoCoordinates].
  const HostGeoCoordinates({
    required this.latitude,
    required this.longitude,
    required this.accuracyMeters,
    this.locality,
    this.altitudeMeters,
    this.motionState,
    this.streetAddress,
    this.city,
    this.country,
    this.timezone,
    this.headphonesConnected,
  });

  /// Serializes [HostGeoCoordinates] to a platform channel map.
  Map<String, Object?> toMap() => <String, Object?>{
        latitudeKey: latitude,
        longitudeKey: longitude,
        accuracyMetersKey: accuracyMeters,
        localityKey: locality,
        altitudeMetersKey: altitudeMeters,
        motionStateKey: motionState,
        streetAddressKey: streetAddress,
        cityKey: city,
        countryKey: country,
        if (timezone != null) timezoneKey: timezone,
        if (headphonesConnected != null)
          headphonesConnectedKey: headphonesConnected,
      };

  /// Deserializes [HostGeoCoordinates] from a platform channel map.
  ///
  /// Throws [FormatException] naming the field when a coordinate is absent or mistyped; a
  /// fix is never fabricated at `0, 0`.
  factory HostGeoCoordinates.fromMap(Map<Object?, Object?> map) {
    final HostWireMap wire = HostWireMap('HostGeoCoordinates', map);
    final double lat = map.containsKey(latitudeKey)
        ? wire.requireDouble(latitudeKey)
        : wire.requireDouble('latitude_deg');
    final double lon = map.containsKey(longitudeKey)
        ? wire.requireDouble(longitudeKey)
        : wire.requireDouble('longitude_deg');
    final double acc = map.containsKey(accuracyMetersKey)
        ? wire.requireDouble(accuracyMetersKey)
        : wire.requireDouble('accuracy_m');
    return HostGeoCoordinates(
      latitude: lat,
      longitude: lon,
      accuracyMeters: acc,
      locality: wire.optionalString(localityKey),
      altitudeMeters: wire.optionalDouble(altitudeMetersKey),
      motionState: wire.optionalString(motionStateKey),
      streetAddress: wire.optionalString(streetAddressKey),
      city: wire.optionalString(cityKey),
      country: wire.optionalString(countryKey),
      timezone: wire.optionalString(timezoneKey),
      headphonesConnected: wire.optionalBool(headphonesConnectedKey),
    );
  }
}

/// Represents an aggregated health summary over a date window (`L65.1`, `L71.D.1`).
class HostHealthSummary {
  /// Total step count across the query window.
  final int steps;

  /// Mean nightly sleep duration in hours.
  final double sleepDurationHours;

  /// Optional resting heart rate in beats per minute.
  final int? restingHeartRateBpm;

  /// Count of recorded workout sessions in the window.
  final int workoutSessions;

  /// Wire keys.
  static const String stepsKey = 'steps';
  static const String totalStepsKey = 'total_steps';
  static const String sleepDurationHoursKey = 'sleep_duration_hours';
  static const String averageSleepHoursKey = 'average_sleep_hours';
  static const String restingHeartRateBpmKey = 'resting_heart_rate_bpm';
  static const String workoutSessionsKey = 'workout_sessions';
  static const String workoutsKey = 'workouts';

  /// Creates a [HostHealthSummary].
  const HostHealthSummary({
    required this.steps,
    this.sleepDurationHours = 0.0,
    this.restingHeartRateBpm,
    this.workoutSessions = 0,
  });

  /// Serializes to a platform channel map.
  Map<String, Object?> toMap() => <String, Object?>{
        stepsKey: steps,
        totalStepsKey: steps,
        sleepDurationHoursKey: sleepDurationHours,
        averageSleepHoursKey: sleepDurationHours,
        restingHeartRateBpmKey: restingHeartRateBpm,
        workoutSessionsKey: workoutSessions,
        workoutsKey: workoutSessions,
      };

  /// Deserializes [HostHealthSummary] from a platform channel map.
  factory HostHealthSummary.fromMap(Map<Object?, Object?> map) {
    final HostWireMap wire = HostWireMap('HostHealthSummary', map);
    final int steps = map.containsKey(totalStepsKey)
        ? wire.requireInt(totalStepsKey)
        : wire.requireInt(stepsKey);
    final double sleepHours = wire.optionalDouble(averageSleepHoursKey) ??
        wire.optionalDouble(sleepDurationHoursKey) ??
        0.0;
    final Object? rawWorkouts = map[workoutSessionsKey];
    final int workouts = switch (rawWorkouts) {
      int count => count,
      List<Object?> list => list.length,
      null => wire.optionalInt(workoutsKey) ?? 0,
      _ => wire.optionalInt(workoutSessionsKey) ?? 0,
    };
    final int? hr = wire.optionalInt(restingHeartRateBpmKey);
    return HostHealthSummary(
      steps: steps,
      sleepDurationHours: sleepHours,
      restingHeartRateBpm: hr,
      workoutSessions: workouts,
    );
  }
}
