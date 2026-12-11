import 'package:flutter/foundation.dart';

/// Centralized widget keys and layout metrics for [NativeActionPreviewCard].
@immutable
abstract final class NativeActionConstants {
  // Widget Keys
  static const String cardKey = 'native_action_preview_card';
  static const String intentUriBadgeKey = 'native_action_intent_uri_badge';
  static const String titleFieldKey = 'native_action_title_field';
  static const String locationFieldKey = 'native_action_location_field';
  static const String startFieldKey = 'native_action_start_field';
  static const String endFieldKey = 'native_action_end_field';
  static const String attendeesFieldKey = 'native_action_attendees_field';
  static const String recipientFieldKey = 'native_action_recipient_field';
  static const String subjectFieldKey = 'native_action_subject_field';
  static const String bodyFieldKey = 'native_action_body_field';
  static const String cancelButtonKey = 'native_action_cancel_button';
  static const String confirmButtonKey = 'native_action_confirm_button';

  // Layout Metrics
  static const double timeRowBreakpoint = 420.0;
  static const int singleLineMinLines = 1;
  static const int compactFieldMaxLines = 2;
  static const int bodyMaxLines = 4;
  static const double uriBadgeFontSize = 11.0;
  static const double uriBadgeMaxWidth = 160.0;
  static const double uriBadgeFillAlpha = 0.12;
  static const double uriBadgeBorderAlpha = 0.35;
}
