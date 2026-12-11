// coverage:ignore-file
// GENERATED CODE - DO NOT MODIFY BY HAND
// ignore_for_file: type=lint
// ignore_for_file: unused_element, deprecated_member_use, deprecated_member_use_from_same_package, use_function_type_syntax_for_parameters, unnecessary_const, avoid_init_to_null, invalid_override_different_default_values_named, prefer_expression_function_bodies, annotate_overrides, invalid_annotation_target, unnecessary_question_mark

part of 'scripts.dart';

// **************************************************************************
// FreezedGenerator
// **************************************************************************

T _$identity<T>(T value) => value;

final _privateConstructorUsedError = UnsupportedError(
    'It seems like you constructed your class using `MyClass._()`. This constructor is only meant to be used by freezed and you are not supposed to need it nor use it.\nPlease check the documentation here for more information: https://github.com/rrousselGit/freezed#adding-getters-and-methods-to-our-models');

/// @nodoc
mixin _$ScheduleSpec {
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt seconds) delaySeconds,
    required TResult Function(String expr) cron,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt seconds)? delaySeconds,
    TResult? Function(String expr)? cron,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt seconds)? delaySeconds,
    TResult Function(String expr)? cron,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScheduleSpec_DelaySeconds value) delaySeconds,
    required TResult Function(ScheduleSpec_Cron value) cron,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScheduleSpec_DelaySeconds value)? delaySeconds,
    TResult? Function(ScheduleSpec_Cron value)? cron,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScheduleSpec_DelaySeconds value)? delaySeconds,
    TResult Function(ScheduleSpec_Cron value)? cron,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class $ScheduleSpecCopyWith<$Res> {
  factory $ScheduleSpecCopyWith(
          ScheduleSpec value, $Res Function(ScheduleSpec) then) =
      _$ScheduleSpecCopyWithImpl<$Res, ScheduleSpec>;
}

/// @nodoc
class _$ScheduleSpecCopyWithImpl<$Res, $Val extends ScheduleSpec>
    implements $ScheduleSpecCopyWith<$Res> {
  _$ScheduleSpecCopyWithImpl(this._value, this._then);

  // ignore: unused_field
  final $Val _value;
  // ignore: unused_field
  final $Res Function($Val) _then;

  /// Create a copy of ScheduleSpec
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc
abstract class _$$ScheduleSpec_DelaySecondsImplCopyWith<$Res> {
  factory _$$ScheduleSpec_DelaySecondsImplCopyWith(
          _$ScheduleSpec_DelaySecondsImpl value,
          $Res Function(_$ScheduleSpec_DelaySecondsImpl) then) =
      __$$ScheduleSpec_DelaySecondsImplCopyWithImpl<$Res>;
  @useResult
  $Res call({BigInt seconds});
}

/// @nodoc
class __$$ScheduleSpec_DelaySecondsImplCopyWithImpl<$Res>
    extends _$ScheduleSpecCopyWithImpl<$Res, _$ScheduleSpec_DelaySecondsImpl>
    implements _$$ScheduleSpec_DelaySecondsImplCopyWith<$Res> {
  __$$ScheduleSpec_DelaySecondsImplCopyWithImpl(
      _$ScheduleSpec_DelaySecondsImpl _value,
      $Res Function(_$ScheduleSpec_DelaySecondsImpl) _then)
      : super(_value, _then);

  /// Create a copy of ScheduleSpec
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? seconds = null,
  }) {
    return _then(_$ScheduleSpec_DelaySecondsImpl(
      seconds: null == seconds
          ? _value.seconds
          : seconds // ignore: cast_nullable_to_non_nullable
              as BigInt,
    ));
  }
}

/// @nodoc

class _$ScheduleSpec_DelaySecondsImpl extends ScheduleSpec_DelaySeconds {
  const _$ScheduleSpec_DelaySecondsImpl({required this.seconds}) : super._();

  /// Delay in seconds from scheduling time.
  @override
  final BigInt seconds;

  @override
  String toString() {
    return 'ScheduleSpec.delaySeconds(seconds: $seconds)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ScheduleSpec_DelaySecondsImpl &&
            (identical(other.seconds, seconds) || other.seconds == seconds));
  }

  @override
  int get hashCode => Object.hash(runtimeType, seconds);

  /// Create a copy of ScheduleSpec
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ScheduleSpec_DelaySecondsImplCopyWith<_$ScheduleSpec_DelaySecondsImpl>
      get copyWith => __$$ScheduleSpec_DelaySecondsImplCopyWithImpl<
          _$ScheduleSpec_DelaySecondsImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt seconds) delaySeconds,
    required TResult Function(String expr) cron,
  }) {
    return delaySeconds(seconds);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt seconds)? delaySeconds,
    TResult? Function(String expr)? cron,
  }) {
    return delaySeconds?.call(seconds);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt seconds)? delaySeconds,
    TResult Function(String expr)? cron,
    required TResult orElse(),
  }) {
    if (delaySeconds != null) {
      return delaySeconds(seconds);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScheduleSpec_DelaySeconds value) delaySeconds,
    required TResult Function(ScheduleSpec_Cron value) cron,
  }) {
    return delaySeconds(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScheduleSpec_DelaySeconds value)? delaySeconds,
    TResult? Function(ScheduleSpec_Cron value)? cron,
  }) {
    return delaySeconds?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScheduleSpec_DelaySeconds value)? delaySeconds,
    TResult Function(ScheduleSpec_Cron value)? cron,
    required TResult orElse(),
  }) {
    if (delaySeconds != null) {
      return delaySeconds(this);
    }
    return orElse();
  }
}

abstract class ScheduleSpec_DelaySeconds extends ScheduleSpec {
  const factory ScheduleSpec_DelaySeconds({required final BigInt seconds}) =
      _$ScheduleSpec_DelaySecondsImpl;
  const ScheduleSpec_DelaySeconds._() : super._();

  /// Delay in seconds from scheduling time.
  BigInt get seconds;

  /// Create a copy of ScheduleSpec
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ScheduleSpec_DelaySecondsImplCopyWith<_$ScheduleSpec_DelaySecondsImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ScheduleSpec_CronImplCopyWith<$Res> {
  factory _$$ScheduleSpec_CronImplCopyWith(_$ScheduleSpec_CronImpl value,
          $Res Function(_$ScheduleSpec_CronImpl) then) =
      __$$ScheduleSpec_CronImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String expr});
}

/// @nodoc
class __$$ScheduleSpec_CronImplCopyWithImpl<$Res>
    extends _$ScheduleSpecCopyWithImpl<$Res, _$ScheduleSpec_CronImpl>
    implements _$$ScheduleSpec_CronImplCopyWith<$Res> {
  __$$ScheduleSpec_CronImplCopyWithImpl(_$ScheduleSpec_CronImpl _value,
      $Res Function(_$ScheduleSpec_CronImpl) _then)
      : super(_value, _then);

  /// Create a copy of ScheduleSpec
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? expr = null,
  }) {
    return _then(_$ScheduleSpec_CronImpl(
      expr: null == expr
          ? _value.expr
          : expr // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ScheduleSpec_CronImpl extends ScheduleSpec_Cron {
  const _$ScheduleSpec_CronImpl({required this.expr}) : super._();

  /// Cron expression.
  @override
  final String expr;

  @override
  String toString() {
    return 'ScheduleSpec.cron(expr: $expr)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ScheduleSpec_CronImpl &&
            (identical(other.expr, expr) || other.expr == expr));
  }

  @override
  int get hashCode => Object.hash(runtimeType, expr);

  /// Create a copy of ScheduleSpec
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ScheduleSpec_CronImplCopyWith<_$ScheduleSpec_CronImpl> get copyWith =>
      __$$ScheduleSpec_CronImplCopyWithImpl<_$ScheduleSpec_CronImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt seconds) delaySeconds,
    required TResult Function(String expr) cron,
  }) {
    return cron(expr);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt seconds)? delaySeconds,
    TResult? Function(String expr)? cron,
  }) {
    return cron?.call(expr);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt seconds)? delaySeconds,
    TResult Function(String expr)? cron,
    required TResult orElse(),
  }) {
    if (cron != null) {
      return cron(expr);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScheduleSpec_DelaySeconds value) delaySeconds,
    required TResult Function(ScheduleSpec_Cron value) cron,
  }) {
    return cron(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScheduleSpec_DelaySeconds value)? delaySeconds,
    TResult? Function(ScheduleSpec_Cron value)? cron,
  }) {
    return cron?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScheduleSpec_DelaySeconds value)? delaySeconds,
    TResult Function(ScheduleSpec_Cron value)? cron,
    required TResult orElse(),
  }) {
    if (cron != null) {
      return cron(this);
    }
    return orElse();
  }
}

abstract class ScheduleSpec_Cron extends ScheduleSpec {
  const factory ScheduleSpec_Cron({required final String expr}) =
      _$ScheduleSpec_CronImpl;
  const ScheduleSpec_Cron._() : super._();

  /// Cron expression.
  String get expr;

  /// Create a copy of ScheduleSpec
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ScheduleSpec_CronImplCopyWith<_$ScheduleSpec_CronImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
mixin _$ScheduledTaskState {
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function() armed,
    required TResult Function(BigInt firedAtMs) fired,
    required TResult Function(String reason) disarmed,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function()? armed,
    TResult? Function(BigInt firedAtMs)? fired,
    TResult? Function(String reason)? disarmed,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function()? armed,
    TResult Function(BigInt firedAtMs)? fired,
    TResult Function(String reason)? disarmed,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScheduledTaskState_Armed value) armed,
    required TResult Function(ScheduledTaskState_Fired value) fired,
    required TResult Function(ScheduledTaskState_Disarmed value) disarmed,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScheduledTaskState_Armed value)? armed,
    TResult? Function(ScheduledTaskState_Fired value)? fired,
    TResult? Function(ScheduledTaskState_Disarmed value)? disarmed,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScheduledTaskState_Armed value)? armed,
    TResult Function(ScheduledTaskState_Fired value)? fired,
    TResult Function(ScheduledTaskState_Disarmed value)? disarmed,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class $ScheduledTaskStateCopyWith<$Res> {
  factory $ScheduledTaskStateCopyWith(
          ScheduledTaskState value, $Res Function(ScheduledTaskState) then) =
      _$ScheduledTaskStateCopyWithImpl<$Res, ScheduledTaskState>;
}

/// @nodoc
class _$ScheduledTaskStateCopyWithImpl<$Res, $Val extends ScheduledTaskState>
    implements $ScheduledTaskStateCopyWith<$Res> {
  _$ScheduledTaskStateCopyWithImpl(this._value, this._then);

  // ignore: unused_field
  final $Val _value;
  // ignore: unused_field
  final $Res Function($Val) _then;

  /// Create a copy of ScheduledTaskState
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc
abstract class _$$ScheduledTaskState_ArmedImplCopyWith<$Res> {
  factory _$$ScheduledTaskState_ArmedImplCopyWith(
          _$ScheduledTaskState_ArmedImpl value,
          $Res Function(_$ScheduledTaskState_ArmedImpl) then) =
      __$$ScheduledTaskState_ArmedImplCopyWithImpl<$Res>;
}

/// @nodoc
class __$$ScheduledTaskState_ArmedImplCopyWithImpl<$Res>
    extends _$ScheduledTaskStateCopyWithImpl<$Res,
        _$ScheduledTaskState_ArmedImpl>
    implements _$$ScheduledTaskState_ArmedImplCopyWith<$Res> {
  __$$ScheduledTaskState_ArmedImplCopyWithImpl(
      _$ScheduledTaskState_ArmedImpl _value,
      $Res Function(_$ScheduledTaskState_ArmedImpl) _then)
      : super(_value, _then);

  /// Create a copy of ScheduledTaskState
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc

class _$ScheduledTaskState_ArmedImpl extends ScheduledTaskState_Armed {
  const _$ScheduledTaskState_ArmedImpl() : super._();

  @override
  String toString() {
    return 'ScheduledTaskState.armed()';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ScheduledTaskState_ArmedImpl);
  }

  @override
  int get hashCode => runtimeType.hashCode;

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function() armed,
    required TResult Function(BigInt firedAtMs) fired,
    required TResult Function(String reason) disarmed,
  }) {
    return armed();
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function()? armed,
    TResult? Function(BigInt firedAtMs)? fired,
    TResult? Function(String reason)? disarmed,
  }) {
    return armed?.call();
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function()? armed,
    TResult Function(BigInt firedAtMs)? fired,
    TResult Function(String reason)? disarmed,
    required TResult orElse(),
  }) {
    if (armed != null) {
      return armed();
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScheduledTaskState_Armed value) armed,
    required TResult Function(ScheduledTaskState_Fired value) fired,
    required TResult Function(ScheduledTaskState_Disarmed value) disarmed,
  }) {
    return armed(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScheduledTaskState_Armed value)? armed,
    TResult? Function(ScheduledTaskState_Fired value)? fired,
    TResult? Function(ScheduledTaskState_Disarmed value)? disarmed,
  }) {
    return armed?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScheduledTaskState_Armed value)? armed,
    TResult Function(ScheduledTaskState_Fired value)? fired,
    TResult Function(ScheduledTaskState_Disarmed value)? disarmed,
    required TResult orElse(),
  }) {
    if (armed != null) {
      return armed(this);
    }
    return orElse();
  }
}

abstract class ScheduledTaskState_Armed extends ScheduledTaskState {
  const factory ScheduledTaskState_Armed() = _$ScheduledTaskState_ArmedImpl;
  const ScheduledTaskState_Armed._() : super._();
}

/// @nodoc
abstract class _$$ScheduledTaskState_FiredImplCopyWith<$Res> {
  factory _$$ScheduledTaskState_FiredImplCopyWith(
          _$ScheduledTaskState_FiredImpl value,
          $Res Function(_$ScheduledTaskState_FiredImpl) then) =
      __$$ScheduledTaskState_FiredImplCopyWithImpl<$Res>;
  @useResult
  $Res call({BigInt firedAtMs});
}

/// @nodoc
class __$$ScheduledTaskState_FiredImplCopyWithImpl<$Res>
    extends _$ScheduledTaskStateCopyWithImpl<$Res,
        _$ScheduledTaskState_FiredImpl>
    implements _$$ScheduledTaskState_FiredImplCopyWith<$Res> {
  __$$ScheduledTaskState_FiredImplCopyWithImpl(
      _$ScheduledTaskState_FiredImpl _value,
      $Res Function(_$ScheduledTaskState_FiredImpl) _then)
      : super(_value, _then);

  /// Create a copy of ScheduledTaskState
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? firedAtMs = null,
  }) {
    return _then(_$ScheduledTaskState_FiredImpl(
      firedAtMs: null == firedAtMs
          ? _value.firedAtMs
          : firedAtMs // ignore: cast_nullable_to_non_nullable
              as BigInt,
    ));
  }
}

/// @nodoc

class _$ScheduledTaskState_FiredImpl extends ScheduledTaskState_Fired {
  const _$ScheduledTaskState_FiredImpl({required this.firedAtMs}) : super._();

  /// Timestamp of the firing in milliseconds since the Unix epoch.
  @override
  final BigInt firedAtMs;

  @override
  String toString() {
    return 'ScheduledTaskState.fired(firedAtMs: $firedAtMs)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ScheduledTaskState_FiredImpl &&
            (identical(other.firedAtMs, firedAtMs) ||
                other.firedAtMs == firedAtMs));
  }

  @override
  int get hashCode => Object.hash(runtimeType, firedAtMs);

  /// Create a copy of ScheduledTaskState
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ScheduledTaskState_FiredImplCopyWith<_$ScheduledTaskState_FiredImpl>
      get copyWith => __$$ScheduledTaskState_FiredImplCopyWithImpl<
          _$ScheduledTaskState_FiredImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function() armed,
    required TResult Function(BigInt firedAtMs) fired,
    required TResult Function(String reason) disarmed,
  }) {
    return fired(firedAtMs);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function()? armed,
    TResult? Function(BigInt firedAtMs)? fired,
    TResult? Function(String reason)? disarmed,
  }) {
    return fired?.call(firedAtMs);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function()? armed,
    TResult Function(BigInt firedAtMs)? fired,
    TResult Function(String reason)? disarmed,
    required TResult orElse(),
  }) {
    if (fired != null) {
      return fired(firedAtMs);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScheduledTaskState_Armed value) armed,
    required TResult Function(ScheduledTaskState_Fired value) fired,
    required TResult Function(ScheduledTaskState_Disarmed value) disarmed,
  }) {
    return fired(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScheduledTaskState_Armed value)? armed,
    TResult? Function(ScheduledTaskState_Fired value)? fired,
    TResult? Function(ScheduledTaskState_Disarmed value)? disarmed,
  }) {
    return fired?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScheduledTaskState_Armed value)? armed,
    TResult Function(ScheduledTaskState_Fired value)? fired,
    TResult Function(ScheduledTaskState_Disarmed value)? disarmed,
    required TResult orElse(),
  }) {
    if (fired != null) {
      return fired(this);
    }
    return orElse();
  }
}

abstract class ScheduledTaskState_Fired extends ScheduledTaskState {
  const factory ScheduledTaskState_Fired({required final BigInt firedAtMs}) =
      _$ScheduledTaskState_FiredImpl;
  const ScheduledTaskState_Fired._() : super._();

  /// Timestamp of the firing in milliseconds since the Unix epoch.
  BigInt get firedAtMs;

  /// Create a copy of ScheduledTaskState
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ScheduledTaskState_FiredImplCopyWith<_$ScheduledTaskState_FiredImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ScheduledTaskState_DisarmedImplCopyWith<$Res> {
  factory _$$ScheduledTaskState_DisarmedImplCopyWith(
          _$ScheduledTaskState_DisarmedImpl value,
          $Res Function(_$ScheduledTaskState_DisarmedImpl) then) =
      __$$ScheduledTaskState_DisarmedImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String reason});
}

/// @nodoc
class __$$ScheduledTaskState_DisarmedImplCopyWithImpl<$Res>
    extends _$ScheduledTaskStateCopyWithImpl<$Res,
        _$ScheduledTaskState_DisarmedImpl>
    implements _$$ScheduledTaskState_DisarmedImplCopyWith<$Res> {
  __$$ScheduledTaskState_DisarmedImplCopyWithImpl(
      _$ScheduledTaskState_DisarmedImpl _value,
      $Res Function(_$ScheduledTaskState_DisarmedImpl) _then)
      : super(_value, _then);

  /// Create a copy of ScheduledTaskState
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? reason = null,
  }) {
    return _then(_$ScheduledTaskState_DisarmedImpl(
      reason: null == reason
          ? _value.reason
          : reason // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ScheduledTaskState_DisarmedImpl extends ScheduledTaskState_Disarmed {
  const _$ScheduledTaskState_DisarmedImpl({required this.reason}) : super._();

  /// Reason recorded at cancellation time.
  @override
  final String reason;

  @override
  String toString() {
    return 'ScheduledTaskState.disarmed(reason: $reason)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ScheduledTaskState_DisarmedImpl &&
            (identical(other.reason, reason) || other.reason == reason));
  }

  @override
  int get hashCode => Object.hash(runtimeType, reason);

  /// Create a copy of ScheduledTaskState
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ScheduledTaskState_DisarmedImplCopyWith<_$ScheduledTaskState_DisarmedImpl>
      get copyWith => __$$ScheduledTaskState_DisarmedImplCopyWithImpl<
          _$ScheduledTaskState_DisarmedImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function() armed,
    required TResult Function(BigInt firedAtMs) fired,
    required TResult Function(String reason) disarmed,
  }) {
    return disarmed(reason);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function()? armed,
    TResult? Function(BigInt firedAtMs)? fired,
    TResult? Function(String reason)? disarmed,
  }) {
    return disarmed?.call(reason);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function()? armed,
    TResult Function(BigInt firedAtMs)? fired,
    TResult Function(String reason)? disarmed,
    required TResult orElse(),
  }) {
    if (disarmed != null) {
      return disarmed(reason);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScheduledTaskState_Armed value) armed,
    required TResult Function(ScheduledTaskState_Fired value) fired,
    required TResult Function(ScheduledTaskState_Disarmed value) disarmed,
  }) {
    return disarmed(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScheduledTaskState_Armed value)? armed,
    TResult? Function(ScheduledTaskState_Fired value)? fired,
    TResult? Function(ScheduledTaskState_Disarmed value)? disarmed,
  }) {
    return disarmed?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScheduledTaskState_Armed value)? armed,
    TResult Function(ScheduledTaskState_Fired value)? fired,
    TResult Function(ScheduledTaskState_Disarmed value)? disarmed,
    required TResult orElse(),
  }) {
    if (disarmed != null) {
      return disarmed(this);
    }
    return orElse();
  }
}

abstract class ScheduledTaskState_Disarmed extends ScheduledTaskState {
  const factory ScheduledTaskState_Disarmed({required final String reason}) =
      _$ScheduledTaskState_DisarmedImpl;
  const ScheduledTaskState_Disarmed._() : super._();

  /// Reason recorded at cancellation time.
  String get reason;

  /// Create a copy of ScheduledTaskState
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ScheduledTaskState_DisarmedImplCopyWith<_$ScheduledTaskState_DisarmedImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
mixin _$ScriptRunEvent {
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)
        started,
    required TResult Function(String line) stdout,
    required TResult Function(String line) stderr,
    required TResult Function(String valueJson) returnValue,
    required TResult Function(int code, BigInt durationMs) exited,
    required TResult Function(String reason) denied,
    required TResult Function(ScriptRunner runner, String reason) unavailable,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)?
        started,
    TResult? Function(String line)? stdout,
    TResult? Function(String line)? stderr,
    TResult? Function(String valueJson)? returnValue,
    TResult? Function(int code, BigInt durationMs)? exited,
    TResult? Function(String reason)? denied,
    TResult? Function(ScriptRunner runner, String reason)? unavailable,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)?
        started,
    TResult Function(String line)? stdout,
    TResult Function(String line)? stderr,
    TResult Function(String valueJson)? returnValue,
    TResult Function(int code, BigInt durationMs)? exited,
    TResult Function(String reason)? denied,
    TResult Function(ScriptRunner runner, String reason)? unavailable,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScriptRunEvent_Started value) started,
    required TResult Function(ScriptRunEvent_Stdout value) stdout,
    required TResult Function(ScriptRunEvent_Stderr value) stderr,
    required TResult Function(ScriptRunEvent_ReturnValue value) returnValue,
    required TResult Function(ScriptRunEvent_Exited value) exited,
    required TResult Function(ScriptRunEvent_Denied value) denied,
    required TResult Function(ScriptRunEvent_Unavailable value) unavailable,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScriptRunEvent_Started value)? started,
    TResult? Function(ScriptRunEvent_Stdout value)? stdout,
    TResult? Function(ScriptRunEvent_Stderr value)? stderr,
    TResult? Function(ScriptRunEvent_ReturnValue value)? returnValue,
    TResult? Function(ScriptRunEvent_Exited value)? exited,
    TResult? Function(ScriptRunEvent_Denied value)? denied,
    TResult? Function(ScriptRunEvent_Unavailable value)? unavailable,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScriptRunEvent_Started value)? started,
    TResult Function(ScriptRunEvent_Stdout value)? stdout,
    TResult Function(ScriptRunEvent_Stderr value)? stderr,
    TResult Function(ScriptRunEvent_ReturnValue value)? returnValue,
    TResult Function(ScriptRunEvent_Exited value)? exited,
    TResult Function(ScriptRunEvent_Denied value)? denied,
    TResult Function(ScriptRunEvent_Unavailable value)? unavailable,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class $ScriptRunEventCopyWith<$Res> {
  factory $ScriptRunEventCopyWith(
          ScriptRunEvent value, $Res Function(ScriptRunEvent) then) =
      _$ScriptRunEventCopyWithImpl<$Res, ScriptRunEvent>;
}

/// @nodoc
class _$ScriptRunEventCopyWithImpl<$Res, $Val extends ScriptRunEvent>
    implements $ScriptRunEventCopyWith<$Res> {
  _$ScriptRunEventCopyWithImpl(this._value, this._then);

  // ignore: unused_field
  final $Val _value;
  // ignore: unused_field
  final $Res Function($Val) _then;

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc
abstract class _$$ScriptRunEvent_StartedImplCopyWith<$Res> {
  factory _$$ScriptRunEvent_StartedImplCopyWith(
          _$ScriptRunEvent_StartedImpl value,
          $Res Function(_$ScriptRunEvent_StartedImpl) then) =
      __$$ScriptRunEvent_StartedImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String commandLine, ScriptRunner runner, BigInt startedAtMs});
}

/// @nodoc
class __$$ScriptRunEvent_StartedImplCopyWithImpl<$Res>
    extends _$ScriptRunEventCopyWithImpl<$Res, _$ScriptRunEvent_StartedImpl>
    implements _$$ScriptRunEvent_StartedImplCopyWith<$Res> {
  __$$ScriptRunEvent_StartedImplCopyWithImpl(
      _$ScriptRunEvent_StartedImpl _value,
      $Res Function(_$ScriptRunEvent_StartedImpl) _then)
      : super(_value, _then);

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? commandLine = null,
    Object? runner = null,
    Object? startedAtMs = null,
  }) {
    return _then(_$ScriptRunEvent_StartedImpl(
      commandLine: null == commandLine
          ? _value.commandLine
          : commandLine // ignore: cast_nullable_to_non_nullable
              as String,
      runner: null == runner
          ? _value.runner
          : runner // ignore: cast_nullable_to_non_nullable
              as ScriptRunner,
      startedAtMs: null == startedAtMs
          ? _value.startedAtMs
          : startedAtMs // ignore: cast_nullable_to_non_nullable
              as BigInt,
    ));
  }
}

/// @nodoc

class _$ScriptRunEvent_StartedImpl extends ScriptRunEvent_Started {
  const _$ScriptRunEvent_StartedImpl(
      {required this.commandLine,
      required this.runner,
      required this.startedAtMs})
      : super._();

  /// Human-readable command line that was executed.
  @override
  final String commandLine;

  /// Runner that executes the script.
  @override
  final ScriptRunner runner;

  /// Wall-clock start timestamp in milliseconds since the Unix epoch.
  @override
  final BigInt startedAtMs;

  @override
  String toString() {
    return 'ScriptRunEvent.started(commandLine: $commandLine, runner: $runner, startedAtMs: $startedAtMs)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ScriptRunEvent_StartedImpl &&
            (identical(other.commandLine, commandLine) ||
                other.commandLine == commandLine) &&
            (identical(other.runner, runner) || other.runner == runner) &&
            (identical(other.startedAtMs, startedAtMs) ||
                other.startedAtMs == startedAtMs));
  }

  @override
  int get hashCode =>
      Object.hash(runtimeType, commandLine, runner, startedAtMs);

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ScriptRunEvent_StartedImplCopyWith<_$ScriptRunEvent_StartedImpl>
      get copyWith => __$$ScriptRunEvent_StartedImplCopyWithImpl<
          _$ScriptRunEvent_StartedImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)
        started,
    required TResult Function(String line) stdout,
    required TResult Function(String line) stderr,
    required TResult Function(String valueJson) returnValue,
    required TResult Function(int code, BigInt durationMs) exited,
    required TResult Function(String reason) denied,
    required TResult Function(ScriptRunner runner, String reason) unavailable,
  }) {
    return started(commandLine, runner, startedAtMs);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)?
        started,
    TResult? Function(String line)? stdout,
    TResult? Function(String line)? stderr,
    TResult? Function(String valueJson)? returnValue,
    TResult? Function(int code, BigInt durationMs)? exited,
    TResult? Function(String reason)? denied,
    TResult? Function(ScriptRunner runner, String reason)? unavailable,
  }) {
    return started?.call(commandLine, runner, startedAtMs);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)?
        started,
    TResult Function(String line)? stdout,
    TResult Function(String line)? stderr,
    TResult Function(String valueJson)? returnValue,
    TResult Function(int code, BigInt durationMs)? exited,
    TResult Function(String reason)? denied,
    TResult Function(ScriptRunner runner, String reason)? unavailable,
    required TResult orElse(),
  }) {
    if (started != null) {
      return started(commandLine, runner, startedAtMs);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScriptRunEvent_Started value) started,
    required TResult Function(ScriptRunEvent_Stdout value) stdout,
    required TResult Function(ScriptRunEvent_Stderr value) stderr,
    required TResult Function(ScriptRunEvent_ReturnValue value) returnValue,
    required TResult Function(ScriptRunEvent_Exited value) exited,
    required TResult Function(ScriptRunEvent_Denied value) denied,
    required TResult Function(ScriptRunEvent_Unavailable value) unavailable,
  }) {
    return started(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScriptRunEvent_Started value)? started,
    TResult? Function(ScriptRunEvent_Stdout value)? stdout,
    TResult? Function(ScriptRunEvent_Stderr value)? stderr,
    TResult? Function(ScriptRunEvent_ReturnValue value)? returnValue,
    TResult? Function(ScriptRunEvent_Exited value)? exited,
    TResult? Function(ScriptRunEvent_Denied value)? denied,
    TResult? Function(ScriptRunEvent_Unavailable value)? unavailable,
  }) {
    return started?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScriptRunEvent_Started value)? started,
    TResult Function(ScriptRunEvent_Stdout value)? stdout,
    TResult Function(ScriptRunEvent_Stderr value)? stderr,
    TResult Function(ScriptRunEvent_ReturnValue value)? returnValue,
    TResult Function(ScriptRunEvent_Exited value)? exited,
    TResult Function(ScriptRunEvent_Denied value)? denied,
    TResult Function(ScriptRunEvent_Unavailable value)? unavailable,
    required TResult orElse(),
  }) {
    if (started != null) {
      return started(this);
    }
    return orElse();
  }
}

abstract class ScriptRunEvent_Started extends ScriptRunEvent {
  const factory ScriptRunEvent_Started(
      {required final String commandLine,
      required final ScriptRunner runner,
      required final BigInt startedAtMs}) = _$ScriptRunEvent_StartedImpl;
  const ScriptRunEvent_Started._() : super._();

  /// Human-readable command line that was executed.
  String get commandLine;

  /// Runner that executes the script.
  ScriptRunner get runner;

  /// Wall-clock start timestamp in milliseconds since the Unix epoch.
  BigInt get startedAtMs;

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ScriptRunEvent_StartedImplCopyWith<_$ScriptRunEvent_StartedImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ScriptRunEvent_StdoutImplCopyWith<$Res> {
  factory _$$ScriptRunEvent_StdoutImplCopyWith(
          _$ScriptRunEvent_StdoutImpl value,
          $Res Function(_$ScriptRunEvent_StdoutImpl) then) =
      __$$ScriptRunEvent_StdoutImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String line});
}

/// @nodoc
class __$$ScriptRunEvent_StdoutImplCopyWithImpl<$Res>
    extends _$ScriptRunEventCopyWithImpl<$Res, _$ScriptRunEvent_StdoutImpl>
    implements _$$ScriptRunEvent_StdoutImplCopyWith<$Res> {
  __$$ScriptRunEvent_StdoutImplCopyWithImpl(_$ScriptRunEvent_StdoutImpl _value,
      $Res Function(_$ScriptRunEvent_StdoutImpl) _then)
      : super(_value, _then);

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? line = null,
  }) {
    return _then(_$ScriptRunEvent_StdoutImpl(
      line: null == line
          ? _value.line
          : line // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ScriptRunEvent_StdoutImpl extends ScriptRunEvent_Stdout {
  const _$ScriptRunEvent_StdoutImpl({required this.line}) : super._();

  /// Line content without the trailing newline.
  @override
  final String line;

  @override
  String toString() {
    return 'ScriptRunEvent.stdout(line: $line)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ScriptRunEvent_StdoutImpl &&
            (identical(other.line, line) || other.line == line));
  }

  @override
  int get hashCode => Object.hash(runtimeType, line);

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ScriptRunEvent_StdoutImplCopyWith<_$ScriptRunEvent_StdoutImpl>
      get copyWith => __$$ScriptRunEvent_StdoutImplCopyWithImpl<
          _$ScriptRunEvent_StdoutImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)
        started,
    required TResult Function(String line) stdout,
    required TResult Function(String line) stderr,
    required TResult Function(String valueJson) returnValue,
    required TResult Function(int code, BigInt durationMs) exited,
    required TResult Function(String reason) denied,
    required TResult Function(ScriptRunner runner, String reason) unavailable,
  }) {
    return stdout(line);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)?
        started,
    TResult? Function(String line)? stdout,
    TResult? Function(String line)? stderr,
    TResult? Function(String valueJson)? returnValue,
    TResult? Function(int code, BigInt durationMs)? exited,
    TResult? Function(String reason)? denied,
    TResult? Function(ScriptRunner runner, String reason)? unavailable,
  }) {
    return stdout?.call(line);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)?
        started,
    TResult Function(String line)? stdout,
    TResult Function(String line)? stderr,
    TResult Function(String valueJson)? returnValue,
    TResult Function(int code, BigInt durationMs)? exited,
    TResult Function(String reason)? denied,
    TResult Function(ScriptRunner runner, String reason)? unavailable,
    required TResult orElse(),
  }) {
    if (stdout != null) {
      return stdout(line);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScriptRunEvent_Started value) started,
    required TResult Function(ScriptRunEvent_Stdout value) stdout,
    required TResult Function(ScriptRunEvent_Stderr value) stderr,
    required TResult Function(ScriptRunEvent_ReturnValue value) returnValue,
    required TResult Function(ScriptRunEvent_Exited value) exited,
    required TResult Function(ScriptRunEvent_Denied value) denied,
    required TResult Function(ScriptRunEvent_Unavailable value) unavailable,
  }) {
    return stdout(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScriptRunEvent_Started value)? started,
    TResult? Function(ScriptRunEvent_Stdout value)? stdout,
    TResult? Function(ScriptRunEvent_Stderr value)? stderr,
    TResult? Function(ScriptRunEvent_ReturnValue value)? returnValue,
    TResult? Function(ScriptRunEvent_Exited value)? exited,
    TResult? Function(ScriptRunEvent_Denied value)? denied,
    TResult? Function(ScriptRunEvent_Unavailable value)? unavailable,
  }) {
    return stdout?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScriptRunEvent_Started value)? started,
    TResult Function(ScriptRunEvent_Stdout value)? stdout,
    TResult Function(ScriptRunEvent_Stderr value)? stderr,
    TResult Function(ScriptRunEvent_ReturnValue value)? returnValue,
    TResult Function(ScriptRunEvent_Exited value)? exited,
    TResult Function(ScriptRunEvent_Denied value)? denied,
    TResult Function(ScriptRunEvent_Unavailable value)? unavailable,
    required TResult orElse(),
  }) {
    if (stdout != null) {
      return stdout(this);
    }
    return orElse();
  }
}

abstract class ScriptRunEvent_Stdout extends ScriptRunEvent {
  const factory ScriptRunEvent_Stdout({required final String line}) =
      _$ScriptRunEvent_StdoutImpl;
  const ScriptRunEvent_Stdout._() : super._();

  /// Line content without the trailing newline.
  String get line;

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ScriptRunEvent_StdoutImplCopyWith<_$ScriptRunEvent_StdoutImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ScriptRunEvent_StderrImplCopyWith<$Res> {
  factory _$$ScriptRunEvent_StderrImplCopyWith(
          _$ScriptRunEvent_StderrImpl value,
          $Res Function(_$ScriptRunEvent_StderrImpl) then) =
      __$$ScriptRunEvent_StderrImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String line});
}

/// @nodoc
class __$$ScriptRunEvent_StderrImplCopyWithImpl<$Res>
    extends _$ScriptRunEventCopyWithImpl<$Res, _$ScriptRunEvent_StderrImpl>
    implements _$$ScriptRunEvent_StderrImplCopyWith<$Res> {
  __$$ScriptRunEvent_StderrImplCopyWithImpl(_$ScriptRunEvent_StderrImpl _value,
      $Res Function(_$ScriptRunEvent_StderrImpl) _then)
      : super(_value, _then);

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? line = null,
  }) {
    return _then(_$ScriptRunEvent_StderrImpl(
      line: null == line
          ? _value.line
          : line // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ScriptRunEvent_StderrImpl extends ScriptRunEvent_Stderr {
  const _$ScriptRunEvent_StderrImpl({required this.line}) : super._();

  /// Line content without the trailing newline.
  @override
  final String line;

  @override
  String toString() {
    return 'ScriptRunEvent.stderr(line: $line)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ScriptRunEvent_StderrImpl &&
            (identical(other.line, line) || other.line == line));
  }

  @override
  int get hashCode => Object.hash(runtimeType, line);

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ScriptRunEvent_StderrImplCopyWith<_$ScriptRunEvent_StderrImpl>
      get copyWith => __$$ScriptRunEvent_StderrImplCopyWithImpl<
          _$ScriptRunEvent_StderrImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)
        started,
    required TResult Function(String line) stdout,
    required TResult Function(String line) stderr,
    required TResult Function(String valueJson) returnValue,
    required TResult Function(int code, BigInt durationMs) exited,
    required TResult Function(String reason) denied,
    required TResult Function(ScriptRunner runner, String reason) unavailable,
  }) {
    return stderr(line);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)?
        started,
    TResult? Function(String line)? stdout,
    TResult? Function(String line)? stderr,
    TResult? Function(String valueJson)? returnValue,
    TResult? Function(int code, BigInt durationMs)? exited,
    TResult? Function(String reason)? denied,
    TResult? Function(ScriptRunner runner, String reason)? unavailable,
  }) {
    return stderr?.call(line);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)?
        started,
    TResult Function(String line)? stdout,
    TResult Function(String line)? stderr,
    TResult Function(String valueJson)? returnValue,
    TResult Function(int code, BigInt durationMs)? exited,
    TResult Function(String reason)? denied,
    TResult Function(ScriptRunner runner, String reason)? unavailable,
    required TResult orElse(),
  }) {
    if (stderr != null) {
      return stderr(line);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScriptRunEvent_Started value) started,
    required TResult Function(ScriptRunEvent_Stdout value) stdout,
    required TResult Function(ScriptRunEvent_Stderr value) stderr,
    required TResult Function(ScriptRunEvent_ReturnValue value) returnValue,
    required TResult Function(ScriptRunEvent_Exited value) exited,
    required TResult Function(ScriptRunEvent_Denied value) denied,
    required TResult Function(ScriptRunEvent_Unavailable value) unavailable,
  }) {
    return stderr(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScriptRunEvent_Started value)? started,
    TResult? Function(ScriptRunEvent_Stdout value)? stdout,
    TResult? Function(ScriptRunEvent_Stderr value)? stderr,
    TResult? Function(ScriptRunEvent_ReturnValue value)? returnValue,
    TResult? Function(ScriptRunEvent_Exited value)? exited,
    TResult? Function(ScriptRunEvent_Denied value)? denied,
    TResult? Function(ScriptRunEvent_Unavailable value)? unavailable,
  }) {
    return stderr?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScriptRunEvent_Started value)? started,
    TResult Function(ScriptRunEvent_Stdout value)? stdout,
    TResult Function(ScriptRunEvent_Stderr value)? stderr,
    TResult Function(ScriptRunEvent_ReturnValue value)? returnValue,
    TResult Function(ScriptRunEvent_Exited value)? exited,
    TResult Function(ScriptRunEvent_Denied value)? denied,
    TResult Function(ScriptRunEvent_Unavailable value)? unavailable,
    required TResult orElse(),
  }) {
    if (stderr != null) {
      return stderr(this);
    }
    return orElse();
  }
}

abstract class ScriptRunEvent_Stderr extends ScriptRunEvent {
  const factory ScriptRunEvent_Stderr({required final String line}) =
      _$ScriptRunEvent_StderrImpl;
  const ScriptRunEvent_Stderr._() : super._();

  /// Line content without the trailing newline.
  String get line;

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ScriptRunEvent_StderrImplCopyWith<_$ScriptRunEvent_StderrImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ScriptRunEvent_ReturnValueImplCopyWith<$Res> {
  factory _$$ScriptRunEvent_ReturnValueImplCopyWith(
          _$ScriptRunEvent_ReturnValueImpl value,
          $Res Function(_$ScriptRunEvent_ReturnValueImpl) then) =
      __$$ScriptRunEvent_ReturnValueImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String valueJson});
}

/// @nodoc
class __$$ScriptRunEvent_ReturnValueImplCopyWithImpl<$Res>
    extends _$ScriptRunEventCopyWithImpl<$Res, _$ScriptRunEvent_ReturnValueImpl>
    implements _$$ScriptRunEvent_ReturnValueImplCopyWith<$Res> {
  __$$ScriptRunEvent_ReturnValueImplCopyWithImpl(
      _$ScriptRunEvent_ReturnValueImpl _value,
      $Res Function(_$ScriptRunEvent_ReturnValueImpl) _then)
      : super(_value, _then);

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? valueJson = null,
  }) {
    return _then(_$ScriptRunEvent_ReturnValueImpl(
      valueJson: null == valueJson
          ? _value.valueJson
          : valueJson // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ScriptRunEvent_ReturnValueImpl extends ScriptRunEvent_ReturnValue {
  const _$ScriptRunEvent_ReturnValueImpl({required this.valueJson}) : super._();

  /// JSON serialization of the return value.
  @override
  final String valueJson;

  @override
  String toString() {
    return 'ScriptRunEvent.returnValue(valueJson: $valueJson)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ScriptRunEvent_ReturnValueImpl &&
            (identical(other.valueJson, valueJson) ||
                other.valueJson == valueJson));
  }

  @override
  int get hashCode => Object.hash(runtimeType, valueJson);

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ScriptRunEvent_ReturnValueImplCopyWith<_$ScriptRunEvent_ReturnValueImpl>
      get copyWith => __$$ScriptRunEvent_ReturnValueImplCopyWithImpl<
          _$ScriptRunEvent_ReturnValueImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)
        started,
    required TResult Function(String line) stdout,
    required TResult Function(String line) stderr,
    required TResult Function(String valueJson) returnValue,
    required TResult Function(int code, BigInt durationMs) exited,
    required TResult Function(String reason) denied,
    required TResult Function(ScriptRunner runner, String reason) unavailable,
  }) {
    return returnValue(valueJson);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)?
        started,
    TResult? Function(String line)? stdout,
    TResult? Function(String line)? stderr,
    TResult? Function(String valueJson)? returnValue,
    TResult? Function(int code, BigInt durationMs)? exited,
    TResult? Function(String reason)? denied,
    TResult? Function(ScriptRunner runner, String reason)? unavailable,
  }) {
    return returnValue?.call(valueJson);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)?
        started,
    TResult Function(String line)? stdout,
    TResult Function(String line)? stderr,
    TResult Function(String valueJson)? returnValue,
    TResult Function(int code, BigInt durationMs)? exited,
    TResult Function(String reason)? denied,
    TResult Function(ScriptRunner runner, String reason)? unavailable,
    required TResult orElse(),
  }) {
    if (returnValue != null) {
      return returnValue(valueJson);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScriptRunEvent_Started value) started,
    required TResult Function(ScriptRunEvent_Stdout value) stdout,
    required TResult Function(ScriptRunEvent_Stderr value) stderr,
    required TResult Function(ScriptRunEvent_ReturnValue value) returnValue,
    required TResult Function(ScriptRunEvent_Exited value) exited,
    required TResult Function(ScriptRunEvent_Denied value) denied,
    required TResult Function(ScriptRunEvent_Unavailable value) unavailable,
  }) {
    return returnValue(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScriptRunEvent_Started value)? started,
    TResult? Function(ScriptRunEvent_Stdout value)? stdout,
    TResult? Function(ScriptRunEvent_Stderr value)? stderr,
    TResult? Function(ScriptRunEvent_ReturnValue value)? returnValue,
    TResult? Function(ScriptRunEvent_Exited value)? exited,
    TResult? Function(ScriptRunEvent_Denied value)? denied,
    TResult? Function(ScriptRunEvent_Unavailable value)? unavailable,
  }) {
    return returnValue?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScriptRunEvent_Started value)? started,
    TResult Function(ScriptRunEvent_Stdout value)? stdout,
    TResult Function(ScriptRunEvent_Stderr value)? stderr,
    TResult Function(ScriptRunEvent_ReturnValue value)? returnValue,
    TResult Function(ScriptRunEvent_Exited value)? exited,
    TResult Function(ScriptRunEvent_Denied value)? denied,
    TResult Function(ScriptRunEvent_Unavailable value)? unavailable,
    required TResult orElse(),
  }) {
    if (returnValue != null) {
      return returnValue(this);
    }
    return orElse();
  }
}

abstract class ScriptRunEvent_ReturnValue extends ScriptRunEvent {
  const factory ScriptRunEvent_ReturnValue({required final String valueJson}) =
      _$ScriptRunEvent_ReturnValueImpl;
  const ScriptRunEvent_ReturnValue._() : super._();

  /// JSON serialization of the return value.
  String get valueJson;

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ScriptRunEvent_ReturnValueImplCopyWith<_$ScriptRunEvent_ReturnValueImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ScriptRunEvent_ExitedImplCopyWith<$Res> {
  factory _$$ScriptRunEvent_ExitedImplCopyWith(
          _$ScriptRunEvent_ExitedImpl value,
          $Res Function(_$ScriptRunEvent_ExitedImpl) then) =
      __$$ScriptRunEvent_ExitedImplCopyWithImpl<$Res>;
  @useResult
  $Res call({int code, BigInt durationMs});
}

/// @nodoc
class __$$ScriptRunEvent_ExitedImplCopyWithImpl<$Res>
    extends _$ScriptRunEventCopyWithImpl<$Res, _$ScriptRunEvent_ExitedImpl>
    implements _$$ScriptRunEvent_ExitedImplCopyWith<$Res> {
  __$$ScriptRunEvent_ExitedImplCopyWithImpl(_$ScriptRunEvent_ExitedImpl _value,
      $Res Function(_$ScriptRunEvent_ExitedImpl) _then)
      : super(_value, _then);

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? code = null,
    Object? durationMs = null,
  }) {
    return _then(_$ScriptRunEvent_ExitedImpl(
      code: null == code
          ? _value.code
          : code // ignore: cast_nullable_to_non_nullable
              as int,
      durationMs: null == durationMs
          ? _value.durationMs
          : durationMs // ignore: cast_nullable_to_non_nullable
              as BigInt,
    ));
  }
}

/// @nodoc

class _$ScriptRunEvent_ExitedImpl extends ScriptRunEvent_Exited {
  const _$ScriptRunEvent_ExitedImpl(
      {required this.code, required this.durationMs})
      : super._();

  /// Process exit code or interpreter status.
  @override
  final int code;

  /// Wall-clock duration in milliseconds.
  @override
  final BigInt durationMs;

  @override
  String toString() {
    return 'ScriptRunEvent.exited(code: $code, durationMs: $durationMs)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ScriptRunEvent_ExitedImpl &&
            (identical(other.code, code) || other.code == code) &&
            (identical(other.durationMs, durationMs) ||
                other.durationMs == durationMs));
  }

  @override
  int get hashCode => Object.hash(runtimeType, code, durationMs);

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ScriptRunEvent_ExitedImplCopyWith<_$ScriptRunEvent_ExitedImpl>
      get copyWith => __$$ScriptRunEvent_ExitedImplCopyWithImpl<
          _$ScriptRunEvent_ExitedImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)
        started,
    required TResult Function(String line) stdout,
    required TResult Function(String line) stderr,
    required TResult Function(String valueJson) returnValue,
    required TResult Function(int code, BigInt durationMs) exited,
    required TResult Function(String reason) denied,
    required TResult Function(ScriptRunner runner, String reason) unavailable,
  }) {
    return exited(code, durationMs);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)?
        started,
    TResult? Function(String line)? stdout,
    TResult? Function(String line)? stderr,
    TResult? Function(String valueJson)? returnValue,
    TResult? Function(int code, BigInt durationMs)? exited,
    TResult? Function(String reason)? denied,
    TResult? Function(ScriptRunner runner, String reason)? unavailable,
  }) {
    return exited?.call(code, durationMs);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)?
        started,
    TResult Function(String line)? stdout,
    TResult Function(String line)? stderr,
    TResult Function(String valueJson)? returnValue,
    TResult Function(int code, BigInt durationMs)? exited,
    TResult Function(String reason)? denied,
    TResult Function(ScriptRunner runner, String reason)? unavailable,
    required TResult orElse(),
  }) {
    if (exited != null) {
      return exited(code, durationMs);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScriptRunEvent_Started value) started,
    required TResult Function(ScriptRunEvent_Stdout value) stdout,
    required TResult Function(ScriptRunEvent_Stderr value) stderr,
    required TResult Function(ScriptRunEvent_ReturnValue value) returnValue,
    required TResult Function(ScriptRunEvent_Exited value) exited,
    required TResult Function(ScriptRunEvent_Denied value) denied,
    required TResult Function(ScriptRunEvent_Unavailable value) unavailable,
  }) {
    return exited(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScriptRunEvent_Started value)? started,
    TResult? Function(ScriptRunEvent_Stdout value)? stdout,
    TResult? Function(ScriptRunEvent_Stderr value)? stderr,
    TResult? Function(ScriptRunEvent_ReturnValue value)? returnValue,
    TResult? Function(ScriptRunEvent_Exited value)? exited,
    TResult? Function(ScriptRunEvent_Denied value)? denied,
    TResult? Function(ScriptRunEvent_Unavailable value)? unavailable,
  }) {
    return exited?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScriptRunEvent_Started value)? started,
    TResult Function(ScriptRunEvent_Stdout value)? stdout,
    TResult Function(ScriptRunEvent_Stderr value)? stderr,
    TResult Function(ScriptRunEvent_ReturnValue value)? returnValue,
    TResult Function(ScriptRunEvent_Exited value)? exited,
    TResult Function(ScriptRunEvent_Denied value)? denied,
    TResult Function(ScriptRunEvent_Unavailable value)? unavailable,
    required TResult orElse(),
  }) {
    if (exited != null) {
      return exited(this);
    }
    return orElse();
  }
}

abstract class ScriptRunEvent_Exited extends ScriptRunEvent {
  const factory ScriptRunEvent_Exited(
      {required final int code,
      required final BigInt durationMs}) = _$ScriptRunEvent_ExitedImpl;
  const ScriptRunEvent_Exited._() : super._();

  /// Process exit code or interpreter status.
  int get code;

  /// Wall-clock duration in milliseconds.
  BigInt get durationMs;

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ScriptRunEvent_ExitedImplCopyWith<_$ScriptRunEvent_ExitedImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ScriptRunEvent_DeniedImplCopyWith<$Res> {
  factory _$$ScriptRunEvent_DeniedImplCopyWith(
          _$ScriptRunEvent_DeniedImpl value,
          $Res Function(_$ScriptRunEvent_DeniedImpl) then) =
      __$$ScriptRunEvent_DeniedImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String reason});
}

/// @nodoc
class __$$ScriptRunEvent_DeniedImplCopyWithImpl<$Res>
    extends _$ScriptRunEventCopyWithImpl<$Res, _$ScriptRunEvent_DeniedImpl>
    implements _$$ScriptRunEvent_DeniedImplCopyWith<$Res> {
  __$$ScriptRunEvent_DeniedImplCopyWithImpl(_$ScriptRunEvent_DeniedImpl _value,
      $Res Function(_$ScriptRunEvent_DeniedImpl) _then)
      : super(_value, _then);

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? reason = null,
  }) {
    return _then(_$ScriptRunEvent_DeniedImpl(
      reason: null == reason
          ? _value.reason
          : reason // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ScriptRunEvent_DeniedImpl extends ScriptRunEvent_Denied {
  const _$ScriptRunEvent_DeniedImpl({required this.reason}) : super._();

  /// Reason reported by the policy or sandbox.
  @override
  final String reason;

  @override
  String toString() {
    return 'ScriptRunEvent.denied(reason: $reason)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ScriptRunEvent_DeniedImpl &&
            (identical(other.reason, reason) || other.reason == reason));
  }

  @override
  int get hashCode => Object.hash(runtimeType, reason);

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ScriptRunEvent_DeniedImplCopyWith<_$ScriptRunEvent_DeniedImpl>
      get copyWith => __$$ScriptRunEvent_DeniedImplCopyWithImpl<
          _$ScriptRunEvent_DeniedImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)
        started,
    required TResult Function(String line) stdout,
    required TResult Function(String line) stderr,
    required TResult Function(String valueJson) returnValue,
    required TResult Function(int code, BigInt durationMs) exited,
    required TResult Function(String reason) denied,
    required TResult Function(ScriptRunner runner, String reason) unavailable,
  }) {
    return denied(reason);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)?
        started,
    TResult? Function(String line)? stdout,
    TResult? Function(String line)? stderr,
    TResult? Function(String valueJson)? returnValue,
    TResult? Function(int code, BigInt durationMs)? exited,
    TResult? Function(String reason)? denied,
    TResult? Function(ScriptRunner runner, String reason)? unavailable,
  }) {
    return denied?.call(reason);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)?
        started,
    TResult Function(String line)? stdout,
    TResult Function(String line)? stderr,
    TResult Function(String valueJson)? returnValue,
    TResult Function(int code, BigInt durationMs)? exited,
    TResult Function(String reason)? denied,
    TResult Function(ScriptRunner runner, String reason)? unavailable,
    required TResult orElse(),
  }) {
    if (denied != null) {
      return denied(reason);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScriptRunEvent_Started value) started,
    required TResult Function(ScriptRunEvent_Stdout value) stdout,
    required TResult Function(ScriptRunEvent_Stderr value) stderr,
    required TResult Function(ScriptRunEvent_ReturnValue value) returnValue,
    required TResult Function(ScriptRunEvent_Exited value) exited,
    required TResult Function(ScriptRunEvent_Denied value) denied,
    required TResult Function(ScriptRunEvent_Unavailable value) unavailable,
  }) {
    return denied(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScriptRunEvent_Started value)? started,
    TResult? Function(ScriptRunEvent_Stdout value)? stdout,
    TResult? Function(ScriptRunEvent_Stderr value)? stderr,
    TResult? Function(ScriptRunEvent_ReturnValue value)? returnValue,
    TResult? Function(ScriptRunEvent_Exited value)? exited,
    TResult? Function(ScriptRunEvent_Denied value)? denied,
    TResult? Function(ScriptRunEvent_Unavailable value)? unavailable,
  }) {
    return denied?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScriptRunEvent_Started value)? started,
    TResult Function(ScriptRunEvent_Stdout value)? stdout,
    TResult Function(ScriptRunEvent_Stderr value)? stderr,
    TResult Function(ScriptRunEvent_ReturnValue value)? returnValue,
    TResult Function(ScriptRunEvent_Exited value)? exited,
    TResult Function(ScriptRunEvent_Denied value)? denied,
    TResult Function(ScriptRunEvent_Unavailable value)? unavailable,
    required TResult orElse(),
  }) {
    if (denied != null) {
      return denied(this);
    }
    return orElse();
  }
}

abstract class ScriptRunEvent_Denied extends ScriptRunEvent {
  const factory ScriptRunEvent_Denied({required final String reason}) =
      _$ScriptRunEvent_DeniedImpl;
  const ScriptRunEvent_Denied._() : super._();

  /// Reason reported by the policy or sandbox.
  String get reason;

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ScriptRunEvent_DeniedImplCopyWith<_$ScriptRunEvent_DeniedImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ScriptRunEvent_UnavailableImplCopyWith<$Res> {
  factory _$$ScriptRunEvent_UnavailableImplCopyWith(
          _$ScriptRunEvent_UnavailableImpl value,
          $Res Function(_$ScriptRunEvent_UnavailableImpl) then) =
      __$$ScriptRunEvent_UnavailableImplCopyWithImpl<$Res>;
  @useResult
  $Res call({ScriptRunner runner, String reason});
}

/// @nodoc
class __$$ScriptRunEvent_UnavailableImplCopyWithImpl<$Res>
    extends _$ScriptRunEventCopyWithImpl<$Res, _$ScriptRunEvent_UnavailableImpl>
    implements _$$ScriptRunEvent_UnavailableImplCopyWith<$Res> {
  __$$ScriptRunEvent_UnavailableImplCopyWithImpl(
      _$ScriptRunEvent_UnavailableImpl _value,
      $Res Function(_$ScriptRunEvent_UnavailableImpl) _then)
      : super(_value, _then);

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? runner = null,
    Object? reason = null,
  }) {
    return _then(_$ScriptRunEvent_UnavailableImpl(
      runner: null == runner
          ? _value.runner
          : runner // ignore: cast_nullable_to_non_nullable
              as ScriptRunner,
      reason: null == reason
          ? _value.reason
          : reason // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ScriptRunEvent_UnavailableImpl extends ScriptRunEvent_Unavailable {
  const _$ScriptRunEvent_UnavailableImpl(
      {required this.runner, required this.reason})
      : super._();

  /// Runner that was requested.
  @override
  final ScriptRunner runner;

  /// Why the runner is unavailable.
  @override
  final String reason;

  @override
  String toString() {
    return 'ScriptRunEvent.unavailable(runner: $runner, reason: $reason)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ScriptRunEvent_UnavailableImpl &&
            (identical(other.runner, runner) || other.runner == runner) &&
            (identical(other.reason, reason) || other.reason == reason));
  }

  @override
  int get hashCode => Object.hash(runtimeType, runner, reason);

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ScriptRunEvent_UnavailableImplCopyWith<_$ScriptRunEvent_UnavailableImpl>
      get copyWith => __$$ScriptRunEvent_UnavailableImplCopyWithImpl<
          _$ScriptRunEvent_UnavailableImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)
        started,
    required TResult Function(String line) stdout,
    required TResult Function(String line) stderr,
    required TResult Function(String valueJson) returnValue,
    required TResult Function(int code, BigInt durationMs) exited,
    required TResult Function(String reason) denied,
    required TResult Function(ScriptRunner runner, String reason) unavailable,
  }) {
    return unavailable(runner, reason);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)?
        started,
    TResult? Function(String line)? stdout,
    TResult? Function(String line)? stderr,
    TResult? Function(String valueJson)? returnValue,
    TResult? Function(int code, BigInt durationMs)? exited,
    TResult? Function(String reason)? denied,
    TResult? Function(ScriptRunner runner, String reason)? unavailable,
  }) {
    return unavailable?.call(runner, reason);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(
            String commandLine, ScriptRunner runner, BigInt startedAtMs)?
        started,
    TResult Function(String line)? stdout,
    TResult Function(String line)? stderr,
    TResult Function(String valueJson)? returnValue,
    TResult Function(int code, BigInt durationMs)? exited,
    TResult Function(String reason)? denied,
    TResult Function(ScriptRunner runner, String reason)? unavailable,
    required TResult orElse(),
  }) {
    if (unavailable != null) {
      return unavailable(runner, reason);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScriptRunEvent_Started value) started,
    required TResult Function(ScriptRunEvent_Stdout value) stdout,
    required TResult Function(ScriptRunEvent_Stderr value) stderr,
    required TResult Function(ScriptRunEvent_ReturnValue value) returnValue,
    required TResult Function(ScriptRunEvent_Exited value) exited,
    required TResult Function(ScriptRunEvent_Denied value) denied,
    required TResult Function(ScriptRunEvent_Unavailable value) unavailable,
  }) {
    return unavailable(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScriptRunEvent_Started value)? started,
    TResult? Function(ScriptRunEvent_Stdout value)? stdout,
    TResult? Function(ScriptRunEvent_Stderr value)? stderr,
    TResult? Function(ScriptRunEvent_ReturnValue value)? returnValue,
    TResult? Function(ScriptRunEvent_Exited value)? exited,
    TResult? Function(ScriptRunEvent_Denied value)? denied,
    TResult? Function(ScriptRunEvent_Unavailable value)? unavailable,
  }) {
    return unavailable?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScriptRunEvent_Started value)? started,
    TResult Function(ScriptRunEvent_Stdout value)? stdout,
    TResult Function(ScriptRunEvent_Stderr value)? stderr,
    TResult Function(ScriptRunEvent_ReturnValue value)? returnValue,
    TResult Function(ScriptRunEvent_Exited value)? exited,
    TResult Function(ScriptRunEvent_Denied value)? denied,
    TResult Function(ScriptRunEvent_Unavailable value)? unavailable,
    required TResult orElse(),
  }) {
    if (unavailable != null) {
      return unavailable(this);
    }
    return orElse();
  }
}

abstract class ScriptRunEvent_Unavailable extends ScriptRunEvent {
  const factory ScriptRunEvent_Unavailable(
      {required final ScriptRunner runner,
      required final String reason}) = _$ScriptRunEvent_UnavailableImpl;
  const ScriptRunEvent_Unavailable._() : super._();

  /// Runner that was requested.
  ScriptRunner get runner;

  /// Why the runner is unavailable.
  String get reason;

  /// Create a copy of ScriptRunEvent
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ScriptRunEvent_UnavailableImplCopyWith<_$ScriptRunEvent_UnavailableImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
mixin _$ScriptRunOutcome {
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(int code) exited,
    required TResult Function(String reason) denied,
    required TResult Function(String reason) unavailable,
    required TResult Function(String reason) failed,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(int code)? exited,
    TResult? Function(String reason)? denied,
    TResult? Function(String reason)? unavailable,
    TResult? Function(String reason)? failed,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(int code)? exited,
    TResult Function(String reason)? denied,
    TResult Function(String reason)? unavailable,
    TResult Function(String reason)? failed,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScriptRunOutcome_Exited value) exited,
    required TResult Function(ScriptRunOutcome_Denied value) denied,
    required TResult Function(ScriptRunOutcome_Unavailable value) unavailable,
    required TResult Function(ScriptRunOutcome_Failed value) failed,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScriptRunOutcome_Exited value)? exited,
    TResult? Function(ScriptRunOutcome_Denied value)? denied,
    TResult? Function(ScriptRunOutcome_Unavailable value)? unavailable,
    TResult? Function(ScriptRunOutcome_Failed value)? failed,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScriptRunOutcome_Exited value)? exited,
    TResult Function(ScriptRunOutcome_Denied value)? denied,
    TResult Function(ScriptRunOutcome_Unavailable value)? unavailable,
    TResult Function(ScriptRunOutcome_Failed value)? failed,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class $ScriptRunOutcomeCopyWith<$Res> {
  factory $ScriptRunOutcomeCopyWith(
          ScriptRunOutcome value, $Res Function(ScriptRunOutcome) then) =
      _$ScriptRunOutcomeCopyWithImpl<$Res, ScriptRunOutcome>;
}

/// @nodoc
class _$ScriptRunOutcomeCopyWithImpl<$Res, $Val extends ScriptRunOutcome>
    implements $ScriptRunOutcomeCopyWith<$Res> {
  _$ScriptRunOutcomeCopyWithImpl(this._value, this._then);

  // ignore: unused_field
  final $Val _value;
  // ignore: unused_field
  final $Res Function($Val) _then;

  /// Create a copy of ScriptRunOutcome
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc
abstract class _$$ScriptRunOutcome_ExitedImplCopyWith<$Res> {
  factory _$$ScriptRunOutcome_ExitedImplCopyWith(
          _$ScriptRunOutcome_ExitedImpl value,
          $Res Function(_$ScriptRunOutcome_ExitedImpl) then) =
      __$$ScriptRunOutcome_ExitedImplCopyWithImpl<$Res>;
  @useResult
  $Res call({int code});
}

/// @nodoc
class __$$ScriptRunOutcome_ExitedImplCopyWithImpl<$Res>
    extends _$ScriptRunOutcomeCopyWithImpl<$Res, _$ScriptRunOutcome_ExitedImpl>
    implements _$$ScriptRunOutcome_ExitedImplCopyWith<$Res> {
  __$$ScriptRunOutcome_ExitedImplCopyWithImpl(
      _$ScriptRunOutcome_ExitedImpl _value,
      $Res Function(_$ScriptRunOutcome_ExitedImpl) _then)
      : super(_value, _then);

  /// Create a copy of ScriptRunOutcome
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? code = null,
  }) {
    return _then(_$ScriptRunOutcome_ExitedImpl(
      code: null == code
          ? _value.code
          : code // ignore: cast_nullable_to_non_nullable
              as int,
    ));
  }
}

/// @nodoc

class _$ScriptRunOutcome_ExitedImpl extends ScriptRunOutcome_Exited {
  const _$ScriptRunOutcome_ExitedImpl({required this.code}) : super._();

  /// Exit code.
  @override
  final int code;

  @override
  String toString() {
    return 'ScriptRunOutcome.exited(code: $code)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ScriptRunOutcome_ExitedImpl &&
            (identical(other.code, code) || other.code == code));
  }

  @override
  int get hashCode => Object.hash(runtimeType, code);

  /// Create a copy of ScriptRunOutcome
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ScriptRunOutcome_ExitedImplCopyWith<_$ScriptRunOutcome_ExitedImpl>
      get copyWith => __$$ScriptRunOutcome_ExitedImplCopyWithImpl<
          _$ScriptRunOutcome_ExitedImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(int code) exited,
    required TResult Function(String reason) denied,
    required TResult Function(String reason) unavailable,
    required TResult Function(String reason) failed,
  }) {
    return exited(code);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(int code)? exited,
    TResult? Function(String reason)? denied,
    TResult? Function(String reason)? unavailable,
    TResult? Function(String reason)? failed,
  }) {
    return exited?.call(code);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(int code)? exited,
    TResult Function(String reason)? denied,
    TResult Function(String reason)? unavailable,
    TResult Function(String reason)? failed,
    required TResult orElse(),
  }) {
    if (exited != null) {
      return exited(code);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScriptRunOutcome_Exited value) exited,
    required TResult Function(ScriptRunOutcome_Denied value) denied,
    required TResult Function(ScriptRunOutcome_Unavailable value) unavailable,
    required TResult Function(ScriptRunOutcome_Failed value) failed,
  }) {
    return exited(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScriptRunOutcome_Exited value)? exited,
    TResult? Function(ScriptRunOutcome_Denied value)? denied,
    TResult? Function(ScriptRunOutcome_Unavailable value)? unavailable,
    TResult? Function(ScriptRunOutcome_Failed value)? failed,
  }) {
    return exited?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScriptRunOutcome_Exited value)? exited,
    TResult Function(ScriptRunOutcome_Denied value)? denied,
    TResult Function(ScriptRunOutcome_Unavailable value)? unavailable,
    TResult Function(ScriptRunOutcome_Failed value)? failed,
    required TResult orElse(),
  }) {
    if (exited != null) {
      return exited(this);
    }
    return orElse();
  }
}

abstract class ScriptRunOutcome_Exited extends ScriptRunOutcome {
  const factory ScriptRunOutcome_Exited({required final int code}) =
      _$ScriptRunOutcome_ExitedImpl;
  const ScriptRunOutcome_Exited._() : super._();

  /// Exit code.
  int get code;

  /// Create a copy of ScriptRunOutcome
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ScriptRunOutcome_ExitedImplCopyWith<_$ScriptRunOutcome_ExitedImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ScriptRunOutcome_DeniedImplCopyWith<$Res> {
  factory _$$ScriptRunOutcome_DeniedImplCopyWith(
          _$ScriptRunOutcome_DeniedImpl value,
          $Res Function(_$ScriptRunOutcome_DeniedImpl) then) =
      __$$ScriptRunOutcome_DeniedImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String reason});
}

/// @nodoc
class __$$ScriptRunOutcome_DeniedImplCopyWithImpl<$Res>
    extends _$ScriptRunOutcomeCopyWithImpl<$Res, _$ScriptRunOutcome_DeniedImpl>
    implements _$$ScriptRunOutcome_DeniedImplCopyWith<$Res> {
  __$$ScriptRunOutcome_DeniedImplCopyWithImpl(
      _$ScriptRunOutcome_DeniedImpl _value,
      $Res Function(_$ScriptRunOutcome_DeniedImpl) _then)
      : super(_value, _then);

  /// Create a copy of ScriptRunOutcome
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? reason = null,
  }) {
    return _then(_$ScriptRunOutcome_DeniedImpl(
      reason: null == reason
          ? _value.reason
          : reason // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ScriptRunOutcome_DeniedImpl extends ScriptRunOutcome_Denied {
  const _$ScriptRunOutcome_DeniedImpl({required this.reason}) : super._();

  /// Reason.
  @override
  final String reason;

  @override
  String toString() {
    return 'ScriptRunOutcome.denied(reason: $reason)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ScriptRunOutcome_DeniedImpl &&
            (identical(other.reason, reason) || other.reason == reason));
  }

  @override
  int get hashCode => Object.hash(runtimeType, reason);

  /// Create a copy of ScriptRunOutcome
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ScriptRunOutcome_DeniedImplCopyWith<_$ScriptRunOutcome_DeniedImpl>
      get copyWith => __$$ScriptRunOutcome_DeniedImplCopyWithImpl<
          _$ScriptRunOutcome_DeniedImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(int code) exited,
    required TResult Function(String reason) denied,
    required TResult Function(String reason) unavailable,
    required TResult Function(String reason) failed,
  }) {
    return denied(reason);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(int code)? exited,
    TResult? Function(String reason)? denied,
    TResult? Function(String reason)? unavailable,
    TResult? Function(String reason)? failed,
  }) {
    return denied?.call(reason);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(int code)? exited,
    TResult Function(String reason)? denied,
    TResult Function(String reason)? unavailable,
    TResult Function(String reason)? failed,
    required TResult orElse(),
  }) {
    if (denied != null) {
      return denied(reason);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScriptRunOutcome_Exited value) exited,
    required TResult Function(ScriptRunOutcome_Denied value) denied,
    required TResult Function(ScriptRunOutcome_Unavailable value) unavailable,
    required TResult Function(ScriptRunOutcome_Failed value) failed,
  }) {
    return denied(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScriptRunOutcome_Exited value)? exited,
    TResult? Function(ScriptRunOutcome_Denied value)? denied,
    TResult? Function(ScriptRunOutcome_Unavailable value)? unavailable,
    TResult? Function(ScriptRunOutcome_Failed value)? failed,
  }) {
    return denied?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScriptRunOutcome_Exited value)? exited,
    TResult Function(ScriptRunOutcome_Denied value)? denied,
    TResult Function(ScriptRunOutcome_Unavailable value)? unavailable,
    TResult Function(ScriptRunOutcome_Failed value)? failed,
    required TResult orElse(),
  }) {
    if (denied != null) {
      return denied(this);
    }
    return orElse();
  }
}

abstract class ScriptRunOutcome_Denied extends ScriptRunOutcome {
  const factory ScriptRunOutcome_Denied({required final String reason}) =
      _$ScriptRunOutcome_DeniedImpl;
  const ScriptRunOutcome_Denied._() : super._();

  /// Reason.
  String get reason;

  /// Create a copy of ScriptRunOutcome
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ScriptRunOutcome_DeniedImplCopyWith<_$ScriptRunOutcome_DeniedImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ScriptRunOutcome_UnavailableImplCopyWith<$Res> {
  factory _$$ScriptRunOutcome_UnavailableImplCopyWith(
          _$ScriptRunOutcome_UnavailableImpl value,
          $Res Function(_$ScriptRunOutcome_UnavailableImpl) then) =
      __$$ScriptRunOutcome_UnavailableImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String reason});
}

/// @nodoc
class __$$ScriptRunOutcome_UnavailableImplCopyWithImpl<$Res>
    extends _$ScriptRunOutcomeCopyWithImpl<$Res,
        _$ScriptRunOutcome_UnavailableImpl>
    implements _$$ScriptRunOutcome_UnavailableImplCopyWith<$Res> {
  __$$ScriptRunOutcome_UnavailableImplCopyWithImpl(
      _$ScriptRunOutcome_UnavailableImpl _value,
      $Res Function(_$ScriptRunOutcome_UnavailableImpl) _then)
      : super(_value, _then);

  /// Create a copy of ScriptRunOutcome
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? reason = null,
  }) {
    return _then(_$ScriptRunOutcome_UnavailableImpl(
      reason: null == reason
          ? _value.reason
          : reason // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ScriptRunOutcome_UnavailableImpl extends ScriptRunOutcome_Unavailable {
  const _$ScriptRunOutcome_UnavailableImpl({required this.reason}) : super._();

  /// Reason.
  @override
  final String reason;

  @override
  String toString() {
    return 'ScriptRunOutcome.unavailable(reason: $reason)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ScriptRunOutcome_UnavailableImpl &&
            (identical(other.reason, reason) || other.reason == reason));
  }

  @override
  int get hashCode => Object.hash(runtimeType, reason);

  /// Create a copy of ScriptRunOutcome
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ScriptRunOutcome_UnavailableImplCopyWith<
          _$ScriptRunOutcome_UnavailableImpl>
      get copyWith => __$$ScriptRunOutcome_UnavailableImplCopyWithImpl<
          _$ScriptRunOutcome_UnavailableImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(int code) exited,
    required TResult Function(String reason) denied,
    required TResult Function(String reason) unavailable,
    required TResult Function(String reason) failed,
  }) {
    return unavailable(reason);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(int code)? exited,
    TResult? Function(String reason)? denied,
    TResult? Function(String reason)? unavailable,
    TResult? Function(String reason)? failed,
  }) {
    return unavailable?.call(reason);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(int code)? exited,
    TResult Function(String reason)? denied,
    TResult Function(String reason)? unavailable,
    TResult Function(String reason)? failed,
    required TResult orElse(),
  }) {
    if (unavailable != null) {
      return unavailable(reason);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScriptRunOutcome_Exited value) exited,
    required TResult Function(ScriptRunOutcome_Denied value) denied,
    required TResult Function(ScriptRunOutcome_Unavailable value) unavailable,
    required TResult Function(ScriptRunOutcome_Failed value) failed,
  }) {
    return unavailable(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScriptRunOutcome_Exited value)? exited,
    TResult? Function(ScriptRunOutcome_Denied value)? denied,
    TResult? Function(ScriptRunOutcome_Unavailable value)? unavailable,
    TResult? Function(ScriptRunOutcome_Failed value)? failed,
  }) {
    return unavailable?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScriptRunOutcome_Exited value)? exited,
    TResult Function(ScriptRunOutcome_Denied value)? denied,
    TResult Function(ScriptRunOutcome_Unavailable value)? unavailable,
    TResult Function(ScriptRunOutcome_Failed value)? failed,
    required TResult orElse(),
  }) {
    if (unavailable != null) {
      return unavailable(this);
    }
    return orElse();
  }
}

abstract class ScriptRunOutcome_Unavailable extends ScriptRunOutcome {
  const factory ScriptRunOutcome_Unavailable({required final String reason}) =
      _$ScriptRunOutcome_UnavailableImpl;
  const ScriptRunOutcome_Unavailable._() : super._();

  /// Reason.
  String get reason;

  /// Create a copy of ScriptRunOutcome
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ScriptRunOutcome_UnavailableImplCopyWith<
          _$ScriptRunOutcome_UnavailableImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ScriptRunOutcome_FailedImplCopyWith<$Res> {
  factory _$$ScriptRunOutcome_FailedImplCopyWith(
          _$ScriptRunOutcome_FailedImpl value,
          $Res Function(_$ScriptRunOutcome_FailedImpl) then) =
      __$$ScriptRunOutcome_FailedImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String reason});
}

/// @nodoc
class __$$ScriptRunOutcome_FailedImplCopyWithImpl<$Res>
    extends _$ScriptRunOutcomeCopyWithImpl<$Res, _$ScriptRunOutcome_FailedImpl>
    implements _$$ScriptRunOutcome_FailedImplCopyWith<$Res> {
  __$$ScriptRunOutcome_FailedImplCopyWithImpl(
      _$ScriptRunOutcome_FailedImpl _value,
      $Res Function(_$ScriptRunOutcome_FailedImpl) _then)
      : super(_value, _then);

  /// Create a copy of ScriptRunOutcome
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? reason = null,
  }) {
    return _then(_$ScriptRunOutcome_FailedImpl(
      reason: null == reason
          ? _value.reason
          : reason // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ScriptRunOutcome_FailedImpl extends ScriptRunOutcome_Failed {
  const _$ScriptRunOutcome_FailedImpl({required this.reason}) : super._();

  /// Reason.
  @override
  final String reason;

  @override
  String toString() {
    return 'ScriptRunOutcome.failed(reason: $reason)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ScriptRunOutcome_FailedImpl &&
            (identical(other.reason, reason) || other.reason == reason));
  }

  @override
  int get hashCode => Object.hash(runtimeType, reason);

  /// Create a copy of ScriptRunOutcome
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ScriptRunOutcome_FailedImplCopyWith<_$ScriptRunOutcome_FailedImpl>
      get copyWith => __$$ScriptRunOutcome_FailedImplCopyWithImpl<
          _$ScriptRunOutcome_FailedImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(int code) exited,
    required TResult Function(String reason) denied,
    required TResult Function(String reason) unavailable,
    required TResult Function(String reason) failed,
  }) {
    return failed(reason);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(int code)? exited,
    TResult? Function(String reason)? denied,
    TResult? Function(String reason)? unavailable,
    TResult? Function(String reason)? failed,
  }) {
    return failed?.call(reason);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(int code)? exited,
    TResult Function(String reason)? denied,
    TResult Function(String reason)? unavailable,
    TResult Function(String reason)? failed,
    required TResult orElse(),
  }) {
    if (failed != null) {
      return failed(reason);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ScriptRunOutcome_Exited value) exited,
    required TResult Function(ScriptRunOutcome_Denied value) denied,
    required TResult Function(ScriptRunOutcome_Unavailable value) unavailable,
    required TResult Function(ScriptRunOutcome_Failed value) failed,
  }) {
    return failed(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ScriptRunOutcome_Exited value)? exited,
    TResult? Function(ScriptRunOutcome_Denied value)? denied,
    TResult? Function(ScriptRunOutcome_Unavailable value)? unavailable,
    TResult? Function(ScriptRunOutcome_Failed value)? failed,
  }) {
    return failed?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ScriptRunOutcome_Exited value)? exited,
    TResult Function(ScriptRunOutcome_Denied value)? denied,
    TResult Function(ScriptRunOutcome_Unavailable value)? unavailable,
    TResult Function(ScriptRunOutcome_Failed value)? failed,
    required TResult orElse(),
  }) {
    if (failed != null) {
      return failed(this);
    }
    return orElse();
  }
}

abstract class ScriptRunOutcome_Failed extends ScriptRunOutcome {
  const factory ScriptRunOutcome_Failed({required final String reason}) =
      _$ScriptRunOutcome_FailedImpl;
  const ScriptRunOutcome_Failed._() : super._();

  /// Reason.
  String get reason;

  /// Create a copy of ScriptRunOutcome
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ScriptRunOutcome_FailedImplCopyWith<_$ScriptRunOutcome_FailedImpl>
      get copyWith => throw _privateConstructorUsedError;
}
