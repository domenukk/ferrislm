// coverage:ignore-file
// GENERATED CODE - DO NOT MODIFY BY HAND
// ignore_for_file: type=lint
// ignore_for_file: unused_element, deprecated_member_use, deprecated_member_use_from_same_package, use_function_type_syntax_for_parameters, unnecessary_const, avoid_init_to_null, invalid_override_different_default_values_named, prefer_expression_function_bodies, annotate_overrides, invalid_annotation_target, unnecessary_question_mark

part of 'dto.dart';

// **************************************************************************
// FreezedGenerator
// **************************************************************************

T _$identity<T>(T value) => value;

final _privateConstructorUsedError = UnsupportedError(
    'It seems like you constructed your class using `MyClass._()`. This constructor is only meant to be used by freezed and you are not supposed to need it nor use it.\nPlease check the documentation here for more information: https://github.com/rrousselGit/freezed#adding-getters-and-methods-to-our-models');

/// @nodoc
mixin _$DownloadProgress {
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt doneBytes, BigInt totalBytes,
            double bytesPerS, BigInt? etaSecs)
        downloading,
    required TResult Function(BigInt bytesDone, BigInt bytesTotal) verifying,
    required TResult Function(int tensorsDone, int tensorsTotal) repacking,
    required TResult Function(String path, BigInt bytesOnDisk) ready,
    required TResult Function(String error) failed,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt doneBytes, BigInt totalBytes, double bytesPerS,
            BigInt? etaSecs)?
        downloading,
    TResult? Function(BigInt bytesDone, BigInt bytesTotal)? verifying,
    TResult? Function(int tensorsDone, int tensorsTotal)? repacking,
    TResult? Function(String path, BigInt bytesOnDisk)? ready,
    TResult? Function(String error)? failed,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt doneBytes, BigInt totalBytes, double bytesPerS,
            BigInt? etaSecs)?
        downloading,
    TResult Function(BigInt bytesDone, BigInt bytesTotal)? verifying,
    TResult Function(int tensorsDone, int tensorsTotal)? repacking,
    TResult Function(String path, BigInt bytesOnDisk)? ready,
    TResult Function(String error)? failed,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(DownloadProgress_Downloading value) downloading,
    required TResult Function(DownloadProgress_Verifying value) verifying,
    required TResult Function(DownloadProgress_Repacking value) repacking,
    required TResult Function(DownloadProgress_Ready value) ready,
    required TResult Function(DownloadProgress_Failed value) failed,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(DownloadProgress_Downloading value)? downloading,
    TResult? Function(DownloadProgress_Verifying value)? verifying,
    TResult? Function(DownloadProgress_Repacking value)? repacking,
    TResult? Function(DownloadProgress_Ready value)? ready,
    TResult? Function(DownloadProgress_Failed value)? failed,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(DownloadProgress_Downloading value)? downloading,
    TResult Function(DownloadProgress_Verifying value)? verifying,
    TResult Function(DownloadProgress_Repacking value)? repacking,
    TResult Function(DownloadProgress_Ready value)? ready,
    TResult Function(DownloadProgress_Failed value)? failed,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class $DownloadProgressCopyWith<$Res> {
  factory $DownloadProgressCopyWith(
          DownloadProgress value, $Res Function(DownloadProgress) then) =
      _$DownloadProgressCopyWithImpl<$Res, DownloadProgress>;
}

/// @nodoc
class _$DownloadProgressCopyWithImpl<$Res, $Val extends DownloadProgress>
    implements $DownloadProgressCopyWith<$Res> {
  _$DownloadProgressCopyWithImpl(this._value, this._then);

  // ignore: unused_field
  final $Val _value;
  // ignore: unused_field
  final $Res Function($Val) _then;

  /// Create a copy of DownloadProgress
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc
abstract class _$$DownloadProgress_DownloadingImplCopyWith<$Res> {
  factory _$$DownloadProgress_DownloadingImplCopyWith(
          _$DownloadProgress_DownloadingImpl value,
          $Res Function(_$DownloadProgress_DownloadingImpl) then) =
      __$$DownloadProgress_DownloadingImplCopyWithImpl<$Res>;
  @useResult
  $Res call(
      {BigInt doneBytes, BigInt totalBytes, double bytesPerS, BigInt? etaSecs});
}

/// @nodoc
class __$$DownloadProgress_DownloadingImplCopyWithImpl<$Res>
    extends _$DownloadProgressCopyWithImpl<$Res,
        _$DownloadProgress_DownloadingImpl>
    implements _$$DownloadProgress_DownloadingImplCopyWith<$Res> {
  __$$DownloadProgress_DownloadingImplCopyWithImpl(
      _$DownloadProgress_DownloadingImpl _value,
      $Res Function(_$DownloadProgress_DownloadingImpl) _then)
      : super(_value, _then);

  /// Create a copy of DownloadProgress
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? doneBytes = null,
    Object? totalBytes = null,
    Object? bytesPerS = null,
    Object? etaSecs = freezed,
  }) {
    return _then(_$DownloadProgress_DownloadingImpl(
      doneBytes: null == doneBytes
          ? _value.doneBytes
          : doneBytes // ignore: cast_nullable_to_non_nullable
              as BigInt,
      totalBytes: null == totalBytes
          ? _value.totalBytes
          : totalBytes // ignore: cast_nullable_to_non_nullable
              as BigInt,
      bytesPerS: null == bytesPerS
          ? _value.bytesPerS
          : bytesPerS // ignore: cast_nullable_to_non_nullable
              as double,
      etaSecs: freezed == etaSecs
          ? _value.etaSecs
          : etaSecs // ignore: cast_nullable_to_non_nullable
              as BigInt?,
    ));
  }
}

/// @nodoc

class _$DownloadProgress_DownloadingImpl extends DownloadProgress_Downloading {
  const _$DownloadProgress_DownloadingImpl(
      {required this.doneBytes,
      required this.totalBytes,
      required this.bytesPerS,
      this.etaSecs})
      : super._();

  /// Bytes downloaded so far.
  @override
  final BigInt doneBytes;

  /// Total file size in bytes.
  @override
  final BigInt totalBytes;

  /// Instantaneous download speed in bytes per second.
  @override
  final double bytesPerS;

  /// Estimated seconds remaining.
  @override
  final BigInt? etaSecs;

  @override
  String toString() {
    return 'DownloadProgress.downloading(doneBytes: $doneBytes, totalBytes: $totalBytes, bytesPerS: $bytesPerS, etaSecs: $etaSecs)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$DownloadProgress_DownloadingImpl &&
            (identical(other.doneBytes, doneBytes) ||
                other.doneBytes == doneBytes) &&
            (identical(other.totalBytes, totalBytes) ||
                other.totalBytes == totalBytes) &&
            (identical(other.bytesPerS, bytesPerS) ||
                other.bytesPerS == bytesPerS) &&
            (identical(other.etaSecs, etaSecs) || other.etaSecs == etaSecs));
  }

  @override
  int get hashCode =>
      Object.hash(runtimeType, doneBytes, totalBytes, bytesPerS, etaSecs);

  /// Create a copy of DownloadProgress
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$DownloadProgress_DownloadingImplCopyWith<
          _$DownloadProgress_DownloadingImpl>
      get copyWith => __$$DownloadProgress_DownloadingImplCopyWithImpl<
          _$DownloadProgress_DownloadingImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt doneBytes, BigInt totalBytes,
            double bytesPerS, BigInt? etaSecs)
        downloading,
    required TResult Function(BigInt bytesDone, BigInt bytesTotal) verifying,
    required TResult Function(int tensorsDone, int tensorsTotal) repacking,
    required TResult Function(String path, BigInt bytesOnDisk) ready,
    required TResult Function(String error) failed,
  }) {
    return downloading(doneBytes, totalBytes, bytesPerS, etaSecs);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt doneBytes, BigInt totalBytes, double bytesPerS,
            BigInt? etaSecs)?
        downloading,
    TResult? Function(BigInt bytesDone, BigInt bytesTotal)? verifying,
    TResult? Function(int tensorsDone, int tensorsTotal)? repacking,
    TResult? Function(String path, BigInt bytesOnDisk)? ready,
    TResult? Function(String error)? failed,
  }) {
    return downloading?.call(doneBytes, totalBytes, bytesPerS, etaSecs);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt doneBytes, BigInt totalBytes, double bytesPerS,
            BigInt? etaSecs)?
        downloading,
    TResult Function(BigInt bytesDone, BigInt bytesTotal)? verifying,
    TResult Function(int tensorsDone, int tensorsTotal)? repacking,
    TResult Function(String path, BigInt bytesOnDisk)? ready,
    TResult Function(String error)? failed,
    required TResult orElse(),
  }) {
    if (downloading != null) {
      return downloading(doneBytes, totalBytes, bytesPerS, etaSecs);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(DownloadProgress_Downloading value) downloading,
    required TResult Function(DownloadProgress_Verifying value) verifying,
    required TResult Function(DownloadProgress_Repacking value) repacking,
    required TResult Function(DownloadProgress_Ready value) ready,
    required TResult Function(DownloadProgress_Failed value) failed,
  }) {
    return downloading(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(DownloadProgress_Downloading value)? downloading,
    TResult? Function(DownloadProgress_Verifying value)? verifying,
    TResult? Function(DownloadProgress_Repacking value)? repacking,
    TResult? Function(DownloadProgress_Ready value)? ready,
    TResult? Function(DownloadProgress_Failed value)? failed,
  }) {
    return downloading?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(DownloadProgress_Downloading value)? downloading,
    TResult Function(DownloadProgress_Verifying value)? verifying,
    TResult Function(DownloadProgress_Repacking value)? repacking,
    TResult Function(DownloadProgress_Ready value)? ready,
    TResult Function(DownloadProgress_Failed value)? failed,
    required TResult orElse(),
  }) {
    if (downloading != null) {
      return downloading(this);
    }
    return orElse();
  }
}

abstract class DownloadProgress_Downloading extends DownloadProgress {
  const factory DownloadProgress_Downloading(
      {required final BigInt doneBytes,
      required final BigInt totalBytes,
      required final double bytesPerS,
      final BigInt? etaSecs}) = _$DownloadProgress_DownloadingImpl;
  const DownloadProgress_Downloading._() : super._();

  /// Bytes downloaded so far.
  BigInt get doneBytes;

  /// Total file size in bytes.
  BigInt get totalBytes;

  /// Instantaneous download speed in bytes per second.
  double get bytesPerS;

  /// Estimated seconds remaining.
  BigInt? get etaSecs;

  /// Create a copy of DownloadProgress
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$DownloadProgress_DownloadingImplCopyWith<
          _$DownloadProgress_DownloadingImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$DownloadProgress_VerifyingImplCopyWith<$Res> {
  factory _$$DownloadProgress_VerifyingImplCopyWith(
          _$DownloadProgress_VerifyingImpl value,
          $Res Function(_$DownloadProgress_VerifyingImpl) then) =
      __$$DownloadProgress_VerifyingImplCopyWithImpl<$Res>;
  @useResult
  $Res call({BigInt bytesDone, BigInt bytesTotal});
}

/// @nodoc
class __$$DownloadProgress_VerifyingImplCopyWithImpl<$Res>
    extends _$DownloadProgressCopyWithImpl<$Res,
        _$DownloadProgress_VerifyingImpl>
    implements _$$DownloadProgress_VerifyingImplCopyWith<$Res> {
  __$$DownloadProgress_VerifyingImplCopyWithImpl(
      _$DownloadProgress_VerifyingImpl _value,
      $Res Function(_$DownloadProgress_VerifyingImpl) _then)
      : super(_value, _then);

  /// Create a copy of DownloadProgress
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? bytesDone = null,
    Object? bytesTotal = null,
  }) {
    return _then(_$DownloadProgress_VerifyingImpl(
      bytesDone: null == bytesDone
          ? _value.bytesDone
          : bytesDone // ignore: cast_nullable_to_non_nullable
              as BigInt,
      bytesTotal: null == bytesTotal
          ? _value.bytesTotal
          : bytesTotal // ignore: cast_nullable_to_non_nullable
              as BigInt,
    ));
  }
}

/// @nodoc

class _$DownloadProgress_VerifyingImpl extends DownloadProgress_Verifying {
  const _$DownloadProgress_VerifyingImpl(
      {required this.bytesDone, required this.bytesTotal})
      : super._();

  /// Bytes hashed so far.
  @override
  final BigInt bytesDone;

  /// Total bytes to hash.
  @override
  final BigInt bytesTotal;

  @override
  String toString() {
    return 'DownloadProgress.verifying(bytesDone: $bytesDone, bytesTotal: $bytesTotal)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$DownloadProgress_VerifyingImpl &&
            (identical(other.bytesDone, bytesDone) ||
                other.bytesDone == bytesDone) &&
            (identical(other.bytesTotal, bytesTotal) ||
                other.bytesTotal == bytesTotal));
  }

  @override
  int get hashCode => Object.hash(runtimeType, bytesDone, bytesTotal);

  /// Create a copy of DownloadProgress
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$DownloadProgress_VerifyingImplCopyWith<_$DownloadProgress_VerifyingImpl>
      get copyWith => __$$DownloadProgress_VerifyingImplCopyWithImpl<
          _$DownloadProgress_VerifyingImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt doneBytes, BigInt totalBytes,
            double bytesPerS, BigInt? etaSecs)
        downloading,
    required TResult Function(BigInt bytesDone, BigInt bytesTotal) verifying,
    required TResult Function(int tensorsDone, int tensorsTotal) repacking,
    required TResult Function(String path, BigInt bytesOnDisk) ready,
    required TResult Function(String error) failed,
  }) {
    return verifying(bytesDone, bytesTotal);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt doneBytes, BigInt totalBytes, double bytesPerS,
            BigInt? etaSecs)?
        downloading,
    TResult? Function(BigInt bytesDone, BigInt bytesTotal)? verifying,
    TResult? Function(int tensorsDone, int tensorsTotal)? repacking,
    TResult? Function(String path, BigInt bytesOnDisk)? ready,
    TResult? Function(String error)? failed,
  }) {
    return verifying?.call(bytesDone, bytesTotal);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt doneBytes, BigInt totalBytes, double bytesPerS,
            BigInt? etaSecs)?
        downloading,
    TResult Function(BigInt bytesDone, BigInt bytesTotal)? verifying,
    TResult Function(int tensorsDone, int tensorsTotal)? repacking,
    TResult Function(String path, BigInt bytesOnDisk)? ready,
    TResult Function(String error)? failed,
    required TResult orElse(),
  }) {
    if (verifying != null) {
      return verifying(bytesDone, bytesTotal);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(DownloadProgress_Downloading value) downloading,
    required TResult Function(DownloadProgress_Verifying value) verifying,
    required TResult Function(DownloadProgress_Repacking value) repacking,
    required TResult Function(DownloadProgress_Ready value) ready,
    required TResult Function(DownloadProgress_Failed value) failed,
  }) {
    return verifying(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(DownloadProgress_Downloading value)? downloading,
    TResult? Function(DownloadProgress_Verifying value)? verifying,
    TResult? Function(DownloadProgress_Repacking value)? repacking,
    TResult? Function(DownloadProgress_Ready value)? ready,
    TResult? Function(DownloadProgress_Failed value)? failed,
  }) {
    return verifying?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(DownloadProgress_Downloading value)? downloading,
    TResult Function(DownloadProgress_Verifying value)? verifying,
    TResult Function(DownloadProgress_Repacking value)? repacking,
    TResult Function(DownloadProgress_Ready value)? ready,
    TResult Function(DownloadProgress_Failed value)? failed,
    required TResult orElse(),
  }) {
    if (verifying != null) {
      return verifying(this);
    }
    return orElse();
  }
}

abstract class DownloadProgress_Verifying extends DownloadProgress {
  const factory DownloadProgress_Verifying(
      {required final BigInt bytesDone,
      required final BigInt bytesTotal}) = _$DownloadProgress_VerifyingImpl;
  const DownloadProgress_Verifying._() : super._();

  /// Bytes hashed so far.
  BigInt get bytesDone;

  /// Total bytes to hash.
  BigInt get bytesTotal;

  /// Create a copy of DownloadProgress
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$DownloadProgress_VerifyingImplCopyWith<_$DownloadProgress_VerifyingImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$DownloadProgress_RepackingImplCopyWith<$Res> {
  factory _$$DownloadProgress_RepackingImplCopyWith(
          _$DownloadProgress_RepackingImpl value,
          $Res Function(_$DownloadProgress_RepackingImpl) then) =
      __$$DownloadProgress_RepackingImplCopyWithImpl<$Res>;
  @useResult
  $Res call({int tensorsDone, int tensorsTotal});
}

/// @nodoc
class __$$DownloadProgress_RepackingImplCopyWithImpl<$Res>
    extends _$DownloadProgressCopyWithImpl<$Res,
        _$DownloadProgress_RepackingImpl>
    implements _$$DownloadProgress_RepackingImplCopyWith<$Res> {
  __$$DownloadProgress_RepackingImplCopyWithImpl(
      _$DownloadProgress_RepackingImpl _value,
      $Res Function(_$DownloadProgress_RepackingImpl) _then)
      : super(_value, _then);

  /// Create a copy of DownloadProgress
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? tensorsDone = null,
    Object? tensorsTotal = null,
  }) {
    return _then(_$DownloadProgress_RepackingImpl(
      tensorsDone: null == tensorsDone
          ? _value.tensorsDone
          : tensorsDone // ignore: cast_nullable_to_non_nullable
              as int,
      tensorsTotal: null == tensorsTotal
          ? _value.tensorsTotal
          : tensorsTotal // ignore: cast_nullable_to_non_nullable
              as int,
    ));
  }
}

/// @nodoc

class _$DownloadProgress_RepackingImpl extends DownloadProgress_Repacking {
  const _$DownloadProgress_RepackingImpl(
      {required this.tensorsDone, required this.tensorsTotal})
      : super._();

  /// Tensors aligned so far.
  @override
  final int tensorsDone;

  /// Total tensors in checkpoint.
  @override
  final int tensorsTotal;

  @override
  String toString() {
    return 'DownloadProgress.repacking(tensorsDone: $tensorsDone, tensorsTotal: $tensorsTotal)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$DownloadProgress_RepackingImpl &&
            (identical(other.tensorsDone, tensorsDone) ||
                other.tensorsDone == tensorsDone) &&
            (identical(other.tensorsTotal, tensorsTotal) ||
                other.tensorsTotal == tensorsTotal));
  }

  @override
  int get hashCode => Object.hash(runtimeType, tensorsDone, tensorsTotal);

  /// Create a copy of DownloadProgress
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$DownloadProgress_RepackingImplCopyWith<_$DownloadProgress_RepackingImpl>
      get copyWith => __$$DownloadProgress_RepackingImplCopyWithImpl<
          _$DownloadProgress_RepackingImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt doneBytes, BigInt totalBytes,
            double bytesPerS, BigInt? etaSecs)
        downloading,
    required TResult Function(BigInt bytesDone, BigInt bytesTotal) verifying,
    required TResult Function(int tensorsDone, int tensorsTotal) repacking,
    required TResult Function(String path, BigInt bytesOnDisk) ready,
    required TResult Function(String error) failed,
  }) {
    return repacking(tensorsDone, tensorsTotal);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt doneBytes, BigInt totalBytes, double bytesPerS,
            BigInt? etaSecs)?
        downloading,
    TResult? Function(BigInt bytesDone, BigInt bytesTotal)? verifying,
    TResult? Function(int tensorsDone, int tensorsTotal)? repacking,
    TResult? Function(String path, BigInt bytesOnDisk)? ready,
    TResult? Function(String error)? failed,
  }) {
    return repacking?.call(tensorsDone, tensorsTotal);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt doneBytes, BigInt totalBytes, double bytesPerS,
            BigInt? etaSecs)?
        downloading,
    TResult Function(BigInt bytesDone, BigInt bytesTotal)? verifying,
    TResult Function(int tensorsDone, int tensorsTotal)? repacking,
    TResult Function(String path, BigInt bytesOnDisk)? ready,
    TResult Function(String error)? failed,
    required TResult orElse(),
  }) {
    if (repacking != null) {
      return repacking(tensorsDone, tensorsTotal);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(DownloadProgress_Downloading value) downloading,
    required TResult Function(DownloadProgress_Verifying value) verifying,
    required TResult Function(DownloadProgress_Repacking value) repacking,
    required TResult Function(DownloadProgress_Ready value) ready,
    required TResult Function(DownloadProgress_Failed value) failed,
  }) {
    return repacking(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(DownloadProgress_Downloading value)? downloading,
    TResult? Function(DownloadProgress_Verifying value)? verifying,
    TResult? Function(DownloadProgress_Repacking value)? repacking,
    TResult? Function(DownloadProgress_Ready value)? ready,
    TResult? Function(DownloadProgress_Failed value)? failed,
  }) {
    return repacking?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(DownloadProgress_Downloading value)? downloading,
    TResult Function(DownloadProgress_Verifying value)? verifying,
    TResult Function(DownloadProgress_Repacking value)? repacking,
    TResult Function(DownloadProgress_Ready value)? ready,
    TResult Function(DownloadProgress_Failed value)? failed,
    required TResult orElse(),
  }) {
    if (repacking != null) {
      return repacking(this);
    }
    return orElse();
  }
}

abstract class DownloadProgress_Repacking extends DownloadProgress {
  const factory DownloadProgress_Repacking(
      {required final int tensorsDone,
      required final int tensorsTotal}) = _$DownloadProgress_RepackingImpl;
  const DownloadProgress_Repacking._() : super._();

  /// Tensors aligned so far.
  int get tensorsDone;

  /// Total tensors in checkpoint.
  int get tensorsTotal;

  /// Create a copy of DownloadProgress
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$DownloadProgress_RepackingImplCopyWith<_$DownloadProgress_RepackingImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$DownloadProgress_ReadyImplCopyWith<$Res> {
  factory _$$DownloadProgress_ReadyImplCopyWith(
          _$DownloadProgress_ReadyImpl value,
          $Res Function(_$DownloadProgress_ReadyImpl) then) =
      __$$DownloadProgress_ReadyImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String path, BigInt bytesOnDisk});
}

/// @nodoc
class __$$DownloadProgress_ReadyImplCopyWithImpl<$Res>
    extends _$DownloadProgressCopyWithImpl<$Res, _$DownloadProgress_ReadyImpl>
    implements _$$DownloadProgress_ReadyImplCopyWith<$Res> {
  __$$DownloadProgress_ReadyImplCopyWithImpl(
      _$DownloadProgress_ReadyImpl _value,
      $Res Function(_$DownloadProgress_ReadyImpl) _then)
      : super(_value, _then);

  /// Create a copy of DownloadProgress
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? path = null,
    Object? bytesOnDisk = null,
  }) {
    return _then(_$DownloadProgress_ReadyImpl(
      path: null == path
          ? _value.path
          : path // ignore: cast_nullable_to_non_nullable
              as String,
      bytesOnDisk: null == bytesOnDisk
          ? _value.bytesOnDisk
          : bytesOnDisk // ignore: cast_nullable_to_non_nullable
              as BigInt,
    ));
  }
}

/// @nodoc

class _$DownloadProgress_ReadyImpl extends DownloadProgress_Ready {
  const _$DownloadProgress_ReadyImpl(
      {required this.path, required this.bytesOnDisk})
      : super._();

  /// Local directory path of installed model.
  @override
  final String path;

  /// Total disk footprint in bytes.
  @override
  final BigInt bytesOnDisk;

  @override
  String toString() {
    return 'DownloadProgress.ready(path: $path, bytesOnDisk: $bytesOnDisk)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$DownloadProgress_ReadyImpl &&
            (identical(other.path, path) || other.path == path) &&
            (identical(other.bytesOnDisk, bytesOnDisk) ||
                other.bytesOnDisk == bytesOnDisk));
  }

  @override
  int get hashCode => Object.hash(runtimeType, path, bytesOnDisk);

  /// Create a copy of DownloadProgress
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$DownloadProgress_ReadyImplCopyWith<_$DownloadProgress_ReadyImpl>
      get copyWith => __$$DownloadProgress_ReadyImplCopyWithImpl<
          _$DownloadProgress_ReadyImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt doneBytes, BigInt totalBytes,
            double bytesPerS, BigInt? etaSecs)
        downloading,
    required TResult Function(BigInt bytesDone, BigInt bytesTotal) verifying,
    required TResult Function(int tensorsDone, int tensorsTotal) repacking,
    required TResult Function(String path, BigInt bytesOnDisk) ready,
    required TResult Function(String error) failed,
  }) {
    return ready(path, bytesOnDisk);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt doneBytes, BigInt totalBytes, double bytesPerS,
            BigInt? etaSecs)?
        downloading,
    TResult? Function(BigInt bytesDone, BigInt bytesTotal)? verifying,
    TResult? Function(int tensorsDone, int tensorsTotal)? repacking,
    TResult? Function(String path, BigInt bytesOnDisk)? ready,
    TResult? Function(String error)? failed,
  }) {
    return ready?.call(path, bytesOnDisk);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt doneBytes, BigInt totalBytes, double bytesPerS,
            BigInt? etaSecs)?
        downloading,
    TResult Function(BigInt bytesDone, BigInt bytesTotal)? verifying,
    TResult Function(int tensorsDone, int tensorsTotal)? repacking,
    TResult Function(String path, BigInt bytesOnDisk)? ready,
    TResult Function(String error)? failed,
    required TResult orElse(),
  }) {
    if (ready != null) {
      return ready(path, bytesOnDisk);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(DownloadProgress_Downloading value) downloading,
    required TResult Function(DownloadProgress_Verifying value) verifying,
    required TResult Function(DownloadProgress_Repacking value) repacking,
    required TResult Function(DownloadProgress_Ready value) ready,
    required TResult Function(DownloadProgress_Failed value) failed,
  }) {
    return ready(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(DownloadProgress_Downloading value)? downloading,
    TResult? Function(DownloadProgress_Verifying value)? verifying,
    TResult? Function(DownloadProgress_Repacking value)? repacking,
    TResult? Function(DownloadProgress_Ready value)? ready,
    TResult? Function(DownloadProgress_Failed value)? failed,
  }) {
    return ready?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(DownloadProgress_Downloading value)? downloading,
    TResult Function(DownloadProgress_Verifying value)? verifying,
    TResult Function(DownloadProgress_Repacking value)? repacking,
    TResult Function(DownloadProgress_Ready value)? ready,
    TResult Function(DownloadProgress_Failed value)? failed,
    required TResult orElse(),
  }) {
    if (ready != null) {
      return ready(this);
    }
    return orElse();
  }
}

abstract class DownloadProgress_Ready extends DownloadProgress {
  const factory DownloadProgress_Ready(
      {required final String path,
      required final BigInt bytesOnDisk}) = _$DownloadProgress_ReadyImpl;
  const DownloadProgress_Ready._() : super._();

  /// Local directory path of installed model.
  String get path;

  /// Total disk footprint in bytes.
  BigInt get bytesOnDisk;

  /// Create a copy of DownloadProgress
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$DownloadProgress_ReadyImplCopyWith<_$DownloadProgress_ReadyImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$DownloadProgress_FailedImplCopyWith<$Res> {
  factory _$$DownloadProgress_FailedImplCopyWith(
          _$DownloadProgress_FailedImpl value,
          $Res Function(_$DownloadProgress_FailedImpl) then) =
      __$$DownloadProgress_FailedImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String error});
}

/// @nodoc
class __$$DownloadProgress_FailedImplCopyWithImpl<$Res>
    extends _$DownloadProgressCopyWithImpl<$Res, _$DownloadProgress_FailedImpl>
    implements _$$DownloadProgress_FailedImplCopyWith<$Res> {
  __$$DownloadProgress_FailedImplCopyWithImpl(
      _$DownloadProgress_FailedImpl _value,
      $Res Function(_$DownloadProgress_FailedImpl) _then)
      : super(_value, _then);

  /// Create a copy of DownloadProgress
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? error = null,
  }) {
    return _then(_$DownloadProgress_FailedImpl(
      error: null == error
          ? _value.error
          : error // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$DownloadProgress_FailedImpl extends DownloadProgress_Failed {
  const _$DownloadProgress_FailedImpl({required this.error}) : super._();

  /// Diagnostic error description.
  @override
  final String error;

  @override
  String toString() {
    return 'DownloadProgress.failed(error: $error)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$DownloadProgress_FailedImpl &&
            (identical(other.error, error) || other.error == error));
  }

  @override
  int get hashCode => Object.hash(runtimeType, error);

  /// Create a copy of DownloadProgress
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$DownloadProgress_FailedImplCopyWith<_$DownloadProgress_FailedImpl>
      get copyWith => __$$DownloadProgress_FailedImplCopyWithImpl<
          _$DownloadProgress_FailedImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt doneBytes, BigInt totalBytes,
            double bytesPerS, BigInt? etaSecs)
        downloading,
    required TResult Function(BigInt bytesDone, BigInt bytesTotal) verifying,
    required TResult Function(int tensorsDone, int tensorsTotal) repacking,
    required TResult Function(String path, BigInt bytesOnDisk) ready,
    required TResult Function(String error) failed,
  }) {
    return failed(error);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt doneBytes, BigInt totalBytes, double bytesPerS,
            BigInt? etaSecs)?
        downloading,
    TResult? Function(BigInt bytesDone, BigInt bytesTotal)? verifying,
    TResult? Function(int tensorsDone, int tensorsTotal)? repacking,
    TResult? Function(String path, BigInt bytesOnDisk)? ready,
    TResult? Function(String error)? failed,
  }) {
    return failed?.call(error);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt doneBytes, BigInt totalBytes, double bytesPerS,
            BigInt? etaSecs)?
        downloading,
    TResult Function(BigInt bytesDone, BigInt bytesTotal)? verifying,
    TResult Function(int tensorsDone, int tensorsTotal)? repacking,
    TResult Function(String path, BigInt bytesOnDisk)? ready,
    TResult Function(String error)? failed,
    required TResult orElse(),
  }) {
    if (failed != null) {
      return failed(error);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(DownloadProgress_Downloading value) downloading,
    required TResult Function(DownloadProgress_Verifying value) verifying,
    required TResult Function(DownloadProgress_Repacking value) repacking,
    required TResult Function(DownloadProgress_Ready value) ready,
    required TResult Function(DownloadProgress_Failed value) failed,
  }) {
    return failed(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(DownloadProgress_Downloading value)? downloading,
    TResult? Function(DownloadProgress_Verifying value)? verifying,
    TResult? Function(DownloadProgress_Repacking value)? repacking,
    TResult? Function(DownloadProgress_Ready value)? ready,
    TResult? Function(DownloadProgress_Failed value)? failed,
  }) {
    return failed?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(DownloadProgress_Downloading value)? downloading,
    TResult Function(DownloadProgress_Verifying value)? verifying,
    TResult Function(DownloadProgress_Repacking value)? repacking,
    TResult Function(DownloadProgress_Ready value)? ready,
    TResult Function(DownloadProgress_Failed value)? failed,
    required TResult orElse(),
  }) {
    if (failed != null) {
      return failed(this);
    }
    return orElse();
  }
}

abstract class DownloadProgress_Failed extends DownloadProgress {
  const factory DownloadProgress_Failed({required final String error}) =
      _$DownloadProgress_FailedImpl;
  const DownloadProgress_Failed._() : super._();

  /// Diagnostic error description.
  String get error;

  /// Create a copy of DownloadProgress
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$DownloadProgress_FailedImplCopyWith<_$DownloadProgress_FailedImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
mixin _$FfiBackendConfig {
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String modelDir) local,
    required TResult Function(String url, String? authToken) remote,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String modelDir)? local,
    TResult? Function(String url, String? authToken)? remote,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String modelDir)? local,
    TResult Function(String url, String? authToken)? remote,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(FfiBackendConfig_Local value) local,
    required TResult Function(FfiBackendConfig_Remote value) remote,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(FfiBackendConfig_Local value)? local,
    TResult? Function(FfiBackendConfig_Remote value)? remote,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(FfiBackendConfig_Local value)? local,
    TResult Function(FfiBackendConfig_Remote value)? remote,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class $FfiBackendConfigCopyWith<$Res> {
  factory $FfiBackendConfigCopyWith(
          FfiBackendConfig value, $Res Function(FfiBackendConfig) then) =
      _$FfiBackendConfigCopyWithImpl<$Res, FfiBackendConfig>;
}

/// @nodoc
class _$FfiBackendConfigCopyWithImpl<$Res, $Val extends FfiBackendConfig>
    implements $FfiBackendConfigCopyWith<$Res> {
  _$FfiBackendConfigCopyWithImpl(this._value, this._then);

  // ignore: unused_field
  final $Val _value;
  // ignore: unused_field
  final $Res Function($Val) _then;

  /// Create a copy of FfiBackendConfig
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc
abstract class _$$FfiBackendConfig_LocalImplCopyWith<$Res> {
  factory _$$FfiBackendConfig_LocalImplCopyWith(
          _$FfiBackendConfig_LocalImpl value,
          $Res Function(_$FfiBackendConfig_LocalImpl) then) =
      __$$FfiBackendConfig_LocalImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String modelDir});
}

/// @nodoc
class __$$FfiBackendConfig_LocalImplCopyWithImpl<$Res>
    extends _$FfiBackendConfigCopyWithImpl<$Res, _$FfiBackendConfig_LocalImpl>
    implements _$$FfiBackendConfig_LocalImplCopyWith<$Res> {
  __$$FfiBackendConfig_LocalImplCopyWithImpl(
      _$FfiBackendConfig_LocalImpl _value,
      $Res Function(_$FfiBackendConfig_LocalImpl) _then)
      : super(_value, _then);

  /// Create a copy of FfiBackendConfig
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? modelDir = null,
  }) {
    return _then(_$FfiBackendConfig_LocalImpl(
      modelDir: null == modelDir
          ? _value.modelDir
          : modelDir // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$FfiBackendConfig_LocalImpl extends FfiBackendConfig_Local {
  const _$FfiBackendConfig_LocalImpl({required this.modelDir}) : super._();

  /// Absolute path to the unzipped safetensors model checklist directory.
  @override
  final String modelDir;

  @override
  String toString() {
    return 'FfiBackendConfig.local(modelDir: $modelDir)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$FfiBackendConfig_LocalImpl &&
            (identical(other.modelDir, modelDir) ||
                other.modelDir == modelDir));
  }

  @override
  int get hashCode => Object.hash(runtimeType, modelDir);

  /// Create a copy of FfiBackendConfig
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$FfiBackendConfig_LocalImplCopyWith<_$FfiBackendConfig_LocalImpl>
      get copyWith => __$$FfiBackendConfig_LocalImplCopyWithImpl<
          _$FfiBackendConfig_LocalImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String modelDir) local,
    required TResult Function(String url, String? authToken) remote,
  }) {
    return local(modelDir);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String modelDir)? local,
    TResult? Function(String url, String? authToken)? remote,
  }) {
    return local?.call(modelDir);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String modelDir)? local,
    TResult Function(String url, String? authToken)? remote,
    required TResult orElse(),
  }) {
    if (local != null) {
      return local(modelDir);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(FfiBackendConfig_Local value) local,
    required TResult Function(FfiBackendConfig_Remote value) remote,
  }) {
    return local(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(FfiBackendConfig_Local value)? local,
    TResult? Function(FfiBackendConfig_Remote value)? remote,
  }) {
    return local?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(FfiBackendConfig_Local value)? local,
    TResult Function(FfiBackendConfig_Remote value)? remote,
    required TResult orElse(),
  }) {
    if (local != null) {
      return local(this);
    }
    return orElse();
  }
}

abstract class FfiBackendConfig_Local extends FfiBackendConfig {
  const factory FfiBackendConfig_Local({required final String modelDir}) =
      _$FfiBackendConfig_LocalImpl;
  const FfiBackendConfig_Local._() : super._();

  /// Absolute path to the unzipped safetensors model checklist directory.
  String get modelDir;

  /// Create a copy of FfiBackendConfig
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$FfiBackendConfig_LocalImplCopyWith<_$FfiBackendConfig_LocalImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$FfiBackendConfig_RemoteImplCopyWith<$Res> {
  factory _$$FfiBackendConfig_RemoteImplCopyWith(
          _$FfiBackendConfig_RemoteImpl value,
          $Res Function(_$FfiBackendConfig_RemoteImpl) then) =
      __$$FfiBackendConfig_RemoteImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String url, String? authToken});
}

/// @nodoc
class __$$FfiBackendConfig_RemoteImplCopyWithImpl<$Res>
    extends _$FfiBackendConfigCopyWithImpl<$Res, _$FfiBackendConfig_RemoteImpl>
    implements _$$FfiBackendConfig_RemoteImplCopyWith<$Res> {
  __$$FfiBackendConfig_RemoteImplCopyWithImpl(
      _$FfiBackendConfig_RemoteImpl _value,
      $Res Function(_$FfiBackendConfig_RemoteImpl) _then)
      : super(_value, _then);

  /// Create a copy of FfiBackendConfig
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? url = null,
    Object? authToken = freezed,
  }) {
    return _then(_$FfiBackendConfig_RemoteImpl(
      url: null == url
          ? _value.url
          : url // ignore: cast_nullable_to_non_nullable
              as String,
      authToken: freezed == authToken
          ? _value.authToken
          : authToken // ignore: cast_nullable_to_non_nullable
              as String?,
    ));
  }
}

/// @nodoc

class _$FfiBackendConfig_RemoteImpl extends FfiBackendConfig_Remote {
  const _$FfiBackendConfig_RemoteImpl({required this.url, this.authToken})
      : super._();

  /// Base URL for the remote server.
  @override
  final String url;

  /// Optional authentication token.
  @override
  final String? authToken;

  @override
  String toString() {
    return 'FfiBackendConfig.remote(url: $url, authToken: $authToken)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$FfiBackendConfig_RemoteImpl &&
            (identical(other.url, url) || other.url == url) &&
            (identical(other.authToken, authToken) ||
                other.authToken == authToken));
  }

  @override
  int get hashCode => Object.hash(runtimeType, url, authToken);

  /// Create a copy of FfiBackendConfig
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$FfiBackendConfig_RemoteImplCopyWith<_$FfiBackendConfig_RemoteImpl>
      get copyWith => __$$FfiBackendConfig_RemoteImplCopyWithImpl<
          _$FfiBackendConfig_RemoteImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String modelDir) local,
    required TResult Function(String url, String? authToken) remote,
  }) {
    return remote(url, authToken);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String modelDir)? local,
    TResult? Function(String url, String? authToken)? remote,
  }) {
    return remote?.call(url, authToken);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String modelDir)? local,
    TResult Function(String url, String? authToken)? remote,
    required TResult orElse(),
  }) {
    if (remote != null) {
      return remote(url, authToken);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(FfiBackendConfig_Local value) local,
    required TResult Function(FfiBackendConfig_Remote value) remote,
  }) {
    return remote(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(FfiBackendConfig_Local value)? local,
    TResult? Function(FfiBackendConfig_Remote value)? remote,
  }) {
    return remote?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(FfiBackendConfig_Local value)? local,
    TResult Function(FfiBackendConfig_Remote value)? remote,
    required TResult orElse(),
  }) {
    if (remote != null) {
      return remote(this);
    }
    return orElse();
  }
}

abstract class FfiBackendConfig_Remote extends FfiBackendConfig {
  const factory FfiBackendConfig_Remote(
      {required final String url,
      final String? authToken}) = _$FfiBackendConfig_RemoteImpl;
  const FfiBackendConfig_Remote._() : super._();

  /// Base URL for the remote server.
  String get url;

  /// Optional authentication token.
  String? get authToken;

  /// Create a copy of FfiBackendConfig
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$FfiBackendConfig_RemoteImplCopyWith<_$FfiBackendConfig_RemoteImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
mixin _$ModelQuantization {
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt groupSize) affine4Bit,
    required TResult Function(ModelWeightDType dtype) plain,
    required TResult Function(BigInt groupSize, bool actOrder) gptq4,
    required TResult Function(BigInt groupSize) awq4,
    required TResult Function(BigInt groupSize) affine8Bit,
    required TResult Function() mxfp4,
    required TResult Function(BigInt blockSize) fp8E4M3,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt groupSize)? affine4Bit,
    TResult? Function(ModelWeightDType dtype)? plain,
    TResult? Function(BigInt groupSize, bool actOrder)? gptq4,
    TResult? Function(BigInt groupSize)? awq4,
    TResult? Function(BigInt groupSize)? affine8Bit,
    TResult? Function()? mxfp4,
    TResult? Function(BigInt blockSize)? fp8E4M3,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt groupSize)? affine4Bit,
    TResult Function(ModelWeightDType dtype)? plain,
    TResult Function(BigInt groupSize, bool actOrder)? gptq4,
    TResult Function(BigInt groupSize)? awq4,
    TResult Function(BigInt groupSize)? affine8Bit,
    TResult Function()? mxfp4,
    TResult Function(BigInt blockSize)? fp8E4M3,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ModelQuantization_Affine4Bit value) affine4Bit,
    required TResult Function(ModelQuantization_Plain value) plain,
    required TResult Function(ModelQuantization_Gptq4 value) gptq4,
    required TResult Function(ModelQuantization_Awq4 value) awq4,
    required TResult Function(ModelQuantization_Affine8Bit value) affine8Bit,
    required TResult Function(ModelQuantization_Mxfp4 value) mxfp4,
    required TResult Function(ModelQuantization_Fp8E4m3 value) fp8E4M3,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ModelQuantization_Affine4Bit value)? affine4Bit,
    TResult? Function(ModelQuantization_Plain value)? plain,
    TResult? Function(ModelQuantization_Gptq4 value)? gptq4,
    TResult? Function(ModelQuantization_Awq4 value)? awq4,
    TResult? Function(ModelQuantization_Affine8Bit value)? affine8Bit,
    TResult? Function(ModelQuantization_Mxfp4 value)? mxfp4,
    TResult? Function(ModelQuantization_Fp8E4m3 value)? fp8E4M3,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ModelQuantization_Affine4Bit value)? affine4Bit,
    TResult Function(ModelQuantization_Plain value)? plain,
    TResult Function(ModelQuantization_Gptq4 value)? gptq4,
    TResult Function(ModelQuantization_Awq4 value)? awq4,
    TResult Function(ModelQuantization_Affine8Bit value)? affine8Bit,
    TResult Function(ModelQuantization_Mxfp4 value)? mxfp4,
    TResult Function(ModelQuantization_Fp8E4m3 value)? fp8E4M3,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class $ModelQuantizationCopyWith<$Res> {
  factory $ModelQuantizationCopyWith(
          ModelQuantization value, $Res Function(ModelQuantization) then) =
      _$ModelQuantizationCopyWithImpl<$Res, ModelQuantization>;
}

/// @nodoc
class _$ModelQuantizationCopyWithImpl<$Res, $Val extends ModelQuantization>
    implements $ModelQuantizationCopyWith<$Res> {
  _$ModelQuantizationCopyWithImpl(this._value, this._then);

  // ignore: unused_field
  final $Val _value;
  // ignore: unused_field
  final $Res Function($Val) _then;

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc
abstract class _$$ModelQuantization_Affine4BitImplCopyWith<$Res> {
  factory _$$ModelQuantization_Affine4BitImplCopyWith(
          _$ModelQuantization_Affine4BitImpl value,
          $Res Function(_$ModelQuantization_Affine4BitImpl) then) =
      __$$ModelQuantization_Affine4BitImplCopyWithImpl<$Res>;
  @useResult
  $Res call({BigInt groupSize});
}

/// @nodoc
class __$$ModelQuantization_Affine4BitImplCopyWithImpl<$Res>
    extends _$ModelQuantizationCopyWithImpl<$Res,
        _$ModelQuantization_Affine4BitImpl>
    implements _$$ModelQuantization_Affine4BitImplCopyWith<$Res> {
  __$$ModelQuantization_Affine4BitImplCopyWithImpl(
      _$ModelQuantization_Affine4BitImpl _value,
      $Res Function(_$ModelQuantization_Affine4BitImpl) _then)
      : super(_value, _then);

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? groupSize = null,
  }) {
    return _then(_$ModelQuantization_Affine4BitImpl(
      groupSize: null == groupSize
          ? _value.groupSize
          : groupSize // ignore: cast_nullable_to_non_nullable
              as BigInt,
    ));
  }
}

/// @nodoc

class _$ModelQuantization_Affine4BitImpl extends ModelQuantization_Affine4Bit {
  const _$ModelQuantization_Affine4BitImpl({required this.groupSize})
      : super._();

  /// Number of elements sharing one scale and bias.
  @override
  final BigInt groupSize;

  @override
  String toString() {
    return 'ModelQuantization.affine4Bit(groupSize: $groupSize)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ModelQuantization_Affine4BitImpl &&
            (identical(other.groupSize, groupSize) ||
                other.groupSize == groupSize));
  }

  @override
  int get hashCode => Object.hash(runtimeType, groupSize);

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ModelQuantization_Affine4BitImplCopyWith<
          _$ModelQuantization_Affine4BitImpl>
      get copyWith => __$$ModelQuantization_Affine4BitImplCopyWithImpl<
          _$ModelQuantization_Affine4BitImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt groupSize) affine4Bit,
    required TResult Function(ModelWeightDType dtype) plain,
    required TResult Function(BigInt groupSize, bool actOrder) gptq4,
    required TResult Function(BigInt groupSize) awq4,
    required TResult Function(BigInt groupSize) affine8Bit,
    required TResult Function() mxfp4,
    required TResult Function(BigInt blockSize) fp8E4M3,
  }) {
    return affine4Bit(groupSize);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt groupSize)? affine4Bit,
    TResult? Function(ModelWeightDType dtype)? plain,
    TResult? Function(BigInt groupSize, bool actOrder)? gptq4,
    TResult? Function(BigInt groupSize)? awq4,
    TResult? Function(BigInt groupSize)? affine8Bit,
    TResult? Function()? mxfp4,
    TResult? Function(BigInt blockSize)? fp8E4M3,
  }) {
    return affine4Bit?.call(groupSize);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt groupSize)? affine4Bit,
    TResult Function(ModelWeightDType dtype)? plain,
    TResult Function(BigInt groupSize, bool actOrder)? gptq4,
    TResult Function(BigInt groupSize)? awq4,
    TResult Function(BigInt groupSize)? affine8Bit,
    TResult Function()? mxfp4,
    TResult Function(BigInt blockSize)? fp8E4M3,
    required TResult orElse(),
  }) {
    if (affine4Bit != null) {
      return affine4Bit(groupSize);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ModelQuantization_Affine4Bit value) affine4Bit,
    required TResult Function(ModelQuantization_Plain value) plain,
    required TResult Function(ModelQuantization_Gptq4 value) gptq4,
    required TResult Function(ModelQuantization_Awq4 value) awq4,
    required TResult Function(ModelQuantization_Affine8Bit value) affine8Bit,
    required TResult Function(ModelQuantization_Mxfp4 value) mxfp4,
    required TResult Function(ModelQuantization_Fp8E4m3 value) fp8E4M3,
  }) {
    return affine4Bit(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ModelQuantization_Affine4Bit value)? affine4Bit,
    TResult? Function(ModelQuantization_Plain value)? plain,
    TResult? Function(ModelQuantization_Gptq4 value)? gptq4,
    TResult? Function(ModelQuantization_Awq4 value)? awq4,
    TResult? Function(ModelQuantization_Affine8Bit value)? affine8Bit,
    TResult? Function(ModelQuantization_Mxfp4 value)? mxfp4,
    TResult? Function(ModelQuantization_Fp8E4m3 value)? fp8E4M3,
  }) {
    return affine4Bit?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ModelQuantization_Affine4Bit value)? affine4Bit,
    TResult Function(ModelQuantization_Plain value)? plain,
    TResult Function(ModelQuantization_Gptq4 value)? gptq4,
    TResult Function(ModelQuantization_Awq4 value)? awq4,
    TResult Function(ModelQuantization_Affine8Bit value)? affine8Bit,
    TResult Function(ModelQuantization_Mxfp4 value)? mxfp4,
    TResult Function(ModelQuantization_Fp8E4m3 value)? fp8E4M3,
    required TResult orElse(),
  }) {
    if (affine4Bit != null) {
      return affine4Bit(this);
    }
    return orElse();
  }
}

abstract class ModelQuantization_Affine4Bit extends ModelQuantization {
  const factory ModelQuantization_Affine4Bit(
      {required final BigInt groupSize}) = _$ModelQuantization_Affine4BitImpl;
  const ModelQuantization_Affine4Bit._() : super._();

  /// Number of elements sharing one scale and bias.
  BigInt get groupSize;

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ModelQuantization_Affine4BitImplCopyWith<
          _$ModelQuantization_Affine4BitImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ModelQuantization_PlainImplCopyWith<$Res> {
  factory _$$ModelQuantization_PlainImplCopyWith(
          _$ModelQuantization_PlainImpl value,
          $Res Function(_$ModelQuantization_PlainImpl) then) =
      __$$ModelQuantization_PlainImplCopyWithImpl<$Res>;
  @useResult
  $Res call({ModelWeightDType dtype});
}

/// @nodoc
class __$$ModelQuantization_PlainImplCopyWithImpl<$Res>
    extends _$ModelQuantizationCopyWithImpl<$Res, _$ModelQuantization_PlainImpl>
    implements _$$ModelQuantization_PlainImplCopyWith<$Res> {
  __$$ModelQuantization_PlainImplCopyWithImpl(
      _$ModelQuantization_PlainImpl _value,
      $Res Function(_$ModelQuantization_PlainImpl) _then)
      : super(_value, _then);

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? dtype = null,
  }) {
    return _then(_$ModelQuantization_PlainImpl(
      dtype: null == dtype
          ? _value.dtype
          : dtype // ignore: cast_nullable_to_non_nullable
              as ModelWeightDType,
    ));
  }
}

/// @nodoc

class _$ModelQuantization_PlainImpl extends ModelQuantization_Plain {
  const _$ModelQuantization_PlainImpl({required this.dtype}) : super._();

  /// Element data type of the stored weights.
  @override
  final ModelWeightDType dtype;

  @override
  String toString() {
    return 'ModelQuantization.plain(dtype: $dtype)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ModelQuantization_PlainImpl &&
            (identical(other.dtype, dtype) || other.dtype == dtype));
  }

  @override
  int get hashCode => Object.hash(runtimeType, dtype);

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ModelQuantization_PlainImplCopyWith<_$ModelQuantization_PlainImpl>
      get copyWith => __$$ModelQuantization_PlainImplCopyWithImpl<
          _$ModelQuantization_PlainImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt groupSize) affine4Bit,
    required TResult Function(ModelWeightDType dtype) plain,
    required TResult Function(BigInt groupSize, bool actOrder) gptq4,
    required TResult Function(BigInt groupSize) awq4,
    required TResult Function(BigInt groupSize) affine8Bit,
    required TResult Function() mxfp4,
    required TResult Function(BigInt blockSize) fp8E4M3,
  }) {
    return plain(dtype);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt groupSize)? affine4Bit,
    TResult? Function(ModelWeightDType dtype)? plain,
    TResult? Function(BigInt groupSize, bool actOrder)? gptq4,
    TResult? Function(BigInt groupSize)? awq4,
    TResult? Function(BigInt groupSize)? affine8Bit,
    TResult? Function()? mxfp4,
    TResult? Function(BigInt blockSize)? fp8E4M3,
  }) {
    return plain?.call(dtype);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt groupSize)? affine4Bit,
    TResult Function(ModelWeightDType dtype)? plain,
    TResult Function(BigInt groupSize, bool actOrder)? gptq4,
    TResult Function(BigInt groupSize)? awq4,
    TResult Function(BigInt groupSize)? affine8Bit,
    TResult Function()? mxfp4,
    TResult Function(BigInt blockSize)? fp8E4M3,
    required TResult orElse(),
  }) {
    if (plain != null) {
      return plain(dtype);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ModelQuantization_Affine4Bit value) affine4Bit,
    required TResult Function(ModelQuantization_Plain value) plain,
    required TResult Function(ModelQuantization_Gptq4 value) gptq4,
    required TResult Function(ModelQuantization_Awq4 value) awq4,
    required TResult Function(ModelQuantization_Affine8Bit value) affine8Bit,
    required TResult Function(ModelQuantization_Mxfp4 value) mxfp4,
    required TResult Function(ModelQuantization_Fp8E4m3 value) fp8E4M3,
  }) {
    return plain(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ModelQuantization_Affine4Bit value)? affine4Bit,
    TResult? Function(ModelQuantization_Plain value)? plain,
    TResult? Function(ModelQuantization_Gptq4 value)? gptq4,
    TResult? Function(ModelQuantization_Awq4 value)? awq4,
    TResult? Function(ModelQuantization_Affine8Bit value)? affine8Bit,
    TResult? Function(ModelQuantization_Mxfp4 value)? mxfp4,
    TResult? Function(ModelQuantization_Fp8E4m3 value)? fp8E4M3,
  }) {
    return plain?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ModelQuantization_Affine4Bit value)? affine4Bit,
    TResult Function(ModelQuantization_Plain value)? plain,
    TResult Function(ModelQuantization_Gptq4 value)? gptq4,
    TResult Function(ModelQuantization_Awq4 value)? awq4,
    TResult Function(ModelQuantization_Affine8Bit value)? affine8Bit,
    TResult Function(ModelQuantization_Mxfp4 value)? mxfp4,
    TResult Function(ModelQuantization_Fp8E4m3 value)? fp8E4M3,
    required TResult orElse(),
  }) {
    if (plain != null) {
      return plain(this);
    }
    return orElse();
  }
}

abstract class ModelQuantization_Plain extends ModelQuantization {
  const factory ModelQuantization_Plain(
      {required final ModelWeightDType dtype}) = _$ModelQuantization_PlainImpl;
  const ModelQuantization_Plain._() : super._();

  /// Element data type of the stored weights.
  ModelWeightDType get dtype;

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ModelQuantization_PlainImplCopyWith<_$ModelQuantization_PlainImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ModelQuantization_Gptq4ImplCopyWith<$Res> {
  factory _$$ModelQuantization_Gptq4ImplCopyWith(
          _$ModelQuantization_Gptq4Impl value,
          $Res Function(_$ModelQuantization_Gptq4Impl) then) =
      __$$ModelQuantization_Gptq4ImplCopyWithImpl<$Res>;
  @useResult
  $Res call({BigInt groupSize, bool actOrder});
}

/// @nodoc
class __$$ModelQuantization_Gptq4ImplCopyWithImpl<$Res>
    extends _$ModelQuantizationCopyWithImpl<$Res, _$ModelQuantization_Gptq4Impl>
    implements _$$ModelQuantization_Gptq4ImplCopyWith<$Res> {
  __$$ModelQuantization_Gptq4ImplCopyWithImpl(
      _$ModelQuantization_Gptq4Impl _value,
      $Res Function(_$ModelQuantization_Gptq4Impl) _then)
      : super(_value, _then);

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? groupSize = null,
    Object? actOrder = null,
  }) {
    return _then(_$ModelQuantization_Gptq4Impl(
      groupSize: null == groupSize
          ? _value.groupSize
          : groupSize // ignore: cast_nullable_to_non_nullable
              as BigInt,
      actOrder: null == actOrder
          ? _value.actOrder
          : actOrder // ignore: cast_nullable_to_non_nullable
              as bool,
    ));
  }
}

/// @nodoc

class _$ModelQuantization_Gptq4Impl extends ModelQuantization_Gptq4 {
  const _$ModelQuantization_Gptq4Impl(
      {required this.groupSize, required this.actOrder})
      : super._();

  /// Number of elements per quantization group.
  @override
  final BigInt groupSize;

  /// Whether activation-order permutation is applied.
  @override
  final bool actOrder;

  @override
  String toString() {
    return 'ModelQuantization.gptq4(groupSize: $groupSize, actOrder: $actOrder)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ModelQuantization_Gptq4Impl &&
            (identical(other.groupSize, groupSize) ||
                other.groupSize == groupSize) &&
            (identical(other.actOrder, actOrder) ||
                other.actOrder == actOrder));
  }

  @override
  int get hashCode => Object.hash(runtimeType, groupSize, actOrder);

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ModelQuantization_Gptq4ImplCopyWith<_$ModelQuantization_Gptq4Impl>
      get copyWith => __$$ModelQuantization_Gptq4ImplCopyWithImpl<
          _$ModelQuantization_Gptq4Impl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt groupSize) affine4Bit,
    required TResult Function(ModelWeightDType dtype) plain,
    required TResult Function(BigInt groupSize, bool actOrder) gptq4,
    required TResult Function(BigInt groupSize) awq4,
    required TResult Function(BigInt groupSize) affine8Bit,
    required TResult Function() mxfp4,
    required TResult Function(BigInt blockSize) fp8E4M3,
  }) {
    return gptq4(groupSize, actOrder);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt groupSize)? affine4Bit,
    TResult? Function(ModelWeightDType dtype)? plain,
    TResult? Function(BigInt groupSize, bool actOrder)? gptq4,
    TResult? Function(BigInt groupSize)? awq4,
    TResult? Function(BigInt groupSize)? affine8Bit,
    TResult? Function()? mxfp4,
    TResult? Function(BigInt blockSize)? fp8E4M3,
  }) {
    return gptq4?.call(groupSize, actOrder);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt groupSize)? affine4Bit,
    TResult Function(ModelWeightDType dtype)? plain,
    TResult Function(BigInt groupSize, bool actOrder)? gptq4,
    TResult Function(BigInt groupSize)? awq4,
    TResult Function(BigInt groupSize)? affine8Bit,
    TResult Function()? mxfp4,
    TResult Function(BigInt blockSize)? fp8E4M3,
    required TResult orElse(),
  }) {
    if (gptq4 != null) {
      return gptq4(groupSize, actOrder);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ModelQuantization_Affine4Bit value) affine4Bit,
    required TResult Function(ModelQuantization_Plain value) plain,
    required TResult Function(ModelQuantization_Gptq4 value) gptq4,
    required TResult Function(ModelQuantization_Awq4 value) awq4,
    required TResult Function(ModelQuantization_Affine8Bit value) affine8Bit,
    required TResult Function(ModelQuantization_Mxfp4 value) mxfp4,
    required TResult Function(ModelQuantization_Fp8E4m3 value) fp8E4M3,
  }) {
    return gptq4(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ModelQuantization_Affine4Bit value)? affine4Bit,
    TResult? Function(ModelQuantization_Plain value)? plain,
    TResult? Function(ModelQuantization_Gptq4 value)? gptq4,
    TResult? Function(ModelQuantization_Awq4 value)? awq4,
    TResult? Function(ModelQuantization_Affine8Bit value)? affine8Bit,
    TResult? Function(ModelQuantization_Mxfp4 value)? mxfp4,
    TResult? Function(ModelQuantization_Fp8E4m3 value)? fp8E4M3,
  }) {
    return gptq4?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ModelQuantization_Affine4Bit value)? affine4Bit,
    TResult Function(ModelQuantization_Plain value)? plain,
    TResult Function(ModelQuantization_Gptq4 value)? gptq4,
    TResult Function(ModelQuantization_Awq4 value)? awq4,
    TResult Function(ModelQuantization_Affine8Bit value)? affine8Bit,
    TResult Function(ModelQuantization_Mxfp4 value)? mxfp4,
    TResult Function(ModelQuantization_Fp8E4m3 value)? fp8E4M3,
    required TResult orElse(),
  }) {
    if (gptq4 != null) {
      return gptq4(this);
    }
    return orElse();
  }
}

abstract class ModelQuantization_Gptq4 extends ModelQuantization {
  const factory ModelQuantization_Gptq4(
      {required final BigInt groupSize,
      required final bool actOrder}) = _$ModelQuantization_Gptq4Impl;
  const ModelQuantization_Gptq4._() : super._();

  /// Number of elements per quantization group.
  BigInt get groupSize;

  /// Whether activation-order permutation is applied.
  bool get actOrder;

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ModelQuantization_Gptq4ImplCopyWith<_$ModelQuantization_Gptq4Impl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ModelQuantization_Awq4ImplCopyWith<$Res> {
  factory _$$ModelQuantization_Awq4ImplCopyWith(
          _$ModelQuantization_Awq4Impl value,
          $Res Function(_$ModelQuantization_Awq4Impl) then) =
      __$$ModelQuantization_Awq4ImplCopyWithImpl<$Res>;
  @useResult
  $Res call({BigInt groupSize});
}

/// @nodoc
class __$$ModelQuantization_Awq4ImplCopyWithImpl<$Res>
    extends _$ModelQuantizationCopyWithImpl<$Res, _$ModelQuantization_Awq4Impl>
    implements _$$ModelQuantization_Awq4ImplCopyWith<$Res> {
  __$$ModelQuantization_Awq4ImplCopyWithImpl(
      _$ModelQuantization_Awq4Impl _value,
      $Res Function(_$ModelQuantization_Awq4Impl) _then)
      : super(_value, _then);

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? groupSize = null,
  }) {
    return _then(_$ModelQuantization_Awq4Impl(
      groupSize: null == groupSize
          ? _value.groupSize
          : groupSize // ignore: cast_nullable_to_non_nullable
              as BigInt,
    ));
  }
}

/// @nodoc

class _$ModelQuantization_Awq4Impl extends ModelQuantization_Awq4 {
  const _$ModelQuantization_Awq4Impl({required this.groupSize}) : super._();

  /// Number of elements per quantization group.
  @override
  final BigInt groupSize;

  @override
  String toString() {
    return 'ModelQuantization.awq4(groupSize: $groupSize)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ModelQuantization_Awq4Impl &&
            (identical(other.groupSize, groupSize) ||
                other.groupSize == groupSize));
  }

  @override
  int get hashCode => Object.hash(runtimeType, groupSize);

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ModelQuantization_Awq4ImplCopyWith<_$ModelQuantization_Awq4Impl>
      get copyWith => __$$ModelQuantization_Awq4ImplCopyWithImpl<
          _$ModelQuantization_Awq4Impl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt groupSize) affine4Bit,
    required TResult Function(ModelWeightDType dtype) plain,
    required TResult Function(BigInt groupSize, bool actOrder) gptq4,
    required TResult Function(BigInt groupSize) awq4,
    required TResult Function(BigInt groupSize) affine8Bit,
    required TResult Function() mxfp4,
    required TResult Function(BigInt blockSize) fp8E4M3,
  }) {
    return awq4(groupSize);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt groupSize)? affine4Bit,
    TResult? Function(ModelWeightDType dtype)? plain,
    TResult? Function(BigInt groupSize, bool actOrder)? gptq4,
    TResult? Function(BigInt groupSize)? awq4,
    TResult? Function(BigInt groupSize)? affine8Bit,
    TResult? Function()? mxfp4,
    TResult? Function(BigInt blockSize)? fp8E4M3,
  }) {
    return awq4?.call(groupSize);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt groupSize)? affine4Bit,
    TResult Function(ModelWeightDType dtype)? plain,
    TResult Function(BigInt groupSize, bool actOrder)? gptq4,
    TResult Function(BigInt groupSize)? awq4,
    TResult Function(BigInt groupSize)? affine8Bit,
    TResult Function()? mxfp4,
    TResult Function(BigInt blockSize)? fp8E4M3,
    required TResult orElse(),
  }) {
    if (awq4 != null) {
      return awq4(groupSize);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ModelQuantization_Affine4Bit value) affine4Bit,
    required TResult Function(ModelQuantization_Plain value) plain,
    required TResult Function(ModelQuantization_Gptq4 value) gptq4,
    required TResult Function(ModelQuantization_Awq4 value) awq4,
    required TResult Function(ModelQuantization_Affine8Bit value) affine8Bit,
    required TResult Function(ModelQuantization_Mxfp4 value) mxfp4,
    required TResult Function(ModelQuantization_Fp8E4m3 value) fp8E4M3,
  }) {
    return awq4(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ModelQuantization_Affine4Bit value)? affine4Bit,
    TResult? Function(ModelQuantization_Plain value)? plain,
    TResult? Function(ModelQuantization_Gptq4 value)? gptq4,
    TResult? Function(ModelQuantization_Awq4 value)? awq4,
    TResult? Function(ModelQuantization_Affine8Bit value)? affine8Bit,
    TResult? Function(ModelQuantization_Mxfp4 value)? mxfp4,
    TResult? Function(ModelQuantization_Fp8E4m3 value)? fp8E4M3,
  }) {
    return awq4?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ModelQuantization_Affine4Bit value)? affine4Bit,
    TResult Function(ModelQuantization_Plain value)? plain,
    TResult Function(ModelQuantization_Gptq4 value)? gptq4,
    TResult Function(ModelQuantization_Awq4 value)? awq4,
    TResult Function(ModelQuantization_Affine8Bit value)? affine8Bit,
    TResult Function(ModelQuantization_Mxfp4 value)? mxfp4,
    TResult Function(ModelQuantization_Fp8E4m3 value)? fp8E4M3,
    required TResult orElse(),
  }) {
    if (awq4 != null) {
      return awq4(this);
    }
    return orElse();
  }
}

abstract class ModelQuantization_Awq4 extends ModelQuantization {
  const factory ModelQuantization_Awq4({required final BigInt groupSize}) =
      _$ModelQuantization_Awq4Impl;
  const ModelQuantization_Awq4._() : super._();

  /// Number of elements per quantization group.
  BigInt get groupSize;

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ModelQuantization_Awq4ImplCopyWith<_$ModelQuantization_Awq4Impl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ModelQuantization_Affine8BitImplCopyWith<$Res> {
  factory _$$ModelQuantization_Affine8BitImplCopyWith(
          _$ModelQuantization_Affine8BitImpl value,
          $Res Function(_$ModelQuantization_Affine8BitImpl) then) =
      __$$ModelQuantization_Affine8BitImplCopyWithImpl<$Res>;
  @useResult
  $Res call({BigInt groupSize});
}

/// @nodoc
class __$$ModelQuantization_Affine8BitImplCopyWithImpl<$Res>
    extends _$ModelQuantizationCopyWithImpl<$Res,
        _$ModelQuantization_Affine8BitImpl>
    implements _$$ModelQuantization_Affine8BitImplCopyWith<$Res> {
  __$$ModelQuantization_Affine8BitImplCopyWithImpl(
      _$ModelQuantization_Affine8BitImpl _value,
      $Res Function(_$ModelQuantization_Affine8BitImpl) _then)
      : super(_value, _then);

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? groupSize = null,
  }) {
    return _then(_$ModelQuantization_Affine8BitImpl(
      groupSize: null == groupSize
          ? _value.groupSize
          : groupSize // ignore: cast_nullable_to_non_nullable
              as BigInt,
    ));
  }
}

/// @nodoc

class _$ModelQuantization_Affine8BitImpl extends ModelQuantization_Affine8Bit {
  const _$ModelQuantization_Affine8BitImpl({required this.groupSize})
      : super._();

  /// Number of elements per quantization group.
  @override
  final BigInt groupSize;

  @override
  String toString() {
    return 'ModelQuantization.affine8Bit(groupSize: $groupSize)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ModelQuantization_Affine8BitImpl &&
            (identical(other.groupSize, groupSize) ||
                other.groupSize == groupSize));
  }

  @override
  int get hashCode => Object.hash(runtimeType, groupSize);

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ModelQuantization_Affine8BitImplCopyWith<
          _$ModelQuantization_Affine8BitImpl>
      get copyWith => __$$ModelQuantization_Affine8BitImplCopyWithImpl<
          _$ModelQuantization_Affine8BitImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt groupSize) affine4Bit,
    required TResult Function(ModelWeightDType dtype) plain,
    required TResult Function(BigInt groupSize, bool actOrder) gptq4,
    required TResult Function(BigInt groupSize) awq4,
    required TResult Function(BigInt groupSize) affine8Bit,
    required TResult Function() mxfp4,
    required TResult Function(BigInt blockSize) fp8E4M3,
  }) {
    return affine8Bit(groupSize);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt groupSize)? affine4Bit,
    TResult? Function(ModelWeightDType dtype)? plain,
    TResult? Function(BigInt groupSize, bool actOrder)? gptq4,
    TResult? Function(BigInt groupSize)? awq4,
    TResult? Function(BigInt groupSize)? affine8Bit,
    TResult? Function()? mxfp4,
    TResult? Function(BigInt blockSize)? fp8E4M3,
  }) {
    return affine8Bit?.call(groupSize);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt groupSize)? affine4Bit,
    TResult Function(ModelWeightDType dtype)? plain,
    TResult Function(BigInt groupSize, bool actOrder)? gptq4,
    TResult Function(BigInt groupSize)? awq4,
    TResult Function(BigInt groupSize)? affine8Bit,
    TResult Function()? mxfp4,
    TResult Function(BigInt blockSize)? fp8E4M3,
    required TResult orElse(),
  }) {
    if (affine8Bit != null) {
      return affine8Bit(groupSize);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ModelQuantization_Affine4Bit value) affine4Bit,
    required TResult Function(ModelQuantization_Plain value) plain,
    required TResult Function(ModelQuantization_Gptq4 value) gptq4,
    required TResult Function(ModelQuantization_Awq4 value) awq4,
    required TResult Function(ModelQuantization_Affine8Bit value) affine8Bit,
    required TResult Function(ModelQuantization_Mxfp4 value) mxfp4,
    required TResult Function(ModelQuantization_Fp8E4m3 value) fp8E4M3,
  }) {
    return affine8Bit(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ModelQuantization_Affine4Bit value)? affine4Bit,
    TResult? Function(ModelQuantization_Plain value)? plain,
    TResult? Function(ModelQuantization_Gptq4 value)? gptq4,
    TResult? Function(ModelQuantization_Awq4 value)? awq4,
    TResult? Function(ModelQuantization_Affine8Bit value)? affine8Bit,
    TResult? Function(ModelQuantization_Mxfp4 value)? mxfp4,
    TResult? Function(ModelQuantization_Fp8E4m3 value)? fp8E4M3,
  }) {
    return affine8Bit?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ModelQuantization_Affine4Bit value)? affine4Bit,
    TResult Function(ModelQuantization_Plain value)? plain,
    TResult Function(ModelQuantization_Gptq4 value)? gptq4,
    TResult Function(ModelQuantization_Awq4 value)? awq4,
    TResult Function(ModelQuantization_Affine8Bit value)? affine8Bit,
    TResult Function(ModelQuantization_Mxfp4 value)? mxfp4,
    TResult Function(ModelQuantization_Fp8E4m3 value)? fp8E4M3,
    required TResult orElse(),
  }) {
    if (affine8Bit != null) {
      return affine8Bit(this);
    }
    return orElse();
  }
}

abstract class ModelQuantization_Affine8Bit extends ModelQuantization {
  const factory ModelQuantization_Affine8Bit(
      {required final BigInt groupSize}) = _$ModelQuantization_Affine8BitImpl;
  const ModelQuantization_Affine8Bit._() : super._();

  /// Number of elements per quantization group.
  BigInt get groupSize;

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ModelQuantization_Affine8BitImplCopyWith<
          _$ModelQuantization_Affine8BitImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ModelQuantization_Mxfp4ImplCopyWith<$Res> {
  factory _$$ModelQuantization_Mxfp4ImplCopyWith(
          _$ModelQuantization_Mxfp4Impl value,
          $Res Function(_$ModelQuantization_Mxfp4Impl) then) =
      __$$ModelQuantization_Mxfp4ImplCopyWithImpl<$Res>;
}

/// @nodoc
class __$$ModelQuantization_Mxfp4ImplCopyWithImpl<$Res>
    extends _$ModelQuantizationCopyWithImpl<$Res, _$ModelQuantization_Mxfp4Impl>
    implements _$$ModelQuantization_Mxfp4ImplCopyWith<$Res> {
  __$$ModelQuantization_Mxfp4ImplCopyWithImpl(
      _$ModelQuantization_Mxfp4Impl _value,
      $Res Function(_$ModelQuantization_Mxfp4Impl) _then)
      : super(_value, _then);

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc

class _$ModelQuantization_Mxfp4Impl extends ModelQuantization_Mxfp4 {
  const _$ModelQuantization_Mxfp4Impl() : super._();

  @override
  String toString() {
    return 'ModelQuantization.mxfp4()';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ModelQuantization_Mxfp4Impl);
  }

  @override
  int get hashCode => runtimeType.hashCode;

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt groupSize) affine4Bit,
    required TResult Function(ModelWeightDType dtype) plain,
    required TResult Function(BigInt groupSize, bool actOrder) gptq4,
    required TResult Function(BigInt groupSize) awq4,
    required TResult Function(BigInt groupSize) affine8Bit,
    required TResult Function() mxfp4,
    required TResult Function(BigInt blockSize) fp8E4M3,
  }) {
    return mxfp4();
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt groupSize)? affine4Bit,
    TResult? Function(ModelWeightDType dtype)? plain,
    TResult? Function(BigInt groupSize, bool actOrder)? gptq4,
    TResult? Function(BigInt groupSize)? awq4,
    TResult? Function(BigInt groupSize)? affine8Bit,
    TResult? Function()? mxfp4,
    TResult? Function(BigInt blockSize)? fp8E4M3,
  }) {
    return mxfp4?.call();
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt groupSize)? affine4Bit,
    TResult Function(ModelWeightDType dtype)? plain,
    TResult Function(BigInt groupSize, bool actOrder)? gptq4,
    TResult Function(BigInt groupSize)? awq4,
    TResult Function(BigInt groupSize)? affine8Bit,
    TResult Function()? mxfp4,
    TResult Function(BigInt blockSize)? fp8E4M3,
    required TResult orElse(),
  }) {
    if (mxfp4 != null) {
      return mxfp4();
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ModelQuantization_Affine4Bit value) affine4Bit,
    required TResult Function(ModelQuantization_Plain value) plain,
    required TResult Function(ModelQuantization_Gptq4 value) gptq4,
    required TResult Function(ModelQuantization_Awq4 value) awq4,
    required TResult Function(ModelQuantization_Affine8Bit value) affine8Bit,
    required TResult Function(ModelQuantization_Mxfp4 value) mxfp4,
    required TResult Function(ModelQuantization_Fp8E4m3 value) fp8E4M3,
  }) {
    return mxfp4(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ModelQuantization_Affine4Bit value)? affine4Bit,
    TResult? Function(ModelQuantization_Plain value)? plain,
    TResult? Function(ModelQuantization_Gptq4 value)? gptq4,
    TResult? Function(ModelQuantization_Awq4 value)? awq4,
    TResult? Function(ModelQuantization_Affine8Bit value)? affine8Bit,
    TResult? Function(ModelQuantization_Mxfp4 value)? mxfp4,
    TResult? Function(ModelQuantization_Fp8E4m3 value)? fp8E4M3,
  }) {
    return mxfp4?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ModelQuantization_Affine4Bit value)? affine4Bit,
    TResult Function(ModelQuantization_Plain value)? plain,
    TResult Function(ModelQuantization_Gptq4 value)? gptq4,
    TResult Function(ModelQuantization_Awq4 value)? awq4,
    TResult Function(ModelQuantization_Affine8Bit value)? affine8Bit,
    TResult Function(ModelQuantization_Mxfp4 value)? mxfp4,
    TResult Function(ModelQuantization_Fp8E4m3 value)? fp8E4M3,
    required TResult orElse(),
  }) {
    if (mxfp4 != null) {
      return mxfp4(this);
    }
    return orElse();
  }
}

abstract class ModelQuantization_Mxfp4 extends ModelQuantization {
  const factory ModelQuantization_Mxfp4() = _$ModelQuantization_Mxfp4Impl;
  const ModelQuantization_Mxfp4._() : super._();
}

/// @nodoc
abstract class _$$ModelQuantization_Fp8E4m3ImplCopyWith<$Res> {
  factory _$$ModelQuantization_Fp8E4m3ImplCopyWith(
          _$ModelQuantization_Fp8E4m3Impl value,
          $Res Function(_$ModelQuantization_Fp8E4m3Impl) then) =
      __$$ModelQuantization_Fp8E4m3ImplCopyWithImpl<$Res>;
  @useResult
  $Res call({BigInt blockSize});
}

/// @nodoc
class __$$ModelQuantization_Fp8E4m3ImplCopyWithImpl<$Res>
    extends _$ModelQuantizationCopyWithImpl<$Res,
        _$ModelQuantization_Fp8E4m3Impl>
    implements _$$ModelQuantization_Fp8E4m3ImplCopyWith<$Res> {
  __$$ModelQuantization_Fp8E4m3ImplCopyWithImpl(
      _$ModelQuantization_Fp8E4m3Impl _value,
      $Res Function(_$ModelQuantization_Fp8E4m3Impl) _then)
      : super(_value, _then);

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? blockSize = null,
  }) {
    return _then(_$ModelQuantization_Fp8E4m3Impl(
      blockSize: null == blockSize
          ? _value.blockSize
          : blockSize // ignore: cast_nullable_to_non_nullable
              as BigInt,
    ));
  }
}

/// @nodoc

class _$ModelQuantization_Fp8E4m3Impl extends ModelQuantization_Fp8E4m3 {
  const _$ModelQuantization_Fp8E4m3Impl({required this.blockSize}) : super._();

  /// Number of elements sharing a block scale.
  @override
  final BigInt blockSize;

  @override
  String toString() {
    return 'ModelQuantization.fp8E4M3(blockSize: $blockSize)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ModelQuantization_Fp8E4m3Impl &&
            (identical(other.blockSize, blockSize) ||
                other.blockSize == blockSize));
  }

  @override
  int get hashCode => Object.hash(runtimeType, blockSize);

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ModelQuantization_Fp8E4m3ImplCopyWith<_$ModelQuantization_Fp8E4m3Impl>
      get copyWith => __$$ModelQuantization_Fp8E4m3ImplCopyWithImpl<
          _$ModelQuantization_Fp8E4m3Impl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(BigInt groupSize) affine4Bit,
    required TResult Function(ModelWeightDType dtype) plain,
    required TResult Function(BigInt groupSize, bool actOrder) gptq4,
    required TResult Function(BigInt groupSize) awq4,
    required TResult Function(BigInt groupSize) affine8Bit,
    required TResult Function() mxfp4,
    required TResult Function(BigInt blockSize) fp8E4M3,
  }) {
    return fp8E4M3(blockSize);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(BigInt groupSize)? affine4Bit,
    TResult? Function(ModelWeightDType dtype)? plain,
    TResult? Function(BigInt groupSize, bool actOrder)? gptq4,
    TResult? Function(BigInt groupSize)? awq4,
    TResult? Function(BigInt groupSize)? affine8Bit,
    TResult? Function()? mxfp4,
    TResult? Function(BigInt blockSize)? fp8E4M3,
  }) {
    return fp8E4M3?.call(blockSize);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(BigInt groupSize)? affine4Bit,
    TResult Function(ModelWeightDType dtype)? plain,
    TResult Function(BigInt groupSize, bool actOrder)? gptq4,
    TResult Function(BigInt groupSize)? awq4,
    TResult Function(BigInt groupSize)? affine8Bit,
    TResult Function()? mxfp4,
    TResult Function(BigInt blockSize)? fp8E4M3,
    required TResult orElse(),
  }) {
    if (fp8E4M3 != null) {
      return fp8E4M3(blockSize);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ModelQuantization_Affine4Bit value) affine4Bit,
    required TResult Function(ModelQuantization_Plain value) plain,
    required TResult Function(ModelQuantization_Gptq4 value) gptq4,
    required TResult Function(ModelQuantization_Awq4 value) awq4,
    required TResult Function(ModelQuantization_Affine8Bit value) affine8Bit,
    required TResult Function(ModelQuantization_Mxfp4 value) mxfp4,
    required TResult Function(ModelQuantization_Fp8E4m3 value) fp8E4M3,
  }) {
    return fp8E4M3(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ModelQuantization_Affine4Bit value)? affine4Bit,
    TResult? Function(ModelQuantization_Plain value)? plain,
    TResult? Function(ModelQuantization_Gptq4 value)? gptq4,
    TResult? Function(ModelQuantization_Awq4 value)? awq4,
    TResult? Function(ModelQuantization_Affine8Bit value)? affine8Bit,
    TResult? Function(ModelQuantization_Mxfp4 value)? mxfp4,
    TResult? Function(ModelQuantization_Fp8E4m3 value)? fp8E4M3,
  }) {
    return fp8E4M3?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ModelQuantization_Affine4Bit value)? affine4Bit,
    TResult Function(ModelQuantization_Plain value)? plain,
    TResult Function(ModelQuantization_Gptq4 value)? gptq4,
    TResult Function(ModelQuantization_Awq4 value)? awq4,
    TResult Function(ModelQuantization_Affine8Bit value)? affine8Bit,
    TResult Function(ModelQuantization_Mxfp4 value)? mxfp4,
    TResult Function(ModelQuantization_Fp8E4m3 value)? fp8E4M3,
    required TResult orElse(),
  }) {
    if (fp8E4M3 != null) {
      return fp8E4M3(this);
    }
    return orElse();
  }
}

abstract class ModelQuantization_Fp8E4m3 extends ModelQuantization {
  const factory ModelQuantization_Fp8E4m3({required final BigInt blockSize}) =
      _$ModelQuantization_Fp8E4m3Impl;
  const ModelQuantization_Fp8E4m3._() : super._();

  /// Number of elements sharing a block scale.
  BigInt get blockSize;

  /// Create a copy of ModelQuantization
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ModelQuantization_Fp8E4m3ImplCopyWith<_$ModelQuantization_Fp8E4m3Impl>
      get copyWith => throw _privateConstructorUsedError;
}
