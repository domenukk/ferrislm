// coverage:ignore-file
// GENERATED CODE - DO NOT MODIFY BY HAND
// ignore_for_file: type=lint
// ignore_for_file: unused_element, deprecated_member_use, deprecated_member_use_from_same_package, use_function_type_syntax_for_parameters, unnecessary_const, avoid_init_to_null, invalid_override_different_default_values_named, prefer_expression_function_bodies, annotate_overrides, invalid_annotation_target, unnecessary_question_mark

part of 'markdown.dart';

// **************************************************************************
// FreezedGenerator
// **************************************************************************

T _$identity<T>(T value) => value;

final _privateConstructorUsedError = UnsupportedError(
    'It seems like you constructed your class using `MyClass._()`. This constructor is only meant to be used by freezed and you are not supposed to need it nor use it.\nPlease check the documentation here for more information: https://github.com/rrousselGit/freezed#adding-getters-and-methods-to-our-models');

/// @nodoc
mixin _$MdBlockDto {
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(List<MdInlineDto> inlines) paragraph,
    required TResult Function(
            MdHeadingLevelDto level, List<MdInlineDto> inlines)
        heading,
    required TResult Function(String? language, List<HighlightedLineDto> lines)
        codeBlock,
    required TResult Function(MdNestedBlocksDto content) blockQuote,
    required TResult Function(MdListKindDto kind, List<MdListItemDto> items)
        list,
    required TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)
        table,
    required TResult Function() thematicBreak,
    required TResult Function(String raw) html,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(List<MdInlineDto> inlines)? paragraph,
    TResult? Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult? Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult? Function(MdNestedBlocksDto content)? blockQuote,
    TResult? Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult? Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult? Function()? thematicBreak,
    TResult? Function(String raw)? html,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(List<MdInlineDto> inlines)? paragraph,
    TResult Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult Function(MdNestedBlocksDto content)? blockQuote,
    TResult Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult Function()? thematicBreak,
    TResult Function(String raw)? html,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdBlockDto_Paragraph value) paragraph,
    required TResult Function(MdBlockDto_Heading value) heading,
    required TResult Function(MdBlockDto_CodeBlock value) codeBlock,
    required TResult Function(MdBlockDto_BlockQuote value) blockQuote,
    required TResult Function(MdBlockDto_List value) list,
    required TResult Function(MdBlockDto_Table value) table,
    required TResult Function(MdBlockDto_ThematicBreak value) thematicBreak,
    required TResult Function(MdBlockDto_Html value) html,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdBlockDto_Paragraph value)? paragraph,
    TResult? Function(MdBlockDto_Heading value)? heading,
    TResult? Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult? Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult? Function(MdBlockDto_List value)? list,
    TResult? Function(MdBlockDto_Table value)? table,
    TResult? Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult? Function(MdBlockDto_Html value)? html,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdBlockDto_Paragraph value)? paragraph,
    TResult Function(MdBlockDto_Heading value)? heading,
    TResult Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult Function(MdBlockDto_List value)? list,
    TResult Function(MdBlockDto_Table value)? table,
    TResult Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult Function(MdBlockDto_Html value)? html,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class $MdBlockDtoCopyWith<$Res> {
  factory $MdBlockDtoCopyWith(
          MdBlockDto value, $Res Function(MdBlockDto) then) =
      _$MdBlockDtoCopyWithImpl<$Res, MdBlockDto>;
}

/// @nodoc
class _$MdBlockDtoCopyWithImpl<$Res, $Val extends MdBlockDto>
    implements $MdBlockDtoCopyWith<$Res> {
  _$MdBlockDtoCopyWithImpl(this._value, this._then);

  // ignore: unused_field
  final $Val _value;
  // ignore: unused_field
  final $Res Function($Val) _then;

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc
abstract class _$$MdBlockDto_ParagraphImplCopyWith<$Res> {
  factory _$$MdBlockDto_ParagraphImplCopyWith(_$MdBlockDto_ParagraphImpl value,
          $Res Function(_$MdBlockDto_ParagraphImpl) then) =
      __$$MdBlockDto_ParagraphImplCopyWithImpl<$Res>;
  @useResult
  $Res call({List<MdInlineDto> inlines});
}

/// @nodoc
class __$$MdBlockDto_ParagraphImplCopyWithImpl<$Res>
    extends _$MdBlockDtoCopyWithImpl<$Res, _$MdBlockDto_ParagraphImpl>
    implements _$$MdBlockDto_ParagraphImplCopyWith<$Res> {
  __$$MdBlockDto_ParagraphImplCopyWithImpl(_$MdBlockDto_ParagraphImpl _value,
      $Res Function(_$MdBlockDto_ParagraphImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? inlines = null,
  }) {
    return _then(_$MdBlockDto_ParagraphImpl(
      inlines: null == inlines
          ? _value._inlines
          : inlines // ignore: cast_nullable_to_non_nullable
              as List<MdInlineDto>,
    ));
  }
}

/// @nodoc

class _$MdBlockDto_ParagraphImpl extends MdBlockDto_Paragraph {
  const _$MdBlockDto_ParagraphImpl({required final List<MdInlineDto> inlines})
      : _inlines = inlines,
        super._();

  /// Inline children.
  final List<MdInlineDto> _inlines;

  /// Inline children.
  @override
  List<MdInlineDto> get inlines {
    if (_inlines is EqualUnmodifiableListView) return _inlines;
    // ignore: implicit_dynamic_type
    return EqualUnmodifiableListView(_inlines);
  }

  @override
  String toString() {
    return 'MdBlockDto.paragraph(inlines: $inlines)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdBlockDto_ParagraphImpl &&
            const DeepCollectionEquality().equals(other._inlines, _inlines));
  }

  @override
  int get hashCode =>
      Object.hash(runtimeType, const DeepCollectionEquality().hash(_inlines));

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$MdBlockDto_ParagraphImplCopyWith<_$MdBlockDto_ParagraphImpl>
      get copyWith =>
          __$$MdBlockDto_ParagraphImplCopyWithImpl<_$MdBlockDto_ParagraphImpl>(
              this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(List<MdInlineDto> inlines) paragraph,
    required TResult Function(
            MdHeadingLevelDto level, List<MdInlineDto> inlines)
        heading,
    required TResult Function(String? language, List<HighlightedLineDto> lines)
        codeBlock,
    required TResult Function(MdNestedBlocksDto content) blockQuote,
    required TResult Function(MdListKindDto kind, List<MdListItemDto> items)
        list,
    required TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)
        table,
    required TResult Function() thematicBreak,
    required TResult Function(String raw) html,
  }) {
    return paragraph(inlines);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(List<MdInlineDto> inlines)? paragraph,
    TResult? Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult? Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult? Function(MdNestedBlocksDto content)? blockQuote,
    TResult? Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult? Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult? Function()? thematicBreak,
    TResult? Function(String raw)? html,
  }) {
    return paragraph?.call(inlines);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(List<MdInlineDto> inlines)? paragraph,
    TResult Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult Function(MdNestedBlocksDto content)? blockQuote,
    TResult Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult Function()? thematicBreak,
    TResult Function(String raw)? html,
    required TResult orElse(),
  }) {
    if (paragraph != null) {
      return paragraph(inlines);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdBlockDto_Paragraph value) paragraph,
    required TResult Function(MdBlockDto_Heading value) heading,
    required TResult Function(MdBlockDto_CodeBlock value) codeBlock,
    required TResult Function(MdBlockDto_BlockQuote value) blockQuote,
    required TResult Function(MdBlockDto_List value) list,
    required TResult Function(MdBlockDto_Table value) table,
    required TResult Function(MdBlockDto_ThematicBreak value) thematicBreak,
    required TResult Function(MdBlockDto_Html value) html,
  }) {
    return paragraph(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdBlockDto_Paragraph value)? paragraph,
    TResult? Function(MdBlockDto_Heading value)? heading,
    TResult? Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult? Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult? Function(MdBlockDto_List value)? list,
    TResult? Function(MdBlockDto_Table value)? table,
    TResult? Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult? Function(MdBlockDto_Html value)? html,
  }) {
    return paragraph?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdBlockDto_Paragraph value)? paragraph,
    TResult Function(MdBlockDto_Heading value)? heading,
    TResult Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult Function(MdBlockDto_List value)? list,
    TResult Function(MdBlockDto_Table value)? table,
    TResult Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult Function(MdBlockDto_Html value)? html,
    required TResult orElse(),
  }) {
    if (paragraph != null) {
      return paragraph(this);
    }
    return orElse();
  }
}

abstract class MdBlockDto_Paragraph extends MdBlockDto {
  const factory MdBlockDto_Paragraph(
      {required final List<MdInlineDto> inlines}) = _$MdBlockDto_ParagraphImpl;
  const MdBlockDto_Paragraph._() : super._();

  /// Inline children.
  List<MdInlineDto> get inlines;

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$MdBlockDto_ParagraphImplCopyWith<_$MdBlockDto_ParagraphImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$MdBlockDto_HeadingImplCopyWith<$Res> {
  factory _$$MdBlockDto_HeadingImplCopyWith(_$MdBlockDto_HeadingImpl value,
          $Res Function(_$MdBlockDto_HeadingImpl) then) =
      __$$MdBlockDto_HeadingImplCopyWithImpl<$Res>;
  @useResult
  $Res call({MdHeadingLevelDto level, List<MdInlineDto> inlines});
}

/// @nodoc
class __$$MdBlockDto_HeadingImplCopyWithImpl<$Res>
    extends _$MdBlockDtoCopyWithImpl<$Res, _$MdBlockDto_HeadingImpl>
    implements _$$MdBlockDto_HeadingImplCopyWith<$Res> {
  __$$MdBlockDto_HeadingImplCopyWithImpl(_$MdBlockDto_HeadingImpl _value,
      $Res Function(_$MdBlockDto_HeadingImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? level = null,
    Object? inlines = null,
  }) {
    return _then(_$MdBlockDto_HeadingImpl(
      level: null == level
          ? _value.level
          : level // ignore: cast_nullable_to_non_nullable
              as MdHeadingLevelDto,
      inlines: null == inlines
          ? _value._inlines
          : inlines // ignore: cast_nullable_to_non_nullable
              as List<MdInlineDto>,
    ));
  }
}

/// @nodoc

class _$MdBlockDto_HeadingImpl extends MdBlockDto_Heading {
  const _$MdBlockDto_HeadingImpl(
      {required this.level, required final List<MdInlineDto> inlines})
      : _inlines = inlines,
        super._();

  /// Heading depth.
  @override
  final MdHeadingLevelDto level;

  /// Inline children.
  final List<MdInlineDto> _inlines;

  /// Inline children.
  @override
  List<MdInlineDto> get inlines {
    if (_inlines is EqualUnmodifiableListView) return _inlines;
    // ignore: implicit_dynamic_type
    return EqualUnmodifiableListView(_inlines);
  }

  @override
  String toString() {
    return 'MdBlockDto.heading(level: $level, inlines: $inlines)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdBlockDto_HeadingImpl &&
            (identical(other.level, level) || other.level == level) &&
            const DeepCollectionEquality().equals(other._inlines, _inlines));
  }

  @override
  int get hashCode => Object.hash(
      runtimeType, level, const DeepCollectionEquality().hash(_inlines));

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$MdBlockDto_HeadingImplCopyWith<_$MdBlockDto_HeadingImpl> get copyWith =>
      __$$MdBlockDto_HeadingImplCopyWithImpl<_$MdBlockDto_HeadingImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(List<MdInlineDto> inlines) paragraph,
    required TResult Function(
            MdHeadingLevelDto level, List<MdInlineDto> inlines)
        heading,
    required TResult Function(String? language, List<HighlightedLineDto> lines)
        codeBlock,
    required TResult Function(MdNestedBlocksDto content) blockQuote,
    required TResult Function(MdListKindDto kind, List<MdListItemDto> items)
        list,
    required TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)
        table,
    required TResult Function() thematicBreak,
    required TResult Function(String raw) html,
  }) {
    return heading(level, inlines);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(List<MdInlineDto> inlines)? paragraph,
    TResult? Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult? Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult? Function(MdNestedBlocksDto content)? blockQuote,
    TResult? Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult? Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult? Function()? thematicBreak,
    TResult? Function(String raw)? html,
  }) {
    return heading?.call(level, inlines);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(List<MdInlineDto> inlines)? paragraph,
    TResult Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult Function(MdNestedBlocksDto content)? blockQuote,
    TResult Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult Function()? thematicBreak,
    TResult Function(String raw)? html,
    required TResult orElse(),
  }) {
    if (heading != null) {
      return heading(level, inlines);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdBlockDto_Paragraph value) paragraph,
    required TResult Function(MdBlockDto_Heading value) heading,
    required TResult Function(MdBlockDto_CodeBlock value) codeBlock,
    required TResult Function(MdBlockDto_BlockQuote value) blockQuote,
    required TResult Function(MdBlockDto_List value) list,
    required TResult Function(MdBlockDto_Table value) table,
    required TResult Function(MdBlockDto_ThematicBreak value) thematicBreak,
    required TResult Function(MdBlockDto_Html value) html,
  }) {
    return heading(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdBlockDto_Paragraph value)? paragraph,
    TResult? Function(MdBlockDto_Heading value)? heading,
    TResult? Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult? Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult? Function(MdBlockDto_List value)? list,
    TResult? Function(MdBlockDto_Table value)? table,
    TResult? Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult? Function(MdBlockDto_Html value)? html,
  }) {
    return heading?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdBlockDto_Paragraph value)? paragraph,
    TResult Function(MdBlockDto_Heading value)? heading,
    TResult Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult Function(MdBlockDto_List value)? list,
    TResult Function(MdBlockDto_Table value)? table,
    TResult Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult Function(MdBlockDto_Html value)? html,
    required TResult orElse(),
  }) {
    if (heading != null) {
      return heading(this);
    }
    return orElse();
  }
}

abstract class MdBlockDto_Heading extends MdBlockDto {
  const factory MdBlockDto_Heading(
      {required final MdHeadingLevelDto level,
      required final List<MdInlineDto> inlines}) = _$MdBlockDto_HeadingImpl;
  const MdBlockDto_Heading._() : super._();

  /// Heading depth.
  MdHeadingLevelDto get level;

  /// Inline children.
  List<MdInlineDto> get inlines;

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$MdBlockDto_HeadingImplCopyWith<_$MdBlockDto_HeadingImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$MdBlockDto_CodeBlockImplCopyWith<$Res> {
  factory _$$MdBlockDto_CodeBlockImplCopyWith(_$MdBlockDto_CodeBlockImpl value,
          $Res Function(_$MdBlockDto_CodeBlockImpl) then) =
      __$$MdBlockDto_CodeBlockImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String? language, List<HighlightedLineDto> lines});
}

/// @nodoc
class __$$MdBlockDto_CodeBlockImplCopyWithImpl<$Res>
    extends _$MdBlockDtoCopyWithImpl<$Res, _$MdBlockDto_CodeBlockImpl>
    implements _$$MdBlockDto_CodeBlockImplCopyWith<$Res> {
  __$$MdBlockDto_CodeBlockImplCopyWithImpl(_$MdBlockDto_CodeBlockImpl _value,
      $Res Function(_$MdBlockDto_CodeBlockImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? language = freezed,
    Object? lines = null,
  }) {
    return _then(_$MdBlockDto_CodeBlockImpl(
      language: freezed == language
          ? _value.language
          : language // ignore: cast_nullable_to_non_nullable
              as String?,
      lines: null == lines
          ? _value._lines
          : lines // ignore: cast_nullable_to_non_nullable
              as List<HighlightedLineDto>,
    ));
  }
}

/// @nodoc

class _$MdBlockDto_CodeBlockImpl extends MdBlockDto_CodeBlock {
  const _$MdBlockDto_CodeBlockImpl(
      {this.language, required final List<HighlightedLineDto> lines})
      : _lines = lines,
        super._();

  /// Fence info token as written by the author; `None` for plain blocks.
  @override
  final String? language;

  /// One entry per source line, without line terminators.
  final List<HighlightedLineDto> _lines;

  /// One entry per source line, without line terminators.
  @override
  List<HighlightedLineDto> get lines {
    if (_lines is EqualUnmodifiableListView) return _lines;
    // ignore: implicit_dynamic_type
    return EqualUnmodifiableListView(_lines);
  }

  @override
  String toString() {
    return 'MdBlockDto.codeBlock(language: $language, lines: $lines)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdBlockDto_CodeBlockImpl &&
            (identical(other.language, language) ||
                other.language == language) &&
            const DeepCollectionEquality().equals(other._lines, _lines));
  }

  @override
  int get hashCode => Object.hash(
      runtimeType, language, const DeepCollectionEquality().hash(_lines));

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$MdBlockDto_CodeBlockImplCopyWith<_$MdBlockDto_CodeBlockImpl>
      get copyWith =>
          __$$MdBlockDto_CodeBlockImplCopyWithImpl<_$MdBlockDto_CodeBlockImpl>(
              this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(List<MdInlineDto> inlines) paragraph,
    required TResult Function(
            MdHeadingLevelDto level, List<MdInlineDto> inlines)
        heading,
    required TResult Function(String? language, List<HighlightedLineDto> lines)
        codeBlock,
    required TResult Function(MdNestedBlocksDto content) blockQuote,
    required TResult Function(MdListKindDto kind, List<MdListItemDto> items)
        list,
    required TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)
        table,
    required TResult Function() thematicBreak,
    required TResult Function(String raw) html,
  }) {
    return codeBlock(language, lines);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(List<MdInlineDto> inlines)? paragraph,
    TResult? Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult? Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult? Function(MdNestedBlocksDto content)? blockQuote,
    TResult? Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult? Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult? Function()? thematicBreak,
    TResult? Function(String raw)? html,
  }) {
    return codeBlock?.call(language, lines);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(List<MdInlineDto> inlines)? paragraph,
    TResult Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult Function(MdNestedBlocksDto content)? blockQuote,
    TResult Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult Function()? thematicBreak,
    TResult Function(String raw)? html,
    required TResult orElse(),
  }) {
    if (codeBlock != null) {
      return codeBlock(language, lines);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdBlockDto_Paragraph value) paragraph,
    required TResult Function(MdBlockDto_Heading value) heading,
    required TResult Function(MdBlockDto_CodeBlock value) codeBlock,
    required TResult Function(MdBlockDto_BlockQuote value) blockQuote,
    required TResult Function(MdBlockDto_List value) list,
    required TResult Function(MdBlockDto_Table value) table,
    required TResult Function(MdBlockDto_ThematicBreak value) thematicBreak,
    required TResult Function(MdBlockDto_Html value) html,
  }) {
    return codeBlock(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdBlockDto_Paragraph value)? paragraph,
    TResult? Function(MdBlockDto_Heading value)? heading,
    TResult? Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult? Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult? Function(MdBlockDto_List value)? list,
    TResult? Function(MdBlockDto_Table value)? table,
    TResult? Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult? Function(MdBlockDto_Html value)? html,
  }) {
    return codeBlock?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdBlockDto_Paragraph value)? paragraph,
    TResult Function(MdBlockDto_Heading value)? heading,
    TResult Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult Function(MdBlockDto_List value)? list,
    TResult Function(MdBlockDto_Table value)? table,
    TResult Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult Function(MdBlockDto_Html value)? html,
    required TResult orElse(),
  }) {
    if (codeBlock != null) {
      return codeBlock(this);
    }
    return orElse();
  }
}

abstract class MdBlockDto_CodeBlock extends MdBlockDto {
  const factory MdBlockDto_CodeBlock(
          {final String? language,
          required final List<HighlightedLineDto> lines}) =
      _$MdBlockDto_CodeBlockImpl;
  const MdBlockDto_CodeBlock._() : super._();

  /// Fence info token as written by the author; `None` for plain blocks.
  String? get language;

  /// One entry per source line, without line terminators.
  List<HighlightedLineDto> get lines;

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$MdBlockDto_CodeBlockImplCopyWith<_$MdBlockDto_CodeBlockImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$MdBlockDto_BlockQuoteImplCopyWith<$Res> {
  factory _$$MdBlockDto_BlockQuoteImplCopyWith(
          _$MdBlockDto_BlockQuoteImpl value,
          $Res Function(_$MdBlockDto_BlockQuoteImpl) then) =
      __$$MdBlockDto_BlockQuoteImplCopyWithImpl<$Res>;
  @useResult
  $Res call({MdNestedBlocksDto content});
}

/// @nodoc
class __$$MdBlockDto_BlockQuoteImplCopyWithImpl<$Res>
    extends _$MdBlockDtoCopyWithImpl<$Res, _$MdBlockDto_BlockQuoteImpl>
    implements _$$MdBlockDto_BlockQuoteImplCopyWith<$Res> {
  __$$MdBlockDto_BlockQuoteImplCopyWithImpl(_$MdBlockDto_BlockQuoteImpl _value,
      $Res Function(_$MdBlockDto_BlockQuoteImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? content = null,
  }) {
    return _then(_$MdBlockDto_BlockQuoteImpl(
      content: null == content
          ? _value.content
          : content // ignore: cast_nullable_to_non_nullable
              as MdNestedBlocksDto,
    ));
  }
}

/// @nodoc

class _$MdBlockDto_BlockQuoteImpl extends MdBlockDto_BlockQuote {
  const _$MdBlockDto_BlockQuoteImpl({required this.content}) : super._();

  /// The quoted blocks.
  @override
  final MdNestedBlocksDto content;

  @override
  String toString() {
    return 'MdBlockDto.blockQuote(content: $content)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdBlockDto_BlockQuoteImpl &&
            (identical(other.content, content) || other.content == content));
  }

  @override
  int get hashCode => Object.hash(runtimeType, content);

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$MdBlockDto_BlockQuoteImplCopyWith<_$MdBlockDto_BlockQuoteImpl>
      get copyWith => __$$MdBlockDto_BlockQuoteImplCopyWithImpl<
          _$MdBlockDto_BlockQuoteImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(List<MdInlineDto> inlines) paragraph,
    required TResult Function(
            MdHeadingLevelDto level, List<MdInlineDto> inlines)
        heading,
    required TResult Function(String? language, List<HighlightedLineDto> lines)
        codeBlock,
    required TResult Function(MdNestedBlocksDto content) blockQuote,
    required TResult Function(MdListKindDto kind, List<MdListItemDto> items)
        list,
    required TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)
        table,
    required TResult Function() thematicBreak,
    required TResult Function(String raw) html,
  }) {
    return blockQuote(content);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(List<MdInlineDto> inlines)? paragraph,
    TResult? Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult? Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult? Function(MdNestedBlocksDto content)? blockQuote,
    TResult? Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult? Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult? Function()? thematicBreak,
    TResult? Function(String raw)? html,
  }) {
    return blockQuote?.call(content);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(List<MdInlineDto> inlines)? paragraph,
    TResult Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult Function(MdNestedBlocksDto content)? blockQuote,
    TResult Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult Function()? thematicBreak,
    TResult Function(String raw)? html,
    required TResult orElse(),
  }) {
    if (blockQuote != null) {
      return blockQuote(content);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdBlockDto_Paragraph value) paragraph,
    required TResult Function(MdBlockDto_Heading value) heading,
    required TResult Function(MdBlockDto_CodeBlock value) codeBlock,
    required TResult Function(MdBlockDto_BlockQuote value) blockQuote,
    required TResult Function(MdBlockDto_List value) list,
    required TResult Function(MdBlockDto_Table value) table,
    required TResult Function(MdBlockDto_ThematicBreak value) thematicBreak,
    required TResult Function(MdBlockDto_Html value) html,
  }) {
    return blockQuote(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdBlockDto_Paragraph value)? paragraph,
    TResult? Function(MdBlockDto_Heading value)? heading,
    TResult? Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult? Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult? Function(MdBlockDto_List value)? list,
    TResult? Function(MdBlockDto_Table value)? table,
    TResult? Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult? Function(MdBlockDto_Html value)? html,
  }) {
    return blockQuote?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdBlockDto_Paragraph value)? paragraph,
    TResult Function(MdBlockDto_Heading value)? heading,
    TResult Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult Function(MdBlockDto_List value)? list,
    TResult Function(MdBlockDto_Table value)? table,
    TResult Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult Function(MdBlockDto_Html value)? html,
    required TResult orElse(),
  }) {
    if (blockQuote != null) {
      return blockQuote(this);
    }
    return orElse();
  }
}

abstract class MdBlockDto_BlockQuote extends MdBlockDto {
  const factory MdBlockDto_BlockQuote(
      {required final MdNestedBlocksDto content}) = _$MdBlockDto_BlockQuoteImpl;
  const MdBlockDto_BlockQuote._() : super._();

  /// The quoted blocks.
  MdNestedBlocksDto get content;

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$MdBlockDto_BlockQuoteImplCopyWith<_$MdBlockDto_BlockQuoteImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$MdBlockDto_ListImplCopyWith<$Res> {
  factory _$$MdBlockDto_ListImplCopyWith(_$MdBlockDto_ListImpl value,
          $Res Function(_$MdBlockDto_ListImpl) then) =
      __$$MdBlockDto_ListImplCopyWithImpl<$Res>;
  @useResult
  $Res call({MdListKindDto kind, List<MdListItemDto> items});

  $MdListKindDtoCopyWith<$Res> get kind;
}

/// @nodoc
class __$$MdBlockDto_ListImplCopyWithImpl<$Res>
    extends _$MdBlockDtoCopyWithImpl<$Res, _$MdBlockDto_ListImpl>
    implements _$$MdBlockDto_ListImplCopyWith<$Res> {
  __$$MdBlockDto_ListImplCopyWithImpl(
      _$MdBlockDto_ListImpl _value, $Res Function(_$MdBlockDto_ListImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? kind = null,
    Object? items = null,
  }) {
    return _then(_$MdBlockDto_ListImpl(
      kind: null == kind
          ? _value.kind
          : kind // ignore: cast_nullable_to_non_nullable
              as MdListKindDto,
      items: null == items
          ? _value._items
          : items // ignore: cast_nullable_to_non_nullable
              as List<MdListItemDto>,
    ));
  }

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @override
  @pragma('vm:prefer-inline')
  $MdListKindDtoCopyWith<$Res> get kind {
    return $MdListKindDtoCopyWith<$Res>(_value.kind, (value) {
      return _then(_value.copyWith(kind: value));
    });
  }
}

/// @nodoc

class _$MdBlockDto_ListImpl extends MdBlockDto_List {
  const _$MdBlockDto_ListImpl(
      {required this.kind, required final List<MdListItemDto> items})
      : _items = items,
        super._();

  /// Bullet vs. numbered (with start index).
  @override
  final MdListKindDto kind;

  /// List items in order.
  final List<MdListItemDto> _items;

  /// List items in order.
  @override
  List<MdListItemDto> get items {
    if (_items is EqualUnmodifiableListView) return _items;
    // ignore: implicit_dynamic_type
    return EqualUnmodifiableListView(_items);
  }

  @override
  String toString() {
    return 'MdBlockDto.list(kind: $kind, items: $items)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdBlockDto_ListImpl &&
            (identical(other.kind, kind) || other.kind == kind) &&
            const DeepCollectionEquality().equals(other._items, _items));
  }

  @override
  int get hashCode => Object.hash(
      runtimeType, kind, const DeepCollectionEquality().hash(_items));

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$MdBlockDto_ListImplCopyWith<_$MdBlockDto_ListImpl> get copyWith =>
      __$$MdBlockDto_ListImplCopyWithImpl<_$MdBlockDto_ListImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(List<MdInlineDto> inlines) paragraph,
    required TResult Function(
            MdHeadingLevelDto level, List<MdInlineDto> inlines)
        heading,
    required TResult Function(String? language, List<HighlightedLineDto> lines)
        codeBlock,
    required TResult Function(MdNestedBlocksDto content) blockQuote,
    required TResult Function(MdListKindDto kind, List<MdListItemDto> items)
        list,
    required TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)
        table,
    required TResult Function() thematicBreak,
    required TResult Function(String raw) html,
  }) {
    return list(kind, items);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(List<MdInlineDto> inlines)? paragraph,
    TResult? Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult? Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult? Function(MdNestedBlocksDto content)? blockQuote,
    TResult? Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult? Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult? Function()? thematicBreak,
    TResult? Function(String raw)? html,
  }) {
    return list?.call(kind, items);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(List<MdInlineDto> inlines)? paragraph,
    TResult Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult Function(MdNestedBlocksDto content)? blockQuote,
    TResult Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult Function()? thematicBreak,
    TResult Function(String raw)? html,
    required TResult orElse(),
  }) {
    if (list != null) {
      return list(kind, items);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdBlockDto_Paragraph value) paragraph,
    required TResult Function(MdBlockDto_Heading value) heading,
    required TResult Function(MdBlockDto_CodeBlock value) codeBlock,
    required TResult Function(MdBlockDto_BlockQuote value) blockQuote,
    required TResult Function(MdBlockDto_List value) list,
    required TResult Function(MdBlockDto_Table value) table,
    required TResult Function(MdBlockDto_ThematicBreak value) thematicBreak,
    required TResult Function(MdBlockDto_Html value) html,
  }) {
    return list(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdBlockDto_Paragraph value)? paragraph,
    TResult? Function(MdBlockDto_Heading value)? heading,
    TResult? Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult? Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult? Function(MdBlockDto_List value)? list,
    TResult? Function(MdBlockDto_Table value)? table,
    TResult? Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult? Function(MdBlockDto_Html value)? html,
  }) {
    return list?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdBlockDto_Paragraph value)? paragraph,
    TResult Function(MdBlockDto_Heading value)? heading,
    TResult Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult Function(MdBlockDto_List value)? list,
    TResult Function(MdBlockDto_Table value)? table,
    TResult Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult Function(MdBlockDto_Html value)? html,
    required TResult orElse(),
  }) {
    if (list != null) {
      return list(this);
    }
    return orElse();
  }
}

abstract class MdBlockDto_List extends MdBlockDto {
  const factory MdBlockDto_List(
      {required final MdListKindDto kind,
      required final List<MdListItemDto> items}) = _$MdBlockDto_ListImpl;
  const MdBlockDto_List._() : super._();

  /// Bullet vs. numbered (with start index).
  MdListKindDto get kind;

  /// List items in order.
  List<MdListItemDto> get items;

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$MdBlockDto_ListImplCopyWith<_$MdBlockDto_ListImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$MdBlockDto_TableImplCopyWith<$Res> {
  factory _$$MdBlockDto_TableImplCopyWith(_$MdBlockDto_TableImpl value,
          $Res Function(_$MdBlockDto_TableImpl) then) =
      __$$MdBlockDto_TableImplCopyWithImpl<$Res>;
  @useResult
  $Res call(
      {List<MdColumnAlignmentDto> alignments,
      List<MdTableCellDto> header,
      List<MdTableRowDto> rows});
}

/// @nodoc
class __$$MdBlockDto_TableImplCopyWithImpl<$Res>
    extends _$MdBlockDtoCopyWithImpl<$Res, _$MdBlockDto_TableImpl>
    implements _$$MdBlockDto_TableImplCopyWith<$Res> {
  __$$MdBlockDto_TableImplCopyWithImpl(_$MdBlockDto_TableImpl _value,
      $Res Function(_$MdBlockDto_TableImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? alignments = null,
    Object? header = null,
    Object? rows = null,
  }) {
    return _then(_$MdBlockDto_TableImpl(
      alignments: null == alignments
          ? _value._alignments
          : alignments // ignore: cast_nullable_to_non_nullable
              as List<MdColumnAlignmentDto>,
      header: null == header
          ? _value._header
          : header // ignore: cast_nullable_to_non_nullable
              as List<MdTableCellDto>,
      rows: null == rows
          ? _value._rows
          : rows // ignore: cast_nullable_to_non_nullable
              as List<MdTableRowDto>,
    ));
  }
}

/// @nodoc

class _$MdBlockDto_TableImpl extends MdBlockDto_Table {
  const _$MdBlockDto_TableImpl(
      {required final List<MdColumnAlignmentDto> alignments,
      required final List<MdTableCellDto> header,
      required final List<MdTableRowDto> rows})
      : _alignments = alignments,
        _header = header,
        _rows = rows,
        super._();

  /// Per-column alignment from the delimiter row.
  final List<MdColumnAlignmentDto> _alignments;

  /// Per-column alignment from the delimiter row.
  @override
  List<MdColumnAlignmentDto> get alignments {
    if (_alignments is EqualUnmodifiableListView) return _alignments;
    // ignore: implicit_dynamic_type
    return EqualUnmodifiableListView(_alignments);
  }

  /// Header cells, one per column.
  final List<MdTableCellDto> _header;

  /// Header cells, one per column.
  @override
  List<MdTableCellDto> get header {
    if (_header is EqualUnmodifiableListView) return _header;
    // ignore: implicit_dynamic_type
    return EqualUnmodifiableListView(_header);
  }

  /// Body rows.
  final List<MdTableRowDto> _rows;

  /// Body rows.
  @override
  List<MdTableRowDto> get rows {
    if (_rows is EqualUnmodifiableListView) return _rows;
    // ignore: implicit_dynamic_type
    return EqualUnmodifiableListView(_rows);
  }

  @override
  String toString() {
    return 'MdBlockDto.table(alignments: $alignments, header: $header, rows: $rows)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdBlockDto_TableImpl &&
            const DeepCollectionEquality()
                .equals(other._alignments, _alignments) &&
            const DeepCollectionEquality().equals(other._header, _header) &&
            const DeepCollectionEquality().equals(other._rows, _rows));
  }

  @override
  int get hashCode => Object.hash(
      runtimeType,
      const DeepCollectionEquality().hash(_alignments),
      const DeepCollectionEquality().hash(_header),
      const DeepCollectionEquality().hash(_rows));

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$MdBlockDto_TableImplCopyWith<_$MdBlockDto_TableImpl> get copyWith =>
      __$$MdBlockDto_TableImplCopyWithImpl<_$MdBlockDto_TableImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(List<MdInlineDto> inlines) paragraph,
    required TResult Function(
            MdHeadingLevelDto level, List<MdInlineDto> inlines)
        heading,
    required TResult Function(String? language, List<HighlightedLineDto> lines)
        codeBlock,
    required TResult Function(MdNestedBlocksDto content) blockQuote,
    required TResult Function(MdListKindDto kind, List<MdListItemDto> items)
        list,
    required TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)
        table,
    required TResult Function() thematicBreak,
    required TResult Function(String raw) html,
  }) {
    return table(alignments, header, rows);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(List<MdInlineDto> inlines)? paragraph,
    TResult? Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult? Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult? Function(MdNestedBlocksDto content)? blockQuote,
    TResult? Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult? Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult? Function()? thematicBreak,
    TResult? Function(String raw)? html,
  }) {
    return table?.call(alignments, header, rows);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(List<MdInlineDto> inlines)? paragraph,
    TResult Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult Function(MdNestedBlocksDto content)? blockQuote,
    TResult Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult Function()? thematicBreak,
    TResult Function(String raw)? html,
    required TResult orElse(),
  }) {
    if (table != null) {
      return table(alignments, header, rows);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdBlockDto_Paragraph value) paragraph,
    required TResult Function(MdBlockDto_Heading value) heading,
    required TResult Function(MdBlockDto_CodeBlock value) codeBlock,
    required TResult Function(MdBlockDto_BlockQuote value) blockQuote,
    required TResult Function(MdBlockDto_List value) list,
    required TResult Function(MdBlockDto_Table value) table,
    required TResult Function(MdBlockDto_ThematicBreak value) thematicBreak,
    required TResult Function(MdBlockDto_Html value) html,
  }) {
    return table(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdBlockDto_Paragraph value)? paragraph,
    TResult? Function(MdBlockDto_Heading value)? heading,
    TResult? Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult? Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult? Function(MdBlockDto_List value)? list,
    TResult? Function(MdBlockDto_Table value)? table,
    TResult? Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult? Function(MdBlockDto_Html value)? html,
  }) {
    return table?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdBlockDto_Paragraph value)? paragraph,
    TResult Function(MdBlockDto_Heading value)? heading,
    TResult Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult Function(MdBlockDto_List value)? list,
    TResult Function(MdBlockDto_Table value)? table,
    TResult Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult Function(MdBlockDto_Html value)? html,
    required TResult orElse(),
  }) {
    if (table != null) {
      return table(this);
    }
    return orElse();
  }
}

abstract class MdBlockDto_Table extends MdBlockDto {
  const factory MdBlockDto_Table(
      {required final List<MdColumnAlignmentDto> alignments,
      required final List<MdTableCellDto> header,
      required final List<MdTableRowDto> rows}) = _$MdBlockDto_TableImpl;
  const MdBlockDto_Table._() : super._();

  /// Per-column alignment from the delimiter row.
  List<MdColumnAlignmentDto> get alignments;

  /// Header cells, one per column.
  List<MdTableCellDto> get header;

  /// Body rows.
  List<MdTableRowDto> get rows;

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$MdBlockDto_TableImplCopyWith<_$MdBlockDto_TableImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$MdBlockDto_ThematicBreakImplCopyWith<$Res> {
  factory _$$MdBlockDto_ThematicBreakImplCopyWith(
          _$MdBlockDto_ThematicBreakImpl value,
          $Res Function(_$MdBlockDto_ThematicBreakImpl) then) =
      __$$MdBlockDto_ThematicBreakImplCopyWithImpl<$Res>;
}

/// @nodoc
class __$$MdBlockDto_ThematicBreakImplCopyWithImpl<$Res>
    extends _$MdBlockDtoCopyWithImpl<$Res, _$MdBlockDto_ThematicBreakImpl>
    implements _$$MdBlockDto_ThematicBreakImplCopyWith<$Res> {
  __$$MdBlockDto_ThematicBreakImplCopyWithImpl(
      _$MdBlockDto_ThematicBreakImpl _value,
      $Res Function(_$MdBlockDto_ThematicBreakImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc

class _$MdBlockDto_ThematicBreakImpl extends MdBlockDto_ThematicBreak {
  const _$MdBlockDto_ThematicBreakImpl() : super._();

  @override
  String toString() {
    return 'MdBlockDto.thematicBreak()';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdBlockDto_ThematicBreakImpl);
  }

  @override
  int get hashCode => runtimeType.hashCode;

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(List<MdInlineDto> inlines) paragraph,
    required TResult Function(
            MdHeadingLevelDto level, List<MdInlineDto> inlines)
        heading,
    required TResult Function(String? language, List<HighlightedLineDto> lines)
        codeBlock,
    required TResult Function(MdNestedBlocksDto content) blockQuote,
    required TResult Function(MdListKindDto kind, List<MdListItemDto> items)
        list,
    required TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)
        table,
    required TResult Function() thematicBreak,
    required TResult Function(String raw) html,
  }) {
    return thematicBreak();
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(List<MdInlineDto> inlines)? paragraph,
    TResult? Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult? Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult? Function(MdNestedBlocksDto content)? blockQuote,
    TResult? Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult? Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult? Function()? thematicBreak,
    TResult? Function(String raw)? html,
  }) {
    return thematicBreak?.call();
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(List<MdInlineDto> inlines)? paragraph,
    TResult Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult Function(MdNestedBlocksDto content)? blockQuote,
    TResult Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult Function()? thematicBreak,
    TResult Function(String raw)? html,
    required TResult orElse(),
  }) {
    if (thematicBreak != null) {
      return thematicBreak();
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdBlockDto_Paragraph value) paragraph,
    required TResult Function(MdBlockDto_Heading value) heading,
    required TResult Function(MdBlockDto_CodeBlock value) codeBlock,
    required TResult Function(MdBlockDto_BlockQuote value) blockQuote,
    required TResult Function(MdBlockDto_List value) list,
    required TResult Function(MdBlockDto_Table value) table,
    required TResult Function(MdBlockDto_ThematicBreak value) thematicBreak,
    required TResult Function(MdBlockDto_Html value) html,
  }) {
    return thematicBreak(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdBlockDto_Paragraph value)? paragraph,
    TResult? Function(MdBlockDto_Heading value)? heading,
    TResult? Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult? Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult? Function(MdBlockDto_List value)? list,
    TResult? Function(MdBlockDto_Table value)? table,
    TResult? Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult? Function(MdBlockDto_Html value)? html,
  }) {
    return thematicBreak?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdBlockDto_Paragraph value)? paragraph,
    TResult Function(MdBlockDto_Heading value)? heading,
    TResult Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult Function(MdBlockDto_List value)? list,
    TResult Function(MdBlockDto_Table value)? table,
    TResult Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult Function(MdBlockDto_Html value)? html,
    required TResult orElse(),
  }) {
    if (thematicBreak != null) {
      return thematicBreak(this);
    }
    return orElse();
  }
}

abstract class MdBlockDto_ThematicBreak extends MdBlockDto {
  const factory MdBlockDto_ThematicBreak() = _$MdBlockDto_ThematicBreakImpl;
  const MdBlockDto_ThematicBreak._() : super._();
}

/// @nodoc
abstract class _$$MdBlockDto_HtmlImplCopyWith<$Res> {
  factory _$$MdBlockDto_HtmlImplCopyWith(_$MdBlockDto_HtmlImpl value,
          $Res Function(_$MdBlockDto_HtmlImpl) then) =
      __$$MdBlockDto_HtmlImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String raw});
}

/// @nodoc
class __$$MdBlockDto_HtmlImplCopyWithImpl<$Res>
    extends _$MdBlockDtoCopyWithImpl<$Res, _$MdBlockDto_HtmlImpl>
    implements _$$MdBlockDto_HtmlImplCopyWith<$Res> {
  __$$MdBlockDto_HtmlImplCopyWithImpl(
      _$MdBlockDto_HtmlImpl _value, $Res Function(_$MdBlockDto_HtmlImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? raw = null,
  }) {
    return _then(_$MdBlockDto_HtmlImpl(
      raw: null == raw
          ? _value.raw
          : raw // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$MdBlockDto_HtmlImpl extends MdBlockDto_Html {
  const _$MdBlockDto_HtmlImpl({required this.raw}) : super._();

  /// The raw source text of the block.
  @override
  final String raw;

  @override
  String toString() {
    return 'MdBlockDto.html(raw: $raw)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdBlockDto_HtmlImpl &&
            (identical(other.raw, raw) || other.raw == raw));
  }

  @override
  int get hashCode => Object.hash(runtimeType, raw);

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$MdBlockDto_HtmlImplCopyWith<_$MdBlockDto_HtmlImpl> get copyWith =>
      __$$MdBlockDto_HtmlImplCopyWithImpl<_$MdBlockDto_HtmlImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(List<MdInlineDto> inlines) paragraph,
    required TResult Function(
            MdHeadingLevelDto level, List<MdInlineDto> inlines)
        heading,
    required TResult Function(String? language, List<HighlightedLineDto> lines)
        codeBlock,
    required TResult Function(MdNestedBlocksDto content) blockQuote,
    required TResult Function(MdListKindDto kind, List<MdListItemDto> items)
        list,
    required TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)
        table,
    required TResult Function() thematicBreak,
    required TResult Function(String raw) html,
  }) {
    return html(raw);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(List<MdInlineDto> inlines)? paragraph,
    TResult? Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult? Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult? Function(MdNestedBlocksDto content)? blockQuote,
    TResult? Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult? Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult? Function()? thematicBreak,
    TResult? Function(String raw)? html,
  }) {
    return html?.call(raw);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(List<MdInlineDto> inlines)? paragraph,
    TResult Function(MdHeadingLevelDto level, List<MdInlineDto> inlines)?
        heading,
    TResult Function(String? language, List<HighlightedLineDto> lines)?
        codeBlock,
    TResult Function(MdNestedBlocksDto content)? blockQuote,
    TResult Function(MdListKindDto kind, List<MdListItemDto> items)? list,
    TResult Function(List<MdColumnAlignmentDto> alignments,
            List<MdTableCellDto> header, List<MdTableRowDto> rows)?
        table,
    TResult Function()? thematicBreak,
    TResult Function(String raw)? html,
    required TResult orElse(),
  }) {
    if (html != null) {
      return html(raw);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdBlockDto_Paragraph value) paragraph,
    required TResult Function(MdBlockDto_Heading value) heading,
    required TResult Function(MdBlockDto_CodeBlock value) codeBlock,
    required TResult Function(MdBlockDto_BlockQuote value) blockQuote,
    required TResult Function(MdBlockDto_List value) list,
    required TResult Function(MdBlockDto_Table value) table,
    required TResult Function(MdBlockDto_ThematicBreak value) thematicBreak,
    required TResult Function(MdBlockDto_Html value) html,
  }) {
    return html(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdBlockDto_Paragraph value)? paragraph,
    TResult? Function(MdBlockDto_Heading value)? heading,
    TResult? Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult? Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult? Function(MdBlockDto_List value)? list,
    TResult? Function(MdBlockDto_Table value)? table,
    TResult? Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult? Function(MdBlockDto_Html value)? html,
  }) {
    return html?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdBlockDto_Paragraph value)? paragraph,
    TResult Function(MdBlockDto_Heading value)? heading,
    TResult Function(MdBlockDto_CodeBlock value)? codeBlock,
    TResult Function(MdBlockDto_BlockQuote value)? blockQuote,
    TResult Function(MdBlockDto_List value)? list,
    TResult Function(MdBlockDto_Table value)? table,
    TResult Function(MdBlockDto_ThematicBreak value)? thematicBreak,
    TResult Function(MdBlockDto_Html value)? html,
    required TResult orElse(),
  }) {
    if (html != null) {
      return html(this);
    }
    return orElse();
  }
}

abstract class MdBlockDto_Html extends MdBlockDto {
  const factory MdBlockDto_Html({required final String raw}) =
      _$MdBlockDto_HtmlImpl;
  const MdBlockDto_Html._() : super._();

  /// The raw source text of the block.
  String get raw;

  /// Create a copy of MdBlockDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$MdBlockDto_HtmlImplCopyWith<_$MdBlockDto_HtmlImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
mixin _$MdInlineDto {
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String text) text,
    required TResult Function(MdInlineChildrenDto children) emphasis,
    required TResult Function(MdInlineChildrenDto children) strong,
    required TResult Function(MdInlineChildrenDto children) strikethrough,
    required TResult Function(String code) code,
    required TResult Function(
            String url, String? title, MdInlineChildrenDto children)
        link,
    required TResult Function(String url, String alt) image,
    required TResult Function() softBreak,
    required TResult Function() hardBreak,
    required TResult Function(MdTaskStateDto state) taskMarker,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String text)? text,
    TResult? Function(MdInlineChildrenDto children)? emphasis,
    TResult? Function(MdInlineChildrenDto children)? strong,
    TResult? Function(MdInlineChildrenDto children)? strikethrough,
    TResult? Function(String code)? code,
    TResult? Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult? Function(String url, String alt)? image,
    TResult? Function()? softBreak,
    TResult? Function()? hardBreak,
    TResult? Function(MdTaskStateDto state)? taskMarker,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String text)? text,
    TResult Function(MdInlineChildrenDto children)? emphasis,
    TResult Function(MdInlineChildrenDto children)? strong,
    TResult Function(MdInlineChildrenDto children)? strikethrough,
    TResult Function(String code)? code,
    TResult Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult Function(String url, String alt)? image,
    TResult Function()? softBreak,
    TResult Function()? hardBreak,
    TResult Function(MdTaskStateDto state)? taskMarker,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdInlineDto_Text value) text,
    required TResult Function(MdInlineDto_Emphasis value) emphasis,
    required TResult Function(MdInlineDto_Strong value) strong,
    required TResult Function(MdInlineDto_Strikethrough value) strikethrough,
    required TResult Function(MdInlineDto_Code value) code,
    required TResult Function(MdInlineDto_Link value) link,
    required TResult Function(MdInlineDto_Image value) image,
    required TResult Function(MdInlineDto_SoftBreak value) softBreak,
    required TResult Function(MdInlineDto_HardBreak value) hardBreak,
    required TResult Function(MdInlineDto_TaskMarker value) taskMarker,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdInlineDto_Text value)? text,
    TResult? Function(MdInlineDto_Emphasis value)? emphasis,
    TResult? Function(MdInlineDto_Strong value)? strong,
    TResult? Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult? Function(MdInlineDto_Code value)? code,
    TResult? Function(MdInlineDto_Link value)? link,
    TResult? Function(MdInlineDto_Image value)? image,
    TResult? Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult? Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult? Function(MdInlineDto_TaskMarker value)? taskMarker,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdInlineDto_Text value)? text,
    TResult Function(MdInlineDto_Emphasis value)? emphasis,
    TResult Function(MdInlineDto_Strong value)? strong,
    TResult Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult Function(MdInlineDto_Code value)? code,
    TResult Function(MdInlineDto_Link value)? link,
    TResult Function(MdInlineDto_Image value)? image,
    TResult Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult Function(MdInlineDto_TaskMarker value)? taskMarker,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class $MdInlineDtoCopyWith<$Res> {
  factory $MdInlineDtoCopyWith(
          MdInlineDto value, $Res Function(MdInlineDto) then) =
      _$MdInlineDtoCopyWithImpl<$Res, MdInlineDto>;
}

/// @nodoc
class _$MdInlineDtoCopyWithImpl<$Res, $Val extends MdInlineDto>
    implements $MdInlineDtoCopyWith<$Res> {
  _$MdInlineDtoCopyWithImpl(this._value, this._then);

  // ignore: unused_field
  final $Val _value;
  // ignore: unused_field
  final $Res Function($Val) _then;

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc
abstract class _$$MdInlineDto_TextImplCopyWith<$Res> {
  factory _$$MdInlineDto_TextImplCopyWith(_$MdInlineDto_TextImpl value,
          $Res Function(_$MdInlineDto_TextImpl) then) =
      __$$MdInlineDto_TextImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String text});
}

/// @nodoc
class __$$MdInlineDto_TextImplCopyWithImpl<$Res>
    extends _$MdInlineDtoCopyWithImpl<$Res, _$MdInlineDto_TextImpl>
    implements _$$MdInlineDto_TextImplCopyWith<$Res> {
  __$$MdInlineDto_TextImplCopyWithImpl(_$MdInlineDto_TextImpl _value,
      $Res Function(_$MdInlineDto_TextImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? text = null,
  }) {
    return _then(_$MdInlineDto_TextImpl(
      text: null == text
          ? _value.text
          : text // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$MdInlineDto_TextImpl extends MdInlineDto_Text {
  const _$MdInlineDto_TextImpl({required this.text}) : super._();

  /// The literal text.
  @override
  final String text;

  @override
  String toString() {
    return 'MdInlineDto.text(text: $text)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdInlineDto_TextImpl &&
            (identical(other.text, text) || other.text == text));
  }

  @override
  int get hashCode => Object.hash(runtimeType, text);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$MdInlineDto_TextImplCopyWith<_$MdInlineDto_TextImpl> get copyWith =>
      __$$MdInlineDto_TextImplCopyWithImpl<_$MdInlineDto_TextImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String text) text,
    required TResult Function(MdInlineChildrenDto children) emphasis,
    required TResult Function(MdInlineChildrenDto children) strong,
    required TResult Function(MdInlineChildrenDto children) strikethrough,
    required TResult Function(String code) code,
    required TResult Function(
            String url, String? title, MdInlineChildrenDto children)
        link,
    required TResult Function(String url, String alt) image,
    required TResult Function() softBreak,
    required TResult Function() hardBreak,
    required TResult Function(MdTaskStateDto state) taskMarker,
  }) {
    return text(this.text);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String text)? text,
    TResult? Function(MdInlineChildrenDto children)? emphasis,
    TResult? Function(MdInlineChildrenDto children)? strong,
    TResult? Function(MdInlineChildrenDto children)? strikethrough,
    TResult? Function(String code)? code,
    TResult? Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult? Function(String url, String alt)? image,
    TResult? Function()? softBreak,
    TResult? Function()? hardBreak,
    TResult? Function(MdTaskStateDto state)? taskMarker,
  }) {
    return text?.call(this.text);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String text)? text,
    TResult Function(MdInlineChildrenDto children)? emphasis,
    TResult Function(MdInlineChildrenDto children)? strong,
    TResult Function(MdInlineChildrenDto children)? strikethrough,
    TResult Function(String code)? code,
    TResult Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult Function(String url, String alt)? image,
    TResult Function()? softBreak,
    TResult Function()? hardBreak,
    TResult Function(MdTaskStateDto state)? taskMarker,
    required TResult orElse(),
  }) {
    if (text != null) {
      return text(this.text);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdInlineDto_Text value) text,
    required TResult Function(MdInlineDto_Emphasis value) emphasis,
    required TResult Function(MdInlineDto_Strong value) strong,
    required TResult Function(MdInlineDto_Strikethrough value) strikethrough,
    required TResult Function(MdInlineDto_Code value) code,
    required TResult Function(MdInlineDto_Link value) link,
    required TResult Function(MdInlineDto_Image value) image,
    required TResult Function(MdInlineDto_SoftBreak value) softBreak,
    required TResult Function(MdInlineDto_HardBreak value) hardBreak,
    required TResult Function(MdInlineDto_TaskMarker value) taskMarker,
  }) {
    return text(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdInlineDto_Text value)? text,
    TResult? Function(MdInlineDto_Emphasis value)? emphasis,
    TResult? Function(MdInlineDto_Strong value)? strong,
    TResult? Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult? Function(MdInlineDto_Code value)? code,
    TResult? Function(MdInlineDto_Link value)? link,
    TResult? Function(MdInlineDto_Image value)? image,
    TResult? Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult? Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult? Function(MdInlineDto_TaskMarker value)? taskMarker,
  }) {
    return text?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdInlineDto_Text value)? text,
    TResult Function(MdInlineDto_Emphasis value)? emphasis,
    TResult Function(MdInlineDto_Strong value)? strong,
    TResult Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult Function(MdInlineDto_Code value)? code,
    TResult Function(MdInlineDto_Link value)? link,
    TResult Function(MdInlineDto_Image value)? image,
    TResult Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult Function(MdInlineDto_TaskMarker value)? taskMarker,
    required TResult orElse(),
  }) {
    if (text != null) {
      return text(this);
    }
    return orElse();
  }
}

abstract class MdInlineDto_Text extends MdInlineDto {
  const factory MdInlineDto_Text({required final String text}) =
      _$MdInlineDto_TextImpl;
  const MdInlineDto_Text._() : super._();

  /// The literal text.
  String get text;

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$MdInlineDto_TextImplCopyWith<_$MdInlineDto_TextImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$MdInlineDto_EmphasisImplCopyWith<$Res> {
  factory _$$MdInlineDto_EmphasisImplCopyWith(_$MdInlineDto_EmphasisImpl value,
          $Res Function(_$MdInlineDto_EmphasisImpl) then) =
      __$$MdInlineDto_EmphasisImplCopyWithImpl<$Res>;
  @useResult
  $Res call({MdInlineChildrenDto children});
}

/// @nodoc
class __$$MdInlineDto_EmphasisImplCopyWithImpl<$Res>
    extends _$MdInlineDtoCopyWithImpl<$Res, _$MdInlineDto_EmphasisImpl>
    implements _$$MdInlineDto_EmphasisImplCopyWith<$Res> {
  __$$MdInlineDto_EmphasisImplCopyWithImpl(_$MdInlineDto_EmphasisImpl _value,
      $Res Function(_$MdInlineDto_EmphasisImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? children = null,
  }) {
    return _then(_$MdInlineDto_EmphasisImpl(
      children: null == children
          ? _value.children
          : children // ignore: cast_nullable_to_non_nullable
              as MdInlineChildrenDto,
    ));
  }
}

/// @nodoc

class _$MdInlineDto_EmphasisImpl extends MdInlineDto_Emphasis {
  const _$MdInlineDto_EmphasisImpl({required this.children}) : super._();

  /// Inline children.
  @override
  final MdInlineChildrenDto children;

  @override
  String toString() {
    return 'MdInlineDto.emphasis(children: $children)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdInlineDto_EmphasisImpl &&
            (identical(other.children, children) ||
                other.children == children));
  }

  @override
  int get hashCode => Object.hash(runtimeType, children);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$MdInlineDto_EmphasisImplCopyWith<_$MdInlineDto_EmphasisImpl>
      get copyWith =>
          __$$MdInlineDto_EmphasisImplCopyWithImpl<_$MdInlineDto_EmphasisImpl>(
              this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String text) text,
    required TResult Function(MdInlineChildrenDto children) emphasis,
    required TResult Function(MdInlineChildrenDto children) strong,
    required TResult Function(MdInlineChildrenDto children) strikethrough,
    required TResult Function(String code) code,
    required TResult Function(
            String url, String? title, MdInlineChildrenDto children)
        link,
    required TResult Function(String url, String alt) image,
    required TResult Function() softBreak,
    required TResult Function() hardBreak,
    required TResult Function(MdTaskStateDto state) taskMarker,
  }) {
    return emphasis(children);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String text)? text,
    TResult? Function(MdInlineChildrenDto children)? emphasis,
    TResult? Function(MdInlineChildrenDto children)? strong,
    TResult? Function(MdInlineChildrenDto children)? strikethrough,
    TResult? Function(String code)? code,
    TResult? Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult? Function(String url, String alt)? image,
    TResult? Function()? softBreak,
    TResult? Function()? hardBreak,
    TResult? Function(MdTaskStateDto state)? taskMarker,
  }) {
    return emphasis?.call(children);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String text)? text,
    TResult Function(MdInlineChildrenDto children)? emphasis,
    TResult Function(MdInlineChildrenDto children)? strong,
    TResult Function(MdInlineChildrenDto children)? strikethrough,
    TResult Function(String code)? code,
    TResult Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult Function(String url, String alt)? image,
    TResult Function()? softBreak,
    TResult Function()? hardBreak,
    TResult Function(MdTaskStateDto state)? taskMarker,
    required TResult orElse(),
  }) {
    if (emphasis != null) {
      return emphasis(children);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdInlineDto_Text value) text,
    required TResult Function(MdInlineDto_Emphasis value) emphasis,
    required TResult Function(MdInlineDto_Strong value) strong,
    required TResult Function(MdInlineDto_Strikethrough value) strikethrough,
    required TResult Function(MdInlineDto_Code value) code,
    required TResult Function(MdInlineDto_Link value) link,
    required TResult Function(MdInlineDto_Image value) image,
    required TResult Function(MdInlineDto_SoftBreak value) softBreak,
    required TResult Function(MdInlineDto_HardBreak value) hardBreak,
    required TResult Function(MdInlineDto_TaskMarker value) taskMarker,
  }) {
    return emphasis(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdInlineDto_Text value)? text,
    TResult? Function(MdInlineDto_Emphasis value)? emphasis,
    TResult? Function(MdInlineDto_Strong value)? strong,
    TResult? Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult? Function(MdInlineDto_Code value)? code,
    TResult? Function(MdInlineDto_Link value)? link,
    TResult? Function(MdInlineDto_Image value)? image,
    TResult? Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult? Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult? Function(MdInlineDto_TaskMarker value)? taskMarker,
  }) {
    return emphasis?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdInlineDto_Text value)? text,
    TResult Function(MdInlineDto_Emphasis value)? emphasis,
    TResult Function(MdInlineDto_Strong value)? strong,
    TResult Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult Function(MdInlineDto_Code value)? code,
    TResult Function(MdInlineDto_Link value)? link,
    TResult Function(MdInlineDto_Image value)? image,
    TResult Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult Function(MdInlineDto_TaskMarker value)? taskMarker,
    required TResult orElse(),
  }) {
    if (emphasis != null) {
      return emphasis(this);
    }
    return orElse();
  }
}

abstract class MdInlineDto_Emphasis extends MdInlineDto {
  const factory MdInlineDto_Emphasis(
          {required final MdInlineChildrenDto children}) =
      _$MdInlineDto_EmphasisImpl;
  const MdInlineDto_Emphasis._() : super._();

  /// Inline children.
  MdInlineChildrenDto get children;

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$MdInlineDto_EmphasisImplCopyWith<_$MdInlineDto_EmphasisImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$MdInlineDto_StrongImplCopyWith<$Res> {
  factory _$$MdInlineDto_StrongImplCopyWith(_$MdInlineDto_StrongImpl value,
          $Res Function(_$MdInlineDto_StrongImpl) then) =
      __$$MdInlineDto_StrongImplCopyWithImpl<$Res>;
  @useResult
  $Res call({MdInlineChildrenDto children});
}

/// @nodoc
class __$$MdInlineDto_StrongImplCopyWithImpl<$Res>
    extends _$MdInlineDtoCopyWithImpl<$Res, _$MdInlineDto_StrongImpl>
    implements _$$MdInlineDto_StrongImplCopyWith<$Res> {
  __$$MdInlineDto_StrongImplCopyWithImpl(_$MdInlineDto_StrongImpl _value,
      $Res Function(_$MdInlineDto_StrongImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? children = null,
  }) {
    return _then(_$MdInlineDto_StrongImpl(
      children: null == children
          ? _value.children
          : children // ignore: cast_nullable_to_non_nullable
              as MdInlineChildrenDto,
    ));
  }
}

/// @nodoc

class _$MdInlineDto_StrongImpl extends MdInlineDto_Strong {
  const _$MdInlineDto_StrongImpl({required this.children}) : super._();

  /// Inline children.
  @override
  final MdInlineChildrenDto children;

  @override
  String toString() {
    return 'MdInlineDto.strong(children: $children)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdInlineDto_StrongImpl &&
            (identical(other.children, children) ||
                other.children == children));
  }

  @override
  int get hashCode => Object.hash(runtimeType, children);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$MdInlineDto_StrongImplCopyWith<_$MdInlineDto_StrongImpl> get copyWith =>
      __$$MdInlineDto_StrongImplCopyWithImpl<_$MdInlineDto_StrongImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String text) text,
    required TResult Function(MdInlineChildrenDto children) emphasis,
    required TResult Function(MdInlineChildrenDto children) strong,
    required TResult Function(MdInlineChildrenDto children) strikethrough,
    required TResult Function(String code) code,
    required TResult Function(
            String url, String? title, MdInlineChildrenDto children)
        link,
    required TResult Function(String url, String alt) image,
    required TResult Function() softBreak,
    required TResult Function() hardBreak,
    required TResult Function(MdTaskStateDto state) taskMarker,
  }) {
    return strong(children);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String text)? text,
    TResult? Function(MdInlineChildrenDto children)? emphasis,
    TResult? Function(MdInlineChildrenDto children)? strong,
    TResult? Function(MdInlineChildrenDto children)? strikethrough,
    TResult? Function(String code)? code,
    TResult? Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult? Function(String url, String alt)? image,
    TResult? Function()? softBreak,
    TResult? Function()? hardBreak,
    TResult? Function(MdTaskStateDto state)? taskMarker,
  }) {
    return strong?.call(children);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String text)? text,
    TResult Function(MdInlineChildrenDto children)? emphasis,
    TResult Function(MdInlineChildrenDto children)? strong,
    TResult Function(MdInlineChildrenDto children)? strikethrough,
    TResult Function(String code)? code,
    TResult Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult Function(String url, String alt)? image,
    TResult Function()? softBreak,
    TResult Function()? hardBreak,
    TResult Function(MdTaskStateDto state)? taskMarker,
    required TResult orElse(),
  }) {
    if (strong != null) {
      return strong(children);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdInlineDto_Text value) text,
    required TResult Function(MdInlineDto_Emphasis value) emphasis,
    required TResult Function(MdInlineDto_Strong value) strong,
    required TResult Function(MdInlineDto_Strikethrough value) strikethrough,
    required TResult Function(MdInlineDto_Code value) code,
    required TResult Function(MdInlineDto_Link value) link,
    required TResult Function(MdInlineDto_Image value) image,
    required TResult Function(MdInlineDto_SoftBreak value) softBreak,
    required TResult Function(MdInlineDto_HardBreak value) hardBreak,
    required TResult Function(MdInlineDto_TaskMarker value) taskMarker,
  }) {
    return strong(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdInlineDto_Text value)? text,
    TResult? Function(MdInlineDto_Emphasis value)? emphasis,
    TResult? Function(MdInlineDto_Strong value)? strong,
    TResult? Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult? Function(MdInlineDto_Code value)? code,
    TResult? Function(MdInlineDto_Link value)? link,
    TResult? Function(MdInlineDto_Image value)? image,
    TResult? Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult? Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult? Function(MdInlineDto_TaskMarker value)? taskMarker,
  }) {
    return strong?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdInlineDto_Text value)? text,
    TResult Function(MdInlineDto_Emphasis value)? emphasis,
    TResult Function(MdInlineDto_Strong value)? strong,
    TResult Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult Function(MdInlineDto_Code value)? code,
    TResult Function(MdInlineDto_Link value)? link,
    TResult Function(MdInlineDto_Image value)? image,
    TResult Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult Function(MdInlineDto_TaskMarker value)? taskMarker,
    required TResult orElse(),
  }) {
    if (strong != null) {
      return strong(this);
    }
    return orElse();
  }
}

abstract class MdInlineDto_Strong extends MdInlineDto {
  const factory MdInlineDto_Strong(
      {required final MdInlineChildrenDto children}) = _$MdInlineDto_StrongImpl;
  const MdInlineDto_Strong._() : super._();

  /// Inline children.
  MdInlineChildrenDto get children;

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$MdInlineDto_StrongImplCopyWith<_$MdInlineDto_StrongImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$MdInlineDto_StrikethroughImplCopyWith<$Res> {
  factory _$$MdInlineDto_StrikethroughImplCopyWith(
          _$MdInlineDto_StrikethroughImpl value,
          $Res Function(_$MdInlineDto_StrikethroughImpl) then) =
      __$$MdInlineDto_StrikethroughImplCopyWithImpl<$Res>;
  @useResult
  $Res call({MdInlineChildrenDto children});
}

/// @nodoc
class __$$MdInlineDto_StrikethroughImplCopyWithImpl<$Res>
    extends _$MdInlineDtoCopyWithImpl<$Res, _$MdInlineDto_StrikethroughImpl>
    implements _$$MdInlineDto_StrikethroughImplCopyWith<$Res> {
  __$$MdInlineDto_StrikethroughImplCopyWithImpl(
      _$MdInlineDto_StrikethroughImpl _value,
      $Res Function(_$MdInlineDto_StrikethroughImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? children = null,
  }) {
    return _then(_$MdInlineDto_StrikethroughImpl(
      children: null == children
          ? _value.children
          : children // ignore: cast_nullable_to_non_nullable
              as MdInlineChildrenDto,
    ));
  }
}

/// @nodoc

class _$MdInlineDto_StrikethroughImpl extends MdInlineDto_Strikethrough {
  const _$MdInlineDto_StrikethroughImpl({required this.children}) : super._();

  /// Inline children.
  @override
  final MdInlineChildrenDto children;

  @override
  String toString() {
    return 'MdInlineDto.strikethrough(children: $children)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdInlineDto_StrikethroughImpl &&
            (identical(other.children, children) ||
                other.children == children));
  }

  @override
  int get hashCode => Object.hash(runtimeType, children);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$MdInlineDto_StrikethroughImplCopyWith<_$MdInlineDto_StrikethroughImpl>
      get copyWith => __$$MdInlineDto_StrikethroughImplCopyWithImpl<
          _$MdInlineDto_StrikethroughImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String text) text,
    required TResult Function(MdInlineChildrenDto children) emphasis,
    required TResult Function(MdInlineChildrenDto children) strong,
    required TResult Function(MdInlineChildrenDto children) strikethrough,
    required TResult Function(String code) code,
    required TResult Function(
            String url, String? title, MdInlineChildrenDto children)
        link,
    required TResult Function(String url, String alt) image,
    required TResult Function() softBreak,
    required TResult Function() hardBreak,
    required TResult Function(MdTaskStateDto state) taskMarker,
  }) {
    return strikethrough(children);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String text)? text,
    TResult? Function(MdInlineChildrenDto children)? emphasis,
    TResult? Function(MdInlineChildrenDto children)? strong,
    TResult? Function(MdInlineChildrenDto children)? strikethrough,
    TResult? Function(String code)? code,
    TResult? Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult? Function(String url, String alt)? image,
    TResult? Function()? softBreak,
    TResult? Function()? hardBreak,
    TResult? Function(MdTaskStateDto state)? taskMarker,
  }) {
    return strikethrough?.call(children);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String text)? text,
    TResult Function(MdInlineChildrenDto children)? emphasis,
    TResult Function(MdInlineChildrenDto children)? strong,
    TResult Function(MdInlineChildrenDto children)? strikethrough,
    TResult Function(String code)? code,
    TResult Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult Function(String url, String alt)? image,
    TResult Function()? softBreak,
    TResult Function()? hardBreak,
    TResult Function(MdTaskStateDto state)? taskMarker,
    required TResult orElse(),
  }) {
    if (strikethrough != null) {
      return strikethrough(children);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdInlineDto_Text value) text,
    required TResult Function(MdInlineDto_Emphasis value) emphasis,
    required TResult Function(MdInlineDto_Strong value) strong,
    required TResult Function(MdInlineDto_Strikethrough value) strikethrough,
    required TResult Function(MdInlineDto_Code value) code,
    required TResult Function(MdInlineDto_Link value) link,
    required TResult Function(MdInlineDto_Image value) image,
    required TResult Function(MdInlineDto_SoftBreak value) softBreak,
    required TResult Function(MdInlineDto_HardBreak value) hardBreak,
    required TResult Function(MdInlineDto_TaskMarker value) taskMarker,
  }) {
    return strikethrough(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdInlineDto_Text value)? text,
    TResult? Function(MdInlineDto_Emphasis value)? emphasis,
    TResult? Function(MdInlineDto_Strong value)? strong,
    TResult? Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult? Function(MdInlineDto_Code value)? code,
    TResult? Function(MdInlineDto_Link value)? link,
    TResult? Function(MdInlineDto_Image value)? image,
    TResult? Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult? Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult? Function(MdInlineDto_TaskMarker value)? taskMarker,
  }) {
    return strikethrough?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdInlineDto_Text value)? text,
    TResult Function(MdInlineDto_Emphasis value)? emphasis,
    TResult Function(MdInlineDto_Strong value)? strong,
    TResult Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult Function(MdInlineDto_Code value)? code,
    TResult Function(MdInlineDto_Link value)? link,
    TResult Function(MdInlineDto_Image value)? image,
    TResult Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult Function(MdInlineDto_TaskMarker value)? taskMarker,
    required TResult orElse(),
  }) {
    if (strikethrough != null) {
      return strikethrough(this);
    }
    return orElse();
  }
}

abstract class MdInlineDto_Strikethrough extends MdInlineDto {
  const factory MdInlineDto_Strikethrough(
          {required final MdInlineChildrenDto children}) =
      _$MdInlineDto_StrikethroughImpl;
  const MdInlineDto_Strikethrough._() : super._();

  /// Inline children.
  MdInlineChildrenDto get children;

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$MdInlineDto_StrikethroughImplCopyWith<_$MdInlineDto_StrikethroughImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$MdInlineDto_CodeImplCopyWith<$Res> {
  factory _$$MdInlineDto_CodeImplCopyWith(_$MdInlineDto_CodeImpl value,
          $Res Function(_$MdInlineDto_CodeImpl) then) =
      __$$MdInlineDto_CodeImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String code});
}

/// @nodoc
class __$$MdInlineDto_CodeImplCopyWithImpl<$Res>
    extends _$MdInlineDtoCopyWithImpl<$Res, _$MdInlineDto_CodeImpl>
    implements _$$MdInlineDto_CodeImplCopyWith<$Res> {
  __$$MdInlineDto_CodeImplCopyWithImpl(_$MdInlineDto_CodeImpl _value,
      $Res Function(_$MdInlineDto_CodeImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? code = null,
  }) {
    return _then(_$MdInlineDto_CodeImpl(
      code: null == code
          ? _value.code
          : code // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$MdInlineDto_CodeImpl extends MdInlineDto_Code {
  const _$MdInlineDto_CodeImpl({required this.code}) : super._();

  /// The code span text without backticks.
  @override
  final String code;

  @override
  String toString() {
    return 'MdInlineDto.code(code: $code)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdInlineDto_CodeImpl &&
            (identical(other.code, code) || other.code == code));
  }

  @override
  int get hashCode => Object.hash(runtimeType, code);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$MdInlineDto_CodeImplCopyWith<_$MdInlineDto_CodeImpl> get copyWith =>
      __$$MdInlineDto_CodeImplCopyWithImpl<_$MdInlineDto_CodeImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String text) text,
    required TResult Function(MdInlineChildrenDto children) emphasis,
    required TResult Function(MdInlineChildrenDto children) strong,
    required TResult Function(MdInlineChildrenDto children) strikethrough,
    required TResult Function(String code) code,
    required TResult Function(
            String url, String? title, MdInlineChildrenDto children)
        link,
    required TResult Function(String url, String alt) image,
    required TResult Function() softBreak,
    required TResult Function() hardBreak,
    required TResult Function(MdTaskStateDto state) taskMarker,
  }) {
    return code(this.code);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String text)? text,
    TResult? Function(MdInlineChildrenDto children)? emphasis,
    TResult? Function(MdInlineChildrenDto children)? strong,
    TResult? Function(MdInlineChildrenDto children)? strikethrough,
    TResult? Function(String code)? code,
    TResult? Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult? Function(String url, String alt)? image,
    TResult? Function()? softBreak,
    TResult? Function()? hardBreak,
    TResult? Function(MdTaskStateDto state)? taskMarker,
  }) {
    return code?.call(this.code);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String text)? text,
    TResult Function(MdInlineChildrenDto children)? emphasis,
    TResult Function(MdInlineChildrenDto children)? strong,
    TResult Function(MdInlineChildrenDto children)? strikethrough,
    TResult Function(String code)? code,
    TResult Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult Function(String url, String alt)? image,
    TResult Function()? softBreak,
    TResult Function()? hardBreak,
    TResult Function(MdTaskStateDto state)? taskMarker,
    required TResult orElse(),
  }) {
    if (code != null) {
      return code(this.code);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdInlineDto_Text value) text,
    required TResult Function(MdInlineDto_Emphasis value) emphasis,
    required TResult Function(MdInlineDto_Strong value) strong,
    required TResult Function(MdInlineDto_Strikethrough value) strikethrough,
    required TResult Function(MdInlineDto_Code value) code,
    required TResult Function(MdInlineDto_Link value) link,
    required TResult Function(MdInlineDto_Image value) image,
    required TResult Function(MdInlineDto_SoftBreak value) softBreak,
    required TResult Function(MdInlineDto_HardBreak value) hardBreak,
    required TResult Function(MdInlineDto_TaskMarker value) taskMarker,
  }) {
    return code(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdInlineDto_Text value)? text,
    TResult? Function(MdInlineDto_Emphasis value)? emphasis,
    TResult? Function(MdInlineDto_Strong value)? strong,
    TResult? Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult? Function(MdInlineDto_Code value)? code,
    TResult? Function(MdInlineDto_Link value)? link,
    TResult? Function(MdInlineDto_Image value)? image,
    TResult? Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult? Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult? Function(MdInlineDto_TaskMarker value)? taskMarker,
  }) {
    return code?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdInlineDto_Text value)? text,
    TResult Function(MdInlineDto_Emphasis value)? emphasis,
    TResult Function(MdInlineDto_Strong value)? strong,
    TResult Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult Function(MdInlineDto_Code value)? code,
    TResult Function(MdInlineDto_Link value)? link,
    TResult Function(MdInlineDto_Image value)? image,
    TResult Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult Function(MdInlineDto_TaskMarker value)? taskMarker,
    required TResult orElse(),
  }) {
    if (code != null) {
      return code(this);
    }
    return orElse();
  }
}

abstract class MdInlineDto_Code extends MdInlineDto {
  const factory MdInlineDto_Code({required final String code}) =
      _$MdInlineDto_CodeImpl;
  const MdInlineDto_Code._() : super._();

  /// The code span text without backticks.
  String get code;

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$MdInlineDto_CodeImplCopyWith<_$MdInlineDto_CodeImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$MdInlineDto_LinkImplCopyWith<$Res> {
  factory _$$MdInlineDto_LinkImplCopyWith(_$MdInlineDto_LinkImpl value,
          $Res Function(_$MdInlineDto_LinkImpl) then) =
      __$$MdInlineDto_LinkImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String url, String? title, MdInlineChildrenDto children});
}

/// @nodoc
class __$$MdInlineDto_LinkImplCopyWithImpl<$Res>
    extends _$MdInlineDtoCopyWithImpl<$Res, _$MdInlineDto_LinkImpl>
    implements _$$MdInlineDto_LinkImplCopyWith<$Res> {
  __$$MdInlineDto_LinkImplCopyWithImpl(_$MdInlineDto_LinkImpl _value,
      $Res Function(_$MdInlineDto_LinkImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? url = null,
    Object? title = freezed,
    Object? children = null,
  }) {
    return _then(_$MdInlineDto_LinkImpl(
      url: null == url
          ? _value.url
          : url // ignore: cast_nullable_to_non_nullable
              as String,
      title: freezed == title
          ? _value.title
          : title // ignore: cast_nullable_to_non_nullable
              as String?,
      children: null == children
          ? _value.children
          : children // ignore: cast_nullable_to_non_nullable
              as MdInlineChildrenDto,
    ));
  }
}

/// @nodoc

class _$MdInlineDto_LinkImpl extends MdInlineDto_Link {
  const _$MdInlineDto_LinkImpl(
      {required this.url, this.title, required this.children})
      : super._();

  /// Destination exactly as written.
  @override
  final String url;

  /// Optional link title.
  @override
  final String? title;

  /// Link text.
  @override
  final MdInlineChildrenDto children;

  @override
  String toString() {
    return 'MdInlineDto.link(url: $url, title: $title, children: $children)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdInlineDto_LinkImpl &&
            (identical(other.url, url) || other.url == url) &&
            (identical(other.title, title) || other.title == title) &&
            (identical(other.children, children) ||
                other.children == children));
  }

  @override
  int get hashCode => Object.hash(runtimeType, url, title, children);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$MdInlineDto_LinkImplCopyWith<_$MdInlineDto_LinkImpl> get copyWith =>
      __$$MdInlineDto_LinkImplCopyWithImpl<_$MdInlineDto_LinkImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String text) text,
    required TResult Function(MdInlineChildrenDto children) emphasis,
    required TResult Function(MdInlineChildrenDto children) strong,
    required TResult Function(MdInlineChildrenDto children) strikethrough,
    required TResult Function(String code) code,
    required TResult Function(
            String url, String? title, MdInlineChildrenDto children)
        link,
    required TResult Function(String url, String alt) image,
    required TResult Function() softBreak,
    required TResult Function() hardBreak,
    required TResult Function(MdTaskStateDto state) taskMarker,
  }) {
    return link(url, title, children);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String text)? text,
    TResult? Function(MdInlineChildrenDto children)? emphasis,
    TResult? Function(MdInlineChildrenDto children)? strong,
    TResult? Function(MdInlineChildrenDto children)? strikethrough,
    TResult? Function(String code)? code,
    TResult? Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult? Function(String url, String alt)? image,
    TResult? Function()? softBreak,
    TResult? Function()? hardBreak,
    TResult? Function(MdTaskStateDto state)? taskMarker,
  }) {
    return link?.call(url, title, children);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String text)? text,
    TResult Function(MdInlineChildrenDto children)? emphasis,
    TResult Function(MdInlineChildrenDto children)? strong,
    TResult Function(MdInlineChildrenDto children)? strikethrough,
    TResult Function(String code)? code,
    TResult Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult Function(String url, String alt)? image,
    TResult Function()? softBreak,
    TResult Function()? hardBreak,
    TResult Function(MdTaskStateDto state)? taskMarker,
    required TResult orElse(),
  }) {
    if (link != null) {
      return link(url, title, children);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdInlineDto_Text value) text,
    required TResult Function(MdInlineDto_Emphasis value) emphasis,
    required TResult Function(MdInlineDto_Strong value) strong,
    required TResult Function(MdInlineDto_Strikethrough value) strikethrough,
    required TResult Function(MdInlineDto_Code value) code,
    required TResult Function(MdInlineDto_Link value) link,
    required TResult Function(MdInlineDto_Image value) image,
    required TResult Function(MdInlineDto_SoftBreak value) softBreak,
    required TResult Function(MdInlineDto_HardBreak value) hardBreak,
    required TResult Function(MdInlineDto_TaskMarker value) taskMarker,
  }) {
    return link(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdInlineDto_Text value)? text,
    TResult? Function(MdInlineDto_Emphasis value)? emphasis,
    TResult? Function(MdInlineDto_Strong value)? strong,
    TResult? Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult? Function(MdInlineDto_Code value)? code,
    TResult? Function(MdInlineDto_Link value)? link,
    TResult? Function(MdInlineDto_Image value)? image,
    TResult? Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult? Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult? Function(MdInlineDto_TaskMarker value)? taskMarker,
  }) {
    return link?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdInlineDto_Text value)? text,
    TResult Function(MdInlineDto_Emphasis value)? emphasis,
    TResult Function(MdInlineDto_Strong value)? strong,
    TResult Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult Function(MdInlineDto_Code value)? code,
    TResult Function(MdInlineDto_Link value)? link,
    TResult Function(MdInlineDto_Image value)? image,
    TResult Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult Function(MdInlineDto_TaskMarker value)? taskMarker,
    required TResult orElse(),
  }) {
    if (link != null) {
      return link(this);
    }
    return orElse();
  }
}

abstract class MdInlineDto_Link extends MdInlineDto {
  const factory MdInlineDto_Link(
      {required final String url,
      final String? title,
      required final MdInlineChildrenDto children}) = _$MdInlineDto_LinkImpl;
  const MdInlineDto_Link._() : super._();

  /// Destination exactly as written.
  String get url;

  /// Optional link title.
  String? get title;

  /// Link text.
  MdInlineChildrenDto get children;

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$MdInlineDto_LinkImplCopyWith<_$MdInlineDto_LinkImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$MdInlineDto_ImageImplCopyWith<$Res> {
  factory _$$MdInlineDto_ImageImplCopyWith(_$MdInlineDto_ImageImpl value,
          $Res Function(_$MdInlineDto_ImageImpl) then) =
      __$$MdInlineDto_ImageImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String url, String alt});
}

/// @nodoc
class __$$MdInlineDto_ImageImplCopyWithImpl<$Res>
    extends _$MdInlineDtoCopyWithImpl<$Res, _$MdInlineDto_ImageImpl>
    implements _$$MdInlineDto_ImageImplCopyWith<$Res> {
  __$$MdInlineDto_ImageImplCopyWithImpl(_$MdInlineDto_ImageImpl _value,
      $Res Function(_$MdInlineDto_ImageImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? url = null,
    Object? alt = null,
  }) {
    return _then(_$MdInlineDto_ImageImpl(
      url: null == url
          ? _value.url
          : url // ignore: cast_nullable_to_non_nullable
              as String,
      alt: null == alt
          ? _value.alt
          : alt // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$MdInlineDto_ImageImpl extends MdInlineDto_Image {
  const _$MdInlineDto_ImageImpl({required this.url, required this.alt})
      : super._();

  /// Image source exactly as written.
  @override
  final String url;

  /// Flattened alternative text.
  @override
  final String alt;

  @override
  String toString() {
    return 'MdInlineDto.image(url: $url, alt: $alt)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdInlineDto_ImageImpl &&
            (identical(other.url, url) || other.url == url) &&
            (identical(other.alt, alt) || other.alt == alt));
  }

  @override
  int get hashCode => Object.hash(runtimeType, url, alt);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$MdInlineDto_ImageImplCopyWith<_$MdInlineDto_ImageImpl> get copyWith =>
      __$$MdInlineDto_ImageImplCopyWithImpl<_$MdInlineDto_ImageImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String text) text,
    required TResult Function(MdInlineChildrenDto children) emphasis,
    required TResult Function(MdInlineChildrenDto children) strong,
    required TResult Function(MdInlineChildrenDto children) strikethrough,
    required TResult Function(String code) code,
    required TResult Function(
            String url, String? title, MdInlineChildrenDto children)
        link,
    required TResult Function(String url, String alt) image,
    required TResult Function() softBreak,
    required TResult Function() hardBreak,
    required TResult Function(MdTaskStateDto state) taskMarker,
  }) {
    return image(url, alt);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String text)? text,
    TResult? Function(MdInlineChildrenDto children)? emphasis,
    TResult? Function(MdInlineChildrenDto children)? strong,
    TResult? Function(MdInlineChildrenDto children)? strikethrough,
    TResult? Function(String code)? code,
    TResult? Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult? Function(String url, String alt)? image,
    TResult? Function()? softBreak,
    TResult? Function()? hardBreak,
    TResult? Function(MdTaskStateDto state)? taskMarker,
  }) {
    return image?.call(url, alt);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String text)? text,
    TResult Function(MdInlineChildrenDto children)? emphasis,
    TResult Function(MdInlineChildrenDto children)? strong,
    TResult Function(MdInlineChildrenDto children)? strikethrough,
    TResult Function(String code)? code,
    TResult Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult Function(String url, String alt)? image,
    TResult Function()? softBreak,
    TResult Function()? hardBreak,
    TResult Function(MdTaskStateDto state)? taskMarker,
    required TResult orElse(),
  }) {
    if (image != null) {
      return image(url, alt);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdInlineDto_Text value) text,
    required TResult Function(MdInlineDto_Emphasis value) emphasis,
    required TResult Function(MdInlineDto_Strong value) strong,
    required TResult Function(MdInlineDto_Strikethrough value) strikethrough,
    required TResult Function(MdInlineDto_Code value) code,
    required TResult Function(MdInlineDto_Link value) link,
    required TResult Function(MdInlineDto_Image value) image,
    required TResult Function(MdInlineDto_SoftBreak value) softBreak,
    required TResult Function(MdInlineDto_HardBreak value) hardBreak,
    required TResult Function(MdInlineDto_TaskMarker value) taskMarker,
  }) {
    return image(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdInlineDto_Text value)? text,
    TResult? Function(MdInlineDto_Emphasis value)? emphasis,
    TResult? Function(MdInlineDto_Strong value)? strong,
    TResult? Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult? Function(MdInlineDto_Code value)? code,
    TResult? Function(MdInlineDto_Link value)? link,
    TResult? Function(MdInlineDto_Image value)? image,
    TResult? Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult? Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult? Function(MdInlineDto_TaskMarker value)? taskMarker,
  }) {
    return image?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdInlineDto_Text value)? text,
    TResult Function(MdInlineDto_Emphasis value)? emphasis,
    TResult Function(MdInlineDto_Strong value)? strong,
    TResult Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult Function(MdInlineDto_Code value)? code,
    TResult Function(MdInlineDto_Link value)? link,
    TResult Function(MdInlineDto_Image value)? image,
    TResult Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult Function(MdInlineDto_TaskMarker value)? taskMarker,
    required TResult orElse(),
  }) {
    if (image != null) {
      return image(this);
    }
    return orElse();
  }
}

abstract class MdInlineDto_Image extends MdInlineDto {
  const factory MdInlineDto_Image(
      {required final String url,
      required final String alt}) = _$MdInlineDto_ImageImpl;
  const MdInlineDto_Image._() : super._();

  /// Image source exactly as written.
  String get url;

  /// Flattened alternative text.
  String get alt;

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$MdInlineDto_ImageImplCopyWith<_$MdInlineDto_ImageImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$MdInlineDto_SoftBreakImplCopyWith<$Res> {
  factory _$$MdInlineDto_SoftBreakImplCopyWith(
          _$MdInlineDto_SoftBreakImpl value,
          $Res Function(_$MdInlineDto_SoftBreakImpl) then) =
      __$$MdInlineDto_SoftBreakImplCopyWithImpl<$Res>;
}

/// @nodoc
class __$$MdInlineDto_SoftBreakImplCopyWithImpl<$Res>
    extends _$MdInlineDtoCopyWithImpl<$Res, _$MdInlineDto_SoftBreakImpl>
    implements _$$MdInlineDto_SoftBreakImplCopyWith<$Res> {
  __$$MdInlineDto_SoftBreakImplCopyWithImpl(_$MdInlineDto_SoftBreakImpl _value,
      $Res Function(_$MdInlineDto_SoftBreakImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc

class _$MdInlineDto_SoftBreakImpl extends MdInlineDto_SoftBreak {
  const _$MdInlineDto_SoftBreakImpl() : super._();

  @override
  String toString() {
    return 'MdInlineDto.softBreak()';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdInlineDto_SoftBreakImpl);
  }

  @override
  int get hashCode => runtimeType.hashCode;

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String text) text,
    required TResult Function(MdInlineChildrenDto children) emphasis,
    required TResult Function(MdInlineChildrenDto children) strong,
    required TResult Function(MdInlineChildrenDto children) strikethrough,
    required TResult Function(String code) code,
    required TResult Function(
            String url, String? title, MdInlineChildrenDto children)
        link,
    required TResult Function(String url, String alt) image,
    required TResult Function() softBreak,
    required TResult Function() hardBreak,
    required TResult Function(MdTaskStateDto state) taskMarker,
  }) {
    return softBreak();
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String text)? text,
    TResult? Function(MdInlineChildrenDto children)? emphasis,
    TResult? Function(MdInlineChildrenDto children)? strong,
    TResult? Function(MdInlineChildrenDto children)? strikethrough,
    TResult? Function(String code)? code,
    TResult? Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult? Function(String url, String alt)? image,
    TResult? Function()? softBreak,
    TResult? Function()? hardBreak,
    TResult? Function(MdTaskStateDto state)? taskMarker,
  }) {
    return softBreak?.call();
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String text)? text,
    TResult Function(MdInlineChildrenDto children)? emphasis,
    TResult Function(MdInlineChildrenDto children)? strong,
    TResult Function(MdInlineChildrenDto children)? strikethrough,
    TResult Function(String code)? code,
    TResult Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult Function(String url, String alt)? image,
    TResult Function()? softBreak,
    TResult Function()? hardBreak,
    TResult Function(MdTaskStateDto state)? taskMarker,
    required TResult orElse(),
  }) {
    if (softBreak != null) {
      return softBreak();
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdInlineDto_Text value) text,
    required TResult Function(MdInlineDto_Emphasis value) emphasis,
    required TResult Function(MdInlineDto_Strong value) strong,
    required TResult Function(MdInlineDto_Strikethrough value) strikethrough,
    required TResult Function(MdInlineDto_Code value) code,
    required TResult Function(MdInlineDto_Link value) link,
    required TResult Function(MdInlineDto_Image value) image,
    required TResult Function(MdInlineDto_SoftBreak value) softBreak,
    required TResult Function(MdInlineDto_HardBreak value) hardBreak,
    required TResult Function(MdInlineDto_TaskMarker value) taskMarker,
  }) {
    return softBreak(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdInlineDto_Text value)? text,
    TResult? Function(MdInlineDto_Emphasis value)? emphasis,
    TResult? Function(MdInlineDto_Strong value)? strong,
    TResult? Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult? Function(MdInlineDto_Code value)? code,
    TResult? Function(MdInlineDto_Link value)? link,
    TResult? Function(MdInlineDto_Image value)? image,
    TResult? Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult? Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult? Function(MdInlineDto_TaskMarker value)? taskMarker,
  }) {
    return softBreak?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdInlineDto_Text value)? text,
    TResult Function(MdInlineDto_Emphasis value)? emphasis,
    TResult Function(MdInlineDto_Strong value)? strong,
    TResult Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult Function(MdInlineDto_Code value)? code,
    TResult Function(MdInlineDto_Link value)? link,
    TResult Function(MdInlineDto_Image value)? image,
    TResult Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult Function(MdInlineDto_TaskMarker value)? taskMarker,
    required TResult orElse(),
  }) {
    if (softBreak != null) {
      return softBreak(this);
    }
    return orElse();
  }
}

abstract class MdInlineDto_SoftBreak extends MdInlineDto {
  const factory MdInlineDto_SoftBreak() = _$MdInlineDto_SoftBreakImpl;
  const MdInlineDto_SoftBreak._() : super._();
}

/// @nodoc
abstract class _$$MdInlineDto_HardBreakImplCopyWith<$Res> {
  factory _$$MdInlineDto_HardBreakImplCopyWith(
          _$MdInlineDto_HardBreakImpl value,
          $Res Function(_$MdInlineDto_HardBreakImpl) then) =
      __$$MdInlineDto_HardBreakImplCopyWithImpl<$Res>;
}

/// @nodoc
class __$$MdInlineDto_HardBreakImplCopyWithImpl<$Res>
    extends _$MdInlineDtoCopyWithImpl<$Res, _$MdInlineDto_HardBreakImpl>
    implements _$$MdInlineDto_HardBreakImplCopyWith<$Res> {
  __$$MdInlineDto_HardBreakImplCopyWithImpl(_$MdInlineDto_HardBreakImpl _value,
      $Res Function(_$MdInlineDto_HardBreakImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc

class _$MdInlineDto_HardBreakImpl extends MdInlineDto_HardBreak {
  const _$MdInlineDto_HardBreakImpl() : super._();

  @override
  String toString() {
    return 'MdInlineDto.hardBreak()';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdInlineDto_HardBreakImpl);
  }

  @override
  int get hashCode => runtimeType.hashCode;

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String text) text,
    required TResult Function(MdInlineChildrenDto children) emphasis,
    required TResult Function(MdInlineChildrenDto children) strong,
    required TResult Function(MdInlineChildrenDto children) strikethrough,
    required TResult Function(String code) code,
    required TResult Function(
            String url, String? title, MdInlineChildrenDto children)
        link,
    required TResult Function(String url, String alt) image,
    required TResult Function() softBreak,
    required TResult Function() hardBreak,
    required TResult Function(MdTaskStateDto state) taskMarker,
  }) {
    return hardBreak();
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String text)? text,
    TResult? Function(MdInlineChildrenDto children)? emphasis,
    TResult? Function(MdInlineChildrenDto children)? strong,
    TResult? Function(MdInlineChildrenDto children)? strikethrough,
    TResult? Function(String code)? code,
    TResult? Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult? Function(String url, String alt)? image,
    TResult? Function()? softBreak,
    TResult? Function()? hardBreak,
    TResult? Function(MdTaskStateDto state)? taskMarker,
  }) {
    return hardBreak?.call();
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String text)? text,
    TResult Function(MdInlineChildrenDto children)? emphasis,
    TResult Function(MdInlineChildrenDto children)? strong,
    TResult Function(MdInlineChildrenDto children)? strikethrough,
    TResult Function(String code)? code,
    TResult Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult Function(String url, String alt)? image,
    TResult Function()? softBreak,
    TResult Function()? hardBreak,
    TResult Function(MdTaskStateDto state)? taskMarker,
    required TResult orElse(),
  }) {
    if (hardBreak != null) {
      return hardBreak();
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdInlineDto_Text value) text,
    required TResult Function(MdInlineDto_Emphasis value) emphasis,
    required TResult Function(MdInlineDto_Strong value) strong,
    required TResult Function(MdInlineDto_Strikethrough value) strikethrough,
    required TResult Function(MdInlineDto_Code value) code,
    required TResult Function(MdInlineDto_Link value) link,
    required TResult Function(MdInlineDto_Image value) image,
    required TResult Function(MdInlineDto_SoftBreak value) softBreak,
    required TResult Function(MdInlineDto_HardBreak value) hardBreak,
    required TResult Function(MdInlineDto_TaskMarker value) taskMarker,
  }) {
    return hardBreak(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdInlineDto_Text value)? text,
    TResult? Function(MdInlineDto_Emphasis value)? emphasis,
    TResult? Function(MdInlineDto_Strong value)? strong,
    TResult? Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult? Function(MdInlineDto_Code value)? code,
    TResult? Function(MdInlineDto_Link value)? link,
    TResult? Function(MdInlineDto_Image value)? image,
    TResult? Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult? Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult? Function(MdInlineDto_TaskMarker value)? taskMarker,
  }) {
    return hardBreak?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdInlineDto_Text value)? text,
    TResult Function(MdInlineDto_Emphasis value)? emphasis,
    TResult Function(MdInlineDto_Strong value)? strong,
    TResult Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult Function(MdInlineDto_Code value)? code,
    TResult Function(MdInlineDto_Link value)? link,
    TResult Function(MdInlineDto_Image value)? image,
    TResult Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult Function(MdInlineDto_TaskMarker value)? taskMarker,
    required TResult orElse(),
  }) {
    if (hardBreak != null) {
      return hardBreak(this);
    }
    return orElse();
  }
}

abstract class MdInlineDto_HardBreak extends MdInlineDto {
  const factory MdInlineDto_HardBreak() = _$MdInlineDto_HardBreakImpl;
  const MdInlineDto_HardBreak._() : super._();
}

/// @nodoc
abstract class _$$MdInlineDto_TaskMarkerImplCopyWith<$Res> {
  factory _$$MdInlineDto_TaskMarkerImplCopyWith(
          _$MdInlineDto_TaskMarkerImpl value,
          $Res Function(_$MdInlineDto_TaskMarkerImpl) then) =
      __$$MdInlineDto_TaskMarkerImplCopyWithImpl<$Res>;
  @useResult
  $Res call({MdTaskStateDto state});
}

/// @nodoc
class __$$MdInlineDto_TaskMarkerImplCopyWithImpl<$Res>
    extends _$MdInlineDtoCopyWithImpl<$Res, _$MdInlineDto_TaskMarkerImpl>
    implements _$$MdInlineDto_TaskMarkerImplCopyWith<$Res> {
  __$$MdInlineDto_TaskMarkerImplCopyWithImpl(
      _$MdInlineDto_TaskMarkerImpl _value,
      $Res Function(_$MdInlineDto_TaskMarkerImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? state = null,
  }) {
    return _then(_$MdInlineDto_TaskMarkerImpl(
      state: null == state
          ? _value.state
          : state // ignore: cast_nullable_to_non_nullable
              as MdTaskStateDto,
    ));
  }
}

/// @nodoc

class _$MdInlineDto_TaskMarkerImpl extends MdInlineDto_TaskMarker {
  const _$MdInlineDto_TaskMarkerImpl({required this.state}) : super._();

  /// Checkbox state.
  @override
  final MdTaskStateDto state;

  @override
  String toString() {
    return 'MdInlineDto.taskMarker(state: $state)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdInlineDto_TaskMarkerImpl &&
            (identical(other.state, state) || other.state == state));
  }

  @override
  int get hashCode => Object.hash(runtimeType, state);

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$MdInlineDto_TaskMarkerImplCopyWith<_$MdInlineDto_TaskMarkerImpl>
      get copyWith => __$$MdInlineDto_TaskMarkerImplCopyWithImpl<
          _$MdInlineDto_TaskMarkerImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String text) text,
    required TResult Function(MdInlineChildrenDto children) emphasis,
    required TResult Function(MdInlineChildrenDto children) strong,
    required TResult Function(MdInlineChildrenDto children) strikethrough,
    required TResult Function(String code) code,
    required TResult Function(
            String url, String? title, MdInlineChildrenDto children)
        link,
    required TResult Function(String url, String alt) image,
    required TResult Function() softBreak,
    required TResult Function() hardBreak,
    required TResult Function(MdTaskStateDto state) taskMarker,
  }) {
    return taskMarker(state);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String text)? text,
    TResult? Function(MdInlineChildrenDto children)? emphasis,
    TResult? Function(MdInlineChildrenDto children)? strong,
    TResult? Function(MdInlineChildrenDto children)? strikethrough,
    TResult? Function(String code)? code,
    TResult? Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult? Function(String url, String alt)? image,
    TResult? Function()? softBreak,
    TResult? Function()? hardBreak,
    TResult? Function(MdTaskStateDto state)? taskMarker,
  }) {
    return taskMarker?.call(state);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String text)? text,
    TResult Function(MdInlineChildrenDto children)? emphasis,
    TResult Function(MdInlineChildrenDto children)? strong,
    TResult Function(MdInlineChildrenDto children)? strikethrough,
    TResult Function(String code)? code,
    TResult Function(String url, String? title, MdInlineChildrenDto children)?
        link,
    TResult Function(String url, String alt)? image,
    TResult Function()? softBreak,
    TResult Function()? hardBreak,
    TResult Function(MdTaskStateDto state)? taskMarker,
    required TResult orElse(),
  }) {
    if (taskMarker != null) {
      return taskMarker(state);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdInlineDto_Text value) text,
    required TResult Function(MdInlineDto_Emphasis value) emphasis,
    required TResult Function(MdInlineDto_Strong value) strong,
    required TResult Function(MdInlineDto_Strikethrough value) strikethrough,
    required TResult Function(MdInlineDto_Code value) code,
    required TResult Function(MdInlineDto_Link value) link,
    required TResult Function(MdInlineDto_Image value) image,
    required TResult Function(MdInlineDto_SoftBreak value) softBreak,
    required TResult Function(MdInlineDto_HardBreak value) hardBreak,
    required TResult Function(MdInlineDto_TaskMarker value) taskMarker,
  }) {
    return taskMarker(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdInlineDto_Text value)? text,
    TResult? Function(MdInlineDto_Emphasis value)? emphasis,
    TResult? Function(MdInlineDto_Strong value)? strong,
    TResult? Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult? Function(MdInlineDto_Code value)? code,
    TResult? Function(MdInlineDto_Link value)? link,
    TResult? Function(MdInlineDto_Image value)? image,
    TResult? Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult? Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult? Function(MdInlineDto_TaskMarker value)? taskMarker,
  }) {
    return taskMarker?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdInlineDto_Text value)? text,
    TResult Function(MdInlineDto_Emphasis value)? emphasis,
    TResult Function(MdInlineDto_Strong value)? strong,
    TResult Function(MdInlineDto_Strikethrough value)? strikethrough,
    TResult Function(MdInlineDto_Code value)? code,
    TResult Function(MdInlineDto_Link value)? link,
    TResult Function(MdInlineDto_Image value)? image,
    TResult Function(MdInlineDto_SoftBreak value)? softBreak,
    TResult Function(MdInlineDto_HardBreak value)? hardBreak,
    TResult Function(MdInlineDto_TaskMarker value)? taskMarker,
    required TResult orElse(),
  }) {
    if (taskMarker != null) {
      return taskMarker(this);
    }
    return orElse();
  }
}

abstract class MdInlineDto_TaskMarker extends MdInlineDto {
  const factory MdInlineDto_TaskMarker({required final MdTaskStateDto state}) =
      _$MdInlineDto_TaskMarkerImpl;
  const MdInlineDto_TaskMarker._() : super._();

  /// Checkbox state.
  MdTaskStateDto get state;

  /// Create a copy of MdInlineDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$MdInlineDto_TaskMarkerImplCopyWith<_$MdInlineDto_TaskMarkerImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
mixin _$MdListKindDto {
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function() bulleted,
    required TResult Function(BigInt start) numbered,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function()? bulleted,
    TResult? Function(BigInt start)? numbered,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function()? bulleted,
    TResult Function(BigInt start)? numbered,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdListKindDto_Bulleted value) bulleted,
    required TResult Function(MdListKindDto_Numbered value) numbered,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdListKindDto_Bulleted value)? bulleted,
    TResult? Function(MdListKindDto_Numbered value)? numbered,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdListKindDto_Bulleted value)? bulleted,
    TResult Function(MdListKindDto_Numbered value)? numbered,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class $MdListKindDtoCopyWith<$Res> {
  factory $MdListKindDtoCopyWith(
          MdListKindDto value, $Res Function(MdListKindDto) then) =
      _$MdListKindDtoCopyWithImpl<$Res, MdListKindDto>;
}

/// @nodoc
class _$MdListKindDtoCopyWithImpl<$Res, $Val extends MdListKindDto>
    implements $MdListKindDtoCopyWith<$Res> {
  _$MdListKindDtoCopyWithImpl(this._value, this._then);

  // ignore: unused_field
  final $Val _value;
  // ignore: unused_field
  final $Res Function($Val) _then;

  /// Create a copy of MdListKindDto
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc
abstract class _$$MdListKindDto_BulletedImplCopyWith<$Res> {
  factory _$$MdListKindDto_BulletedImplCopyWith(
          _$MdListKindDto_BulletedImpl value,
          $Res Function(_$MdListKindDto_BulletedImpl) then) =
      __$$MdListKindDto_BulletedImplCopyWithImpl<$Res>;
}

/// @nodoc
class __$$MdListKindDto_BulletedImplCopyWithImpl<$Res>
    extends _$MdListKindDtoCopyWithImpl<$Res, _$MdListKindDto_BulletedImpl>
    implements _$$MdListKindDto_BulletedImplCopyWith<$Res> {
  __$$MdListKindDto_BulletedImplCopyWithImpl(
      _$MdListKindDto_BulletedImpl _value,
      $Res Function(_$MdListKindDto_BulletedImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdListKindDto
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc

class _$MdListKindDto_BulletedImpl extends MdListKindDto_Bulleted {
  const _$MdListKindDto_BulletedImpl() : super._();

  @override
  String toString() {
    return 'MdListKindDto.bulleted()';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdListKindDto_BulletedImpl);
  }

  @override
  int get hashCode => runtimeType.hashCode;

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function() bulleted,
    required TResult Function(BigInt start) numbered,
  }) {
    return bulleted();
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function()? bulleted,
    TResult? Function(BigInt start)? numbered,
  }) {
    return bulleted?.call();
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function()? bulleted,
    TResult Function(BigInt start)? numbered,
    required TResult orElse(),
  }) {
    if (bulleted != null) {
      return bulleted();
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdListKindDto_Bulleted value) bulleted,
    required TResult Function(MdListKindDto_Numbered value) numbered,
  }) {
    return bulleted(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdListKindDto_Bulleted value)? bulleted,
    TResult? Function(MdListKindDto_Numbered value)? numbered,
  }) {
    return bulleted?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdListKindDto_Bulleted value)? bulleted,
    TResult Function(MdListKindDto_Numbered value)? numbered,
    required TResult orElse(),
  }) {
    if (bulleted != null) {
      return bulleted(this);
    }
    return orElse();
  }
}

abstract class MdListKindDto_Bulleted extends MdListKindDto {
  const factory MdListKindDto_Bulleted() = _$MdListKindDto_BulletedImpl;
  const MdListKindDto_Bulleted._() : super._();
}

/// @nodoc
abstract class _$$MdListKindDto_NumberedImplCopyWith<$Res> {
  factory _$$MdListKindDto_NumberedImplCopyWith(
          _$MdListKindDto_NumberedImpl value,
          $Res Function(_$MdListKindDto_NumberedImpl) then) =
      __$$MdListKindDto_NumberedImplCopyWithImpl<$Res>;
  @useResult
  $Res call({BigInt start});
}

/// @nodoc
class __$$MdListKindDto_NumberedImplCopyWithImpl<$Res>
    extends _$MdListKindDtoCopyWithImpl<$Res, _$MdListKindDto_NumberedImpl>
    implements _$$MdListKindDto_NumberedImplCopyWith<$Res> {
  __$$MdListKindDto_NumberedImplCopyWithImpl(
      _$MdListKindDto_NumberedImpl _value,
      $Res Function(_$MdListKindDto_NumberedImpl) _then)
      : super(_value, _then);

  /// Create a copy of MdListKindDto
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? start = null,
  }) {
    return _then(_$MdListKindDto_NumberedImpl(
      start: null == start
          ? _value.start
          : start // ignore: cast_nullable_to_non_nullable
              as BigInt,
    ));
  }
}

/// @nodoc

class _$MdListKindDto_NumberedImpl extends MdListKindDto_Numbered {
  const _$MdListKindDto_NumberedImpl({required this.start}) : super._();

  /// The number of the first item.
  @override
  final BigInt start;

  @override
  String toString() {
    return 'MdListKindDto.numbered(start: $start)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$MdListKindDto_NumberedImpl &&
            (identical(other.start, start) || other.start == start));
  }

  @override
  int get hashCode => Object.hash(runtimeType, start);

  /// Create a copy of MdListKindDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$MdListKindDto_NumberedImplCopyWith<_$MdListKindDto_NumberedImpl>
      get copyWith => __$$MdListKindDto_NumberedImplCopyWithImpl<
          _$MdListKindDto_NumberedImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function() bulleted,
    required TResult Function(BigInt start) numbered,
  }) {
    return numbered(start);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function()? bulleted,
    TResult? Function(BigInt start)? numbered,
  }) {
    return numbered?.call(start);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function()? bulleted,
    TResult Function(BigInt start)? numbered,
    required TResult orElse(),
  }) {
    if (numbered != null) {
      return numbered(start);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(MdListKindDto_Bulleted value) bulleted,
    required TResult Function(MdListKindDto_Numbered value) numbered,
  }) {
    return numbered(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(MdListKindDto_Bulleted value)? bulleted,
    TResult? Function(MdListKindDto_Numbered value)? numbered,
  }) {
    return numbered?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(MdListKindDto_Bulleted value)? bulleted,
    TResult Function(MdListKindDto_Numbered value)? numbered,
    required TResult orElse(),
  }) {
    if (numbered != null) {
      return numbered(this);
    }
    return orElse();
  }
}

abstract class MdListKindDto_Numbered extends MdListKindDto {
  const factory MdListKindDto_Numbered({required final BigInt start}) =
      _$MdListKindDto_NumberedImpl;
  const MdListKindDto_Numbered._() : super._();

  /// The number of the first item.
  BigInt get start;

  /// Create a copy of MdListKindDto
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$MdListKindDto_NumberedImplCopyWith<_$MdListKindDto_NumberedImpl>
      get copyWith => throw _privateConstructorUsedError;
}
