import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/utils/formatting_utils.dart';
import '../../../../core/widgets/model_fit_face_badge.dart';
import '../../../../rust/api/catalogue.dart' show ModelFitVerdict;
import '../../../../rust/api/dto.dart';
import '../../domain/checkpoint_format_kind.dart';
import '../../models/model_item.dart';
import '../../models/model_storage_fit.dart';
import '../../providers/hf_browser_download_notifier.dart'
    show HfRepoDownloadEntry;
import '../hub_explorer_panel.dart' show HubExplorerPanel;
import '../model_info_sheet.dart' show ModelDetailedInfoData, ModelInfoSheet;
import 'model_family_logo_svg.dart';
import 'onboarding_svg_icons.dart';

export '../model_info_sheet.dart'
    show ModelDetailedInfoData, ModelInfoSheet, ModelShardFileDescriptor;

part 'hub_model_card_actions.dart';

/// Strongly-typed capability symbol and badge descriptor for Hugging Face Hub and Catalogue models (`L165.F.1`).
enum HubModelCapabilityBadge {
  visionMultimodal(
    slug: 'vision',
    shortLabel: 'Vision',
    fullLabel: 'Vision / Multimodal',
    icon: Icons.visibility_outlined,
    glyph: OnboardingSvgGlyph.visionEye,
  ),
  thinkingReasoning(
    slug: 'thinking',
    shortLabel: 'Thinking',
    fullLabel: 'Thinking / Reasoning',
    icon: Icons.psychology_outlined,
    glyph: OnboardingSvgGlyph.reasoningSpark,
  ),
  toolCalling(
    slug: 'tools',
    shortLabel: 'Tools',
    fullLabel: 'Tool Calling',
    icon: Icons.build_circle_outlined,
    glyph: OnboardingSvgGlyph.slidersTune,
  ),
  code(
    slug: 'code',
    shortLabel: 'Code',
    fullLabel: 'Code Generation',
    icon: Icons.code_rounded,
    glyph: OnboardingSvgGlyph.codeBrackets,
  ),
  moe(
    slug: 'moe',
    shortLabel: 'MoE',
    fullLabel: 'Mixture of Experts (MoE)',
    icon: Icons.account_tree_outlined,
    glyph: OnboardingSvgGlyph.moeRouter,
  ),
  fastCompact(
    slug: 'fast',
    shortLabel: 'Fast',
    fullLabel: 'Fast / Compact',
    icon: Icons.bolt_rounded,
    glyph: OnboardingSvgGlyph.bolt,
  ),
  audio(
    slug: 'audio',
    shortLabel: 'Audio',
    fullLabel: 'Audio / Speech',
    icon: Icons.graphic_eq_rounded,
    glyph: OnboardingSvgGlyph.audioWave,
  );

  const HubModelCapabilityBadge({
    required this.slug,
    required this.shortLabel,
    required this.fullLabel,
    required this.icon,
    required this.glyph,
  });

  final String slug;
  final String shortLabel;
  final String fullLabel;
  final IconData icon;
  final OnboardingSvgGlyph glyph;

  static const int _kFastParamCountUpperBound = 2500000000;
  static const double _kFastBillionsUpperBound = 2.5;
  static const int _kFastDiskBytesUpperBound = 2000000000;

  static const Set<String> _kSpeechOnlyPipelineTags = <String>{
    'automatic-speech-recognition',
    'text-to-speech',
    'audio-classification',
    'audio-to-audio',
  };

  static const Set<String> _kVisionPipelineTags = <String>{
    'image-text-to-text',
    'video-text-to-text',
    'visual-question-answering',
    'any-to-any',
  };

  static const Set<String> _kVisionTags = <String>{
    'vision',
    'vl',
    'vlm',
    'multimodal',
    'image-text-to-text',
    'video-text-to-text',
    'any-to-any',
  };

  static const Set<String> _kThinkingTags = <String>{
    'thinking',
    'reasoning',
    'chain-of-thought',
  };

  static const Set<String> _kToolTags = <String>{
    'tools',
    'tool',
    'tool-use',
    'function-calling',
    'agent',
    'instruct',
  };

  static const Set<String> _kCodeTags = <String>{
    'code',
    'coder',
    'coding',
    'code-generation',
  };

  static const Set<String> _kFastTags = <String>{
    'fast',
    'compact',
    'nano',
    'mini',
    'tiny',
    'flash',
    'smol',
  };

  static const Set<String> _kAudioPipelineTags = <String>{
    'audio-text-to-text',
    'automatic-speech-recognition',
    'text-to-speech',
    'any-to-any',
  };

  static const Set<String> _kAudioTags = <String>{
    'audio',
    'speech',
    'omni',
    'any-to-any',
  };

  static final RegExp _kWordCodePattern = RegExp(
    r'(?:^|[/\-_\s.(])(code|coder|coding)(?=$|[/\-_\s.),])',
    caseSensitive: false,
  );
  static final RegExp _kWordVisionPattern = RegExp(
    r'(?:^|[/\-_\s.(])(vision|vl|vlm|multimodal)(?=$|[/\-_\s.),])',
    caseSensitive: false,
  );
  static final RegExp _kWordThinkingPattern = RegExp(
    r'(?:^|[/\-_\s.(])(thinking|reasoning)(?=$|[/\-_\s.),])',
    caseSensitive: false,
  );
  static final RegExp _kWordFastPattern = RegExp(
    r'(?:^|[/\-_\s.(])(fast|compact|nano|mini|tiny|flash)(?=$|[/\-_\s.),])',
    caseSensitive: false,
  );

  /// Resolves all supported [HubModelCapabilityBadge]s for a [HubModelSummaryDto] (`L165.F.1`)
  /// strictly from structural metadata flags, pipeline/capability tags, and numeric sizing.
  static List<HubModelCapabilityBadge> resolveForHubModel(
    HubModelSummaryDto item, {
    ModelItem? localItem,
  }) {
    final Set<String> normalizedTags = item.tags
        .map((String t) => t.trim().toLowerCase())
        .where((String t) => t.isNotEmpty)
        .toSet();
    final String pipeline = (item.pipelineTag ?? '').trim().toLowerCase();
    final String descriptorText = '${item.repoId} ${item.modelName}';
    final CheckpointFormatKind format = CheckpointFormatKind.detect(
      repoId: item.repoId,
      localPath: localItem?.localPath,
      compatibilityText:
          '${item.compatibilityBadge} ${item.compatibilityDetail}',
      quantHint: item.quantizationHint,
      tags: item.tags,
    );
    bool hasAnyTag(Set<String> candidates) =>
        candidates.any(normalizedTags.contains);

    final List<HubModelCapabilityBadge> badges = <HubModelCapabilityBadge>[];

    if (item.supportsVision ||
        item.supportsVideo ||
        (localItem?.supportsVision ?? false) ||
        _kVisionPipelineTags.contains(pipeline) ||
        hasAnyTag(_kVisionTags) ||
        _kWordVisionPattern.hasMatch(descriptorText)) {
      badges.add(HubModelCapabilityBadge.visionMultimodal);
    }

    final bool isSpeechOnly = _kSpeechOnlyPipelineTags.contains(pipeline) ||
        hasAnyTag(_kSpeechOnlyPipelineTags);

    if (!isSpeechOnly &&
        (item.supportsThinking ||
            (localItem?.capabilities.supportsThinking ?? false) ||
            hasAnyTag(_kThinkingTags) ||
            _kWordThinkingPattern.hasMatch(descriptorText))) {
      badges.add(HubModelCapabilityBadge.thinkingReasoning);
    }

    if (!isSpeechOnly &&
        (item.supportsTools ||
            (localItem?.capabilities.supportsTools ?? false) ||
            hasAnyTag(_kToolTags))) {
      badges.add(HubModelCapabilityBadge.toolCalling);
    }

    if (hasAnyTag(_kCodeTags) || _kWordCodePattern.hasMatch(descriptorText)) {
      badges.add(HubModelCapabilityBadge.code);
    }

    if (StructuralModelMetadataParser.hasMoeStructure(
      text: '$descriptorText ${item.compatibilityBadge}',
      tags: item.tags,
      architecture: localItem?.architecture,
      format: format,
    )) {
      badges.add(HubModelCapabilityBadge.moe);
    }

    final int diskBytes = item.estimatedDiskBytes?.toInt() ?? 0;
    final int? params = item.parameterCount;
    final double? parsedBillions =
        StructuralModelMetadataParser.extractBillionParameters(
      '$descriptorText ${item.formattedParams}',
    );
    if ((params != null &&
            params > 0 &&
            params <= _kFastParamCountUpperBound) ||
        (parsedBillions != null &&
            parsedBillions > 0 &&
            parsedBillions <= _kFastBillionsUpperBound) ||
        (diskBytes > 0 && diskBytes <= _kFastDiskBytesUpperBound) ||
        hasAnyTag(_kFastTags) ||
        _kWordFastPattern.hasMatch(descriptorText)) {
      badges.add(HubModelCapabilityBadge.fastCompact);
    }

    if (item.supportsAudio ||
        (localItem?.supportsAudio ?? false) ||
        _kAudioPipelineTags.contains(pipeline) ||
        hasAnyTag(_kAudioTags)) {
      badges.add(HubModelCapabilityBadge.audio);
    }

    return badges;
  }

  /// Resolves all supported [HubModelCapabilityBadge]s for a catalogue [ModelItem] (`L165.F.1`)
  /// strictly from structural capability flags, format metadata, and numeric sizing.
  static List<HubModelCapabilityBadge> resolveForCatalogueModel(
    ModelItem model,
  ) {
    final String descriptorText =
        '${model.id} ${model.name} ${model.hubRepo ?? ""} ${model.architecture ?? ""} ${model.description}';
    final CheckpointFormatKind format =
        model.isCloudApiModel || model.isOsSystemModel
            ? CheckpointFormatKind.unknown
            : CheckpointFormatKind.detect(
                repoId: '${model.hubRepo ?? model.id} ${model.name}',
                localPath: model.localPath ?? model.id,
                compatibilityText: model.description,
                quantHint: model.quantizationLabel,
              );
    final List<HubModelCapabilityBadge> badges = <HubModelCapabilityBadge>[];
    if (model.capabilities.supportsVision ||
        _kWordVisionPattern.hasMatch(descriptorText)) {
      badges.add(HubModelCapabilityBadge.visionMultimodal);
    }
    if (model.capabilities.supportsThinking ||
        _kWordThinkingPattern.hasMatch(descriptorText)) {
      badges.add(HubModelCapabilityBadge.thinkingReasoning);
    }
    if (model.capabilities.supportsTools) {
      badges.add(HubModelCapabilityBadge.toolCalling);
    }
    if (_kWordCodePattern.hasMatch(descriptorText)) {
      badges.add(HubModelCapabilityBadge.code);
    }
    if (StructuralModelMetadataParser.hasMoeStructure(
      text: descriptorText,
      architecture: model.architecture,
      format: format,
    )) {
      badges.add(HubModelCapabilityBadge.moe);
    }
    final double? parsedBillions =
        StructuralModelMetadataParser.extractBillionParameters(
      '${model.sizeTag} ${model.name} ${model.id} ${model.hubRepo ?? ""}',
    );
    if ((model.sizeBytes > 0 && model.sizeBytes <= _kFastDiskBytesUpperBound) ||
        (parsedBillions != null &&
            parsedBillions > 0 &&
            parsedBillions <= _kFastBillionsUpperBound) ||
        model.isOsSystemModel ||
        _kWordFastPattern.hasMatch(descriptorText)) {
      badges.add(HubModelCapabilityBadge.fastCompact);
    }
    if (model.capabilities.supportsAudio) {
      badges.add(HubModelCapabilityBadge.audio);
    }
    return badges;
  }
}

/// Compact, borderless card displaying a single [HubModelSummaryDto] from Hugging Face Hub (`L98.D.1`, `L165.F.1`).
class HubModelCard extends StatelessWidget {
  static const String httpsRequiredDownloadTooltip =
      'HTTPS required for browser downloads';
  static const String cancelDownloadTooltip = 'Cancel download';
  static const String unsupportedModelTooltip = 'Unsupported checkpoint format';

  const HubModelCard({
    required this.item,
    required this.onActionPressed,
    this.onInfoPressed,
    this.onCancelDownload,
    this.localItem,
    this.browserDownloadEntry,
    this.isPickerMode = false,
    this.isSelectedInPicker = false,
    this.isDownloadAllowed = true,
    this.storageFit,
    this.onFreeSpacePressed,
    super.key,
  });

  final HubModelSummaryDto item;
  final ModelItem? localItem;
  final HfRepoDownloadEntry? browserDownloadEntry;
  final bool isPickerMode;
  final bool isSelectedInPicker;
  final bool isDownloadAllowed;
  final VoidCallback? onActionPressed;
  final VoidCallback? onInfoPressed;
  final VoidCallback? onCancelDownload;
  final ModelStorageFit? storageFit;
  final VoidCallback? onFreeSpacePressed;

  static const double _compactStackedActionBreakpoint = 380.0;
  static const double _expandedStackedActionBreakpoint = 430.0;
  static const double _paramBadgeMaxWidth = 112.0;
  static const String _tagContextLen = 'context_len:';
  static const String _tagModelType = 'model_type:';
  static const String _tagCardSummary = 'card_summary:';
  static const String _agePrefixUpdated = 'Updated ';
  static const String _ageSuffixAgo = ' ago';
  static const String _metaSeparator = ' · ';
  static final RegExp _rawIsoDatePattern = RegExp(r'^\d{4}-\d{2}-\d{2}');
  static final RegExp _digitsOnlyPattern = RegExp(r'^\d+$');
  static final RegExp _alphaNumericBoundaryPattern =
      RegExp(r'^([a-zA-Z]+)(\d+[a-zA-Z]*)$');
  static final RegExp _versionShortPattern =
      RegExp(r'^v\d+$', caseSensitive: false);

  static const Map<String, String> _archTokenLabels = <String, String>{
    'qwen': 'Qwen',
    'gemma': 'Gemma',
    'llama': 'Llama',
    'deepseek': 'DeepSeek',
    'minicpm': 'MiniCPM',
    'mistral': 'Mistral',
    'mixtral': 'Mixtral',
    'glm': 'GLM',
    'phi': 'Phi',
    'gpt': 'GPT',
    'oss': 'OSS',
    'lfm': 'LFM',
    'moe': 'MoE',
    'vl': 'VL',
    'vlm': 'VLM',
    'omni': 'Omni',
    'asr': 'ASR',
    'tts': 'TTS',
    'ocr': 'OCR',
    'llm': 'LLM',
    'edge0': 'Edge0',
    'gigachat': 'GigaChat',
    'internvl': 'InternVL',
    'internlm': 'InternLM',
    'nemotron': 'Nemotron',
    'olmo': 'OLMo',
    'olmoe': 'OLMoE',
    'bailing': 'Bailing',
    'granite': 'Granite',
    'command': 'Command',
    'cohere': 'Cohere',
    'starcoder': 'StarCoder',
    'codellama': 'CodeLlama',
    'smollm': 'SmolLM',
    'mamba': 'Mamba',
    'jamba': 'Jamba',
    'whisper': 'Whisper',
    'voxtral': 'Voxtral',
    'text': 'Text',
    'chat': 'Chat',
    'vision': 'Vision',
    'audio': 'Audio',
    'hybrid': 'Hybrid',
    'next': 'Next',
    'for': 'For',
    'conditional': 'Conditional',
    'generation': 'Generation',
  };

  /// Humanizes raw Hugging Face `model_type` slugs (`qwen3_5_moe` -> `Qwen 3.5 MoE`,
  /// `qwen2_5_omni` -> `Qwen 2.5 Omni`, `gemma3_text` -> `Gemma 3 Text`).
  static String formatArchitectureLabel(String raw) {
    final String trimmed = raw.trim();
    if (trimmed.isEmpty) return '';
    final List<String> rawTokens = trimmed
        .split(RegExp(r'[_\-\s]+'))
        .where((String t) => t.isNotEmpty)
        .toList(growable: false);
    if (rawTokens.isEmpty) return trimmed;
    final List<String> splitTokens = <String>[];
    for (final String token in rawTokens) {
      final String lower = token.toLowerCase();
      if (_archTokenLabels.containsKey(lower) ||
          _versionShortPattern.hasMatch(token)) {
        splitTokens.add(lower);
        continue;
      }
      final RegExpMatch? match = _alphaNumericBoundaryPattern.firstMatch(token);
      if (match != null) {
        splitTokens.add(match.group(1)!.toLowerCase());
        splitTokens.add(match.group(2)!.toLowerCase());
      } else {
        splitTokens.add(lower);
      }
    }
    final List<String> mergedTokens = <String>[];
    for (int i = 0; i < splitTokens.length; i++) {
      final String current = splitTokens[i];
      if (_digitsOnlyPattern.hasMatch(current) &&
          i + 1 < splitTokens.length &&
          _digitsOnlyPattern.hasMatch(splitTokens[i + 1])) {
        mergedTokens.add('$current.${splitTokens[i + 1]}');
        i++;
      } else {
        mergedTokens.add(current);
      }
    }
    return mergedTokens.map((String t) {
      final String? known = _archTokenLabels[t];
      if (known != null) return known;
      if (_versionShortPattern.hasMatch(t)) return t.toUpperCase();
      if (t.length == 1) return t.toUpperCase();
      return '${t[0].toUpperCase()}${t.substring(1)}';
    }).join(' ');
  }

  static String? _normalizeCompactAge(String? rawAge) {
    if (rawAge == null) return null;
    final String stripped = rawAge
        .replaceFirst(_agePrefixUpdated, '')
        .replaceFirst(_ageSuffixAgo, '')
        .trim();
    if (stripped.isEmpty || _rawIsoDatePattern.hasMatch(stripped)) {
      return null;
    }
    return stripped;
  }

  static String? _extractPrefixedTag(List<String> tags, String prefix) {
    for (final String tag in tags) {
      if (tag.startsWith(prefix)) {
        final String v = tag.substring(prefix.length).trim();
        if (v.isNotEmpty) return v;
      }
    }
    return null;
  }

  static String? _formatContextTag(List<String> tags) {
    final String? raw = _extractPrefixedTag(tags, _tagContextLen);
    if (raw == null) return null;
    final int? tokens = int.tryParse(raw);
    if (tokens == null || tokens < 256) return null;
    if (tokens >= 1048576 && tokens % 1048576 == 0) {
      return '${tokens ~/ 1048576}M ctx';
    }
    if (tokens >= 1000000 && tokens % 1000000 == 0) {
      return '${tokens ~/ 1000000}M ctx';
    }
    if (tokens >= 1024 && tokens % 1024 == 0) {
      return '${tokens ~/ 1024}K ctx';
    }
    if (tokens >= 1000) {
      return '${tokens ~/ 1000}K ctx';
    }
    return '$tokens ctx';
  }

  String _formatMetadataPrefix(String diskLabel, bool isCompact) {
    final String rawAuthor = item.author.trim().isNotEmpty
        ? item.author.trim()
        : item.repoId.split('/').first;
    final String author =
        isCompact && rawAuthor == 'mlx-community' ? 'mlx' : rawAuthor;
    final String? ctxLabel = _formatContextTag(item.tags);
    final String? rawArch = _extractPrefixedTag(item.tags, _tagModelType);
    final String? arch =
        rawArch != null ? formatArchitectureLabel(rawArch) : null;
    final String? updatedAge = ModelDetailedInfoData.extractUpdatedAgeLabel(
      item.lastModified,
      item.createdAt,
      item.tags,
    );
    final String? compactAge = _normalizeCompactAge(updatedAge);
    final String? dtypes = ModelDetailedInfoData.extractTensorDtypes(item.tags);
    final String? quant = item.quantizationHint?.trim();
    final String? precisionLabel =
        (quant != null && quant.isNotEmpty) ? quant : dtypes;
    final String? license = ModelDetailedInfoData.extractLicense(item.tags);
    final List<String> parts = <String>[
      author,
      if (precisionLabel != null && precisionLabel.isNotEmpty) precisionLabel,
      if (diskLabel.isNotEmpty) diskLabel,
      if (ctxLabel != null) ctxLabel,
      if (!isCompact && arch != null && arch.isNotEmpty) arch,
      if (!isCompact && license != null) license,
      if (compactAge != null && compactAge.isNotEmpty) compactAge,
    ];
    return parts.join(' · ');
  }

  Widget _buildSubtitleRow(
    ThemeData theme,
    String diskLabel, {
    required bool isCompact,
  }) {
    final Color metaColor =
        theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.88);
    final TextStyle? metaStyle = theme.textTheme.labelSmall?.copyWith(
      fontSize: 10.5,
      fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
      color: metaColor,
    );
    final String prefix = _formatMetadataPrefix(diskLabel, isCompact);
    final String dlCount = HubExplorerPanel.formatCompactCount(item.downloads);
    final bool showLikes = !isCompact && item.likes > BigInt.zero;
    final String likesCount = HubExplorerPanel.formatCompactCount(item.likes);

    return Row(
      children: <Widget>[
        Flexible(
          child: Text(
            prefix,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: metaStyle,
          ),
        ),
        if (prefix.isNotEmpty) Text(_metaSeparator, style: metaStyle),
        OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.download,
          fallbackIcon: Icons.download_outlined,
          size: 10.5,
          color: metaColor,
        ),
        const SizedBox(width: 2.5),
        Text(dlCount, style: metaStyle),
        if (showLikes) ...<Widget>[
          Text(_metaSeparator, style: metaStyle),
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.heart,
            fallbackIcon: Icons.favorite_border_rounded,
            size: 10.5,
            color: metaColor,
          ),
          const SizedBox(width: 2.5),
          Text(likesCount, style: metaStyle),
        ],
      ],
    );
  }

  void _openInfoSheet(BuildContext context) {
    if (onInfoPressed != null) {
      onInfoPressed!();
      return;
    }
    ModelInfoSheet.showForHubModel(
      context,
      item: item,
      localItem: localItem,
      browserDownloadEntry: browserDownloadEntry,
      isPickerMode: isPickerMode,
      isSelectedInPicker: isSelectedInPicker,
      storageFit: storageFit,
      onFreeSpace: onFreeSpacePressed,
      onActionPressed:
          (item.compatibilityKind == FlmCompatibilityKindDto.unsupported ||
                  !isDownloadAllowed)
              ? null
              : onActionPressed,
    );
  }

  Widget _buildActionControl(
    ThemeData theme,
    bool isDownloading,
    bool isReady,
  ) =>
      _buildActionControlImpl(theme, isDownloading, isReady);

  ({ModelFitSummaryKind kind, String tooltip})? _resolveCardFitIndicator(
    String diskLabel,
  ) {
    final String rawBadge = item.deviceFitBadge.trim().isNotEmpty
        ? item.deviceFitBadge.trim()
        : item.fitness.badgeLabel.trim();
    if (rawBadge.isNotEmpty) {
      final ModelFitSummaryKind? kind = ModelFitSummaryKind.tryResolveFromBadge(
        rawBadge,
        diskLabel: diskLabel,
      );
      if (kind != null) {
        return (
          kind: kind,
          tooltip: ModelFitSummaryKind.sanitizeDeviceFitBadge(rawBadge),
        );
      }
    }
    if (item.fitness.availableBudgetBytes > BigInt.zero &&
        item.fitness.totalPlannedBytes > BigInt.zero) {
      final ModelFitSummaryKind kind = switch (item.fitness.verdict) {
        ModelFitVerdict.fit => ModelFitSummaryKind.fitsRam,
        ModelFitVerdict.tight => ModelFitSummaryKind.tightFit,
        ModelFitVerdict.oom => ModelFitSummaryKind.exceedsRam,
      };
      return (kind: kind, tooltip: kind.tier.tooltipLabel);
    }
    return null;
  }

  Widget _buildFitBadge(
    ThemeData theme,
    ({ModelFitSummaryKind kind, String tooltip}) indicator,
  ) {
    final ModelFitFaceTier tier = indicator.kind.tier;
    final bool isElevated = tier != ModelFitFaceTier.fit;
    final Color accent = tier.resolveColor(theme.brightness);
    final Color foreground =
        isElevated ? accent : theme.colorScheme.onSurfaceVariant;
    final Color background = isElevated
        ? accent.withValues(alpha: 0.14)
        : theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.70);

    return Tooltip(
      message: indicator.tooltip,
      child: Container(
        key: Key('hub_fit_badge_${item.repoId}'),
        padding: const EdgeInsets.symmetric(
          horizontal: 5.0,
          vertical: 1.5,
        ),
        decoration: BoxDecoration(
          color: background,
          borderRadius: BorderRadius.circular(
            LayoutConstants.radiusPill,
          ),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            ModelFitFaceBadge(
              tier: tier,
              size: 10.5,
              color: foreground,
              semanticLabel: '',
            ),
            const SizedBox(width: 3.0),
            Text(
              indicator.kind.compactLabel,
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: 9.5,
                fontWeight: FontWeight.w600,
                color: foreground,
              ),
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isDownloading = (localItem != null &&
            (localItem!.isDownloading || localItem!.isRepacking)) ||
        (browserDownloadEntry?.isDownloading ?? false);
    final bool isReady = (localItem != null && localItem!.isReady) ||
        (browserDownloadEntry?.isVerified ?? false);
    final int diskBytes = item.estimatedDiskBytes?.toInt() ?? 0;
    final String diskLabel =
        diskBytes > 0 ? FormattingUtils.formatBytes(diskBytes) : '';
    final ({ModelFitSummaryKind kind, String tooltip})? fitIndicator =
        _resolveCardFitIndicator(diskLabel);
    final String? cardSummary = _extractPrefixedTag(item.tags, _tagCardSummary);
    final bool isWide = MediaQuery.sizeOf(context).width >= 440.0;
    final List<HubModelCapabilityBadge> badges =
        HubModelCapabilityBadge.resolveForHubModel(item, localItem: localItem);
    final CheckpointFormatKind checkpointFormat = CheckpointFormatKind.detect(
      repoId: item.repoId,
      localPath: localItem?.localPath,
      compatibilityText:
          '${item.compatibilityBadge} ${item.compatibilityDetail}',
      quantHint: item.quantizationHint,
      tags: item.tags,
    );
    final bool showFormatBadge =
        checkpointFormat == CheckpointFormatKind.strataPack ||
            checkpointFormat == CheckpointFormatKind.gguf;
    final String rawParams = item.formattedParams.trim();
    final String resolvedParamsLabel =
        rawParams.isNotEmpty && rawParams.toLowerCase() != 'unknown'
            ? rawParams
            : (StructuralModelMetadataParser.extractParameterCountLabel(
                  '${item.repoId} ${item.modelName}',
                  parameterCount: item.parameterCount,
                ) ??
                '');

    final Widget identityContent = InkWell(
      key: Key('hub_model_card_tap_${item.repoId}'),
      borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      onTap: () => _openInfoSheet(context),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.center,
        children: <Widget>[
          ModelFamilyLogoSvg(
            repoId: item.repoId,
            modelName: item.modelName,
            author: item.author,
            architecture: _extractPrefixedTag(item.tags, _tagModelType),
            size: 38.0,
            highlighted: isSelectedInPicker || isReady,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall + 2.0),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Row(
                  children: <Widget>[
                    Flexible(
                      child: Text(
                        item.modelName,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.bodyMedium?.copyWith(
                          fontSize: 13.0,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                    if (item.isPinnedOfficial) ...<Widget>[
                      const SizedBox(width: 4.0),
                      OnboardingSvgIcon(
                        glyph: OnboardingSvgGlyph.recommendedStar,
                        size: 12.0,
                        color: (isSelectedInPicker || isReady)
                            ? theme.colorScheme.primary
                            : theme.colorScheme.onSurfaceVariant,
                        isHighlighted: isSelectedInPicker || isReady,
                      ),
                    ],
                    if (resolvedParamsLabel.isNotEmpty) ...<Widget>[
                      const SizedBox(width: 6.0),
                      ConstrainedBox(
                        constraints: const BoxConstraints(
                          maxWidth: _paramBadgeMaxWidth,
                        ),
                        child: Container(
                          key: Key('hub_param_badge_${item.repoId}'),
                          padding: const EdgeInsets.symmetric(
                            horizontal: 6.0,
                            vertical: 1.5,
                          ),
                          decoration: BoxDecoration(
                            color: (isSelectedInPicker || isReady)
                                ? ThemeConstants.primarySeedColor
                                    .withValues(alpha: 0.16)
                                : theme.colorScheme.surfaceContainerHighest
                                    .withValues(alpha: 0.70),
                            borderRadius: BorderRadius.circular(
                              LayoutConstants.radiusPill,
                            ),
                          ),
                          child: Text(
                            () {
                              final String? activeMoe =
                                  ModelDetailedInfoData.extractActiveMoeParams(
                                item.repoId,
                                item.tags,
                              );
                              if (activeMoe != null &&
                                  !resolvedParamsLabel.contains(activeMoe)) {
                                return '$resolvedParamsLabel · $activeMoe';
                              }
                              return resolvedParamsLabel;
                            }(),
                            maxLines: 1,
                            softWrap: false,
                            overflow: TextOverflow.ellipsis,
                            style: theme.textTheme.labelSmall?.copyWith(
                              fontSize: 10.0,
                              fontWeight: FontWeight.w700,
                              fontFeatures: const <FontFeature>[
                                FontFeature.tabularFigures(),
                              ],
                              color: (isSelectedInPicker || isReady)
                                  ? theme.colorScheme.primary
                                  : theme.colorScheme.onSurfaceVariant,
                            ),
                          ),
                        ),
                      ),
                    ],
                  ],
                ),
                const SizedBox(height: 2.0),
                _buildSubtitleRow(theme, diskLabel, isCompact: !isWide),
                if (cardSummary != null && cardSummary.isNotEmpty) ...<Widget>[
                  const SizedBox(height: 3.0),
                  Text(
                    cardSummary,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontSize: 11.5,
                      color: theme.colorScheme.onSurfaceVariant
                          .withValues(alpha: 0.80),
                    ),
                  ),
                ],
                if (fitIndicator != null ||
                    badges.isNotEmpty ||
                    showFormatBadge) ...<Widget>[
                  const SizedBox(height: 4.0),
                  Wrap(
                    spacing: 4.0,
                    runSpacing: 3.0,
                    crossAxisAlignment: WrapCrossAlignment.center,
                    children: <Widget>[
                      if (fitIndicator != null)
                        _buildFitBadge(theme, fitIndicator),
                      if (showFormatBadge)
                        Tooltip(
                          message: checkpointFormat.label,
                          child: Container(
                            key: Key(
                              'hub_format_badge_${item.repoId}_${checkpointFormat.slug}',
                            ),
                            padding: const EdgeInsets.symmetric(
                              horizontal: 5.0,
                              vertical: 1.5,
                            ),
                            decoration: BoxDecoration(
                              color: theme.colorScheme.secondaryContainer
                                  .withValues(alpha: 0.65),
                              borderRadius: BorderRadius.circular(
                                LayoutConstants.radiusPill,
                              ),
                            ),
                            child: Text(
                              checkpointFormat.shortBadge,
                              style: theme.textTheme.labelSmall?.copyWith(
                                fontSize: 9.5,
                                fontWeight: FontWeight.w700,
                                color: theme.colorScheme.onSecondaryContainer,
                              ),
                            ),
                          ),
                        ),
                      ...badges.map((HubModelCapabilityBadge b) {
                        return Tooltip(
                          message: b.fullLabel,
                          child: Container(
                            key: Key(
                              'hub_capability_badge_${item.repoId}_${b.slug}',
                            ),
                            padding: const EdgeInsets.symmetric(
                              horizontal: 5.0,
                              vertical: 1.5,
                            ),
                            decoration: BoxDecoration(
                              color: theme.colorScheme.surfaceContainerHighest
                                  .withValues(alpha: 0.70),
                              borderRadius: BorderRadius.circular(
                                LayoutConstants.radiusPill,
                              ),
                            ),
                            child: Row(
                              mainAxisSize: MainAxisSize.min,
                              children: <Widget>[
                                OnboardingSvgIcon(
                                  glyph: b.glyph,
                                  fallbackIcon: b.icon,
                                  size: 11.0,
                                  color: theme.colorScheme.onSurfaceVariant
                                      .withValues(alpha: 0.90),
                                ),
                                const SizedBox(width: 3.0),
                                Text(
                                  b.shortLabel,
                                  style: theme.textTheme.labelSmall?.copyWith(
                                    fontSize: 9.5,
                                    fontWeight: FontWeight.w600,
                                    color: theme.colorScheme.onSurfaceVariant,
                                  ),
                                ),
                              ],
                            ),
                          ),
                        );
                      }),
                    ],
                  ),
                ],
              ],
            ),
          ),
        ],
      ),
    );
    final Widget infoButton = IconButton(
      key: Key('hub_model_info_button_${item.repoId}'),
      style: IconButton.styleFrom(
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        minimumSize: const Size(28.0, 28.0),
        padding: EdgeInsets.zero,
      ),
      tooltip: 'Model Info (${item.modelName})',
      icon: Icon(
        Icons.info_outline_rounded,
        size: 16.0,
        color: theme.colorScheme.onSurfaceVariant,
      ),
      onPressed: () => _openInfoSheet(context),
    );
    final Widget actionControl =
        _buildActionControl(theme, isDownloading, isReady);

    return Container(
      margin: const EdgeInsets.only(bottom: 6.0),
      padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 8.0),
      decoration: BoxDecoration(
        color: (isSelectedInPicker || isReady)
            ? theme.colorScheme.primaryContainer.withValues(alpha: 0.22)
            : theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.55),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints constraints) {
          final double stackedBreakpoint =
              (isDownloading || (storageFit?.isInsufficient ?? false))
                  ? _expandedStackedActionBreakpoint
                  : _compactStackedActionBreakpoint;
          if (constraints.maxWidth < stackedBreakpoint) {
            return Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                identityContent,
                const SizedBox(height: 6.0),
                Row(
                  mainAxisAlignment: MainAxisAlignment.end,
                  children: <Widget>[
                    infoButton,
                    const SizedBox(width: 4.0),
                    actionControl,
                  ],
                ),
              ],
            );
          }
          return Row(
            children: <Widget>[
              Expanded(child: identityContent),
              const SizedBox(width: 4.0),
              infoButton,
              const SizedBox(width: 4.0),
              actionControl,
            ],
          );
        },
      ),
    );
  }
}
