import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../../studio/models/artifact_kind.dart';
import '../../../studio/models/artifact_record.dart';
import '../../../studio/providers/studio_provider.dart';

/// Interactive web citation pill widget rendering `[🌐 domain — Title]`.
///
/// Tapping opens the clean Reader Mode Markdown view inside the Studio surface.
class WebCitationPill extends ConsumerWidget {
  final String domain;
  final String title;
  final String? url;
  final String? markdownContent;

  const WebCitationPill({
    super.key,
    required this.domain,
    required this.title,
    this.url,
    this.markdownContent,
  });

  /// Factory parsing a pill string like `[🌐 techjournal.example.com — Quantum Advances]`.
  factory WebCitationPill.fromRawPill(
    String rawPill, {
    String? url,
    String? markdownContent,
  }) {
    var clean = rawPill.trim();
    if (clean.startsWith('[')) clean = clean.substring(1);
    if (clean.endsWith(']')) clean = clean.substring(0, clean.length - 1);
    if (clean.startsWith('🌐')) clean = clean.substring('🌐'.length).trim();

    String domain = ToolActionConstants.defaultWebDomain;
    String title = clean;
    if (clean.contains('—')) {
      final parts = clean.split('—');
      domain = parts.first.trim();
      title = parts.sublist(1).join('—').trim();
    } else if (clean.contains('-')) {
      final parts = clean.split('-');
      domain = parts.first.trim();
      title = parts.sublist(1).join('-').trim();
    }

    return WebCitationPill(
      domain: domain,
      title: title,
      url: url,
      markdownContent: markdownContent,
    );
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final theme = Theme.of(context);

    return Container(
      margin: const EdgeInsets.symmetric(vertical: LayoutConstants.spacingTiny),
      child: Material(
        color: Colors.transparent,
        child: InkWell(
          onTap: () => _openReaderMode(ref),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          child: Container(
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingCompact,
              vertical: LayoutConstants.spacingTiny,
            ),
            decoration: BoxDecoration(
              color: theme.colorScheme.surfaceContainerHigh,
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.globe,
                  fallbackIcon: Icons.public_rounded,
                  size: LayoutConstants.iconSizeMini,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: LayoutConstants.spacingTiny),
                Flexible(
                  child: Text(
                    domain,
                    style: theme.textTheme.labelSmall?.copyWith(
                      fontWeight: FontWeight.w600,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
                const Text(
                  ToolActionConstants.emDashSeparator,
                  style: TextStyle(
                    fontSize: LayoutConstants.fontSizeBadgeAction,
                  ),
                ),
                Flexible(
                  child: Text(
                    title,
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: theme.colorScheme.onSurface,
                    ),
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
                const SizedBox(width: LayoutConstants.spacingTiny),
                Icon(
                  Icons.article_outlined,
                  size: LayoutConstants.iconSizeMini,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  void _openReaderMode(WidgetRef ref) {
    final content = markdownContent ??
        '# $title\n\n**${ToolActionConstants.sourceLabel}**: [${url ?? domain}](${url ?? "https://$domain"})\n\n${ToolActionConstants.cleanReaderModeContent}';
    final artifact = ArtifactRecord.initial(
      id: 'citation_${domain.hashCode}_${title.hashCode}',
      title: title,
      kind: ArtifactKind.document,
      content: content,
    );

    ref.read(studioProvider.notifier).openArtifact(artifact, snapPoint: 0.92);
  }
}
