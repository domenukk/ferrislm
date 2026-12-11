import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../features/chat/models/chat_message.dart';
import '../../features/chat/providers/chat_provider.dart';
import '../../features/conversation/models/conversation_item.dart';
import '../../features/conversation/providers/conversation_list_provider.dart';
import '../../features/model/presentation/widgets/onboarding_svg_icons.dart';
import '../constants/layout_constants.dart';
import '../constants/theme_constants.dart';
import '../router/app_router.dart';
import '../widgets/flm_nav_icon.dart';
import 'notification_coordinator.dart';

/// Fixed height of the single top system health strip (`36 px`, `L107.D.1`).
const double kTopSystemHealthBannerHeight = 36.0;

/// Single priority-muxed `36 px` top system health strip (`Slot 4`, `L107.D.1`).
///
/// Replaces stacked `ErrorBanner` + `ConfigRecoveryBanner` + `UpdateBanner` + `AppAttentionBanner`
/// towers with at most **1** strip displaying the highest-priority condition
/// (`ActionRequiredInOtherChat > StorageOrConfigDegraded > HardwareFallback > UpdateAvailable`)
/// plus a `[+K more ▾]` popover for any lower-priority conditions.
class TopSystemHealthBanner extends ConsumerWidget {
  static const String _bannerKey = 'top_system_health_banner';
  static const String _titleKey = 'top_system_health_banner_title';
  static const String _dismissKey = 'top_system_health_banner_dismiss';
  static const String _moreButtonKey = 'top_system_health_banner_more_button';
  static const String _moreLabelKey = 'top_system_health_banner_more_label';
  static const String _moreTooltip = 'Additional system notices';
  static const String _actionRequiredPrefix = 'action_required:';
  static const String _attentionIdPrefix = 'attn_';
  static const String _fallbackErrorId = 'err_fallback';
  static const String _fallbackErrorDedupKey = 'system:fallback_error';
  static const String _waitingForReplySuffix = ' · Waiting for reply';
  static const double _moreBgAlpha = 0.12;
  static const double _dismissIconSize = 15.0;
  static const double _moreChevronSize = 13.0;

  final String? inlineErrorMessage;
  final VoidCallback? onClearError;
  final String? fallbackErrorMessage;
  final VoidCallback? onDismissError;

  const TopSystemHealthBanner({
    super.key,
    this.inlineErrorMessage,
    this.onClearError,
    this.fallbackErrorMessage,
    this.onDismissError,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final String? activeConvId = ref.watch(
      routerProvider.select((RouterState r) => r.selectedConversationId),
    );
    final convList = ref.watch(conversationListProvider);
    final attentionConvs = convList.attentionConversations(activeConvId);
    final candidates = _collectSortedCandidates(ref, attentionConvs);
    if (candidates.isEmpty) {
      return const SizedBox.shrink();
    }

    final primary = candidates.first;
    final extraCount = candidates.length - 1;
    final theme = Theme.of(context);
    final isError = primary.severity == NoticeSeverity.error;
    final isWarning = primary.severity == NoticeSeverity.warning;
    final bool isChatAttention =
        primary.dedupKey.startsWith(_actionRequiredPrefix);

    final bgColor = isError
        ? theme.colorScheme.errorContainer
        : theme.colorScheme.surfaceContainerHigh;
    final fgColor = isError
        ? theme.colorScheme.onErrorContainer
        : theme.colorScheme.onSurface;
    final controlColor = isError
        ? theme.colorScheme.onErrorContainer
        : theme.colorScheme.onSurfaceVariant;
    final accentColor = isError
        ? theme.colorScheme.onErrorContainer
        : (isWarning
            ? ThemeConstants.rustAccentGlow
            : theme.colorScheme.onSurfaceVariant);

    return Semantics(
      container: true,
      liveRegion: true,
      child: ConstrainedBox(
        key: const Key(_bannerKey),
        constraints: const BoxConstraints(
          minHeight: kTopSystemHealthBannerHeight,
          minWidth: double.infinity,
        ),
        child: Material(
          color: bgColor,
          child: Padding(
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingMedium,
            ),
            child: Row(
              children: <Widget>[
                if (isChatAttention)
                  const FlmNavIcon(
                    glyph: FlmNavGlyph.chats,
                    fallbackIcon: Icons.chat_bubble_outline_rounded,
                    isSelected: false,
                    size: 16,
                  )
                else
                  OnboardingSvgIcon(
                    glyph: isError
                        ? OnboardingSvgGlyph.alertCircle
                        : (isWarning
                            ? OnboardingSvgGlyph.compass
                            : OnboardingSvgGlyph.reasoningSpark),
                    fallbackIcon: isError
                        ? Icons.error_outline_rounded
                        : (isWarning
                            ? Icons.warning_amber_rounded
                            : Icons.info_outline_rounded),
                    size: 16,
                    color: accentColor,
                    isHighlighted: isError || isWarning,
                  ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: isChatAttention
                      ? InkWell(
                          borderRadius: BorderRadius.circular(
                            LayoutConstants.radiusSmall,
                          ),
                          onTap: () => _onMoreNoticeSelected(
                            ref: ref,
                            notice: primary,
                          ),
                          child: _buildBannerTitleWidget(
                            theme: theme,
                            fgColor: fgColor,
                            formattedTitle: primary.formattedBadgeTitle,
                          ),
                        )
                      : _buildBannerTitleWidget(
                          theme: theme,
                          fgColor: fgColor,
                          formattedTitle: primary.formattedBadgeTitle,
                        ),
                ),
                if (extraCount > 0)
                  _buildMoreMenuButton(
                    ref: ref,
                    theme: theme,
                    controlColor: controlColor,
                    candidates: candidates,
                    extraCount: extraCount,
                  ),
                const SizedBox(width: 4),
                IconButton(
                  key: const Key(_dismissKey),
                  tooltip: 'Dismiss notice',
                  visualDensity: VisualDensity.compact,
                  padding: EdgeInsets.zero,
                  constraints: const BoxConstraints(
                    minWidth: kTopSystemHealthBannerHeight,
                    minHeight: kTopSystemHealthBannerHeight,
                  ),
                  style: IconButton.styleFrom(
                    tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                  ),
                  icon: OnboardingSvgIcon(
                    glyph: OnboardingSvgGlyph.closeX,
                    fallbackIcon: Icons.close_rounded,
                    size: _dismissIconSize,
                    color: controlColor,
                  ),
                  onPressed: () => _dismissPrimary(
                    ref: ref,
                    primary: primary,
                    attentionConvs: attentionConvs,
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  List<UserNoticeItem> _collectSortedCandidates(
    WidgetRef ref,
    List<ConversationItem> attentionConvs,
  ) {
    final notificationState = ref.watch(notificationCoordinatorProvider);
    Set<String> inlineFailedReasons = const <String>{};
    if (notificationState.systemBanners.isNotEmpty) {
      final ({String? convId, int failureRev, bool hasFailed}) failureSlice =
          ref.watch(
        chatProvider.select(
          (s) => (
            convId: s.conversationId,
            failureRev: s.failureRevision,
            hasFailed: s.hasFailedMessage,
          ),
        ),
      );
      if (failureSlice.hasFailed) {
        inlineFailedReasons = ref
            .read(chatProvider)
            .messages
            .where((ChatMessage m) => m.isFailed && m.failureReason != null)
            .map((ChatMessage m) => m.failureReason!.trim())
            .where((String s) => s.isNotEmpty)
            .toSet();
      }
    }
    final candidates = <UserNoticeItem>[
      for (final UserNoticeItem b in notificationState.systemBanners)
        if (!inlineFailedReasons.contains(b.title.trim())) b,
    ];

    if (notificationState.attentionBannerEnabled) {
      for (final conv in attentionConvs) {
        if (!conv.liveState.isAwaitingDecision) continue;
        candidates.add(
          UserNoticeItem(
            id: '$_attentionIdPrefix${conv.id}',
            severity: NoticeSeverity.info,
            placement: NoticePlacement.systemBanner,
            dedupKey: '$_actionRequiredPrefix${conv.id}',
            title: '${conv.title}$_waitingForReplySuffix',
            detail: conv.lastMessagePreview,
            timestampMs: conv.lastActivityAt.millisecondsSinceEpoch,
            systemPriority: SystemNoticePriority.actionRequiredInOtherChat,
          ),
        );
      }
    }

    final resolvedErrorMsg = inlineErrorMessage ?? fallbackErrorMessage;
    if (resolvedErrorMsg != null && resolvedErrorMsg.trim().isNotEmpty) {
      candidates.add(
        UserNoticeItem(
          id: _fallbackErrorId,
          severity: NoticeSeverity.error,
          placement: NoticePlacement.systemBanner,
          dedupKey: _fallbackErrorDedupKey,
          title: resolvedErrorMsg.trim(),
          timestampMs: 0,
          systemPriority: SystemNoticePriority.storageOrConfigDegraded,
        ),
      );
    }

    candidates.sort((a, b) {
      final pa = a.systemPriority?.rank ?? 0;
      final pb = b.systemPriority?.rank ?? 0;
      if (pa != pb) return pb.compareTo(pa);
      return b.timestampMs.compareTo(a.timestampMs);
    });
    return candidates;
  }

  Widget _buildMoreMenuButton({
    required WidgetRef ref,
    required ThemeData theme,
    required Color controlColor,
    required List<UserNoticeItem> candidates,
    required int extraCount,
  }) {
    return PopupMenuButton<UserNoticeItem>(
      key: const Key(_moreButtonKey),
      tooltip: _moreTooltip,
      padding: EdgeInsets.zero,
      onSelected: (UserNoticeItem notice) => _onMoreNoticeSelected(
        ref: ref,
        notice: notice,
      ),
      itemBuilder: (ctx) => <PopupMenuEntry<UserNoticeItem>>[
        for (var i = 1; i < candidates.length; i++)
          PopupMenuItem<UserNoticeItem>(
            value: candidates[i],
            child: Text(candidates[i].formattedBadgeTitle),
          ),
      ],
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
        decoration: BoxDecoration(
          color: controlColor.withValues(alpha: _moreBgAlpha),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Text(
              '+$extraCount more',
              key: const Key(_moreLabelKey),
              style: theme.textTheme.labelSmall?.copyWith(
                color: controlColor,
                fontWeight: FontWeight.w600,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
            ),
            const SizedBox(width: 2),
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.chevronDown,
              fallbackIcon: Icons.keyboard_arrow_down_rounded,
              size: _moreChevronSize,
              color: controlColor,
            ),
          ],
        ),
      ),
    );
  }

  void _onMoreNoticeSelected({
    required WidgetRef ref,
    required UserNoticeItem notice,
  }) {
    final String dedupKey = notice.dedupKey;
    if (dedupKey.startsWith(_actionRequiredPrefix)) {
      final String convId = dedupKey.substring(_actionRequiredPrefix.length);
      if (convId.isNotEmpty) {
        ref.read(routerProvider.notifier).openConversation(convId);
        ref
            .read(conversationListProvider.notifier)
            .dismissAttentionBanner(convId);
      }
      return;
    }
    if (dedupKey == _fallbackErrorDedupKey) {
      onClearError?.call();
      onDismissError?.call();
      return;
    }
    ref
        .read(notificationCoordinatorProvider.notifier)
        .dismissSystemBanner(dedupKey);
  }

  Widget _buildBannerTitleWidget({
    required ThemeData theme,
    required Color fgColor,
    required String formattedTitle,
  }) {
    final TextStyle? baseStyle = theme.textTheme.labelMedium?.copyWith(
      color: fgColor,
      fontWeight: FontWeight.w600,
    );
    final int suffixIndex = formattedTitle.indexOf(_waitingForReplySuffix);
    if (suffixIndex > 0) {
      final String convTitle = formattedTitle.substring(0, suffixIndex);
      final String trailing = formattedTitle.substring(suffixIndex);
      return Row(
        children: <Widget>[
          Flexible(
            child: Text(
              convTitle,
              key: const Key(_titleKey),
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: baseStyle,
            ),
          ),
          Flexible(
            flex: 0,
            child: Text(
              trailing,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: baseStyle?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
                fontWeight: FontWeight.w500,
              ),
            ),
          ),
        ],
      );
    }
    return Text(
      formattedTitle,
      key: const Key(_titleKey),
      maxLines: 1,
      overflow: TextOverflow.ellipsis,
      style: baseStyle,
    );
  }

  void _dismissPrimary({
    required WidgetRef ref,
    required UserNoticeItem primary,
    required List<ConversationItem> attentionConvs,
  }) {
    if (primary.id == _fallbackErrorId) {
      onClearError?.call();
      onDismissError?.call();
    } else if (primary.id.startsWith(_attentionIdPrefix) &&
        attentionConvs.isNotEmpty) {
      final String convId = primary.id.substring(_attentionIdPrefix.length);
      ref.read(conversationListProvider.notifier).dismissAttentionBanner(
            convId.isNotEmpty ? convId : attentionConvs.first.id,
          );
    } else {
      ref
          .read(notificationCoordinatorProvider.notifier)
          .dismissSystemBanner(primary.dedupKey);
    }
  }
}
