import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../rust/api/mirror/models.dart'
    show RunStatus_Queued, RunStatus_Yielded;
import '../../../chat/presentation/widgets/stalled_runs_banner_card.dart';
import '../../../chat/providers/chat_provider.dart';
import '../../../chat/providers/runs_provider.dart';
import '../../data/autoresume_policy.dart';
import '../../providers/settings_provider.dart';
import 'settings_card_header.dart';

/// Radio card persisting `[session].autoresume` — what the app restores after a reload,
/// quit or crash.
///
/// The current value comes from the Rust snapshot; until it has been projected the options are
/// shown unselected and disabled, because the built-in default is chosen by Rust per platform.
class AutoresumePolicyCard extends ConsumerWidget {
  const AutoresumePolicyCard({
    super.key,
    this.forcedPolicy,
    this.onChanged,
    this.stalledRuns = const <StalledRunBannerItem>[],
    this.onResumeAll,
  });

  final AutoresumePolicy? forcedPolicy;
  final ValueChanged<AutoresumePolicy>? onChanged;
  final List<StalledRunBannerItem> stalledRuns;
  final VoidCallback? onResumeAll;

  static const String cardKey = ToolActionConstants.autoresumeCardKey;
  static const Key cardWidgetKey = Key(cardKey);
  static const String tilePrefix = ToolActionConstants.autoresumeTilePrefix;

  /// Widget key of the radio tile for [policy].
  static Key tileKey(AutoresumePolicy policy) =>
      Key('$tilePrefix${policy.wireName}');

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final AutoresumePolicy? current = forcedPolicy ??
        ref.watch(settingsProvider.select((state) => state.autoresumePolicy));
    final ConfigProjectionNotifier notifier = ref.read(
      settingsProvider.notifier,
    );
    final List<StalledRunBannerItem> effectiveStalledRuns = stalledRuns
            .isNotEmpty
        ? stalledRuns
        : ref
            .watch(runsProvider)
            .runs
            .where(
              (r) =>
                  r.status is RunStatus_Yielded || r.status is RunStatus_Queued,
            )
            .map(
              (r) => StalledRunBannerItem(
                runId: r.id.field0,
                conversationTitle: r.spec.conversation.field0,
                lifecycleState:
                    r.status is RunStatus_Yielded ? 'yielded' : 'queued',
              ),
            )
            .toList(growable: false);

    return Card(
      key: cardWidgetKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const SettingsCardHeader(
              icon: Icons.restore_outlined,
              title: ToolActionConstants.autoresumeTitle,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              current == null
                  ? ToolActionConstants.autoresumePendingHint
                  : ToolActionConstants.autoresumeSubtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            for (final AutoresumePolicy policy in AutoresumePolicy.values)
              RadioListTile<AutoresumePolicy>(
                key: tileKey(policy),
                dense: true,
                contentPadding: EdgeInsets.zero,
                value: policy,
                groupValue: current,
                title: Text(policy.displayName),
                subtitle: Text(
                  policy.description,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
                onChanged: current == null
                    ? null
                    : (AutoresumePolicy? selected) {
                        if (selected != null) {
                          if (onChanged != null) {
                            onChanged!(selected);
                          } else {
                            notifier.setAutoresumePolicy(selected);
                          }
                        }
                      },
              ),
            if (current == AutoresumePolicy.resumePrompt ||
                current == AutoresumePolicy.continueOutput)
              StalledRunsBannerCard(
                stalledRuns: effectiveStalledRuns,
                onResumeAll: onResumeAll ??
                    () {
                      ref.read(chatProvider.notifier).continueTurn();
                    },
              ),
          ],
        ),
      ),
    );
  }
}
