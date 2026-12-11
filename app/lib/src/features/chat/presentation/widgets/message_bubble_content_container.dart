import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/services/turn_event.dart' show LiveRuntimePhaseKind;
import '../../../composer/domain/composer_inline_tokenizer.dart';
import '../../../composer/models/line_review_comment.dart';
import '../../../composer/models/slash_command.dart';
import '../../../composer/presentation/trajectory_ref_chip.dart';
import '../../../composer/providers/composer_provider.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../../settings/providers/settings_provider.dart';
import '../../../studio/models/artifact.dart';
import '../../../studio/providers/studio_provider.dart';
import '../../../tool/models/tool_lifecycle.dart';
import '../../../tool/presentation/interactive_file_diff_modal.dart';
import '../../models/chat_message.dart';
import '../../widgets/attachment_tray.dart';
import '../../widgets/resource_pill.dart';
import '../grounded_smart_card.dart';
import '../inference_waiting_indicator.dart';
import '../markdown_renderer.dart';
import 'message_bubble.dart' show MessageBubbleHeaderAndResourceStrip;
import 'message_bubble_media_and_badges.dart';
import 'message_bubble_status_footer.dart';
import 'web_citation_pill.dart';

/// Container housing message bubble payload, attachments, media, tools, and status (`L102.G.1`).
class MessageBubbleContentContainer extends ConsumerWidget {
  static const String _cloudBackendWireName = 'cloud';
  static const String _cloudModelIdPrefix = 'cloud:';
  static const String _webCitationPillPrefix = '🌐';
  static const String _sourceArtifactIdPrefix = 'source:';
  static const String _callingToolFallbackLabel = 'Calling tool...';
  static const String _callingToolIndicatorKeyPrefix =
      'calling_tool_indicator_';
  static final RegExp _whitespaceRegex = RegExp(r'\s');

  final ChatMessage message;
  final String content;
  final bool isUser;
  final bool hasTrailingCompanion;
  final String? associatedUserPrompt;
  final VoidCallback? onRegenerate;
  final VoidCallback? onResendPrompt;
  final ValueChanged<String>? onEditPrompt;
  final VoidCallback? onMovePromptToComposer;
  final VoidCallback? onExpandedContent;
  final ResourceNavigationController? resourceNavigationController;

  const MessageBubbleContentContainer({
    super.key,
    required this.message,
    required this.content,
    required this.isUser,
    this.hasTrailingCompanion = false,
    this.associatedUserPrompt,
    this.onRegenerate,
    this.onResendPrompt,
    this.onEditPrompt,
    this.onMovePromptToComposer,
    this.onExpandedContent,
    this.resourceNavigationController,
  });

  void _handleResourceLinkTap(WidgetRef ref, WireResourceLink link) {
    switch (link.kind) {
      case ResourceLinkKind.file:
      case ResourceLinkKind.symbol:
        final String path = link.effectivePath;
        final String title = link.line != null ? '$path:${link.line}' : path;
        final ArtifactRecord sourceArtifact = ArtifactRecord.initial(
          id: '$_sourceArtifactIdPrefix$path',
          kind: ArtifactKind.codeSnippet,
          title: title,
          content: link.line != null
              ? '// Source: $path (line ${link.line})'
              : '// Source: $path',
        );
        ref.read(studioProvider.notifier).openArtifact(
              sourceArtifact,
              tab: StudioTab.source,
            );
        ref.read(studioProvider.notifier).selectTab(StudioTab.source);
      case ResourceLinkKind.terminalBlock:
      case ResourceLinkKind.pythonExecution:
        ref.read(studioProvider.notifier).selectTab(StudioTab.terminal);
      case ResourceLinkKind.toolCall:
      case ResourceLinkKind.web:
      case ResourceLinkKind.artifact:
        break;
    }
  }

  void _handleAttachTokenToComposer(WidgetRef ref, String token) {
    final String existing = ref.read(composerProvider).text.trim();
    final String updated = existing.isEmpty ? token : '$existing $token';
    ref.read(composerProvider.notifier).updateText(updated);
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final Color bgColor = isUser
        ? theme.colorScheme.primaryContainer
        : theme.colorScheme.surfaceContainerLow;
    final Color fgColor = isUser
        ? theme.colorScheme.onPrimaryContainer
        : theme.colorScheme.onSurface;
    final String sanitizedContent =
        isUser && content.contains(LineReviewComment.promptBlockOpenTag)
            ? LineReviewComment.stripPromptBlock(content)
            : content;
    final ({List<String> leadingHandles, String bodyContent}) handleSplit =
        isUser
            ? ComposerInlineTokenizer.splitPureLeadingHandleLines(
                sanitizedContent,
              )
            : (leadingHandles: const <String>[], bodyContent: sanitizedContent);
    final List<String> handles = handleSplit.leadingHandles;
    final String bodyContent = handleSplit.bodyContent;
    final bool hasSttTag = isUser && hasSttSystemTag(message.content);
    final List<LineReviewComment> lineComments = isUser
        ? LineReviewComment.parseFromPromptBlock(
            message.content.contains(LineReviewComment.promptBlockOpenTag)
                ? message.content
                : content,
          )
        : const <LineReviewComment>[];

    final (
      bool isSlashCommand,
      SlashCommand? matchedSlashCmd,
      String slashArgs
    ) = isUser
        ? () {
            final List<SlashCommand> availableCommands =
                ref.read(composerProvider.notifier).availableCommands;
            return _resolveSlashCommand(
              bodyContent,
              availableCommands.isNotEmpty
                  ? availableCommands
                  : SlashCommand.defaultCommands,
            );
          }()
        : (false, null, '');

    final double viewportWidth = MediaQuery.sizeOf(context).width;
    final bool isMobile = viewportWidth < LayoutConstants.phoneBreakpoint;
    final double maxRatio = isMobile
        ? LayoutConstants.messageBubbleMobileMaxWidthRatio
        : LayoutConstants.messageBubbleMaxWidthRatio;

    final double horizontalPad = isMobile
        ? LayoutConstants.spacingMedium - 2.0
        : LayoutConstants.spacingMedium;

    return Container(
      constraints: BoxConstraints(
        maxWidth: viewportWidth * maxRatio,
      ),
      padding: EdgeInsets.symmetric(
        horizontal: horizontalPad,
        vertical: isMobile ? 9.0 : 10.0,
      ),
      decoration: _buildBubbleDecoration(theme, bgColor),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          ..._buildUserHeaderBadges(hasSttTag),
          ..._buildContextAndAttachmentsSection(
            context,
            lineComments: lineComments,
            handles: handles,
            hasBodyContent: bodyContent.trim().isNotEmpty,
          ),
          ..._buildBodySection(
            theme,
            ref: ref,
            fgColor: fgColor,
            bodyContent: bodyContent,
            isSlashCommand: isSlashCommand,
            matchedSlashCmd: matchedSlashCmd,
            slashArgs: slashArgs,
          ),
          if (message.resourceLinks.isNotEmpty) _buildResourcePillsSection(ref),
          if (message.isStopped || message.isFailed || message.isEmptyCompleted)
            MessageBubbleStatusFooter(
              message: message,
              content: content,
              associatedUserPrompt: associatedUserPrompt,
              onRegenerate: onRegenerate,
              onResendPrompt: onResendPrompt,
              onEditPrompt: onEditPrompt,
              onMovePromptToComposer: onMovePromptToComposer,
            ),
        ],
      ),
    );
  }

  BoxDecoration _buildBubbleDecoration(
    ThemeData theme,
    Color bgColor,
  ) {
    final bool isDark = theme.brightness == Brightness.dark;
    final Color assistantBubbleFill = isDark
        ? theme.colorScheme.surfaceContainerHigh.withValues(alpha: 0.62)
        : theme.colorScheme.surfaceContainer;
    final Color baseBg = isUser ? bgColor : assistantBubbleFill;
    final Color effectiveBg = message.isFailedOrEmptyStopped
        ? Color.alphaBlend(
            theme.colorScheme.errorContainer.withValues(alpha: 0.24),
            baseBg,
          )
        : baseBg;
    const Radius fullCorner = Radius.circular(LayoutConstants.radiusLarge);
    const Radius tailCorner = Radius.circular(LayoutConstants.radiusSmall);
    return BoxDecoration(
      color: effectiveBg,
      borderRadius: isUser
          ? const BorderRadius.only(
              topLeft: fullCorner,
              topRight: fullCorner,
              bottomLeft: fullCorner,
              bottomRight: tailCorner,
            )
          : const BorderRadius.only(
              topLeft: tailCorner,
              topRight: fullCorner,
              bottomLeft: fullCorner,
              bottomRight: fullCorner,
            ),
    );
  }

  List<Widget> _buildUserHeaderBadges(bool hasSttTag) {
    return <Widget>[
      if (isUser &&
          message.effectiveModelBinding != null &&
          message.resourceLinks.isEmpty)
        Padding(
          padding: const EdgeInsets.only(bottom: LayoutConstants.spacingTiny),
          child: MessageBubbleHeaderAndResourceStrip(
            message: message,
            navigationController: resourceNavigationController,
          ),
        ),
      if (isUser && hasSttTag)
        const Padding(
          padding: EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
          child: SttProvenanceBadge(isOnPrimaryBubble: true),
        ),
    ];
  }

  (bool, SlashCommand?, String) _resolveSlashCommand(
    String bodyContent,
    List<SlashCommand> catalog,
  ) {
    final String trimmed = bodyContent.trim();
    final bool isSlashCommand =
        isUser && trimmed.startsWith(MessageBubbleConstants.slashPrefix);
    if (!isSlashCommand) {
      return (false, null, '');
    }
    final int spaceIdx = trimmed.indexOf(_whitespaceRegex);
    final String slashCmdName =
        spaceIdx == -1 ? trimmed : trimmed.substring(0, spaceIdx);
    final String slashArgs =
        spaceIdx == -1 ? '' : trimmed.substring(spaceIdx + 1).trim();
    final SlashCommand? matchedSlashCmd =
        ComposerInlineTokenizer.resolveSlashCommand(slashCmdName, catalog);
    if (matchedSlashCmd == null) {
      return (false, null, '');
    }
    return (true, matchedSlashCmd, slashArgs);
  }

  List<Widget> _buildContextAndAttachmentsSection(
    BuildContext context, {
    required List<LineReviewComment> lineComments,
    required List<String> handles,
    required bool hasBodyContent,
  }) {
    return <Widget>[
      if (lineComments.isNotEmpty ||
          handles.isNotEmpty ||
          message.attachments.isNotEmpty)
        Padding(
          padding: EdgeInsets.only(
            bottom: hasBodyContent ? LayoutConstants.spacingSmall : 0,
          ),
          child: AttachmentTray(
            key: Key(
              MessageBubbleConstants.messageContextTrayKey(message.id),
            ),
            isOnPrimaryBubble: isUser,
            attachments: message.attachments
                .map(WireAttachment.fromAttachmentItem)
                .toList(growable: false),
            extraContextItems: <Widget>[
              for (final LineReviewComment c in lineComments)
                UnifiedContextPill(
                  key: Key(
                    MessageBubbleConstants.sentLineCommentKey(
                      c.filePath,
                      c.lineNumber,
                    ),
                  ),
                  icon: Icons.rate_review_outlined,
                  svgGlyph: OnboardingSvgGlyph.editPen,
                  label: '${c.locationLabel} — "${c.comment}"',
                  isOnPrimaryBubble: isUser,
                  onTap: () => InteractiveFileDiffModal.showForComment(
                    context,
                    comment: c,
                  ),
                ),
              for (final String h in handles)
                TrajectoryRefBadge(
                  handle: h,
                  isOnPrimaryBubble: isUser,
                ),
            ],
            expandedExtraContent: const <Widget>[],
          ),
        ),
      if (message.attachments.any((a) => a.isImage || a.isVideo || a.isAudio))
        Padding(
          padding: EdgeInsets.only(
            bottom: hasBodyContent ? LayoutConstants.spacingSmall : 0,
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: message.attachments
                .where((a) => a.isImage || a.isVideo || a.isAudio)
                .map((att) => TrajectoryMediaCard(attachment: att))
                .toList(growable: false),
          ),
        ),
    ];
  }

  List<Widget> _buildBodySection(
    ThemeData theme, {
    required WidgetRef ref,
    required Color fgColor,
    required String bodyContent,
    required bool isSlashCommand,
    required SlashCommand? matchedSlashCmd,
    required String slashArgs,
  }) {
    return <Widget>[
      if (isSlashCommand && matchedSlashCmd != null)
        Padding(
          padding: const EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
          child: MessageSlashCommandBadge(
            command: matchedSlashCmd,
            arguments: slashArgs,
            isOnPrimaryBubble: isUser,
          ),
        ),
      if (isSlashCommand)
        if (slashArgs.isNotEmpty)
          DefaultTextStyle(
            style: theme.textTheme.bodyMedium!.copyWith(color: fgColor),
            child: StreamingMarkdownRenderer(
              content: slashArgs,
              isStreaming: message.isStreaming,
              isOnPrimaryBubble: isUser,
            ),
          )
        else
          const SizedBox.shrink()
      else if (message.isStreaming && bodyContent.trim().isEmpty)
        InferenceWaitingIndicator(
          isReasoning: message.reasoning.isGenerating,
          isAwaitingCompute: message.isAwaitingCompute,
          reasoningTokenCount: message.reasoning.tokenCount,
          livePhase: message.livePhase,
          livePhaseStatus: message.livePhase?.statusLine,
          isRemote: message.effectiveModelBinding?.backend ==
                  _cloudBackendWireName ||
              (message.effectiveModelBinding?.modelId
                      .startsWith(_cloudModelIdPrefix) ??
                  false) ||
              ref.watch(
                settingsProvider
                    .select((s) => s.isRemoteBackend || s.backendMode.isRemote),
              ),
          onExpanded: onExpandedContent,
          activeToolName: message.tools
              .where((t) => t.lifecycle == ToolLifecycleState.running)
              .map((t) => t.name)
              .firstOrNull,
        )
      else if (bodyContent.trim().isNotEmpty) ...<Widget>[
        DefaultTextStyle(
          style: theme.textTheme.bodyMedium!.copyWith(color: fgColor),
          child: StreamingMarkdownRenderer(
            content: bodyContent,
            isStreaming: message.isStreaming,
            isOnPrimaryBubble: isUser,
            groundingSourceText: isUser || message.tools.isEmpty
                ? null
                : collectSmartCardToolGroundingSource(
                    bodyContent,
                    message.tools.map((t) => t.resultPreview),
                  ),
          ),
        ),
        if (message.isStreaming &&
            message.livePhase?.kind == LiveRuntimePhaseKind.executingTool &&
            !message.tools
                .any((t) => t.lifecycle == ToolLifecycleState.running))
          Padding(
            padding: const EdgeInsets.only(top: LayoutConstants.spacingSmall),
            child: Row(
              key: Key('$_callingToolIndicatorKeyPrefix${message.id}'),
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                SizedBox(
                  width: 12.0,
                  height: 12.0,
                  child: CircularProgressIndicator(
                    strokeWidth: 1.8,
                    color: theme.colorScheme.primary,
                  ),
                ),
                const SizedBox(width: 6.0),
                Flexible(
                  child: Text(
                    message.livePhase!.statusLine.trim().isNotEmpty
                        ? message.livePhase!.statusLine
                        : _callingToolFallbackLabel,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                ),
              ],
            ),
          ),
        if (message.isStreaming &&
            message.livePhase?.isDegradedOrRetrying == true)
          Padding(
            padding: const EdgeInsets.only(top: LayoutConstants.spacingSmall),
            child: Row(
              key: Key(
                MessageBubbleConstants.midStreamRetryStatusKey(message.id),
              ),
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Icon(
                  Icons.cloud_sync_rounded,
                  size: MessageBubbleConstants.retryIconSize,
                  color: theme.colorScheme.tertiary,
                ),
                const SizedBox(width: 6.0),
                Flexible(
                  child: Text(
                    '[${message.livePhase!.badgeLabel}] ${message.livePhase!.statusLine}',
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: theme.colorScheme.tertiary,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                ),
              ],
            ),
          ),
      ],
    ];
  }

  Widget _buildResourcePillsSection(WidgetRef ref) {
    return Padding(
      padding: EdgeInsets.only(
        top: content.trim().isNotEmpty ? LayoutConstants.spacingSmall : 0.0,
      ),
      child: Wrap(
        key: Key(MessageBubbleConstants.messageResourcePillsKey(message.id)),
        spacing: MessageBubbleConstants.resourcePillSpacing,
        runSpacing: MessageBubbleConstants.resourcePillRunSpacing,
        children: <Widget>[
          for (final WireResourceLink link in message.resourceLinks)
            if (link.kind == ResourceLinkKind.web &&
                link.rawPath.startsWith(_webCitationPillPrefix))
              WebCitationPill.fromRawPill(link.rawPath, url: link.url)
            else
              ResourcePill(
                link: link,
                navigationController: resourceNavigationController,
                onTap: (WireResourceLink tapped) =>
                    _handleResourceLinkTap(ref, tapped),
                onAttachFileToComposer: (String token) =>
                    _handleAttachTokenToComposer(ref, token),
              ),
        ],
      ),
    );
  }
}
