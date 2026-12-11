import 'package:flutter/material.dart';

/// Centralized layout metrics, keys, durations, alphas, and copy for
/// Chat Message Bubbles, Voice STT Badges, Slash Badges, and Media Cards (`L158.A`).
abstract final class MessageBubbleConstants {
  const MessageBubbleConstants._();

  // ===========================================================================
  // Layout Metrics & Dimensions
  // ===========================================================================
  static const double sttBadgeVerticalPadding = 2.0;
  static const double sttBadgeHorizontalPadding = 8.0;
  static const double sttIconSize = 12.0;
  static const double sttBadgeFontSize = 10.5;

  static const double slashBadgePaddingHorizontal = 10.0;
  static const double slashBadgePaddingVertical = 5.0;
  static const double slashBadgeIconSize = 16.0;
  static const double slashBadgeFontSize = 13.0;
  static const double slashCategoryFontSize = 10.0;
  static const double slashCategoryPaddingHorizontal = 6.0;
  static const double slashCategoryPaddingVertical = 1.5;

  static const double mediaImageWidth = 220.0;
  static const double mediaImageHeight = 130.0;
  static const double mediaImageFallbackHeight = 110.0;
  static const double mediaFallbackIconSize = 32.0;
  static const double mediaClipIconSize = 18.0;
  static const double mediaHashIconSize = 12.0;
  static const double mediaHashFontSize = 10.5;
  static const double mediaActionButtonSize = 28.0;
  static const double mediaActionIconSize = 16.0;

  static const double assistantAvatarSizeDesktop = 30.0;
  static const double assistantAvatarSizeMobile = 26.0;
  static const double assistantHeaderBottomPadding = 4.0;
  static const double userBubbleHorizontalPaddingDesktop = 4.0;
  static const double userBubbleHorizontalPaddingMobile = 2.0;
  static const double userBubbleVerticalPadding = 4.0;

  static const double resourcePillSpacing = 6.0;
  static const double resourcePillRunSpacing = 6.0;
  static const double retryIconSize = 14.0;

  static const Duration maxTapDuration = Duration(milliseconds: 350);

  // ===========================================================================
  // Opacity & Alpha Values
  // ===========================================================================
  static const double sttBackgroundAlpha = 0.16;
  static const double sttBorderAlpha = 0.45;
  static const double slashSurfaceAlpha = 0.55;
  static const double slashBorderAlpha = 0.35;
  static const double slashCategoryAlpha = 0.12;
  static const double mediaSurfaceAlpha = 0.75;
  static const double mediaClipAlpha = 0.12;
  static const double bubbleErrorBorderAlpha = 0.45;
  static const double expandActionAlpha = 0.6;

  // ===========================================================================
  // Semantic Widget Keys
  // ===========================================================================
  static const Key slashCommandBadgeKey = Key('message_slash_command_badge');

  static String bubbleFullscreenBtnKey(String id) =>
      'bubble_fullscreen_btn_$id';
  static String swipeToReplyKey(String id) => 'swipe_to_reply_$id';
  static String toggleActionsKey(String id) => 'toggle_actions_$id';
  static String messageContextTrayKey(String id) => 'message_context_tray_$id';
  static String sentLineCommentKey(String path, int line) =>
      'sent_line_comment_${path}_$line';
  static String trajectoryMediaCardKey(String id) =>
      'trajectory_media_card_$id';
  static String trajectoryImageKey(String id) => 'trajectory_image_$id';
  static String trajectoryVideoKey(String id) => 'trajectory_video_$id';
  static String downloadAttachmentKey(String id) => 'download_attachment_$id';
  static String shareAttachmentKey(String id) => 'share_attachment_$id';
  static String midStreamRetryStatusKey(String id) =>
      'mid_stream_retry_status_$id';
  static String messageResourcePillsKey(String id) =>
      'message_resource_pills_$id';

  // ===========================================================================
  // Copy Labels & Formatting Prefixes
  // ===========================================================================
  static const String sttBadgeLabel = 'Voice transcript';
  static const String videoClipPrefix = 'Video Clip · ';
  static const String audioClipPrefix = 'Voice Audio Clip · ';
  static const String dbPrefix = ' · DB ';
  static const String downloadTooltipPrefix = 'Download ';
  static const String shareTooltipPrefix = 'Share ';
  static const String defaultModelId = 'edge0-8b';
  static const String defaultBackend = 'local';
  static const String defaultReason = 'Auto';
  static const String turnPrefix = 'Turn #';
  static const String toolPrefix = 'tool `';
  static const String backtick = '`';
  static const String slashPrefix = '/';
  static const String sttMarker = 'the following text is from speech to text';
}
