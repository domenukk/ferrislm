import 'package:flutter/material.dart';

import '../../features/ferris_game/constants/ferris_game_constants.dart';
import '../../features/ferris_game/models/ferris_game_models.dart';

/// Centralized UI constants, tokens, sizing, colors, and user-facing copy
/// for the Ferris Wardrobe Studio and Crab Vault session state manager (`L156.C.4`).
abstract final class FerrisWardrobeConstants {
  const FerrisWardrobeConstants._();

  // ===========================================================================
  // Typography & Layout Dimensions (Wardrobe Studio)
  // ===========================================================================
  static const String fontFamily = 'Roboto';

  static const double maxContentWidth = 960.0;
  static const double surfacePadding = 6.0;
  static const double headerBottomPadding = 4.0;
  static const double listBottomPadding = 96.0;
  static const double sectionGap = 4.0;
  static const double titleGap = 2.0;
  static const double rowGap = 2.5;
  static const double tightGap = 2.0;
  static const double smallGap = 4.0;
  static const double mediumGap = 6.0;
  static const double pedestalBottomGap = 3.0;
  static const double actionButtonGap = 8.0;
  static const double actionButtonPadH = 10.0;
  static const double actionButtonPadV = 5.0;
  static const double actionButtonIconSize = 14.0;

  static const double vaultDialogWidth = 680.0;
  static const double vaultDialogHeight = 460.0;
  static const double vaultDialogRadius = 14.0;
  static const double vaultDialogInsetPadH = 16.0;
  static const double vaultDialogInsetPadV = 24.0;

  static const double activeUnderlineWidth = 28.0;
  static const double activeUnderlineHeight = 2.5;
  static const double activeUnderlineRadius = 1.25;

  static const double heroMascotSize = 100.0;
  static const double heroStageSize = 104.0;
  static const double heroStageWidth = 136.0;
  static const double heroStageHeight = 104.0;
  static const double heroStageRadius = 18.0;
  static const double heroNoChainShiftY = 0.0;
  static const double heroAuraAlpha = 0.22;
  static const double heroCardAlpha = 0.45;
  static const double heroStopMid = 0.68;
  static const double heroStopEnd = 1.0;

  static const double synergyStripPadV = 2.0;

  static const double previewMedallionWidth = 96.0;
  static const double previewMedallionHeight = 62.0;
  static const double previewMascotSize = 58.0;
  static const double previewChainMascotSize = 90.0;
  static const double previewHeadwearShiftY = 0.0;
  static const double previewBodyShiftY = 0.0;
  static const double previewBadgeInset = 3.5;
  static const double cosmeticCardWidth = 114.0;

  static const double cosmeticSpacing = 8.0;
  static const double cosmeticRunSpacing = 6.0;

  static const double titleFontSize = 12.5;
  static const double labelFontSize = 11.0;
  static const double chipFontSize = 9.5;
  static const double sessionsChipFontSize = 10.0;

  static const double sectionIconSize = 14.0;
  static const double stateIconSize = 12.0;

  static const double lockedOpacity = 0.46;

  static const Color unlockReadyAccent = Color(0xFFD49B54);
  static const Color sectionIconColor = Color(0xFFE58E6B);

  // ===========================================================================
  // Sessions & Crab Vault Layout Metrics
  // ===========================================================================
  static const double sessionsSurfacePadding = 8.0;
  static const double cardRadius = 12.0;
  static const double cardBorderWidth = 1.0;
  static const double activeBorderWidth = 1.6;
  static const double avatarGap = 10.0;
  static const double footerTopGap = 12.0;
  static const double cardPadding = 10.0;
  static const double emptyVerticalPad = 24.0;
  static const double emptyHorizontalPad = 16.0;
  static const double storeBtnPadH = 10.0;
  static const double storeBtnPadV = 4.0;
  static const double buttonIconSize = 14.0;
  static const double closeIconSize = 18.0;
  static const double avatarCircleSize = 42.0;
  static const double avatarBoxWidth = 48.0;
  static const double avatarBoxHeight = 42.0;
  static const double avatarBoxRadius = 10.0;
  static const double avatarMascotSize = 36.0;
  static const double avatarFillAlpha = 0.14;
  static const double avatarBorderAlpha = 0.45;
  static const double footerFontSize = 10.0;
  static const double footerIconSize = 12.0;
  static const double justStoredTintAlpha = 0.10;
  static const double compactVaultBreakpoint = 460.0;

  static const int secondsPerMinute = 60;
  static const int minutesPerHour = 60;
  static const int hoursPerDay = 24;

  static const Color activeBadgeAccent = Color(0xFF4EB8B2);

  // ===========================================================================
  // Semantic Widget Keys
  // ===========================================================================
  static const Key heroPedestalKey = Key('ferris_wardrobe_hero_pedestal');
  static const Key rollStyleButtonKey = Key('ferris_style_roll_button');
  static const Key resetToNothingButtonKey =
      Key('ferris_reset_to_nothing_button');
  static const Key resetNothingButtonKey = resetToNothingButtonKey;
  static const Key toggleDancingButtonKey = Key('ferris_toggle_dancing_button');
  static const Key noDancingButtonKey = toggleDancingButtonKey;
  static const Key heroStoreButtonKey =
      Key('ferris_wardrobe_hero_store_button');
  static const Key openVaultButtonKey = Key('ferris_style_open_vault_button');
  static const Key vaultCloseButtonKey = Key('ferris_vault_close_button');
  static const Key sessionDirectoryPathKey =
      Key('ferris_session_dir_path_text');

  static const String colorKeyPrefix = 'ferris_cosmetic_color_';
  static const String hatKeyPrefix = 'ferris_cosmetic_hat_';
  static const String hairKeyPrefix = 'ferris_cosmetic_hair_';
  static const String accessoryKeyPrefix = 'ferris_cosmetic_accessory_';
  static const String savedSlotCardKeyPrefix = 'ferris_saved_slot_';
  static const String loadSlotKeyPrefix = 'ferris_load_slot_';
  static const String deleteSlotKeyPrefix = 'ferris_delete_slot_';
  static const String presetButtonKeyPrefix = 'ferris_vault_preset_';

  // ===========================================================================
  // User-Facing Copy & Formatted Tooltips
  // ===========================================================================
  static const String carePoints = 'Bond';

  static const String shellSection = 'Shell Tints';
  static const String hatSection = 'Headwear';
  static const String hairSection = 'Hair & Beards';
  static const String accessorySection = 'Gear';

  static const String rollStyleButton = 'Roll Style';
  static const String resetToNothingButton = 'Nothing';
  static const String dancingOnButton = 'Dancing: On';
  static const String dancingOffButton = 'No Dancing';
  static const String resetToNothingTooltip =
      'Remove all equipped items and return to pure bare crab';
  static const String toggleDancingTooltip =
      'Toggle companion dancing and rave light animations';
  static const String storeButton = 'Store';
  static const String shellPerk = 'Cosmetic';
  static const String baseMultiplierPrefix = 'Base 1.0x';
  static const String starterLoadoutSummary = 'Pure Style (1.0×)';
  static const String equippedHint = 'Equipped';
  static const String equipHint = 'Tap to equip';
  static const String collectionTooltip =
      'Unlocked wardrobe cosmetics across Shell Tints, Headwear, Hair, and Gear';

  static const String vaultTitle = 'Stored Crabs';
  static const String emptyVault = 'No crabs stored yet';
  static const String loadTooltip = 'Load this crab';
  static const String deleteTooltip = 'Delete this crab';
  static const String closeVaultTooltip = 'Close Vault';
  static const String savedJustNow = 'just now';
  static const String sessionDirTooltip = 'Sanctuary save folder';
  static const String activeBadge = 'ACTIVE';

  static const List<String> quickPresetNames = <String>[
    'Reef Build',
    'Battle Team',
    'Rave Style',
  ];

  static String vaultButton(int count) => 'Vault ($count)';

  static String synergySummary(
    int unlocked,
    int total,
    FerrisCosmeticLoadout worn,
  ) {
    return '$unlocked / $total';
  }

  static String unlockChipLabel(int level) =>
      'Lv.$level · ${FerrisGameConstants.cosmeticTokenUnlockCost}';

  static String petPointsChipLabel(int carePts) => '$carePts';

  static String unlockByLevel(int level) => 'Locked — reach Lv.$level or spend '
      '${FerrisGameConstants.cosmeticTokenUnlockCost} Shells';

  static String unlockByCare(int level, int carePts) =>
      'Locked — reach Lv.$level or $carePts $carePoints';

  static String levelBadge(int level) => 'Lv.$level';

  static String slotSummary(FerrisSaveSlotSummary slot) =>
      '${slot.computeTokens} Shells  ·  Mood ${(slot.happiness * 100).round()}%  ·  ${slot.cosmetics.hat.displayName}  ·  ${slot.cosmetics.accessory.displayName}';

  static String minutesAgo(int mins) => '${mins}m ago';
  static String hoursAgo(int hours) => '${hours}h ago';
  static String daysAgo(int days) => '${days}d ago';
}
